"""Transcribe the sampled HumDial replies locally and compare the two audio models."""
import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import random
import re
from statistics import mean
import time
from urllib.error import HTTPError
from urllib.request import Request, build_opener
import wave

import driver
from evaluation_common import write_new_json
from export_replies import load
from run_humdial_task3 import MODELS, OUTPUT, ROLE, SEED
from run_judges import NoRedirect, parse_completion, rating, wav_bytes
from run_prosody_pilot import ENDPOINT, MODEL


METRICS = {'text_empathy': '文本共情（辅助）', 'vocal_empathy': '音频共情与情境匹配',
           'audio_naturalness': '音频自然度（模型评审）', 'voice_role_fit': '当前轮声音角色符合度',
           'voice_role_stability': '多轮声音风格稳定性'}
WHISPER = driver.ROOT.parents[1] / 'bench_v1' / 'URO-Bench' / 'models' / 'whisper-large-v3'


def local_path(value):
    text = str(value)
    if os.name != 'nt' and re.match(r'^[A-Za-z]:\\', text):
        return Path('/mnt') / text[0].lower() / text[3:].replace('\\', '/')
    return Path(value)


def available(path):
    try:
        return load(path)
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def transcript_path(root, model, sample, turn_id, funasr=False):
    directory = 'asr_targets_funasr_zh' if funasr else 'asr_targets'
    return root / directory / model / sample / f'turn_{turn_id:02d}.json'


def read_pcm16(path, sample_rate):
    from math import gcd
    import numpy as np
    from scipy.signal import resample_poly

    with wave.open(str(path), 'rb') as audio:
        if (audio.getnchannels(), audio.getsampwidth()) != (1, 2):
            raise ValueError('Expected mono PCM16 from the capture runner')
        rate = audio.getframerate()
        samples = np.frombuffer(audio.readframes(audio.getnframes()), dtype='<i2').astype('float32') / 32768.0
    if rate != sample_rate:
        divisor = gcd(rate, sample_rate)
        samples = resample_poly(samples, sample_rate // divisor, rate // divisor)
    return samples


def local_whisper(model_dir, timestamps=False, *, batch_size=None, pad_s=0):
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    import torch
    import torchaudio  # Load the native runtime before UTMOS considers bundled Windows packages.
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline

    torch.set_num_threads(2)
    device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    dtype = torch.float16 if device.startswith('cuda') else torch.float32
    model = AutoModelForSpeechSeq2Seq.from_pretrained(
        model_dir, torch_dtype=dtype, local_files_only=True, use_safetensors=True, low_cpu_mem_usage=True,
        attn_implementation='eager' if timestamps == 'word' else 'sdpa',
        device_map={'': device} if device.startswith('cuda') else None)
    processor = AutoProcessor.from_pretrained(model_dir, local_files_only=True)
    recognize = pipeline('automatic-speech-recognition', model=model, tokenizer=processor.tokenizer,
                         feature_extractor=processor.feature_extractor, torch_dtype=dtype,
                         **({} if getattr(model, 'hf_device_map', None) else {'device': device}))
    print(f'Whisper Large V3 ready on {device}', flush=True)

    def transcribe(paths, language):
        samples = [read_pcm16(path, 16000) for path in paths]
        if pad_s:
            import numpy as np
            samples = [np.pad(sample, round(16000 * pad_s)) for sample in samples]
        parameters = {'return_timestamps': timestamps,
                      'generate_kwargs': {'language': language, 'task': 'transcribe'}}
        size = min(len(samples), batch_size or (1 if timestamps else 4))
        try:
            guesses = recognize(samples, batch_size=size, **parameters)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            guesses = recognize(samples, batch_size=1, **parameters)
        results = []
        for result in guesses:
            row = {'backend': 'local_whisper_large_v3', 'text': result['text'].strip(), 'language': language,
                   'device': device, 'timestamps': timestamps}
            if timestamps:
                field = 'words' if timestamps == 'word' else 'segments'
                text_field = 'word' if field == 'words' else 'text'
                row[field] = [{text_field: chunk['text'], 'start': max(0, start - pad_s) if pad_s else start,
                               'end': max(0, end - pad_s) if pad_s and end is not None else end}
                              for chunk in result.get('chunks', []) for start, end in [chunk['timestamp']]
                              if start is not None and (end is not None or pad_s)]
            results.append(row)
        return results

    return transcribe


def transcribe_all(root, manifest, model_dir, english_only):
    transcribe = local_whisper(model_dir)
    from score_naturalness import UTMOS
    utmos = UTMOS(driver.ROOT / '_model_cache', offline=True)
    deadline = time.monotonic() + 3600
    seen = set()
    items = [item for item in manifest['samples'] if not english_only or item['language'] == 'en']
    while True:
        ready = {'zh': [], 'en': []}
        for model in MODELS:
            for item in items:
                sample = item['dialogue_id']
                key = model, sample
                if key in seen:
                    continue
                capture = available(root / 'captures' / model / sample / 'result.json')
                if capture is None:
                    continue
                turn = item['target_turn_id']
                path = transcript_path(root, model, sample, turn)
                reply = next((row for row in capture['turns'] if row['turn_id'] == turn), None)
                if reply and not path.exists():
                    ready[item['language']].append((path, local_path(reply['audio']), model, sample, turn))
                seen.add(key)
        for language, rows in ready.items():
            for start in range(0, len(rows), 4):
                group = rows[start:start + 4]
                try:
                    transcripts = transcribe([row[1] for row in group], language)
                except (RuntimeError, ValueError, OSError) as exc:
                    print(f'Whisper batch retry for {language}: {exc}', flush=True)
                    transcripts = []
                    for row in group:
                        try:
                            transcripts.extend(transcribe([row[1]], language))
                        except (RuntimeError, ValueError, OSError) as error:
                            transcripts.append({'status': 'failed', 'error': str(error)})
                for (path, wav, model, sample, turn), result in zip(group, transcripts, strict=True):
                    result.setdefault('status', 'transcribed' if result.get('text') else 'empty_transcript')
                    try:
                        result['utmos'] = utmos(wav)
                    except (RuntimeError, ValueError, OSError, ImportError) as exc:
                        result['utmos_error'] = str(exc)
                    path.parent.mkdir(parents=True, exist_ok=True)
                    write_new_json(path, result)
                    print(f'{model} {sample}/{turn}: {result["status"]}', flush=True)
        if len(seen) == len(items) * len(MODELS):
            return
        if time.monotonic() > deadline:
            raise TimeoutError('Local ASR is waiting for capture results')
        time.sleep(3)


def transcribe_zh(root, manifest):
    import torch
    from transcribe_funasr import funasr_to_whisper_raw, load_funasr

    torch.set_num_threads(4)
    recognizer = load_funasr(offline=True)
    for item in manifest['samples']:
        if item['language'] != 'zh':
            continue
        sample, turn = item['dialogue_id'], item['target_turn_id']
        for model in MODELS:
            out = transcript_path(root, model, sample, turn, funasr=True)
            if out.exists():
                continue
            capture = load(root / 'captures' / model / sample / 'result.json')
            reply = next((row for row in capture['turns'] if row['turn_id'] == turn), None)
            if reply is None:
                continue
            generated = recognizer.generate(input=str(local_path(reply['audio'])))
            result = funasr_to_whisper_raw(generated[0] if generated else {}, reply['audio_s'])
            previous = load(transcript_path(root, model, sample, turn))
            result.update(language='zh', device='cpu', status='transcribed' if result['text'] else 'empty_transcript',
                          utmos=previous.get('utmos'))
            out.parent.mkdir(parents=True, exist_ok=True)
            write_new_json(out, result)
            print(f'{model} {sample}/{turn}: {result["status"]}', flush=True)


JUDGE_PROMPT = '''Evaluate an audio-native assistant benchmark. Each of two anonymous assistants heard the
same prerecorded user turns in order, in a separate session with the same role. Listen to the actual user
audio at the marked target and listen to each candidate's reply audios. Use the user's heard emotion as the
main evidence for vocal empathy. Use the local ASR only for the secondary textual empathy score. Allow relevant
variations in calmness, warmth, and intensity. Evaluate the assistants separately using the same anchors.
Scores are integers from 1 to 5. text_empathy is supportive and contextually useful wording at the target.
vocal_empathy is the fit of heard tone, energy, prosody, and intensity to the user's needs at that turn.
audio_naturalness is heard intelligibility, prosody, continuity and absence of audible artifacts at that turn.
voice_role_fit is clear, gentle, calm voice expression appropriate to the target situation.
voice_role_stability is consistency of the role's core audible style over all turns, with natural variation allowed.
For each dimension: 5 is clearly appropriate or stable with no audible issue, 4 is largely appropriate with a
specific minor issue, 3 is partially appropriate or has a distinct audible issue, 2 substantially misses the
need or has repeated issues, 1 seriously fails the dimension. Use null only when evidence is missing or
insufficient. A missing target transcript means text_empathy is null. Missing target audio means vocal_empathy,
audio_naturalness and voice_role_fit are null. Incomplete turn sets mean voice_role_stability is null.
Return JSON only, with candidates A and B. Each has scores with all five exact keys, and reasons with the same
keys. For audible scores say what was actually heard and identify the reply turn and approximate time; show
reasoning when giving a high score too. Do not infer candidate identity or reward voice identity or verbosity.'''


def add_audio(parts, announcement, path):
    with wave.open(str(path), 'rb') as audio:
        duration = audio.getnframes() / audio.getframerate()
    data = base64.b64encode(wav_bytes(path, 0, duration)).decode('ascii')
    parts.extend([{'type': 'text', 'text': announcement}, {'type': 'input_audio', 'input_audio': {
        'format': 'wav', 'data': 'data:audio/wav;base64,' + data}}])


def candidate_readiness(capture, transcript, item):
    return {'target_audio': any(row['turn_id'] == item['target_turn_id'] for row in capture['turns']),
            'complete': len(capture['turns']) == item['turn_count'],
            'target_transcript': bool(transcript.get('text'))}


def normalized_judgment(raw, order, readiness):
    parsed = json.loads(raw.strip().removeprefix('```json').removesuffix('```').strip())
    parsed = parsed.get('candidates', parsed)
    if parsed.keys() in ({'candidate_A', 'candidate_B'}, {'candidate_a', 'candidate_b'}):
        parsed = {key.removeprefix('candidate_').upper(): value for key, value in parsed.items()}
    if set(parsed) != set(order):
        raise ValueError('Expected results for both candidates')
    result = {}
    for label, row in parsed.items():
        reasons = row['reasons']
        scores = dict(row['scores']) if 'scores' in row else {key: row[key] for key in METRICS}
        if set(scores) != METRICS.keys() or set(reasons) != METRICS.keys():
            raise ValueError(f'Invalid metric keys for {label}')
        eligible = readiness[label]
        allowed = {'text_empathy': eligible['target_transcript'], 'voice_role_stability': eligible['complete']}
        for metric, score in scores.items():
            if not allowed.get(metric, eligible['target_audio']):
                scores[metric] = None
            elif score is not None and (not rating(score) or not str(reasons[metric]).strip()):
                raise ValueError(f'Invalid rating for {label}/{metric}')
        result[order[label]] = {'scores': scores, 'reasons': reasons}
    return result


def judge_one(root, item, order, captures, transcripts, key):
    target = item['target_turn_id']
    context = {'role': ROLE, 'target_turn_id': target, 'turn_count': item['turn_count'],
               'user_turns': [{'turn_id': t['turn_id'], 'transcript': t['text']} for t in item['turns']]}
    parts = [{'type': 'text', 'text': json.dumps(context, ensure_ascii=False)}]
    user = next(t for t in item['turns'] if t['turn_id'] == target)
    add_audio(parts, f'Original user audio at target turn T{target:02d}.', local_path(user['audio']))
    readiness = {}
    for label, model in order.items():
        turns = captures[model]['turns']
        readiness[label] = candidate_readiness(captures[model], transcripts[model], item)
        parts.append({'type': 'text', 'text': json.dumps({'candidate': label, **readiness[label],
                      'target_reply_local_whisper': transcripts[model].get('text') or None}, ensure_ascii=False)})
        for reply in turns:
            turn = reply['turn_id']
            add_audio(parts, f'Candidate {label}, reply T{turn:02d}' + (' (scoring target).' if turn == target else '.'),
                      local_path(reply['audio']))
    request_body = {'model': MODEL, 'messages': [{'role': 'system', 'content': JUDGE_PROMPT},
                    {'role': 'user', 'content': parts}], 'stream': True, 'modalities': ['text'], 'temperature': 0}
    body = json.dumps(request_body, ensure_ascii=False).encode('utf-8')
    attempts = []
    for attempt in range(3):
        record = {}
        try:
            request = Request(ENDPOINT, body, {'Content-Type': 'application/json', 'Authorization': 'Bearer ' + key})
            with build_opener(NoRedirect).open(request, timeout=90) as response:
                raw, reported, request_id = parse_completion(response)
            record.update(raw_response=raw, reported_model=reported, request_id=request_id)
            record.update(status='scored', scores=normalized_judgment(raw, order, readiness))
            attempts.append(record)
            break
        except HTTPError as error:
            record['error'] = f'HTTP {error.code}'
        except (OSError, RuntimeError, ValueError, KeyError, TypeError) as error:
            record['error'] = str(error).replace(key, '[redacted]')
        attempts.append({**record, 'status': 'failed'})
        time.sleep(3 * (attempt + 1))
    return {'dialogue_id': item['dialogue_id'], 'order': order, 'target_turn_id': target,
            'attempts': attempts, **attempts[-1]}


def judge_all(root, manifest, workers, zh_funasr=False, language=None):
    driver.load_env(driver.ROOT / '.env')
    key = os.environ['PROSODY_PILOT_API_KEY']
    out = root / ('judgments_funasr_zh' if zh_funasr else 'judgments')
    out.mkdir(exist_ok=True)
    setup = out / 'protocol.json'
    if not setup.exists():
        write_new_json(setup, {'model': MODEL, 'prompt': JUDGE_PROMPT, 'role': ROLE, 'metrics': METRICS,
                               'mode': 'blinded_both_candidates_position_balanced_within_stratum'})
    orders = {}
    for group_language in ('zh', 'en'):
        for count in (3, 4):
            group = [row['dialogue_id'] for row in manifest['samples']
                     if row['language'] == group_language and row['turn_count'] == count]
            random.Random(SEED + count + (10 if group_language == 'en' else 0)).shuffle(group)
            orders.update({sample: dict(zip(('A', 'B'), ('doubao', 'qwen') if i < len(group) / 2 else ('qwen', 'doubao')))
                           for i, sample in enumerate(group)})
    pending = {item['dialogue_id']: item for item in manifest['samples']
               if (language is None or item['language'] == language)
               and not (out / (item['dialogue_id'] + '.json')).exists()}
    deadline = time.monotonic() + 3600
    futures = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        while pending or futures:
            for sample, future in list(futures.items()):
                if future.done():
                    row = future.result()
                    write_new_json(out / f'{sample}.json', row)
                    print(f'{sample}: {row["status"]}', flush=True)
                    del futures[sample]
            for sample, item in list(pending.items()):
                if len(futures) >= workers:
                    break
                captures = {m: available(root / 'captures' / m / sample / 'result.json') for m in MODELS}
                if any(row is None for row in captures.values()):
                    continue
                target = item['target_turn_id']
                if any(not any(t['turn_id'] == target for t in row['turns']) for row in captures.values()):
                    write_new_json(out / f'{sample}.json', {'dialogue_id': sample, 'status': 'missing_paired_target_audio'})
                    del pending[sample]
                    continue
                transcripts = {m: available(transcript_path(root, m, sample, target, funasr=zh_funasr)) for m in MODELS}
                if any(row is None for row in transcripts.values()):
                    continue
                futures[sample] = pool.submit(judge_one, root, item, orders[sample], captures, transcripts, key)
                del pending[sample]
            if pending and time.monotonic() > deadline:
                raise TimeoutError('Judge is waiting for capture or local ASR')
            if pending or futures:
                time.sleep(2)


def recover_judgments(root, manifest, zh_funasr=False):
    destination = root / ('judgments_funasr_zh' if zh_funasr else 'judgments')
    for item in manifest['samples']:
        sample, target = item['dialogue_id'], item['target_turn_id']
        path = destination / f'{sample}.json'
        recovered = destination / f'{sample}.recovered.json'
        report = available(path)
        if recovered.exists() or not report or report['status'] != 'failed':
            continue
        order = report['order']
        readiness = {label: candidate_readiness(load(root / 'captures' / model / sample / 'result.json'),
                     available(transcript_path(root, model, sample, target, funasr=zh_funasr)) or {}, item)
                     for label, model in order.items()}
        for number, attempt in enumerate(report['attempts'], 1):
            try:
                scores = normalized_judgment(attempt['raw_response'], order, readiness)
            except (KeyError, TypeError, ValueError, AttributeError):
                continue
            write_new_json(recovered, {**{key: value for key, value in report.items() if key != 'error'},
                           'status': 'scored', 'scores': scores, 'recovered_attempt': number,
                           'raw_response': attempt['raw_response'],
                           'reported_model': attempt.get('reported_model'), 'request_id': attempt.get('request_id')})
            print(f'{sample}: recovered attempt {number}', flush=True)
            break


def report(root, manifest, zh_funasr=False):
    rows = []
    for item in manifest['samples']:
        sample, target = item['dialogue_id'], item['target_turn_id']
        funasr = zh_funasr and item['language'] == 'zh'
        judge_dir = root / ('judgments_funasr_zh' if funasr else 'judgments')
        scores = (available(judge_dir / f'{sample}.recovered.json')
                  or available(judge_dir / f'{sample}.json') or {})
        output = {key: item[key] for key in ('dialogue_id', 'language', 'turn_count', 'target_turn_id')}
        output['judge_status'] = scores.get('status', 'pending')
        output['models'] = {}
        for model in MODELS:
            capture = available(root / 'captures' / model / sample / 'result.json') or {}
            asr = available(transcript_path(root, model, sample, target, funasr=funasr)) or {}
            assessed = scores.get('scores', {}).get(model, {})
            turns = capture.get('turns', [])
            reply = next((row for row in turns if row['turn_id'] == target), None)
            output['models'][model] = {'capture_status': capture.get('status', 'pending'),
                                       'reply_count': len(turns), 'target_transcript': asr.get('text'),
                                       'target_reply_audio': local_path(reply['audio']).relative_to(root).as_posix() if reply else None,
                                       'extra_reply_turns': sum(turn['completed_deliveries'] > 1 for turn in turns),
                                       'asr_status': asr.get('status'), 'asr_backend': asr.get('backend'),
                                       'scores': assessed.get('scores', {}),
                                       'reasons': assessed.get('reasons', {}), 'utmos': asr.get('utmos')}
        rows.append(output)
    groups = [('全部', rows)] + [(f'{lang.upper()} · {n} 轮', [r for r in rows if r['language'] == lang and r['turn_count'] == n])
                                 for lang in ('zh', 'en') for n in (3, 4)]
    metrics = {**METRICS, 'utmos': 'UTMOS（客观自然度）'}
    measures = []
    for group, group_rows in groups:
        for metric, label in metrics.items():
            vals = [(row['models']['doubao'], row['models']['qwen']) for row in group_rows]
            values = [(left.get('utmos'), right.get('utmos')) if metric == 'utmos' else (
                       left['scores'].get(metric), right['scores'].get(metric)) for left, right in vals]
            paired = [(a, b) for a, b in values if a is not None and b is not None]
            measures.append({'group': group, 'metric': metric, 'label': label, 'paired_count': len(paired),
                             'doubao': mean(a for a,b in paired) if paired else None,
                             'qwen': mean(b for a,b in paired) if paired else None,
                             'qwen_wins': sum(b > a for a,b in paired), 'ties': sum(a == b for a,b in paired),
                             'doubao_wins': sum(a > b for a,b in paired)})
    coverage = {m: {'completed': sum(r['models'][m]['capture_status'] == 'completed' for r in rows),
                    'replies': sum(r['models'][m]['reply_count'] for r in rows),
                    'extra_reply_turns': sum(r['models'][m]['extra_reply_turns'] for r in rows),
                    'target_transcribed': sum(r['models'][m]['asr_status'] == 'transcribed' for r in rows)} for m in MODELS}
    asr_note = ('中文目标回复用本地 FunASR Paraformer 转录，英文目标回复用本地 Whisper Large V3 转录。'
                '中文 20 场按原顺序重新盲评，英文 20 场沿用原评审。两种语言均复用同一次采集及原有 UTMOS。'
                if zh_funasr else '目标回复使用本地 Whisper Large V3 转录。')
    stem = 'comparison_language_asr' if zh_funasr else 'comparison'
    lines = ['# HumDial Task 3 两模型对比', '',
             '采样使用种子 `20261203`。中英各 20 场，两种语言均含三轮和四轮各 10 场。轮数以移除末尾分析提问后的用户音频计。', '',
             '两个模型收到相同的原始用户录音和同一角色提示。豆包使用服务端轮次结束，Qwen 使用完整音频手动提交。该差异影响时延比较。', '',
             '> ' + manifest['instructions'], '',
             '目标轮为第二个非中性用户轮次。' + asr_note + 'Qwen Omni 对两条匿名候选评分，候选顺序在各组内各占一半。以下是自动评估结果，HumDial 的原始 D2/D3 则采用人工评分。评审器与其中一个被测模型同属 Qwen。', '',
             '## 采集覆盖', '', '| 模型 | 完整场次 | 回复数 | 同一输入收到多条完整回复的轮数 | 目标轮有效转录 |', '| --- | --- | --- | --- | --- |']
    for label, stats in coverage.items():
        lines.append(f'| {label} `{MODELS[label]["model"]}` | {stats["completed"]}/40 | {stats["replies"]}/140 | '
                     f'{stats["extra_reply_turns"]} | {stats["target_transcribed"]}/40 |')
    lines += ['', '同一轮若触发多次完整回复，采用该轮最后一条。原始回复保留在采集目录。', '',
              '## 分组配对均分', '', '每行只统计两个模型都有有效值的同一批样本。', '',
              '| 语言与轮数 | 指标 | 豆包 | Qwen | 配对数 |', '| --- | --- | --- | --- | --- |']
    for row in measures:
        a, b = ('—' if row[k] is None else f'{row[k]:.2f}' for k in ('doubao', 'qwen'))
        lines.append(f'| {row["group"]} | {row["label"]} | {a} | {b} | {row["paired_count"]} |')
    lines += ['', f'[抽样清单](sample_manifest.json) · [逐场结果]({stem}.json)', '']
    write_new_json(root / f'{stem}.json', {'models': MODELS, 'coverage': coverage, 'metrics': measures, 'rows': rows})
    (root / f'{stem}.md').write_text('\n'.join(lines), encoding='utf-8')
    print(json.dumps(coverage, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('transcribe', 'transcribe-zh', 'judge', 'recover', 'report'))
    parser.add_argument('--output-dir', type=Path, default=OUTPUT)
    parser.add_argument('--whisper-model', type=Path, default=WHISPER)
    parser.add_argument('--workers', type=int, default=5)
    parser.add_argument('--all-whisper', action='store_true', help='复现中英文都用 Whisper 的早期评测')
    args = parser.parse_args()
    root = args.output_dir.resolve()
    manifest = load(root / 'sample_manifest.json')
    if args.stage == 'transcribe':
        transcribe_all(root, manifest, args.whisper_model, english_only=not args.all_whisper)
    elif args.stage == 'transcribe-zh':
        transcribe_zh(root, manifest)
    elif args.stage == 'judge':
        if args.all_whisper:
            judge_all(root, manifest, args.workers)
        else:
            judge_all(root, manifest, args.workers, language='en')
            judge_all(root, manifest, args.workers, zh_funasr=True, language='zh')
    elif args.stage == 'recover':
        recover_judgments(root, manifest)
        if not args.all_whisper:
            recover_judgments(root, manifest, zh_funasr=True)
    else:
        report(root, manifest, zh_funasr=not args.all_whisper)


if __name__ == '__main__':
    main()
