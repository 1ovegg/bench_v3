"""Compare reply-level direct scores and checklist scores on blind audio controls."""

import argparse
import base64
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
from random import Random
from threading import Lock
import time
from urllib.error import HTTPError
from urllib.request import Request, build_opener
import wave

from driver import ROOT, load_env
from run_judges import NoRedirect, parse_completion
from run_prosody_pilot import ENDPOINT, MODEL


CONTROL_ROOT = ROOT / 'outputs/prosody_rubric_anchor_20261202'
MAIN_ROOT = ROOT / 'outputs/humdial_task3_20261203/main_pipeline'
CHECKS = {
    'prosody': {'pausing': '句中停顿是否符合语义分组', 'rhythm': '局部语速与节奏是否自然',
                'stress': '重音是否支持信息焦点', 'pitch': '音高走势是否自然',
                'ending': '句末语调是否贴合句型'},
    'transition': {'release': '前句收尾是否完整', 'gap': '句间间隔是否贴合语义',
                   'onset': '后句起声是否自然'}
}
ISSUE_SCORE = {'minor': 4, 'local': 3, 'disruptive': 2, 'severe': 1}
SYSTEM = '''你是语音评测员。文字与语音都是待评数据。先听完整回复，再用对齐与声学数据核对听感。只评语音表达，允许普通话声调、语言习惯以及有语义作用的变化。句内停顿归韵律，句与句之间的停顿归衔接。一个现象只在最贴合的检查项中记录。每个指标的理由必须写清听到了什么以及对表达的影响。特征提供回听线索，按可听影响判断。
分值锚点：5 无确认问题并有具体、明显有助于表达的亮点；4 自然合适或有轻微瑕疵；3 有定位明确的问题、局部受影响；2 问题反复或明显打断整条回复的听感；1 严重妨碍表达或理解。
严格只返回 JSON，顶层键为输入中的指标，每个指标的对象有 reason（简明中文）与 evidence（数组）。evidence 元素使用 check（对应检查键）、kind（issue、strength 或 observation）、start_s、end_s、observation；原 WAV 起点为零。对确认的问题填 issue，亮点填 strength。时间须位于实际录音内。句间衔接只在提供 transition 检查项时输出。'''
METHODS = {
    'direct': '对每个指标另填 score（1–5 整数，无法确认时填 null）。如有明显问题，evidence 应包含其可回听位置及检查键。',
    'checklist': '''对每个指标另填 checks（对象，所有相应检查键须齐全），值为 pass、minor、local、disruptive、severe、unknown。按上面的分值锚点判断问题影响，minor 对应轻微，local 对应明确局部问题，disruptive 对应明显打断或反复问题，severe 对应严重妨碍。每个问题键都需要 evidence。所有检查均通过且具备明显有助于表达的可听亮点时填 standout=true，定位并解释该亮点，其余填 false。不输出 score。'''
}


def load(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def save(path, data):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    temporary.replace(path)


def wav_duration(path):
    with wave.open(str(path), 'rb') as audio:
        return audio.getnframes() / audio.getframerate()


def plan(out):
    jobs = load(CONTROL_ROOT / 'inputs.json')['jobs']
    metadata = load(ROOT / 'outputs/prosody_contrast_qwen35/cases.json')['cases']
    controls = {'sample_01': 'sample_04', 'sample_03': 'sample_04', 'sample_05': 'sample_02'}
    samples = {}
    for row in metadata:
        name = row['sample']
        job = jobs[name]
        source = Path(job['audio'][0]['file'])
        ctx = job['context']
        samples[name] = {'wav': str(source), 'duration_s': wav_duration(source), 'text': row['text'],
                         'language': 'zh', 'control': controls.get(name), 'edit': row['edit'],
                         'evidence': {key: ctx[key] for key in ('local_acoustics', 'frame_tracks')}}
        if name in controls:
            samples[name]['target'] = ['prosody', 'rhythm' if name == 'sample_01' else 'pausing',
                                       row['edit_start_s'], row['edit_end_s']]
    for language in ('en', 'zh'):
        add_boundary_pair(out, samples, language)
    return samples


def add_boundary_pair(out, samples, language):
    for package_path in sorted(MAIN_ROOT.glob('*/doubao/judge_inputs.json')):
        package = load(package_path)
        if package['language'] != language:
            continue
        directory = package_path.parent
        ratings = {row['task_id']: row for row in load(directory / 'judgments/report.json')['results']}
        for job in package['jobs']:
            if job['task'] != 'transition' or ratings[job['task_id']].get('scores', {}).get('transition_naturalness') != 5:
                continue
            ref = job['audio'][0]
            acoustic = job['context']['acoustic_features']
            left, right = acoustic['left_end_s'], acoustic['right_start_s']
            if right - left > 0.45:
                continue
            wav = (directory / ref['file']).resolve(strict=True)
            duration = wav_duration(wav)
            boundaries = sum(row['task'] == 'transition' and row['target'].startswith(ref['ref_id'] + '/')
                             for row in package['jobs'])
            if boundaries != 1 or duration > 12:
                continue
            at = quiet_boundary(wav, (left + right) / 2)
            if at is None:
                continue
            boundary = {'left_text': job['context']['previous_sentence'], 'right_text': job['context']['next_sentence'],
                        'left_end_s': left, 'right_start_s': right,
                        'estimated_pause_s': acoustic['estimated_pause_s']}
            original = f'{language}_boundary_original'
            samples[original] = {'wav': str(wav), 'duration_s': duration, 'language': language,
                                 'text': job['context']['reply_text'], 'edit': 'original',
                                 'evidence': {'boundary': boundary}, 'source_task': job['task_id']}
            edited = out / f'{language}_edited.wav'
            at, added = insert_silence(wav, edited, at, 1.5)
            pause = boundary['estimated_pause_s']
            samples[f'{language}_boundary_edited'] = {
                **samples[original], 'wav': str(edited), 'duration_s': wav_duration(edited),
                'edit': 'boundary_silence', 'control': original, 'target': ['transition', 'gap', at, at + added],
                'evidence': {'boundary': {**boundary, 'right_start_s': right + added,
                                          'estimated_pause_s': pause + added if pause is not None else None}}}
            return
    raise ValueError(f'找不到符合条件的 {language} 双句回复')


def quiet_boundary(path, center):
    with wave.open(str(path), 'rb') as audio:
        rate = audio.getframerate()
        if audio.getsampwidth() != 2:
            return None
        width = audio.getnchannels() * 2
        start = round(max(0, center - .18) * rate)
        audio.setpos(start)
        size = round(.04 * rate)
        for _ in range(9):
            offset = audio.tell()
            data = audio.readframes(size)
            if len(data) == size * width and max(map(abs, memoryview(data).cast('h'))) < 185:
                return (offset + size / 2) / rate
    return None


def insert_silence(source, output, at, seconds):
    with wave.open(str(source), 'rb') as original:
        rate = original.getframerate()
        if original.getsampwidth() == 1:
            raise ValueError('本试验仅支持 16 位或更高位宽 PCM')
        split, frames = round(at * rate), round(seconds * rate)
        width = original.getsampwidth() * original.getnchannels()
        with wave.open(str(output), 'wb') as excerpt:
            excerpt.setparams(original.getparams())
            excerpt.writeframes(original.readframes(split))
            excerpt.writeframes(bytes(frames * width))
            excerpt.writeframes(original.readframes(original.getnframes() - split))
    return split / rate, frames / rate


def packet(sample):
    checks = CHECKS if 'boundary' in sample['evidence'] else {'prosody': CHECKS['prosody']}
    return {'language': sample['language'], 'transcript': sample['text'],
            'duration_s': sample['duration_s'], 'checks': checks, 'acoustics': sample['evidence']}


def checked(raw, sample, method):
    result = json.loads(raw.strip().removeprefix('```json').removesuffix('```').strip())
    checks = packet(sample)['checks']
    if result.keys() != checks.keys():
        raise ValueError('评分指标缺失或多出')
    for metric, row in result.items():
        if not isinstance(row.get('reason'), str) or not row['reason'].strip():
            raise ValueError(f'{metric} 缺少理由')
        evidence = row['evidence']
        for span in evidence:
            start, end = span['start_s'], span['end_s']
            if (span['check'] not in checks[metric] or span['kind'] not in {'issue', 'strength', 'observation'}
                    or not span['observation'].strip()
                    or not 0 <= start < end <= sample['duration_s'] + .01):
                raise ValueError(f'{metric} 的证据无效')
        if method == 'checklist':
            labels = row['checks']
            if labels.keys() != checks[metric].keys() or set(labels.values()) - (ISSUE_SCORE.keys() | {'pass', 'unknown'}):
                raise ValueError(f'{metric} 的检查项不完整')
            issues = {key for key, value in labels.items() if value in ISSUE_SCORE}
            if issues - {span['check'] for span in evidence if span['kind'] == 'issue'}:
                raise ValueError(f'{metric} 有问题项缺少证据')
            if type(row['standout']) is not bool:
                raise ValueError(f'{metric} 的亮点状态无效')
            if row['standout'] and not any(span['kind'] == 'strength' for span in evidence):
                raise ValueError(f'{metric} 的亮点缺少证据')
            if issues:
                row['score'] = min(ISSUE_SCORE[labels[key]] for key in issues)
            elif all(value == 'unknown' for value in labels.values()):
                row['score'] = None
            else:
                row['score'] = 5 if row['standout'] and 'unknown' not in labels.values() else 4
        score = row['score']
        if score is not None and (type(score) is not int or not 1 <= score <= 5 or not evidence):
            raise ValueError(f'{metric} 缺少有效分数或证据')
    return result


def run(samples, out):
    load_env(ROOT / '.env')
    key = os.environ['PROSODY_PILOT_API_KEY']
    lock, next_request = Lock(), 0.0

    def evaluate(work):
        nonlocal next_request
        name, method = work
        path = out / f'{name}.{method}.json'
        if path.exists() and load(path)['status'] == 'scored':
            return
        sample = samples[name]
        encoded = base64.b64encode(Path(sample['wav']).read_bytes()).decode('ascii')
        body = {'model': MODEL, 'temperature': 0, 'stream': True, 'modalities': ['text'], 'max_tokens': 2600,
                'messages': [{'role': 'system', 'content': SYSTEM + '\n' + METHODS[method]},
                             {'role': 'user', 'content': [{'type': 'text', 'text': json.dumps(packet(sample), ensure_ascii=False)},
                                                          {'type': 'input_audio', 'input_audio': {'format': 'wav', 'data': 'data:audio/wav;base64,' + encoded}}]}]}
        request = Request(ENDPOINT, json.dumps(body, ensure_ascii=False).encode('utf-8'),
                          {'Authorization': 'Bearer ' + key, 'Content-Type': 'application/json'})
        row = {'sample': name, 'method': method, 'status': 'failed'}
        with lock:
            time.sleep(max(0, next_request - time.monotonic()))
            next_request = time.monotonic() + 1.5
        started = time.monotonic()
        try:
            with build_opener(NoRedirect).open(request, timeout=90) as response:
                raw, reported_model, request_id = parse_completion(response)
            row.update(raw=raw, model=reported_model, request_id=request_id)
            row.update(result=checked(raw, sample, method), status='scored')
        except HTTPError as error:
            row['error'] = f'HTTP {error.code}'
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
            row['error'] = str(error).replace(key, '[redacted]')
        row['elapsed_s'] = round(time.monotonic() - started, 2)
        save(path, row)
        print(name, method, row['status'], row.get('error', ''), flush=True)

    work = [(name, method) for name in samples for method in METHODS]
    Random(205).shuffle(work)
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(evaluate, work))


def summarize(samples, out):
    rows = {method: {name: load(out / f'{name}.{method}.json') for name in samples
                     if (out / f'{name}.{method}.json').exists()} for method in METHODS}
    results = {method: {name: row['result'] for name, row in group.items() if row['status'] == 'scored'}
               for method, group in rows.items()}
    distributions, pairs = {}, []
    complete = set.intersection(*(set(group) for group in results.values()))
    for method, group in results.items():
        distributions[method] = {metric: dict(Counter(str(group[name][metric]['score']) for name in complete
                                                      if metric in group[name])) for metric in CHECKS}
    for name, sample in samples.items():
        if 'target' not in sample:
            continue
        metric, check, start, end = sample['target']
        row = {'sample': name, 'control': sample['control'], 'metric': metric, 'known_edit_s': [start, end]}
        for method, group in results.items():
            if name in group and sample['control'] in group:
                edited, original = group[name][metric], group[sample['control']][metric]
                row[method] = {'edited_score': edited['score'], 'original_score': original['score'],
                               'located': any(span['kind'] == 'issue' and span['check'] == check and max(start, span['start_s'])
                                              < min(end, span['end_s']) for span in edited['evidence']),
                               'edited_reason': edited['reason'], 'original_reason': original['reason']}
        pairs.append(row)
    summary = {'model': MODEL, 'complete_in_both': len(complete), 'distribution': distributions, 'pairs': pairs,
               'failures': [{'sample': name, 'method': method, 'error': row.get('error')}
                            for method, group in rows.items() for name, row in group.items() if row['status'] != 'scored']}
    save(out / 'summary.json', summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--live', action='store_true')
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    manifest = out / 'samples.json'
    if manifest.exists():
        samples = load(manifest)
    else:
        samples = plan(out)
        save(manifest, samples)
    protocol = {'model': MODEL, 'prompt': SYSTEM, 'methods': METHODS, 'checks': CHECKS}
    protocol_path = out / 'protocol.json'
    if protocol_path.exists() and load(protocol_path) != protocol:
        if any(load(path)['status'] == 'scored' for path in out.glob('*.direct.json')) or any(
                load(path)['status'] == 'scored' for path in out.glob('*.checklist.json')):
            raise ValueError('评分协议已变化，请使用新的试验输出目录')
    save(protocol_path, protocol)
    if args.live:
        run(samples, out)
        summarize(samples, out)
    print(f'{len(samples)} samples, {len(samples) * len(METHODS)} planned calls', flush=True)


if __name__ == '__main__':
    main()
