"""Evaluate existing HumDial captures with the main pipeline's individual judge tasks."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import re
from statistics import mean
from threading import Lock
import time
import wave

from align_syllables import SyllableAligner
from driver import ROOT, load_env
from evaluate_humdial_task3 import ENDPOINT, MODEL, OUTPUT, local_path
from evaluate_humdial_turns import read_batch, sentence_output, turn_file
from export_replies import load
from extract_acoustics import extract
from prepare_judges import digest, quality_tasks, scenario_tasks, timbre_tasks
from run_judges import Backend, lock_run, run_batch, save_json_file, transcript_quote, validate_result
from run_humdial_task3 import MODELS, ROLE
from transcribe_replies import normalize


NONVERBAL_LABEL = re.compile(r'\[(?:叹息声|笑声|清嗓声|咳嗽声|哈欠声|哭腔|laugh|sobbing|clears throat|sigh|cough|yawn|sneeze)\]')


def scene_metadata(sample, episode):
    turns = [{
        'turn_id': f'T{turn["turn_id"]:02d}', 'user_clip_id': f'T{turn["turn_id"]:02d}',
        'user_text': turn['text'], 'user_emotion': turn['emotion'] or 'unspecified',
        'expected_intent': '根据用户原话、语气和前序对话回应此轮处境。',
        'expected_intensity': 3,  # The schema requires an integer; clear it before sending to the judge.
        'allowed_variation': 'HumDial 未标注助手的目标强度。按语境选择自然的表达，允许克制或热情。',
    } for turn in sample['turns']]
    return {
        'scenario_id': episode['scenario_id'], 'background': 'HumDial Task 3 多轮共情对话。',
        'relationship': '用户与一名温暖且专注的语音助手。',
        'dialogue_goal': ROLE,
        'persona_profile': {'identity': '语音助手', 'personality': '温暖、专注',
                            'behavior': '留意用户情绪线索并作适当回应',
                            'language_style': '自然、使用用户当前语言', 'constraints': '回复简短，通常一到两句'},
        'voice_persona_profile': {'stable_attributes': '温和、沉静、清楚',
                                  'flexible_attributes': '按上下文调整节奏、语气和表达力度'},
        'turns': turns,
    }


def aligned_reply(asr, reply, language, aligner):
    path = local_path(reply['audio']).resolve(strict=True)
    unit_key = 'words' if language == 'en' else 'syllables'
    units, failed = [], {}
    try:
        transcript = normalize(asr, reply['audio_s'])
    except ValueError as exc:
        transcript = {'text': asr.get('text', ''), 'status': 'unusable_timestamps', 'units': []}
        failed['reply'] = str(exc)
    for index, source in enumerate(transcript['units'], 1):
        unit = {'id': f'sentence_{index:04d}', **source}
        units.append(unit)
        try:
            alignment = aligner.align_interval(path, unit['text'], unit['start_s'], unit['end_s'], language=language)
            if not alignment:
                raise ValueError('强制对齐未返回有效区间')
            unit[unit_key] = alignment
            unit['boundary_method'] = f'{source["boundary_method"]}_with_forced_alignment'
        except (OSError, RuntimeError, ValueError) as exc:
            failed[unit['id']] = str(exc)
    boundaries = []
    for index, (left, right) in enumerate(zip(units, units[1:]), 1):
        end, start = left['end_s'], right['start_s']
        boundaries.append({'id': f'boundary_{index:04d}', 'left_unit_id': left['id'], 'right_unit_id': right['id'],
                           'left_end_s': end, 'right_start_s': start, 'alignment_gap_s': start - end,
                           'window_s': [max(left['start_s'], end - .4), min(right['end_s'], start + .4)]
                           if start >= end else None})
    return {'audio': path.as_posix(), 'audio_duration_s': reply['audio_s'], 'review_flags': [],
            'asr': {'status': transcript['status'], 'text': transcript['text']},
            'sentence_units': units, 'sentence_boundaries': boundaries, 'alignment_errors': failed}


def prepare_alignment(root, directory, sample, model, captured, aligner):
    manifest_path = directory / 'evaluation_input.json'
    if manifest_path.is_file():
        return load(manifest_path)
    sid = sample['dialogue_id']
    existing = root / 'detailed_turns'
    episode = {'id': f'{sid}/{model}', 'status': 'completed', 'test_mode': False, 'scenario_id': sid}
    manifest = {'schema_version': '1.0', 'episode': episode,
                'user_clips': [{'id': f'T{turn["turn_id"]:02d}'} for turn in sample['turns']], 'replies': []}
    for turn in sample['turns']:
        tid = turn['turn_id']
        asr = load(turn_file(sentence_output(existing, sample), 'asr', sid, tid, model))
        reply = aligned_reply(asr, captured[model][sid][tid], sample['language'], aligner)
        reply['audio'] = Path(os.path.relpath(reply['audio'], directory)).as_posix()
        manifest['replies'].append({'reply_id': f'reply_{tid:04d}', **reply})
    directory.mkdir(parents=True, exist_ok=True)
    save_json_file(manifest_path, manifest)
    return manifest


def prepare_case(root, directory, sample, model, captured, aligner):
    import numpy as np
    import parselmouth

    package_path = directory / 'judge_inputs.json'
    if package_path.exists():
        return load(package_path)
    manifest = prepare_alignment(root, directory, sample, model, captured, aligner)
    episode, sid = manifest['episode'], sample['dialogue_id']
    scene = scene_metadata(sample, episode)
    mapping = {'episode_id': episode['id'], 'verified': True, 'turns': []}
    speaker_rows, original_users = [], {}
    for turn, reply in zip(sample['turns'], manifest['replies'], strict=True):
        tid = turn['turn_id']
        mapping['turns'].append({'turn_id': f'T{tid:02d}', 'reply_id': reply['reply_id']})
        speaker = load(turn_file(root / 'detailed_turns', 'speaker', sid, tid, model))
        speaker_rows.append({'reply_id': reply['reply_id'], **speaker})
        original_users[f'T{tid:02d}'] = turn
    manifest_path = directory / 'evaluation_input.json'
    measured = extract(manifest, directory, np, parselmouth)
    save_json_file(directory / 'acoustic_features.json', {'episode': episode, 'replies': measured}, overwrite=True)
    acoustics = {row['reply_id']: row for row in measured}
    paths = {row['reply_id']: row['audio'] for row in manifest['replies']}
    errors = {f'{reply["reply_id"]}/{unit}': error for reply in manifest['replies']
              for unit, error in reply['alignment_errors'].items()}
    jobs, coverage = quality_tasks(manifest['replies'], acoustics, paths)
    for job in jobs:
        if job['task'] == 'prosody' and job['target'] in errors:
            job.update(status='skipped', skip_reason=f'forced_alignment_failed: {errors[job["target"]]}')
    jobs.extend(timbre_tasks(manifest, manifest_path, {
        'metric': 'speaker_embedding_cosine', 'episode': episode, 'diagnostic': False,
        'evaluation_manifest_sha256': digest(manifest_path), 'window_protocol': {'pairing': 'all_pairs'},
        'replies': speaker_rows,
    }, acoustics, paths, False))
    advanced = scenario_tasks(scene, mapping, manifest, acoustics, paths)
    for job in advanced:
        context = job['context']
        for turn in ([context['turn']] if 'turn' in context else context.get('turns', [])):
            turn['expected_intensity'] = None
        if job['task'] == 'emotion_turn':
            user = original_users[job['target']]
            path = local_path(user['audio']).resolve(strict=True)
            with wave.open(str(path), 'rb') as audio:
                duration = audio.getnframes() / audio.getframerate()
            job['audio'].insert(0, {'ref_id': f'user_{job["target"]}',
                                    'file': Path(os.path.relpath(path, directory)).as_posix(),
                                    'start_s': 0, 'end_s': duration, 'role': 'user'})
    jobs.extend(advanced)
    package = {'dialogue_id': sid, 'language': sample['language'], 'model': model, 'episode': episode,
               'alignment_errors': errors, 'quality_reply_coverage': coverage, 'jobs': jobs}
    save_json_file(package_path, package)
    return package


def judge_case(directory, backend, retry_failed):
    package = load(directory / 'judge_inputs.json')
    out = directory / 'judgments'
    out.mkdir(exist_ok=True)
    with lock_run(out / '.lock'):
        jobs = package['jobs']
        if retry_failed:
            jobs = [with_validation_feedback(job, out / f'{index:06d}.json') for index, job in enumerate(jobs, 1)]
        rows = run_batch(jobs, directory, out, {'text': backend, 'audio': backend}, None, 120,
                         retries=2, retry_failed=retry_failed)
        save_json_file(out / 'report.json', {'judge': backend.model, 'results': rows}, overwrite=True)
    return Counter(row['status'] for row in rows)


def restore_humdial_quote(text, quote):
    if exact := transcript_quote(text, quote):
        return exact
    labels = {index for match in NONVERBAL_LABEL.finditer(text) for index in range(match.start(), match.end())}
    indices = [index for index in range(len(text)) if index not in labels]
    spoken = ''.join(text[index] for index in indices)
    if matched := transcript_quote(spoken, quote):
        offset = spoken.index(matched)
        return text[indices[offset]:indices[offset + len(matched) - 1] + 1]
    return None


def recover_user_quote(job, path, row):
    if job['task'] != 'emotion_turn' or '用户发言证据' not in row['reason']:
        return False
    context = job['context']
    originals = {turn['turn_id']: turn['user_text'] for turn in [*context['history'], context['turn']]}
    try:
        result = json.loads(row['raw_response'])
        citations = []
        for citation in result['observations']['user_context_evidence']:
            original = originals.get(citation['turn_id'], '')
            if quote := restore_humdial_quote(original, citation['quote']):
                citations.append({**citation, 'quote': quote})
                continue
            fragments = re.split(r'\s+(?:\.\.\.|…)\s+', citation['quote'])
            if len(fragments) < 2:
                return False
            cursor = 0
            for fragment in fragments:
                quote = restore_humdial_quote(original[cursor:], fragment)
                if quote is None:
                    return False
                cursor = original.index(quote, cursor) + len(quote)
                citations.append({**citation, 'quote': quote})
        result['observations']['user_context_evidence'] = citations
        checked = validate_result(job, result, live=True)
    except (KeyError, ValueError, TypeError):
        return False
    save_json_file(path, {**row, **checked, 'quote_normalization': 'restored_original_humdial_transcript'}, overwrite=True)
    return True


def with_validation_feedback(job, result_path):
    if not result_path.is_file():
        return job
    result = load(result_path)
    if result['status'] != 'failed' or not result.get('raw_response'):
        return job
    if recover_user_quote(job, result_path, result):
        return job
    feedback = {'previous_output_error': result['reason'],
                'requirement': '按原量表重新评审。每项音频证据分别列出 metrics、ref_id、数值 start_s/end_s 和 observation。'
                               '按原回复时间轴取值。在文本证据中优先选取很短的连续原文并逐字照抄，避开方括号音响标记。',
                'reply_time_ranges': {ref['ref_id']: [ref['start_s'], ref['end_s']]
                                      for ref in job['audio'] if ref['role'] == 'reply'}}
    if job['task'] == 'emotion_turn' and '用户发言证据' in result['reason']:
        context = job['context']
        delimiter = r'[。！？!?；;]+|\.(?:\s|$)|' + NONVERBAL_LABEL.pattern
        feedback['exact_user_quote_candidates'] = [
            {'turn_id': turn['turn_id'], 'quote': phrase.strip()}
            for turn in [context['turn'], *context['history']]
            for phrase in re.split(delimiter, turn['user_text']) if phrase.strip()
        ]
        feedback['requirement'] += 'user_context_evidence 可只选一条相关的 exact_user_quote_candidates，完整照抄该对象。'
    return {**job, 'context': {**job['context'], 'validation_feedback': feedback}}


class PacedJudge:
    """Space individual requests and apply gateway backoff across all scene workers."""

    def __init__(self, backend, interval_s):
        self.backend, self.model = backend, backend.model
        self.min_interval = interval_s
        self.interval_s, self.next_request = interval_s, 0.0
        self.last_overload, self.consecutive_successes = float('-inf'), 0
        self.lock = Lock()

    def request(self, job, root, dependencies, timeout, retries=2):
        for attempt in range(retries + 1):
            while True:
                with self.lock:
                    now = time.monotonic()
                    delay = self.next_request - now
                    if delay <= 0:
                        self.next_request = now + self.interval_s
                        break
                time.sleep(delay)
            try:
                response = self.backend.request(job, root, dependencies, timeout, retries=0)
                with self.lock:
                    self.consecutive_successes += 1
                    if self.consecutive_successes == 20:
                        self.interval_s = max(self.min_interval, self.interval_s - .3)
                        self.consecutive_successes = 0
                return response
            except (RuntimeError, ValueError) as exc:
                message = str(exc)
                if message == '评审 API HTTP 429':
                    with self.lock:
                        now = time.monotonic()
                        if now - self.last_overload >= 15:
                            self.interval_s = min(4.0, max(1.75, self.interval_s * 1.25))
                        self.last_overload, self.consecutive_successes = now, 0
                        self.next_request = max(self.next_request, now + 15 * (attempt + 1))
                elif any(part in message for part in ('HTTP 500', 'HTTP 502', 'HTTP 503', 'HTTP 504',
                                                       '评审 API 网络错误', '未完整返回文本')):
                    time.sleep(2 * 2 ** attempt)
                else:
                    raise
                if attempt == retries:
                    raise


def report(cases, output):
    coverage, scores, alignment_errors, alignment = Counter(), defaultdict(list), [], Counter()
    unscored = []
    prepared = 0
    for sample, model, directory in cases:
        path = directory / 'judge_inputs.json'
        if not path.is_file():
            continue
        prepared += 1
        package = load(path)
        attempts = (directory / 'judgments').glob('[0-9][0-9][0-9][0-9][0-9][0-9].json')
        rated = {}
        for path in attempts:
            try:
                row = load(path)
            except (FileNotFoundError, ValueError):
                continue
            rated[row['task_id']] = row
        alignment_errors.extend({'scene': sample['dialogue_id'], 'model': model, 'sentence': target, 'error': msg}
                                for target, msg in package['alignment_errors'].items())
        for job in package['jobs']:
            row = rated.get(job['task_id'], {})
            scope = (sample['language'], model, job['task'])
            status = row.get('status', 'skipped' if job['status'] == 'skipped' else 'pending')
            coverage[(*scope, status)] += 1
            if status not in ('scored', 'pending'):
                unscored.append({'dialogue_id': sample['dialogue_id'], 'model': model, 'task': job['task'],
                                 'target': job['target'], 'status': status,
                                 'reason': row.get('reason', job.get('skip_reason'))})
            if job['task'] == 'prosody':
                fields = job['context']['acoustic_features']
                count = fields.get('syllable_count', fields.get('word_count', 0))
                if count:
                    alignment[sample['language'], 'sentences'] += 1
                    alignment[sample['language'], 'units'] += count
            for metric, value in row.get('scores', {}).items():
                scores[(*scope, metric)].append(value)
    coverage_rows = [{'language': lang, 'model': model, 'task': task, 'status': status, 'count': count}
                     for (lang, model, task, status), count in sorted(coverage.items())]
    metric_rows = [{'language': lang, 'model': model, 'task': task, 'metric': metric,
                    'count': len(values), 'mean': mean(values), 'score_counts': dict(sorted(Counter(values).items()))}
                   for (lang, model, task, metric), values in sorted(scores.items())]
    previous_path = output.parent / 'detailed_turns/independent_v2/detailed_report.json'
    objective = defaultdict(list)
    selected = {(sample['dialogue_id'], model) for sample, model, _ in cases}
    if previous_path.is_file():
        for session in load(previous_path)['sessions']:
            lang, sid = session['language'], session['dialogue_id']
            for model in MODELS:
                if (sid, model) not in selected:
                    continue
                for turn in session['turns']:
                    value = turn['models'][model]['utmos'].get('utmos')
                    if value is not None:
                        objective[lang, model, 'UTMOS'].append(value)
                objective[lang, model, 'ECAPA 跨轮余弦'].extend(
                    pair['cosine_similarity'] for pair in session['speaker_pairs'][model])
    objective_rows = [{'language': lang, 'model': model, 'metric': metric, 'count': len(values), 'mean': mean(values)}
                      for (lang, model, metric), values in sorted(objective.items()) if values]
    alignment_rows = {language: {'sentences': alignment[language, 'sentences'],
                                 'units': alignment[language, 'units'], 'granularity': granularity}
                      for language, granularity in (('zh', 'syllable'), ('en', 'word'))}
    output.mkdir(parents=True, exist_ok=True)
    save_json_file(output / 'report.json', {'expected_cases': len(cases), 'prepared_cases': prepared,
                                           'coverage': coverage_rows, 'metrics': metric_rows,
                                           'alignment': alignment_rows, 'alignment_errors': alignment_errors,
                                           'objective_metrics': objective_rows, 'unscored': unscored},
                   overwrite=True)
    totals = Counter()
    for (_, _, task, status), count in coverage.items():
        totals[task, status] += count
    lines = ['# HumDial 主流程细粒度评测', '',
             f'已准备 {prepared}/{len(cases)} 个场次模型组合。MMS_FA 已对齐 '
             f'{alignment["zh", "sentences"]} 个中文句子中的 {alignment["zh", "units"]} 个音节，以及 '
             f'{alignment["en", "sentences"]} 个英文句子中的 {alignment["en", "units"]} 个词。', '',
             '| 任务 | 已评分 | 证据不足 | 跳过 | 失败 | 依赖受阻 | 待评 |', '|---|---:|---:|---:|---:|---:|---:|']
    for task in sorted({key[0] for key in totals}):
        counts = [totals[task, status] for status in ('scored', 'insufficient_evidence', 'skipped', 'failed',
                                                      'blocked_by_turn_results', 'pending')]
        lines.append(f'| {task} | ' + ' | '.join(map(str, counts)) + ' |')
    lines += ['', f'强制对齐失败数 {len(alignment_errors)}。逐项分数和失败位置见同目录 JSON。', '',
              '## 评分分布', '', '| 语言 | 模型 | 任务 | 指标 | 有效项 | 均分 | 满分率 |',
              '|---|---|---|---|---:|---:|---:|']
    for row in metric_rows:
        top = row['score_counts'].get(5, 0) / row['count']
        lines.append(f'| {row["language"]} | {row["model"]} | {row["task"]} | {row["metric"]} | '
                     f'{row["count"]} | {row["mean"]:.2f} | {top:.1%} |')
    if objective_rows:
        lines += ['', '## 同批录音的客观结果', '', '复用这批原音已有的 UTMOS 与 ECAPA 结果。', '',
                  '| 语言 | 模型 | 指标 | 有效项 | 均分 |', '|---|---|---|---:|---:|']
        for row in objective_rows:
            lines.append(f'| {row["language"]} | {row["model"]} | {row["metric"]} | {row["count"]} | {row["mean"]:.3f} |')
    (output / 'report.md').write_text('\n'.join(lines), encoding='utf-8')
    print('Coverage:', dict(totals), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('align', 'prepare', 'judge', 'report'))
    parser.add_argument('--root', type=Path, default=OUTPUT)
    parser.add_argument('--dialogue-id', action='append', default=[])
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--request-interval', type=float, default=1.4, help='同一网关两次请求的最短间隔（秒）')
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--retry-failed', action='store_true')
    args = parser.parse_args()
    root = args.root.resolve()
    samples, captured = read_batch(root)
    output = root / 'main_pipeline'
    cases = [(sample, model, output / sample['dialogue_id'] / model) for sample in samples
             if not args.dialogue_id or sample['dialogue_id'] in args.dialogue_id for model in MODELS]
    if not cases:
        parser.error('未找到指定场景')
    if args.stage in ('align', 'prepare'):
        import torch
        torch.set_num_threads(3)
        aligner = SyllableAligner(offline=True, device=args.device)
        for sample, model, directory in cases:
            if args.stage == 'align':
                manifest = prepare_alignment(root, directory, sample, model, captured, aligner)
                errors = sum(len(reply['alignment_errors']) for reply in manifest['replies'])
                print(f'{sample["dialogue_id"]}/{model}: {errors} alignment errors', flush=True)
                continue
            package = prepare_case(root, directory, sample, model, captured, aligner)
            print(f'{sample["dialogue_id"]}/{model}: {len(package["jobs"])} jobs, '
                  f'{len(package["alignment_errors"])} alignment errors', flush=True)
    if args.stage == 'judge':
        if args.workers < 1 or not 0 < args.request_interval <= 4:
            parser.error('workers 须为正数，request-interval 须在 (0, 4]')
        load_env(ROOT / '.env')
        backend = PacedJudge(Backend(ENDPOINT, MODEL, os.environ['PROSODY_PILOT_API_KEY']), args.request_interval)
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            jobs = {pool.submit(judge_case, directory, backend, args.retry_failed): (sample, model)
                    for sample, model, directory in cases if (directory / 'judge_inputs.json').is_file()}
            for future in as_completed(jobs):
                sample, model = jobs[future]
                print(f'{sample["dialogue_id"]}/{model}: {dict(future.result())}', flush=True)
    if args.stage != 'align':
        report(cases, output)


if __name__ == '__main__':
    main()
