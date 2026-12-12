"""Evaluate existing HumDial captures with reply- and episode-level judges."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import cache
import os
from pathlib import Path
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
from humdial_judges import HumDialBackend, OUTPUT_DIRECTORY, PROTOCOL, RUBRICS, build_jobs, run_grouped
from prepare_judges import audio_ref
from run_judges import lock_run, save_json_file
from run_humdial_task3 import MODELS, ROLE
from transcribe_replies import normalize


def previous_input(root, dialogue_id, model, filename):
    paths = (root / stage / dialogue_id / model / filename
             for stage in ('main_pipeline_grouped_v3', 'main_pipeline_grouped_v2', 'main_pipeline'))
    return next((path for path in paths if path.is_file()), None)


@cache
def get_aligner(device):
    import torch

    torch.set_num_threads(3)
    return SyllableAligner(offline=True, device=device)


def scene_metadata(sample, episode):
    turns = [{
        'turn_id': f'T{turn["turn_id"]:02d}', 'user_clip_id': f'T{turn["turn_id"]:02d}',
        'user_text': turn['text'],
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


def prepare_alignment(root, directory, sample, model, captured, device):
    manifest_path = directory / 'evaluation_input.json'
    if manifest_path.is_file():
        return load(manifest_path)
    sid = sample['dialogue_id']
    legacy = previous_input(root, sid, model, 'evaluation_input.json')
    if legacy is not None:
        manifest = load(legacy)
        for reply in manifest['replies']:
            reply['audio'] = Path(os.path.relpath(legacy.parent / reply['audio'], directory)).as_posix()
        directory.mkdir(parents=True, exist_ok=True)
        save_json_file(manifest_path, manifest)
        return manifest
    aligner = get_aligner(device)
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


def prepare_case(root, directory, sample, model, captured, device):
    package_path = directory / 'judge_inputs.json'
    if package_path.exists():
        return load(package_path)
    manifest = prepare_alignment(root, directory, sample, model, captured, device)
    episode, sid = manifest['episode'], sample['dialogue_id']
    scene = scene_metadata(sample, episode)
    mapping = {'episode_id': episode['id'], 'verified': True, 'turns': []}
    speaker_rows, user_audio = [], {}
    for turn, reply in zip(sample['turns'], manifest['replies'], strict=True):
        tid = turn['turn_id']
        mapping['turns'].append({'turn_id': f'T{tid:02d}', 'reply_id': reply['reply_id']})
        speaker_path = turn_file(root / 'detailed_turns', 'speaker', sid, tid, model)
        speaker = load(speaker_path) if speaker_path.is_file() else {'status': 'missing'}
        speaker_rows.append({'reply_id': reply['reply_id'], **speaker})
        path = local_path(turn['audio']).resolve(strict=True)
        with wave.open(str(path), 'rb') as audio:
            duration = audio.getnframes() / audio.getframerate()
        ref_id = f'T{tid:02d}'
        user_audio[ref_id] = audio_ref(f'user_{ref_id}', Path(os.path.relpath(path, directory)).as_posix(),
                                       0, duration, role='user')
    acoustic_path = directory / 'acoustic_features.json'
    legacy = previous_input(root, sid, model, 'acoustic_features.json')
    if acoustic_path.is_file():
        measured = load(acoustic_path)['replies']
    elif legacy is not None:
        measured = load(legacy)['replies']
    else:
        import numpy as np
        import parselmouth

        measured = extract(manifest, directory, np, parselmouth)
    if not acoustic_path.exists():
        save_json_file(acoustic_path, {'episode': episode, 'replies': measured})
    acoustics = {row['reply_id']: row for row in measured}
    errors = {f'{reply["reply_id"]}/{unit}': error for reply in manifest['replies']
              for unit, error in reply['alignment_errors'].items()}
    counts = [len(unit.get('syllables') or unit.get('words') or []) for reply in manifest['replies']
              for unit in reply['sentence_units']]
    jobs = build_jobs(manifest, scene, mapping, acoustics, speaker_rows, user_audio, sample['language'])
    package = {'dialogue_id': sid, 'language': sample['language'], 'model': model, 'episode': episode,
               'protocol': PROTOCOL, 'alignment_errors': errors,
               'alignment': {'sentences': sum(count > 0 for count in counts), 'units': sum(counts)}, 'jobs': jobs}
    save_json_file(package_path, package)
    return package


def judge_case(directory, backend, retry_failed):
    package = load(directory / 'judge_inputs.json')
    if package.get('protocol') != PROTOCOL:
        raise ValueError(f'评审请求协议不匹配，请用 prepare 生成 {PROTOCOL} 的请求：{directory}')
    out = directory / 'judgments'
    out.mkdir(exist_ok=True)
    with lock_run(out / '.lock'):
        rows = run_grouped(package['jobs'], directory, out, backend, retry_failed)
        save_json_file(out / 'report.json', {'judge': backend.model, 'protocol': PROTOCOL, 'results': rows}, overwrite=True)
    return Counter(row['status'] for row in rows)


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
    metric_coverage, requests, transition_coverage = Counter(), Counter(), Counter()
    unscored = []
    prepared = 0
    for sample, model, directory in cases:
        path = directory / 'judge_inputs.json'
        if not path.is_file():
            continue
        prepared += 1
        package = load(path)
        for key, value in package['alignment'].items():
            alignment[sample['language'], key] += value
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
            requests['planned'] += bool(job['rubric'])
            requests['model_responses'] += sum('raw_response' in attempt for attempt in row.get('attempts', []))
            for metric in RUBRICS[job['task']]:
                metric_row = row.get('metrics', {}).get(metric, {})
                omitted = job['omitted'].get(metric)
                state = metric_row.get('status', ('not_applicable' if omitted == 'single_sentence' else 'skipped')
                                       if omitted else 'pending')
                metric_coverage[(*scope, metric, state)] += 1
                if state not in ('scored', 'pending'):
                    unscored.append({'dialogue_id': sample['dialogue_id'], 'model': model, 'task': job['task'],
                                     'target': job['target'], 'metric': metric, 'status': state,
                                     'reason': metric_row.get('reason', omitted)})
            for metric, value in row.get('scores', {}).items():
                scores[(*scope, metric)].append(value)
            if 'transition_naturalness' in job['rubric']:
                transition = row.get('metrics', {}).get('transition_naturalness', {})
                checked = {item['boundary_id']: item['status'] for item in transition.get('boundaries', [])}
                for cue in job['context']['boundary_cues']:
                    state = checked.get(cue['id'], transition.get('status', 'pending'))
                    transition_coverage[state] += 1
    coverage_rows = [{'language': lang, 'model': model, 'task': task, 'status': status, 'count': count}
                     for (lang, model, task, status), count in sorted(coverage.items())]
    metric_rows = [{'language': lang, 'model': model, 'task': task, 'metric': metric,
                    'count': len(values), 'mean': mean(values), 'score_counts': dict(sorted(Counter(values).items()))}
                   for (lang, model, task, metric), values in sorted(scores.items())]
    metric_coverage_rows = [{'language': lang, 'model': model, 'task': task, 'metric': metric,
                             'status': status, 'count': count}
                            for (lang, model, task, metric, status), count in sorted(metric_coverage.items())]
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
    save_json_file(output / 'report.json', {'protocol': PROTOCOL, 'expected_cases': len(cases),
                                           'prepared_cases': prepared, 'requests': dict(requests),
                                           'coverage': coverage_rows, 'metric_coverage': metric_coverage_rows,
                                           'metrics': metric_rows,
                                           'transition_boundary_coverage': dict(transition_coverage),
                                           'alignment': alignment_rows, 'alignment_errors': alignment_errors,
                                           'objective_metrics': objective_rows, 'unscored': unscored},
                   overwrite=True)
    totals = Counter()
    for (_, _, task, status), count in coverage.items():
        totals[task, status] += count
    lines = ['# HumDial 回复级与场次级评测', '',
             f'评审协议 `{PROTOCOL}`。计划首发 {requests["planned"]} 次，已保存模型响应 '
             f'{requests["model_responses"]} 份。', '',
             f'已准备 {prepared}/{len(cases)} 个场次模型组合。MMS_FA 已对齐 '
             f'{alignment["zh", "sentences"]} 个中文句子中的 {alignment["zh", "units"]} 个音节，以及 '
             f'{alignment["en", "sentences"]} 个英文句子中的 {alignment["en", "units"]} 个词。', '',
             '| 请求类型 | 已评分 | 部分有效 | 证据不足 | 跳过 | 失败 | 中断 | 待评 |',
             '|---|---:|---:|---:|---:|---:|---:|---:|']
    for task in sorted({key[0] for key in totals}):
        counts = [totals[task, status] for status in ('scored', 'partial', 'insufficient_evidence', 'skipped',
                                                     'failed', 'interrupted', 'pending')]
        lines.append(f'| {task} | ' + ' | '.join(map(str, counts)) + ' |')
    lines += ['', f'强制对齐失败数 {len(alignment_errors)}。逐项分数、适用状态和失败原因见同目录 JSON。', '',
              f'句间衔接共 {sum(transition_coverage.values())} 个候选句界，已评分 '
              f'{transition_coverage["scored"]} 个，证据不足 {transition_coverage["insufficient_evidence"]} 个。'
              '每处句界的分数、理由和回听区间见各场次的 judgments/report.json。', '',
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
    output = root / OUTPUT_DIRECTORY
    cases = [(sample, model, output / sample['dialogue_id'] / model) for sample in samples
             if not args.dialogue_id or sample['dialogue_id'] in args.dialogue_id for model in MODELS]
    if not cases:
        parser.error('未找到指定场景')
    if args.stage in ('align', 'prepare'):
        for sample, model, directory in cases:
            if args.stage == 'align':
                manifest = prepare_alignment(root, directory, sample, model, captured, args.device)
                errors = sum(len(reply['alignment_errors']) for reply in manifest['replies'])
                print(f'{sample["dialogue_id"]}/{model}: {errors} alignment errors', flush=True)
                continue
            package = prepare_case(root, directory, sample, model, captured, args.device)
            print(f'{sample["dialogue_id"]}/{model}: {len(package["jobs"])} jobs, '
                  f'{len(package["alignment_errors"])} alignment errors', flush=True)
    if args.stage == 'judge':
        if args.workers < 1 or not 0 < args.request_interval <= 4:
            parser.error('workers 须为正数，request-interval 须在 (0, 4]')
        load_env(ROOT / '.env')
        backend = PacedJudge(HumDialBackend(ENDPOINT, MODEL, os.environ['PROSODY_PILOT_API_KEY']), args.request_interval)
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
