"""Summarize per-stage metrics and coverage for one Episode."""
from collections import Counter
from math import comb
from statistics import mean

from prepare_judges import RUBRICS


TRANSITION_ABNORMAL_MAX_SCORE = 3


def metric_rows(manifest, artifacts):
    rows = []

    def add(metric, value, count, unit='', scope=None, source=None, available=None):
        rows.append({'metric': metric, 'scope': scope, 'value': value, 'count': count, 'available': available,
                     'unit': unit, 'source': source, 'status': 'available' if value is not None else 'unavailable'})

    timing = artifacts.get('timing', {})
    for clock in ('first_audio_receive', 'first_virtual_speech'):
        groups = timing.get(clock, {}).get('groups', {})
        for scope in ('verified_annotation', 'client_audio_vad'):
            record = groups.get(scope, {})
            for stat in ('mean', 'p50', 'p90', 'p95'):
                add(f'{clock}_{stat}', record.get(stat + '_ms'), record.get('count', 0), 'ms', scope, 'timing')
    interruptions = timing.get('interruptions', {})
    add('virtual_interrupt_yield_rate', interruptions.get('yield_rate'), interruptions.get('assessable_overlap_count', 0),
        'fraction', 'verified_annotation', 'timing', interruptions.get('labeled_count'))
    interval = interruptions.get('yield_latency', {})
    add('virtual_interrupt_latency_mean', interval.get('mean_ms'), interval.get('count', 0), 'ms', 'verified_annotation', 'timing')
    for key, scope in (('verified_events', 'verified_annotation'), ('client_vad_estimates', 'client_audio_vad')):
        events = timing.get(key, [])
        add('virtual_speech_overlap_mean', mean(row['virtual_overlap_s'] for row in events) if events else None,
            len(events), 's', scope, 'timing')
    durations = [row['speech_span_s'] for row in timing.get('replies', []) if row['speech_span_s'] is not None]
    add('reply_virtual_speech_span_mean', mean(durations) if durations else None, len(durations), 's', 'reply', 'timing', len(manifest['replies']))

    naturalness = artifacts.get('naturalness', {})
    add('utmos22_mean', naturalness.get('episode_mean_turn_mos'), naturalness.get('scored_turn_count', 0),
        'MOS', 'reply', 'naturalness', len(manifest['replies']))
    sentences = [row['mos'] for reply in naturalness.get('replies', []) for row in reply['sentences'] if row['status'] == 'scored']
    add('utmos22_mean', mean(sentences) if sentences else None, len(sentences), 'MOS', 'sentence_diagnostic', 'naturalness',
        sum(len(reply['sentence_units']) for reply in manifest['replies']))

    speaker = artifacts.get('speaker_consistency', {}).get('episode_comparison', {})
    add('speaker_cosine_mean', speaker.get('mean_cosine'), speaker.get('pair_count', 0), 'cosine',
        'reply_pair', 'speaker_consistency', comb(len(manifest['replies']), 2))
    add('speaker_cosine_mean', speaker.get('adjacent_mean_cosine'), speaker.get('adjacent_pair_count', 0), 'cosine',
        'adjacent_reply_pair', 'speaker_consistency', max(0, len(manifest['replies']) - 1))

    judge = artifacts.get('judge_report', {}).get('summary', {})
    jobs = artifacts.get('judge_inputs', {}).get('jobs', [])
    eligible = Counter(job['task'] for job in jobs if job['status'] == 'ready')
    for kind, rubric in RUBRICS.items():
        if kind == 'timbre_turn' and kind not in judge and not any(job['task'] == kind for job in jobs):
            continue
        for item in rubric:
            record = judge.get(kind, {}).get('metrics', {}).get(item, {})
            add(item, record.get('mean'), record.get('count', 0), '1–5', kind, 'judge_report', eligible[kind])
    return rows


def transition_by_reply(replies, jobs, results):
    transition_jobs = {job['task_id']: job for job in jobs if job['task'] == 'transition'}
    results_by_id = {row['task_id']: row for row in results}
    groups = []
    for reply in replies:
        reply_id = reply['reply_id']
        sentences = {unit['id']: {'id': unit['id'], 'index': index, 'text': unit['text']}
                     for index, unit in enumerate(reply['sentence_units'], 1)}
        boundaries = []
        for boundary in reply.get('sentence_boundaries', []):
            task_id = f'transition/{reply_id}/{boundary["id"]}'
            job = transition_jobs.get(task_id)
            result = results_by_id.get(task_id)
            if result is not None:
                status, reason = result['status'], result.get('reason')
            elif job is None:
                status, reason = 'not_prepared', ('回复需要人工核对' if reply.get('review_flags') else None)
            elif job['status'] == 'skipped':
                status, reason = 'skipped', job.get('skip_reason')
            else:
                status, reason = 'not_scored', None
            score = result['scores']['transition_naturalness'] if status == 'scored' else None
            spans = result.get('problem_spans', []) if status == 'scored' else []
            boundaries.append({'boundary_id': boundary['id'], 'task_id': task_id,
                               'left': sentences[boundary['left_unit_id']], 'right': sentences[boundary['right_unit_id']],
                               'left_end_s': boundary['left_end_s'], 'right_start_s': boundary['right_start_s'],
                               'status': status, 'score': score, 'reason': reason, 'problem_spans': spans,
                               'is_abnormal': (score <= TRANSITION_ABNORMAL_MAX_SCORE or bool(spans)) if score is not None else None})
        groups.append({'reply_id': reply_id, 'sentence_count': len(sentences), 'boundary_count': len(boundaries),
                       'scored_count': sum(row['score'] is not None for row in boundaries),
                       'abnormal_count': sum(row['is_abnormal'] is True for row in boundaries), 'boundaries': boundaries})
    return groups


def timbre_by_reply(jobs, results):
    results_by_id = {row['task_id']: row for row in results if row.get('task') == 'timbre_turn'}
    rows = []
    for job in jobs:
        if job['task'] != 'timbre_turn':
            continue
        result = results_by_id.get(job['task_id'], {})
        window_evidence = job['context']['speaker_windows']
        pairs = window_evidence.get('pairs', [])
        rows.append({'reply_id': job['target'], 'valid_window_count': window_evidence.get('valid_window_count', 0),
                     'pair_count': len(pairs), 'min_cosine': min((p['cosine_similarity'] for p in pairs), default=None),
                     'status': result.get('status', 'not_scored' if job['status'] == 'ready' else 'skipped'),
                     'reason': result.get('reason', job['skip_reason']),
                     'score': result.get('scores', {}).get('timbre_consistency'),
                     'problem_spans': result.get('problem_spans', [])})
    return rows


def build(manifest, artifacts, stages, references, diagnostic):
    replies = manifest['replies']
    features = artifacts.get('acoustics', {}).get('replies', [])
    jobs = artifacts.get('judge_inputs', {}).get('jobs', [])
    judge_result = artifacts.get('judge_report', {})
    return {'schema_version': '1.0', 'episode': manifest['episode'], 'diagnostic': diagnostic,
            'stages': stages, 'files': references, 'metrics': metric_rows(manifest, artifacts),
            'transition_by_reply': transition_by_reply(replies, jobs, judge_result.get('results', [])),
            'timbre_by_reply': timbre_by_reply(jobs, judge_result.get('results', [])),
            'coverage': {'reply_count': len(replies), 'reply_review_required': sum(bool(row['review_flags']) for row in replies),
                         'asr_by_reply': dict(Counter(row['asr']['status'] for row in replies)),
                         'aligned_replies': sum(bool(row['asr'].get('alignment')) for row in replies),
                         'acoustics_extracted_replies': sum(row['status'] == 'extracted' for row in features),
                         'acoustic_sentence_count': sum(len(row['sentences']) for row in features if row['status'] == 'extracted'),
                         'acoustic_sentences_with_syllables': sum(bool(unit.get('syllable_count')) for row in features
                                                                 if row['status'] == 'extracted' for unit in row['sentences']),
                         'acoustic_boundary_count': sum(len(row['boundaries']) for row in features if row['status'] == 'extracted'),
                         'judge_job_counts': dict(Counter(row['status'] for row in jobs)),
                         'judge_result_counts': dict(Counter(row['status'] for row in judge_result.get('results', []))),
                         'judge_mode': judge_result.get('mode'),
                         'advanced_status': artifacts.get('judge_inputs', {}).get('advanced_status')}}


def markdown(report):
    episode = report['episode']
    statuses = {'completed': '已完成', 'failed': '失败', 'partial': '部分完成', 'blocked': '缺少依赖产物',
                'not_requested': '本次未执行', 'provided': '复用已有数据', 'not_available': '缺少输入'}

    def cell(text):
        return ' '.join(text.split()).replace('|', '\\|')

    yield '# 语音 Benchmark 单场报告'
    yield ''
    yield f'运行 `{episode["id"]}`。模型 `{episode.get("model") or "未记录"}`，场景 `{episode["scenario_id"]}`。'
    if report['diagnostic']:
        yield '本报告采用诊断模式。'
    yield '时延使用会话时钟，收包和虚拟播放按各自口径报告。'
    yield ''
    yield '## 执行状态'
    yield ''
    yield '| 阶段 | 状态 | 产物 |'
    yield '| --- | --- | --- |'
    for stage, data in report['stages'].items():
        path = report['files'].get(stage)
        link = f'[查看](<{path}>)' if path else '—'
        yield f'| `{stage}` | {statuses.get(data["status"], data["status"])} | {link} |'
    yield ''
    yield '## 分项指标'
    yield ''
    yield '| 指标 | 粒度或端点来源 | 数值 | 实际样本数 | 可用或计划数 |'
    yield '| --- | --- | --- | --- | --- |'
    for row in report['metrics']:
        value = f'{row["value"]:.4g} {row["unit"]}' if row['value'] is not None else '—'
        available = row['available'] if row['available'] is not None else '—'
        yield f'| `{row["metric"]}` | `{row["scope"]}` | {value} | {row["count"]} | {available} |'
    yield ''
    yield '样本数为零或证据不足时保留空值。各子指标独立报告。'
    if report.get('timbre_by_reply'):
        yield ''
        yield '## 角色一致性中的回复内音色'
        yield ''
        yield '评审试听每条回复并参考其有效语音窗口的两两相似度。最低余弦值用于辅助回听。'
        yield ''
        yield '| 回复 | 有效窗口 | 比较对数 | 最低余弦 | 音色一致性 | 理由与问题位置 |'
        yield '| --- | --- | --- | --- | --- | --- |'
        reasons = {'insufficient_speaker_windows': '有效窗口不足两段',
                   'missing_speaker_window_evidence': '缺少音色滑窗产物', 'reply_requires_review': '回复需要人工核对'}
        for row in report['timbre_by_reply']:
            minimum = f'{row["min_cosine"]:.4f}' if row['min_cosine'] is not None else '—'
            score = f'{row["score"]}/5' if row['score'] is not None else '—'
            reason = reasons.get(row['reason'], row['reason'])
            details = [reason] if reason else []
            details.extend(f'{span["start_s"]:.2f}–{span["end_s"]:.2f} 秒 {span["issue"]}' for span in row['problem_spans'])
            yield (f'| `{row["reply_id"]}` | {row["valid_window_count"]} | {row["pair_count"]} | '
                   f'{minimum} | {score} | {cell(" ".join(details)) or "—"} |')
    replies = report.get('transition_by_reply', [])
    if not replies:
        return
    yield ''
    yield '## 同一回复内的句间衔接'
    yield ''
    yield (f'已评分边界中，衔接自然度为 {TRANSITION_ABNORMAL_MAX_SCORE} 分及以下，'
           '或评审标出具体问题区间的边界列为异常。时间以该条回复音频的起点为零。')
    boundary_statuses = {'not_prepared': '未生成评审任务', 'not_scored': '未评', 'skipped': '跳过',
                         'insufficient_evidence': '证据不足', 'not_provided': '缺少导入结果',
                         'failed': '评审失败', 'interrupted': '评审中断'}

    for reply in replies:
        yield ''
        yield f'### `{reply["reply_id"]}`'
        yield ''
        if not reply['boundaries']:
            yield '只有一句，无相邻句界。' if reply['sentence_count'] == 1 else '无可用相邻句界。'
            continue
        yield (f'{reply["sentence_count"]} 句，{reply["boundary_count"]} 处衔接。'
               f'已评分 {reply["scored_count"]} 处，标记异常 {reply["abnormal_count"]} 处。')
        yield ''
        yield '| 句对 | 自然度 | 判定 | 理由与问题位置 |'
        yield '| --- | --- | --- | --- |'
        for row in reply['boundaries']:
            left, right = row['left'], row['right']
            pair = f'S{left["index"]} → S{right["index"]}（{left["text"]} → {right["text"]}）'
            score = f'{row["score"]}/5' if row['score'] is not None else '—'
            status = ('**异常**' if row['is_abnormal'] else '未标记异常') if row['status'] == 'scored' else (
                boundary_statuses.get(row['status'], row['status']))
            reason = '句界需要人工复核' if row['reason'] == 'alignment_requires_review' else row['reason']
            details = [reason] if reason else []
            details.extend(f'{span["start_s"]:.2f}–{span["end_s"]:.2f} 秒 {span["issue"]}' for span in row['problem_spans'])
            if row['is_abnormal'] and not row['problem_spans']:
                details.append(f'句界 {row["left_end_s"]:.2f}–{row["right_start_s"]:.2f} 秒')
            yield f'| {cell(pair)} | {score} | {status} | {cell(" ".join(details)) or "—"} |'
