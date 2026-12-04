"""Compare completed benchmark reports over matched scenarios and trials."""
import argparse
from collections import Counter, defaultdict
import hashlib
from itertools import product
import json
import math
from pathlib import Path
from statistics import mean

from evaluation_common import write_new_json
from export_replies import load
from prepare_judges import digest, keyed, relative_path


SESSION_PROTOCOL_FIELDS = ('frame_ms', 'vad_threshold_dbfs', 'quiet_ms', 'response_timeout_s',
                           'max_send_lag_ms', 'final_tail_s', 'timeout_action')


def fingerprint(value):
    packed = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)
    return hashlib.sha256(packed.encode('utf-8')).hexdigest()


def source_file(report_path, report, name):
    path = report['files'].get(name)
    return (report_path.parent / path).resolve() if path else None


def scenario_protocol(manifest_path, manifest, config, hashes):
    configured = keyed(config['clips'], 'id')
    clips = []
    for row in manifest['user_clips']:
        audio = (manifest_path.parent / row['audio']).resolve(strict=True)
        if audio not in hashes:
            hashes[audio] = digest(audio)
        clips.append({'id': row['id'], 'sha256': hashes[audio], 'after': row['after'],
                      'gap_s': configured[row['id']].get('gap_s', 0), 'events': row['events']})
    return fingerprint({'scenario_sha256': manifest['episode'].get('scenario_sha256'), 'instructions': config.get('instructions'), 'clips': clips,
                        'capture': {key: config.get(key) for key in SESSION_PROTOCOL_FIELDS}})


def metric_protocol(row, artifacts, imported_judge):
    source = row['source']
    artifact = artifacts.get(source)
    if not artifact:
        return None
    if source == 'timing':
        details = {key: artifact[key] for key in ('clock', 'playback_mode', 'baseline_sha256', 'overlap_definition')}
    elif source == 'naturalness':
        details = {key: artifact[key] for key in ('metric', 'implementation', 'min_duration_s', 'backend')}
    elif source == 'speaker_consistency':
        details = {key: artifact[key] for key in ('metric', 'model', 'min_speech_s', 'sample_rate', 'vad', 'model_sha256', 'backend')}
    elif source == 'judge_report':
        mode = artifact['mode']
        if mode == 'imported' and not imported_judge:
            return None
        provider = 'text' if row['scope'] == 'persona_episode' else 'audio'
        scoring_models = sorted({result.get('reported_model') or result.get('model') or '' for result in artifact['results']
                                 if result['task'] == row['scope'] and result['status'] == 'scored'})
        details = {'mode': mode, 'rubric_version': artifact['rubric_version'],
                   'provider': artifact['providers'].get(provider), 'models': scoring_models,
                   'imported_judge_protocol': imported_judge if mode == 'imported' else None,
                   'acoustic_parameters': artifacts.get('acoustics', {}).get('parameters')}
        if row['scope'] == 'prosody':
            details['prosody_evidence_version'] = artifact.get('prosody_evidence_version')
        if row['scope'] == 'timbre_turn':
            details['timbre_evidence_protocol'] = artifact.get('timbre_evidence_protocol')
            details['timbre_prompt_version'] = artifact.get('timbre_prompt_version')
    else:
        return None
    if row['scope'] in ('sentence_diagnostic', 'prosody', 'transition', 'emotion_turn', 'emotion_episode',
                        'voice_turn', 'voice_episode', 'persona_episode'):
        details['asr_endpoint'] = artifacts.get('asr', {}).get('endpoint')
        details['alignment_protocol'] = artifacts.get('asr', {}).get('alignment_protocol')
    return fingerprint(details)


def load_run(plan_path, entry, model, hashes):
    path = (plan_path.parent / entry['report']).resolve(strict=True)
    report = load(path)
    if report['schema_version'] != '1.0':
        raise ValueError(f'不支持的单场报告版本：{path}')
    episode = report['episode']
    if episode['scenario_id'] != entry['scenario_id'] or episode['model'] != model['model'] or episode.get('voice') != model['voice']:
        raise ValueError(f'单场报告中的场景、模型或音色与计划不一致：{path}')
    excluded = {'diagnostic': report['diagnostic'], 'test_mode': episode['test_mode'], 'capture_status': episode['status']}
    if excluded['diagnostic'] or excluded['test_mode'] or excluded['capture_status'] != 'completed':
        return {'path': path, 'episode_id': episode['id'], 'status': 'diagnostic_or_incomplete', 'metrics': {}}
    manifest_path = source_file(path, report, 'evaluation_input')
    manifest = load(manifest_path)
    if manifest['episode'] != episode:
        raise ValueError(f'单场报告与评测输入不匹配：{path}')
    summary = (manifest_path.parent / manifest['sources']['summary']).resolve()
    config = load(summary.with_name('config.json'))
    if model.get('endpoint') and config.get('endpoint') != model['endpoint']:
        raise ValueError(f'捕获接口与待测配置不匹配：{path}')
    protocol = scenario_protocol(manifest_path, manifest, config, hashes)
    artifacts = {}
    for name in ('timing', 'naturalness', 'speaker_consistency', 'acoustics', 'judge_report', 'asr'):
        aligned = source_file(path, report, 'alignment') if name == 'asr' else None
        artifact = aligned or source_file(path, report, name)
        if artifact is None:
            continue
        artifacts[name] = load(artifact)
        if name != 'asr' and (artifacts[name]['episode'] != episode or artifacts[name]['diagnostic']):
            raise ValueError(f'指标产物与单场报告不匹配：{artifact}')
    metrics = {}
    for row in report['metrics']:
        key = (row['metric'], row['scope'], row['unit'])
        if key in metrics:
            raise ValueError(f'单场报告中有重复子指标：{path} / {key}')
        value = row['value']
        if value is not None and (type(value) not in (int, float) or not math.isfinite(value) or row['count'] < 1):
            raise ValueError(f'单场报告中有无效指标值：{path} / {key}')
        metrics[key] = {**row, 'protocol': metric_protocol(row, artifacts, entry.get('imported_judge_protocol')) if value is not None else None}
    return {'path': path, 'episode_id': episode['id'], 'status': 'completed', 'scenario_protocol': protocol, 'metrics': metrics}


def summarize_metric(metric, model_ids, cases, slots):
    values = {model_id: defaultdict(list) for model_id in model_ids}
    counts = Counter()
    reasons = Counter()
    matched = []
    for scenario, trial in slots:
        batch = [cases.get((model_id, scenario, trial)) for model_id in model_ids]
        if any(case is None or case['status'] != 'completed' for case in batch):
            reasons['missing_or_incomplete_report'] += 1
            continue
        if len({case['scenario_protocol'] for case in batch}) != 1:
            reasons['scenario_inputs_or_playback_timing_differ'] += 1
            continue
        rows = [case['metrics'].get(metric) for case in batch]
        if any(row is None or row['value'] is None for row in rows):
            reasons['missing_metric_value'] += 1
            continue
        profiles = {row['protocol'] for row in rows}
        if None in profiles or len(profiles) != 1:
            reasons['metric_protocol_differs_or_is_unknown'] += 1
            continue
        matched.append({'scenario_id': scenario, 'trial': trial})
        for model_id, row in zip(model_ids, rows):
            values[model_id][scenario].append(row['value'])
            counts[model_id] += row['count']
    per_model = []
    for model_id in model_ids:
        scenario_means = {name: mean(scores) for name, scores in values[model_id].items()}
        per_model.append({'model_id': model_id, 'matched_scenario_mean': mean(scenario_means.values()) if scenario_means else None,
                          'scenario_values': scenario_means, 'valid_items_in_matched_trials': counts[model_id]})
    return {'metric': metric[0], 'scope': metric[1], 'unit': metric[2], 'matched_trials': matched,
            'matched_scenarios': len({row['scenario_id'] for row in matched}), 'exclusions': dict(reasons), 'models': per_model}


def compare(plan_path, output):
    plan = load(plan_path)
    if plan['schema_version'] != '1.0':
        raise ValueError('不支持的对比计划版本')
    models, scenarios = keyed(plan['models'], 'id'), keyed(plan['scenarios'], 'id')
    if not models or not scenarios or any(type(scene['trials']) is not int or scene['trials'] < 1 for scene in scenarios.values()):
        raise ValueError('对比计划至少包含一个模型和一个场景，各场景的 trials 必须为正整数')
    slots = [(scene['id'], trial) for scene in scenarios.values() for trial in range(1, scene['trials'] + 1)]
    expected = {(model_id, *slot) for model_id, slot in product(models, slots)}
    cases, hashes, episode_ids = {}, {}, set()
    for entry in plan['runs']:
        key = (entry['model_id'], entry['scenario_id'], entry['trial'])
        if type(entry['trial']) is not int or key not in expected or key in cases:
            raise ValueError(f'计划含有重复或未知的运行组合：{key}')
        case = load_run(plan_path, entry, models[key[0]], hashes)
        if case['episode_id'] in episode_ids:
            raise ValueError(f'同一次采集不可重复纳入对比：{case["episode_id"]}')
        cases[key] = case
        episode_ids.add(case['episode_id'])
    keys = sorted({metric for case in cases.values() for metric in case['metrics']})
    runs = []
    for model_id, (scenario, trial) in product(models, slots):
        case = cases.get((model_id, scenario, trial))
        runs.append({'model_id': model_id, 'scenario_id': scenario, 'trial': trial,
                     'status': case['status'] if case else 'missing_report',
                     'report': relative_path(case['path'], output.parent) if case else None})
    return {'schema_version': '1.0', 'comparison_unit': 'equal_scenario_weight_after_matched_trial_mean',
            'plan': relative_path(plan_path, output.parent), 'models': list(models.values()), 'scenarios': list(scenarios.values()),
            'runs': runs, 'status_counts': dict(Counter(row['status'] for row in runs)),
            'metrics': [summarize_metric(metric, models, cases, slots) for metric in keys]}


def markdown(report):
    yield '# 语音 Benchmark 多场对比'
    yield ''
    yield '仅汇总所有待测配置都有有效值、输入和计分口径一致的场景与重复试验。每个场景等权。'
    yield '每场的 P50、P90 和 P95 先在场内计算。表中是这些场内统计量的场景宏平均。'
    yield ''
    yield '## 运行覆盖'
    yield ''
    yield '| 待测配置 | 场景 | 重复 | 状态 |'
    yield '| --- | --- | --- | --- |'
    for row in report['runs']:
        status = row['status']
        if row['report']:
            status = f'[{status}](<{row["report"]}>)'
        yield f'| {row["model_id"]} | {row["scenario_id"]} | {row["trial"]} | {status} |'
    yield ''
    yield '## 分项对比'
    yield ''
    labels = [model['id'] for model in report['models']]
    yield '| 指标 | 粒度或来源 | 共同场景数 | 共同试验数 | ' + ' | '.join(labels) + ' |'
    yield '| ' + ' | '.join(['---'] * (4 + len(labels))) + ' |'
    for row in report['metrics']:
        scores = [model['matched_scenario_mean'] for model in row['models']]
        shown = [f'{score:.4g} {row["unit"]}' if score is not None else '—' for score in scores]
        yield f'| `{row["metric"]}` | `{row["scope"]}` | {row["matched_scenarios"]} | {len(row["matched_trials"])} | ' + ' | '.join(shown) + ' |'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('plan', type=Path)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    out = args.output_dir.resolve()
    output = out / 'comparison.json'
    try:
        result = compare(args.plan.resolve(), output)
        out.mkdir(parents=True, exist_ok=False)
        write_new_json(output, result)
        (out / 'comparison.md').write_text('\n'.join(markdown(result)) + '\n', encoding='utf-8')
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(1, f'Benchmark 对比失败：{exc}\n')
    print(f'Benchmark comparison: {out / "comparison.md"}')


if __name__ == '__main__':
    main()
