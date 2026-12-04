"""Compare judge scores with independently reviewed human results."""
import argparse
from collections import Counter, defaultdict
from itertools import groupby
import json
from pathlib import Path
from statistics import correlation, mean

from evaluation_common import write_new_json
from export_replies import load
from prepare_judges import digest, keyed, relative_path
from run_judges import validate_result


SPLITS = ('train', 'dev', 'test')


def ranks(values):
    result = [0.0] * len(values)
    ordered = sorted(enumerate(values), key=lambda item: item[1])
    first = 1
    for _, group in groupby(ordered, key=lambda item: item[1]):
        tied = list(group)
        rank = first + (len(tied) - 1) / 2
        for index, _ in tied:
            result[index] = rank
        first += len(tied)
    return result


def score_agreement(pairs):
    n = len(pairs)
    report = {'count': n, 'spearman': None, 'quadratic_weighted_kappa': None,
              'icc_absolute_agreement_single': None}
    if n < 2:
        return report
    judge, gold = zip(*pairs)
    if len(set(judge)) > 1 and len(set(gold)) > 1:
        report['spearman'] = correlation(ranks(judge), ranks(gold))
    judge_counts, gold_counts = Counter(judge), Counter(gold)
    expected = sum((i - j) ** 2 * a * b for i, a in judge_counts.items() for j, b in gold_counts.items())
    if expected:
        report['quadratic_weighted_kappa'] = 1 - n * sum((a - b) ** 2 for a, b in pairs) / expected

    targets = [mean(pair) for pair in pairs]
    raters = (mean(judge), mean(gold))
    grand = mean(targets)
    ms_rows = 2 * sum((target - grand) ** 2 for target in targets) / (n - 1)
    ms_cols = n * sum((rater - grand) ** 2 for rater in raters)
    ms_error = sum((value - target - rater + grand) ** 2 for pair, target in zip(pairs, targets)
                   for value, rater in zip(pair, raters)) / (n - 1)
    denominator = ms_rows + ms_error + 2 * (ms_cols - ms_error) / n
    if denominator > 0:
        report['icc_absolute_agreement_single'] = (ms_rows - ms_error) / denominator
    return report


def class_agreement(pairs):
    if not pairs:
        return {'count': 0, 'accuracy': None, 'macro_f1': None, 'classes': []}
    classes = sorted({label for pair in pairs for label in pair})
    f1 = []
    for label in classes:
        both = sum(judge == gold == label for judge, gold in pairs)
        support = sum((judge == label) + (gold == label) for judge, gold in pairs)
        f1.append(2 * both / support)
    return {'count': len(pairs), 'accuracy': mean(judge == gold for judge, gold in pairs),
            'macro_f1': mean(f1), 'classes': classes}


def location_match(point, reference, threshold):
    if point['ref_id'] != reference['ref_id'] or not (set(point['metrics']) & set(reference['metrics'])):
        return False
    if 'quote' in point and 'quote' in reference:
        return point['quote'] == reference['quote']
    if 'start_s' not in point or 'start_s' not in reference:
        return False
    intersection = min(point['end_s'], reference['end_s']) - max(point['start_s'], reference['start_s'])
    union = max(point['end_s'], reference['end_s']) - min(point['start_s'], reference['start_s'])
    return intersection > 0 and intersection / union >= threshold


def validated_mapping(mapping, jobs):
    if not isinstance(mapping, dict) or set(mapping) - jobs.keys():
        raise ValueError('人工标注中出现未知任务 ID')
    result = {}
    for task_id, payload in mapping.items():
        if jobs[task_id]['status'] != 'ready':
            raise ValueError(f'人工标注引用了证据尚未就绪的任务：{task_id}')
        result[task_id] = validate_result(jobs[task_id], payload)
    return result


def compare_case(package_path, result_path, human_path, imported_model, threshold):
    package, judge, human = (load(path) for path in (package_path, result_path, human_path))
    fingerprint = digest(package_path)
    if (package['rubric_version'] != '1.0' or human['schema_version'] != '1.0' or
            human['input_sha256'] != fingerprint or judge['input_sha256'] != fingerprint):
        raise ValueError(f'评审、标注与任务包的版本或来源不一致：{package_path}')
    annotators = keyed(human['annotators'], 'id')
    if len(annotators) < 2 or any(not isinstance(i, str) or not i.strip() for i in annotators):
        raise ValueError('每批至少登记两个独立的人工标注者 ID')
    split = human.get('split')
    if split is not None and split not in SPLITS:
        raise ValueError('split 须为 train、dev、test 或 null')
    jobs = keyed(package['jobs'], 'task_id')
    ratings = [validated_mapping(row['results'], jobs) for row in annotators.values()]
    adjudicated = validated_mapping(human.get('adjudicated', {}), jobs)
    model_rows = keyed(judge['results'], 'task_id')
    if model_rows.keys() - jobs.keys():
        raise ValueError('评审结果含有未知任务')
    score_pairs, class_pairs, locations, coverage, reviewed = [], [], [], Counter(), []
    for task_id, job in jobs.items():
        if job['status'] != 'ready':
            continue
        coverage['ready'] += 1
        independent = [row[task_id] for row in ratings if task_id in row and row[task_id]['status'] == 'scored']
        if len(independent) < 2:
            continue
        coverage['two_independent_ratings'] += 1
        gold = adjudicated.get(task_id)
        if gold and gold['status'] != 'scored':
            coverage['adjudicated_insufficient'] += 1
            continue
        if gold:
            coverage['adjudicated_scored'] += 1
            reviewed.append((job, gold, len(independent)))
        model = model_rows.get(task_id)
        if model is None or model['status'] != 'scored':
            continue
        checked = validate_result(job, model)
        coverage['paired_tasks'] += 1
        name = (model.get('reported_model') or model.get('model')) if judge['mode'] == 'live' else imported_model
        evaluator = name or 'unidentified_' + judge['mode']
        group = (split or 'unspecified', evaluator, job['task'])
        version = judge.get('prosody_evidence_version', 'legacy') if job['task'] == 'prosody' else ''
        for metric, value in checked['scores'].items():
            votes = {label['scores'][metric] for label in independent}
            target = gold['scores'][metric] if gold else next(iter(votes)) if len(votes) == 1 else None
            if target is not None:
                score_pairs.append(((*group, metric, version), (value, target)))
            else:
                coverage['unresolved_score_pairs'] += 1
        if job['task'] == 'emotion_turn':
            classes = {label['observations']['heard_emotion'] for label in independent}
            expected = gold['observations']['heard_emotion'] if gold else next(iter(classes)) if len(classes) == 1 else None
            if expected is not None:
                class_pairs.append((group, (checked['observations']['heard_emotion'], expected)))
        if gold:
            locations.extend(((*group, version), any(location_match(point, ref, threshold) for ref in gold['evidence']))
                             for point in checked['evidence'])
    return {'package_path': package_path, 'fingerprint': fingerprint, 'episode': package['episode'],
            'diagnostic': package['diagnostic'], 'split': split, 'coverage': dict(coverage),
            'score_pairs': score_pairs, 'class_pairs': class_pairs, 'locations': locations, 'reviewed': reviewed}


def group_results(cases, field, summarize):
    groups = defaultdict(list)
    for case in cases:
        for group, pair in case[field]:
            groups[group].append(pair)
    labels = ('split', 'evaluator', 'task')
    if field == 'score_pairs':
        labels += ('metric',)
    if field in ('score_pairs', 'locations'):
        labels += ('prosody_evidence_version',)
    return [{**{key: value for key, value in zip(labels, group) if value}, **summarize(values)}
            for group, values in sorted(groups.items())]


def check_scene_splits(cases):
    groups = {}
    for case in cases:
        split = case['split']
        scenario = case['episode']['scenario_id']
        if split and groups.setdefault(scenario, split) != split:
            raise ValueError(f'同一场景跨越数据划分：{scenario}')


def reviewed_rows(cases, output):
    check_scene_splits(cases)
    audio_splits, audio_hashes, rows = {}, {}, []
    for case in cases:
        episode, split = case['episode'], case['split']
        if not case['reviewed']:
            continue
        if case['diagnostic'] or not split:
            raise ValueError('导出人工复核样本时需要完整 Episode 和明确的 train、dev 或 test 划分')
        group = episode['scenario_id']
        for job, gold, raters in case['reviewed']:
            audio = []
            for ref in job['audio']:
                path = (case['package_path'].parent / ref['file']).resolve(strict=True)
                if path not in audio_hashes:
                    audio_hashes[path] = digest(path)
                checksum = audio_hashes[path]
                if audio_splits.setdefault(checksum, split) != split:
                    raise ValueError(f'同源音频跨越数据划分：{path}')
                audio.append({**ref, 'file': relative_path(path, output.parent), 'source_sha256': checksum})
            rows.append({'episode_id': episode['id'], 'scenario_id': group, 'split': split,
                         'task_id': job['task_id'], 'task': job['task'], 'rubric': job['rubric'], 'context': job['context'],
                         'audio': audio, 'input_sha256': case['fingerprint'], 'independent_raters': raters, 'human_result': gold})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--template', type=Path, help='从 judge_inputs.json 生成双人标注模板')
    group.add_argument('--case', action='append', nargs=3, type=Path, metavar=('INPUTS', 'JUDGE_REPORT', 'HUMAN_RESULTS'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--reviewed-examples', type=Path, help='导出已复核样本为 JSONL')
    parser.add_argument('--imported-model', help='离线导入结果中的已知评价器名称')
    parser.add_argument('--iou-threshold', type=float, default=0.5)
    args = parser.parse_args()
    if not 0 < args.iou_threshold <= 1:
        parser.error('--iou-threshold 需要在 (0, 1]')
    if args.template and args.reviewed_examples:
        parser.error('--reviewed-examples 仅用于人工校准')
    if args.reviewed_examples and args.reviewed_examples.resolve() == args.output.resolve():
        parser.error('一致性报告和复核样本需要不同的输出文件')
    try:
        if args.output.exists() or (args.reviewed_examples and args.reviewed_examples.exists()):
            raise FileExistsError('输出文件已存在，请指定新路径')
        if args.template:
            package = load(args.template)
            write_new_json(args.output, {'schema_version': '1.0', 'input_sha256': digest(args.template), 'split': None,
                                         'annotators': [{'id': label, 'results': {}} for label in ('annotator_1', 'annotator_2')],
                                         'adjudicated': {}, 'ready_task_ids': [job['task_id'] for job in package['jobs']
                                                                              if job['status'] == 'ready']})
        else:
            cases = [compare_case(*paths, args.imported_model, args.iou_threshold) for paths in args.case]
            if len({case['fingerprint'] for case in cases}) != len(cases):
                raise ValueError('同一任务包不可重复纳入同一份校准报告')
            check_scene_splits(cases)
            examples = reviewed_rows(cases, args.reviewed_examples.resolve()) if args.reviewed_examples else []
            if args.reviewed_examples:
                with args.reviewed_examples.open('x', encoding='utf-8') as stream:
                    for row in examples:
                        stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
            report = {'schema_version': '1.0', 'icc': 'two_way_mixed_absolute_agreement_single_ICC(A,1)',
                      'location_iou_threshold': args.iou_threshold,
                      'cases': [{key: case[key] for key in ('episode', 'split', 'diagnostic', 'coverage', 'fingerprint')} for case in cases],
                      'score_agreement': group_results(cases, 'score_pairs', score_agreement),
                      'emotion_class_agreement': group_results(cases, 'class_pairs', class_agreement),
                      'location_agreement': group_results(cases, 'locations', lambda rows: {'count': len(rows), 'matched_rate': mean(rows)}),
                      'reviewed_example_count': len(examples)}
            write_new_json(args.output, report)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(1, f'人工校准执行失败：{exc}\n')
    print(f'Human review: {args.output}')


if __name__ == '__main__':
    main()
