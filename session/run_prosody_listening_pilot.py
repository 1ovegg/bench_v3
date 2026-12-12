"""Prepare two offline blind reviews and summarize real listener exports."""

import argparse
import base64
from collections import Counter
from itertools import combinations
import json
from pathlib import Path
from random import Random

from driver import ROOT
from export_replies import load
from run_judges import numeric, save_json_file
from run_reply_checklist_pilot import insert_silence, wav_duration


STUDY = 'prosody_listening_20261206_v1'
REVIEWERS = ('A', 'B')
ISSUES = {'none', 'pause', 'pace', 'ending', 'stress', 'mechanical', 'other', 'uncertain'}
SAMPLES = ROOT / 'outputs/reply_checklist_pilot_20261205/samples.json'
BATCH = ROOT / 'outputs/humdial_task3_20261203/main_pipeline_grouped_v2'


def reply_wav(scene, model, reply_id):
    path = BATCH / scene / model
    jobs = load(path / 'judge_inputs.json')['jobs']
    audio = next(row['audio'][0] for row in jobs if row['task'] == 'audio_quality_turn' and row['target'] == reply_id)
    return (path / audio['file']).resolve(strict=True)


def prepare(output):
    output.mkdir(parents=True, exist_ok=True)
    samples = load(SAMPLES)
    paths = {name: Path(row['wav']) for name, row in samples.items() if name.startswith('sample_')}
    pairs = []
    for edited in ('sample_01', 'sample_03', 'sample_05'):
        sample = samples[edited]
        _, label, start, end = sample['target']
        pairs.append({'kind': 'known_edit', 'clips': [sample['control'], edited],
                      'issue': {'pausing': 'pause', 'rhythm': 'pace'}[label], 'span': [start, end]})
    subtle = output / 'source_mild_pause.wav'
    start, inserted = insert_silence(paths['sample_02'], subtle, samples['sample_05']['target'][2], .28)
    paths['mild_pause'] = subtle
    pairs.append({'kind': 'subtle_edit', 'clips': ['sample_02', 'mild_pause'], 'issue': 'pause',
                  'span': [start, start + inserted]})
    for lang, scene, reply_id in (('zh', 'task1_4_zh_0008_0003', 'reply_0002'),
                                  ('en', 'task1_4_en_0008_0003', 'reply_0001')):
        clips = [f'{lang}_{model}' for model in ('doubao', 'qwen')]
        for key, model in zip(clips, ('doubao', 'qwen'), strict=True):
            paths[key] = reply_wav(scene, model, reply_id)
        pairs.append({'kind': 'naturally_different', 'clips': clips, 'language': lang})
    for key in ('sample_04', 'en_doubao'):
        alias = f'{key}_repeat'
        paths[alias] = paths[key]
        pairs.append({'kind': 'identical', 'clips': [key, alias]})

    rng = Random(1206)
    names = list(paths)
    rng.shuffle(names)
    aliases = {name: f'C{number:02d}' for number, name in enumerate(names, 1)}
    rng.shuffle(pairs)
    manifest = {'study': STUDY,
                'pairs': {f'P{number:02d}': {**row, 'clips': [aliases[name] for name in row['clips']]}
                          for number, row in enumerate(pairs, 1)},
                'clips': {aliases[name]: {'source': str(path), 'duration': wav_duration(path)} for name, path in paths.items()},
                'presentations': {}}
    audio = {key: {'duration': item['duration'], 'src': ('data:audio/wav;base64,' + base64.b64encode(
              Path(item['source']).read_bytes()).decode('ascii'))} for key, item in manifest['clips'].items()}
    template = (ROOT / 'prosody_listening_form.html').read_text(encoding='utf-8')
    first_order = {key: rng.randrange(2) for key in manifest['pairs']}
    for reviewer, single_first in zip(REVIEWERS, (True, False), strict=True):
        singles = [{'id': key, 'kind': 'single', 'clip': key} for key in manifest['clips']]
        comparisons = []
        for key, pair in manifest['pairs'].items():
            direction = first_order[key] if single_first else 1 - first_order[key]
            left, right = pair['clips'][direction], pair['clips'][1 - direction]
            comparisons.append({'id': key, 'kind': 'pair', 'a': left, 'b': right})
        rng.shuffle(singles)
        rng.shuffle(comparisons)
        items = singles + comparisons if single_first else comparisons + singles
        manifest['presentations'][reviewer] = items
        packet = {'study': STUDY, 'reviewer': reviewer, 'items': items, 'audio': audio}
        body = json.dumps(packet, ensure_ascii=False, separators=(',', ':')).replace('<', '\\u003c')
        (output / f'listener_{reviewer}.html').write_text(template.replace('__BLIND_DATA__', body), encoding='utf-8')
    save_json_file(output / 'organizer_key.json', manifest, overwrite=True)
    print(f'{len(paths)} single items, {len(pairs)} pair items per reviewer', flush=True)


def validate_export(review, manifest):
    reviewer = review['reviewer']
    presentations = {item['id']: item for item in manifest['presentations'][reviewer]}
    if review['study'] != manifest['study'] or review['answers'].keys() != presentations.keys():
        raise ValueError('提交的评审编号不符，或有题目未完成')
    decisions = {}
    for key, item in presentations.items():
        answer = review['answers'][key]
        choice = answer['decision']
        if not isinstance(answer['reason'], str) or not answer['reason'].strip():
            raise ValueError(f'{key} 缺理由')
        if item['kind'] == 'pair':
            if choice not in ('A', 'B', 'tie', 'uncertain'):
                raise ValueError(f'{key} 的 A/B 选择无效')
            decisions[key] = item[choice.lower()] if choice in ('A', 'B') else choice
        else:
            if choice not in ('1', '2', '3', '4', '5', 'uncertain') or answer['issue'] not in ISSUES:
                raise ValueError(f'{key} 的分数或问题类型无效')
            time = answer['time']
            if (answer['issue'] not in ('none', 'uncertain') or time is not None) and (
                    not numeric(time) or not 0 <= time <= manifest['clips'][key]['duration']):
                raise ValueError(f'{key} 的定位超出录音')
    return decisions


def summarize(output, files):
    manifest = load(output / 'organizer_key.json')
    results = {}
    for path in files:
        review = load(path)
        decisions = validate_export(review, manifest)
        reviewer = review['reviewer']
        if reviewer in results:
            raise ValueError(f'重复提交评审 {reviewer}')
        answers = review['answers']
        rows = {}
        for key, pair in manifest['pairs'].items():
            first, second = pair['clips']
            a, b = answers[first], answers[second]
            single = 'uncertain'
            if 'uncertain' not in (a['decision'], b['decision']):
                left, right = int(a['decision']), int(b['decision'])
                single = first if left > right else second if right > left else 'tie'
            row = {'kind': pair['kind'], 'single_scores': [a['decision'], b['decision']],
                   'single_preferred': single, 'pair_preferred': decisions[key]}
            if 'span' in pair:
                start, end = pair['span']
                time = b['time']
                row['single_localized_edit'] = (b['issue'] == pair['issue'] and time is not None
                                                and start - .15 <= time <= end + .15)
                row['single_original_flagged_same_issue'] = a['issue'] == pair['issue']
                row['single_prefers_original'] = single == first
                row['pair_prefers_original'] = decisions[key] == first
            if pair['kind'] == 'identical':
                row['single_tie'] = single == 'tie'
                row['pair_tie'] = decisions[key] == 'tie'
            rows[key] = row
        both_top = {}
        for row in rows.values():
            if row['single_scores'] == ['5', '5']:
                decision = row['pair_preferred']
                outcome = decision if decision in ('tie', 'uncertain') else 'preference'
                both_top.setdefault(row['kind'], Counter())[outcome] += 1
        results[reviewer] = {'pairs': rows, 'single_score_counts': dict(Counter(
            answer['decision'] for key, answer in answers.items() if key in manifest['clips'])),
            'both_five_pair_decisions': both_top}
    agreement = []
    for left, right in combinations(results, 2):
        bilateral = {}
        for method in ('single_preferred', 'pair_preferred'):
            valid = [(left_row[method], right_row[method]) for left_row, right_row in zip(
                results[left]['pairs'].values(), results[right]['pairs'].values(), strict=True)
                     if 'uncertain' not in (left_row[method], right_row[method])]
            bilateral[method] = {'agree': sum(a == b for a, b in valid), 'eligible': len(valid)}
        agreement.append({'reviewers': [left, right], **bilateral})
    report = {'study': manifest['study'], 'reviewers': results, 'inter_reviewer': agreement}
    save_json_file(output / 'human_review_results.json', report, overwrite=True)
    print(f'{len(results)} reviewer exports summarized', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('prepare', 'summarize'))
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('reviews', nargs='*', type=Path)
    args = parser.parse_intermixed_args()
    if args.stage == 'prepare':
        prepare(args.output.resolve())
    elif not args.reviews:
        parser.error('summarize 至少需要一份评审 JSON')
    else:
        summarize(args.output.resolve(), args.reviews)


if __name__ == '__main__':
    main()
