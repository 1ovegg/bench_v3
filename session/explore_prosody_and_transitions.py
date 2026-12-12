"""Run offline HumDial diagnostics and controlled-edit checks without a judge API."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from statistics import median, quantiles
import wave

from driver import ROOT, speech_regions
from export_replies import load
from extract_acoustics import ACTIVITY_DBFS, intersect, span_duration
from run_judges import save_json_file


PAUSE_LIMITS = (.50, .70, .90)
PACE_LIMITS = (1.4, 1.6, 1.8)
WINDOW_S, STEP_S, ACTIVE_FRACTION = .5, .25, .75


def activity(wav):
    with wave.open(str(wav), 'rb') as reader:
        if reader.getsampwidth() != 2 or reader.getnchannels() != 1:
            raise ValueError(f'需要单声道 PCM16 WAV：{wav}')
        rate, frames = reader.getframerate(), reader.getnframes()
        return speech_regions(reader.readframes(frames), rate, threshold=ACTIVITY_DBFS, merge_ms=0), frames / rate


def quiet_spans(active, start, end):
    regions = intersect(active, start, end)
    return [(left[1], right[0]) for left, right in zip(regions, regions[1:]) if right[0] > left[1]]


def longest(spans):
    return max(spans, key=lambda span: span[1] - span[0], default=None)


def duration(span):
    return span[1] - span[0] if span else 0.0


def exceeds(value, limit):
    return value >= limit - 1e-9


def pace_probe(active, units, start, end, window_s=WINDOW_S):
    """Compare the fastest sufficiently active window with the median window."""
    mids = [(first + last) / 2 for first, last, _ in units if last > first]
    if not mids or end - start < window_s:
        return None
    windows = []
    for index in range(int((end - start - window_s + 1e-9) / STEP_S) + 1):
        left = start + index * STEP_S
        right = left + window_s
        if not exceeds(span_duration(intersect(active, left, right)), window_s * ACTIVE_FRACTION):
            continue
        count = sum(left <= mid < right for mid in mids)
        if count:
            windows.append({'span': [left, right], 'rate': count / window_s})
    if len(windows) < 4:
        return None
    baseline = median(window['rate'] for window in windows)
    peak = max(windows, key=lambda row: row['rate'])
    return {'peak': peak, 'median_rate': baseline, 'ratio': peak['rate'] / baseline, 'eligible_windows': len(windows)}


def controls(pilot, prosody_inputs):
    samples = load(pilot / 'samples.json')
    cues = load(prosody_inputs)['jobs']
    measurements = {}
    for key, sample in samples.items():
        active, clip_duration = activity(Path(sample['wav']))
        quiet = quiet_spans(active, 0, clip_duration)
        boundary = sample['evidence'].get('boundary')
        row = {'edit': sample['edit'], 'language': sample['language'], 'control': sample.get('control'),
               'target': sample.get('target')}
        if boundary:
            center = (boundary['left_end_s'] + boundary['right_start_s']) / 2
            row['boundary_pause'] = longest(span for span in quiet if span[0] <= center <= span[1])
            row['alignment_gap_s'] = boundary['right_start_s'] - boundary['left_end_s']
        else:
            acoustic = cues[key]['context']['acoustic_features']
            units = [[item['start_s'], item['end_s'], item['text']] for item in acoustic['syllables']]
            row['max_internal_pause'] = longest(quiet)
            row['pace'] = pace_probe(active, units, 0, clip_duration)
            row['pace_1s'] = pace_probe(active, units, 0, clip_duration, window_s=1.0)
        measurements[key] = row

    runs = []
    for key, row in measurements.items():
        if not row['target']:
            continue
        metric, label, start, end = row['target']
        if label == 'rhythm':
            field, thresholds = 'pace', PACE_LIMITS
            value = row[field]['ratio'] if row[field] else None
            base = measurements[row['control']][field]
            baseline = base['ratio'] if base else None
            span = row[field]['peak']['span'] if row[field] else None
        else:
            field = 'boundary_pause' if metric == 'transition' else 'max_internal_pause'
            thresholds = PAUSE_LIMITS
            span = row[field]
            value, baseline = duration(span), duration(measurements[row['control']][field])
        overlap = duration((max(span[0], start), min(span[1], end))) if span else 0.0
        for limit in thresholds:
            runs.append({'sample': key, 'control': row['control'], 'measurement': field, 'threshold': limit,
                         'localized_edit': bool(overlap > 0 and value is not None and exceeds(value, limit)),
                         'control_flagged': baseline is not None and exceeds(baseline, limit)})
    return {'measurements': measurements, 'threshold_sweep': runs}


def distribution(values):
    if not values:
        return None
    return {'count': len(values), 'median': median(values),
            'p90': quantiles(values, n=10, method='inclusive')[8] if len(values) > 1 else values[0]}


def corpus(root):
    counts, pauses, disagreements = Counter(), defaultdict(list), defaultdict(list)
    pause_flags, pace_flags = Counter(), Counter()
    for path in sorted(root.glob('*/*/judge_inputs.json')):
        package = load(path)
        language = package['language']
        for job in package['jobs']:
            if job['task'] != 'audio_quality_turn' or not job['audio']:
                continue
            counts[language, 'replies'] += 1
            active, _ = activity(path.parent / job['audio'][0]['file'])
            for sentence in job['context']['sentence_cues']:
                start, end = sentence['start_s'], sentence['end_s']
                counts[language, 'sentences'] += 1
                spans = quiet_spans(active, start, end)
                gap = duration(longest(spans))
                for limit in PAUSE_LIMITS:
                    pause_flags[language, 'within_sentence', limit] += exceeds(gap, limit)
                for size in (WINDOW_S, 1.0):
                    pace = pace_probe(active, sentence['aligned_units'], start, end, window_s=size)
                    if pace:
                        counts[language, f'pace_{size}s_eligible'] += 1
                        for limit in PACE_LIMITS:
                            pace_flags[language, size, limit] += exceeds(pace['ratio'], limit)
            for boundary in job['context']['boundary_cues']:
                counts[language, 'boundaries'] += 1
                estimate = boundary.get('estimated_pause_s')
                if estimate is None:
                    counts[language, 'pause_unconfirmed'] += 1
                    continue
                counts[language, 'pause_estimated'] += 1
                pauses[language].append(estimate)
                disagreements[language].append(abs(estimate - boundary['alignment_gap_s']))
                for limit in PAUSE_LIMITS:
                    pause_flags[language, 'boundary', limit] += exceeds(estimate, limit)
    if not counts:
        raise ValueError(f'找不到评测清单：{root}')
    return {lang: {'coverage': {key: count for (language, key), count in sorted(counts.items()) if language == lang},
                   'pause_estimate_s': distribution(pauses[lang]),
                   'abs_alignment_gap_difference_s': distribution(disagreements[lang]),
                   'pause_sweep': {kind: {str(limit): pause_flags[lang, kind, limit] for limit in PAUSE_LIMITS}
                                   for kind in ('within_sentence', 'boundary')},
                   'pace_sweep': {str(size): {str(limit): pace_flags[lang, size, limit] for limit in PACE_LIMITS}
                                  for size in (WINDOW_S, 1.0)}}
            for lang in sorted({language for language, _ in counts})}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    outputs = ROOT / 'outputs'
    pilot = outputs / 'reply_checklist_pilot_20261205'
    batch = outputs / 'humdial_task3_20261203' / 'main_pipeline_grouped_v2'
    comparison = load(pilot / 'comparison_audit.json')
    current = load(batch / 'task1_5_zh_0010_0005/doubao/audio_quality_pilot/comparison.json')
    report = {'settings': {'energy_threshold_dbfs': ACTIVITY_DBFS, 'pace_windows_s': [WINDOW_S, 1.0],
                           'pace_step_s': STEP_S, 'min_window_active_fraction': ACTIVE_FRACTION},
              'controlled_edit_experiment': controls(pilot, outputs / 'prosody_rubric_anchor_20261202/inputs.json'),
              'corpus_audit': corpus(batch),
              'archived_llm_results': {'earlier_controlled_trial_located': comparison['raw_issue_localization_counts'],
                                       'earlier_controlled_trial_cases': len(comparison['controlled_edits']),
                                       'current_natural_replies': [{'reply_id': row['reply_id'],
                                                                    'scores': row['v2'],
                                                                    'checks': row['v2_prosody']['checks']}
                                                                   for row in current['matched_replies']]}}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_json_file(args.output, report, overwrite=True)
    print(json.dumps(report['corpus_audit'], ensure_ascii=False, indent=2))
    for row in report['controlled_edit_experiment']['threshold_sweep']:
        print(row)


if __name__ == '__main__':
    main()
