"""Compare cached acoustic measurements and ratings for matched HumDial replies."""

import argparse
from collections import defaultdict
from math import log2
from pathlib import Path
from random import Random
from statistics import median, quantiles

from driver import ROOT
from export_replies import load
from run_judges import numeric, save_json_file


MODELS = ('doubao', 'qwen')


def median_available(values):
    values = [value for value in values if numeric(value)]
    return median(values) if values else None


def pitch_span(pitch):
    return 12 * log2(pitch['p90'] / pitch['p10']) if pitch and pitch['p10'] > 0 else None


def boundary_reset(boundary):
    before = boundary.get('left_edge', {}).get('f0_hz')
    after = boundary.get('right_edge', {}).get('f0_hz')
    return abs(12 * log2(after / before)) if before and after else None


def measures(acoustic, reply):
    turn = acoustic['turn']
    boundary = acoustic['boundaries']
    judges = reply['scores'].get('turn', {}).get('audio_naturalness')
    return {'llm_naturalness': judges[0] if judges else None,
            'utmos22': reply['utmos'].get('utmos'),
            'f0_span_semitones': pitch_span(turn['f0_hz']),
            'active_text_units_per_s': turn['orthographic_units_per_active_s'],
            'inside_sentence_pause_pct': median_available(100 * sentence['pause_ratio'] for sentence in acoustic['sentences']),
            'boundary_pause_s': median_available(b['estimated_pause_s'] for b in boundary),
            'boundary_abs_f0_reset_semitones': median_available(boundary_reset(b) for b in boundary)}


def interval(by_scene):
    scenes = list(by_scene.values())
    if len(scenes) < 2:
        return None
    rng = Random(1206)
    draws = [median(delta for group in rng.choices(scenes, k=len(scenes)) for delta in group) for _ in range(4000)]
    cutoffs = quantiles(draws, n=40, method='inclusive')
    return [cutoffs[0], cutoffs[-1]]


def summarize(pairs):
    summaries = {}
    for lang in sorted({pair['language'] for pair in pairs}):
        language_pairs = [pair for pair in pairs if pair['language'] == lang]
        metrics = {}
        for metric in language_pairs[0][MODELS[0]]:
            left, right, by_scene = [], [], defaultdict(list)
            for pair in language_pairs:
                first, second = (pair[model][metric] for model in MODELS)
                if numeric(first) and numeric(second):
                    left.append(first)
                    right.append(second)
                    by_scene[pair['scene']].append(second - first)
            differences = [value for values in by_scene.values() for value in values]
            if not differences:
                continue
            metrics[metric] = {'paired_turns': len(differences), 'scenes': len(by_scene),
                               'doubao_median': median(left), 'qwen_median': median(right),
                               'median_qwen_minus_doubao': median(differences),
                               'median_absolute_difference': median(map(abs, differences)),
                               'paired_difference_ci95': interval(by_scene),
                               'qwen_higher': sum(value > 1e-8 for value in differences),
                               'doubao_higher': sum(value < -1e-8 for value in differences),
                               'ties': sum(abs(value) <= 1e-8 for value in differences)}
        summaries[lang] = {'available_matched_turns': len(language_pairs), 'metrics': metrics}
    return summaries


def compare(root):
    results = load(root / 'detailed_turns/independent_v2/detailed_report.json')
    prepared = root / 'main_pipeline_grouped_v2'
    pairs = []
    for scene in results['sessions']:
        scene_id = scene['dialogue_id']
        measured = {model: {reply['reply_id']: reply for reply in
                            load(prepared / scene_id / model / 'acoustic_features.json')['replies']}
                    for model in MODELS}
        for turn in scene['turns']:
            turn_id = turn['turn_id']
            ref_id = f'reply_{turn_id:04d}'
            pairs.append({'scene': scene_id, 'language': scene['language'], 'turn': turn_id,
                          **{model: measures(measured[model][ref_id], turn['models'][model]) for model in MODELS}})
    return {'comparison': 'Matched recorded replies from the same scenario and turn, without audio edits',
            'interpretation': 'Only naturalness models estimate quality. Acoustic features describe delivery; higher does not imply better.',
            'uncertainty': 'Exploratory percentile intervals resampling complete scenes within each language.',
            'pairs': pairs, 'summary_by_language': summarize(pairs)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT / 'outputs/humdial_task3_20261203')
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    report = compare(args.root)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_json_file(args.output, report, overwrite=True)
    for language, group in report['summary_by_language'].items():
        print(language, group['available_matched_turns'], flush=True)
        for metric, row in group['metrics'].items():
            ci = row['paired_difference_ci95']
            print(f'{metric:<36} n={row["paired_turns"]:3} {row["doubao_median"]:.3f}/{row["qwen_median"]:.3f} '
                  f'diff={row["median_qwen_minus_doubao"]:+.3f} CI={ci} '
                  f'Q/D/tie={row["qwen_higher"]}/{row["doubao_higher"]}/{row["ties"]}', flush=True)


if __name__ == '__main__':
    main()
