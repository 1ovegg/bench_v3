"""Report interaction timing on the existing capture clock and endpoint baseline."""
import argparse
from collections import Counter
import hashlib
from pathlib import Path
from statistics import mean
import sys
import wave

from driver import speech_regions
from evaluation_common import load_evaluation_manifest, write_new_json
from export_replies import load


DEFAULT_PREVIOUS = Path(__file__).resolve().parents[2] / 'bench_1028'


def distribution(values):
    values = sorted(values)
    if not values:
        return dict.fromkeys(('mean_ms', 'p50_ms', 'p90_ms', 'p95_ms')) | {'count': 0}

    def percentile(fraction):
        index = fraction * (len(values) - 1)
        left = int(index)
        right = min(left + 1, len(values) - 1)
        return values[left] + (values[right] - values[left]) * (index - left)

    return {'count': len(values), 'mean_ms': mean(values), 'p50_ms': percentile(.5),
            'p90_ms': percentile(.9), 'p95_ms': percentile(.95)}


def intersections(regions, start, end):
    if end <= start:
        return []
    return [(max(a, start), min(b, end)) for a, b in regions if a < end and b > start]


def overlap_rows(rows, user_regions, model_regions):
    output = []
    for row in rows:
        spans = intersections(user_regions, row['start_s'], row['end_s'])
        overlap = sum(b - a for start, end in spans for a, b in intersections(model_regions, start, end))
        output.append({**row, 'virtual_overlap_s': overlap})
    return output


def activity(path, threshold):
    with wave.open(str(path), 'rb') as wav:
        if wav.getnchannels() != 1 or wav.getsampwidth() != 2:
            raise ValueError(f'会话活动检测需要单声道 PCM16 波形：{path}')
        return speech_regions(wav.readframes(wav.getnframes()), wav.getframerate(), threshold=threshold, merge_ms=0)


def reply_playback(replies, regions, observed_until, chunk_windows):
    output = []
    for reply in replies:
        start, end = reply.get('playback_start_s'), reply.get('playback_end_s')
        row = {'reply_id': reply['reply_id'], 'first_received_s': reply.get('first_received_s'),
               'playback_scheduled_start_s': start, 'playback_scheduled_end_s': end,
               'review_flags': reply['review_flags'], 'speech_start_s': None, 'speech_end_s': None,
               'speech_span_s': None, 'speech_activity_s': None, 'status': 'no_virtual_speech_observed'}
        if reply['review_flags']:
            row['status'] = 'reply_requires_review'
        elif reply['reply_id'] not in chunk_windows:
            row['status'] = 'missing_chunk_timeline'
        else:
            spans = [span for a, b in chunk_windows[reply['reply_id']]
                     for span in intersections(regions, a, min(b, observed_until))]
            if spans:
                row.update(status='virtual_acoustic_candidate', speech_start_s=spans[0][0], speech_end_s=spans[-1][1],
                           speech_span_s=spans[-1][1] - spans[0][0], speech_activity_s=sum(b - a for a, b in spans))
        output.append(row)
    return output


def assemble(manifest, summary, measured, user_regions, model_regions, chunk_windows):
    verified = overlap_rows(measured['turns'], user_regions, model_regions)
    estimated = overlap_rows(measured['estimates'], user_regions, model_regions)
    candidates = measured['receive']['turns']
    receive = {source: distribution([row['response_receive_latency_s'] * 1000 for row in candidates
                                     if row['endpoint_source'] == source and row['status'] == 'received'])
               for source in ('verified_annotation', 'client_audio_vad')}
    virtual = {source: distribution([row['response_latency_s'] * 1000 for row in rows
                                     if row['status'] == 'response_candidate'])
               for source, rows in (('verified_annotation', verified), ('client_audio_vad', estimated))}
    interruptions = [row for row in verified if row.get('kind') == 'interrupt']
    valid_interruptions = [row for row in interruptions if row['status'] in ('yield', 'no_yield')]
    yielded = sum(row['status'] == 'yield' for row in valid_interruptions)
    return {'episode': manifest['episode'], 'clock': measured['clock'], 'playback_mode': measured['playback_mode'],
            'timing_note': summary.get('timing_note'), 'definition': measured.get('definition'),
            'status': measured['status'], 'verified_events': verified, 'client_vad_estimates': estimated,
            'first_audio_receive': {'definition': measured['receive']['definition'], 'groups': receive, 'turns': candidates},
            'first_virtual_speech': {'definition': 'first_virtual_speech_start_minus_user_speech_end', 'groups': virtual},
            'interruptions': {'labeled_count': len(interruptions), 'assessable_overlap_count': len(valid_interruptions),
                              'yielded_within_2s': yielded, 'yield_rate': yielded / len(valid_interruptions) if valid_interruptions else None,
                              'status_counts': dict(Counter(row['status'] for row in interruptions)),
                              'yield_latency': distribution([row['yield_latency_s'] * 1000 for row in valid_interruptions])},
            'overlap_definition': 'intersection_of_unmerged_20ms_energy_activity_on_user_and_virtual_model_timelines',
            'replies': reply_playback(manifest['replies'], model_regions, summary['observed_until_s'], chunk_windows),
            'observed_until_s': summary['observed_until_s']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--diagnostic', action='store_true')
    parser.add_argument('--previous-bench', type=Path, default=DEFAULT_PREVIOUS)
    args = parser.parse_args()
    manifest_path = args.manifest.resolve()
    output = args.output.resolve() if args.output else manifest_path.with_name('timing.json')
    try:
        manifest = load_evaluation_manifest(manifest_path, args.diagnostic)
        summary_file = (manifest_path.parent / manifest['sources']['summary']).resolve()
        run = summary_file.parent
        summary = load(summary_file)
        source_root = args.previous_bench.resolve()
        source = source_root / 'bench1028' / 'metrics' / 'timing.py'
        if not source.is_file():
            raise FileNotFoundError(f'缺少既有时延模块：{source}。可用 --previous-bench 指定。')
        sys.path.insert(0, str(source_root))
        from bench1028.metrics.timing import evaluate_timing

        windows = {}
        for reply in manifest['replies']:
            metadata = (manifest_path.parent / reply['audio']).with_suffix('.json')
            if metadata.is_file():
                windows[reply['reply_id']] = sorted((chunk['playback_start_s'], chunk['playback_end_s'])
                                                     for chunk in load(metadata)['chunks'])
        threshold = load(run / 'config.json').get('vad_threshold_dbfs', -45)
        result = assemble(manifest, summary, evaluate_timing(run, summary), activity(run / 'user_timeline.wav', threshold),
                          activity(run / 'agent_timeline.wav', threshold), windows)
        write_new_json(output, {'metric': 'interaction_timing', 'diagnostic': args.diagnostic,
                                'baseline_sha256': hashlib.sha256(source.read_bytes()).hexdigest(), **result})
    except (OSError, ValueError, KeyError, ImportError, wave.Error) as exc:
        parser.exit(1, f'时延汇总失败：{exc}\n')
    print(f'Interaction timing: {output}')


if __name__ == '__main__':
    main()
