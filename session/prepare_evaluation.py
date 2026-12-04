"""Index existing session artifacts for offline benchmark evaluation."""
import argparse
import math
import os
from pathlib import Path
import wave

from export_replies import load
from evaluation_common import write_new_json


def audio_duration(path):
    with wave.open(str(path), 'rb') as audio:
        return audio.getnframes() / audio.getframerate(), audio.getframerate()


def read_asr_batch(batch_dir, reply_paths):
    rows = {}
    for row in load(batch_dir / 'index.json')['files']:
        audio = (batch_dir / row['audio']).resolve()
        if audio not in reply_paths:
            raise ValueError(f'ASR 批次包含不属于本次运行的音频：{audio}')
        if audio in rows:
            raise ValueError(f'ASR 批次重复记录同一回复：{audio.name}')
        rows[audio] = row
    return rows


def index_transcript(batch_dir, row, duration, rate, reference):
    transcript_dir = (batch_dir / row['output']).resolve()
    transcript_path = transcript_dir / 'transcript.json'
    if row['status'] == 'failed':
        return {'status': 'failed', 'error': reference(transcript_dir / 'error.json')}, [], []

    transcript = load(transcript_path)
    if transcript['timestamp_origin'] != 'reply_audio_start' or transcript['timestamp_unit'] != 'seconds':
        raise ValueError(f'不支持的 ASR 时间轴：{transcript_path}')
    if (batch_dir / transcript['audio']).resolve() != (batch_dir / row['audio']).resolve():
        raise ValueError(f'ASR 批次和转录中的音频来源不一致：{transcript_path}')
    # Older ASR reports measured duration after decoding the reply at 16 kHz.
    tolerance = 1 / 16000 + 1 / rate
    if not math.isclose(transcript['duration_s'], duration, rel_tol=0, abs_tol=tolerance):
        raise ValueError(f'ASR 转录时长与回复音频不一致：{transcript_path}')

    units = []
    ids = set()
    for source in transcript['units']:
        unit = dict(source)
        start, end = unit['start_s'], unit['end_s']
        if not 0 <= start < end <= duration + tolerance or start >= duration:
            raise ValueError(f'ASR 区间超出回复音频范围：{transcript_path} / {unit["id"]}')
        if unit['id'] in ids or (units and start < units[-1]['start_s']):
            raise ValueError(f'ASR 单元重复或时间顺序无效：{transcript_path} / {unit["id"]}')
        ids.add(unit['id'])
        unit['end_s'] = min(end, duration)
        if unit.get('audio'):
            unit['audio'] = reference(transcript_dir / unit['audio'])
        units.append(unit)

    boundaries = []
    for left, right in zip(units, units[1:]):
        left_end, right_start = left['end_s'], right['start_s']
        separation = right_start - left_end
        boundaries.append({
            'id': f'boundary_{len(boundaries) + 1:04d}',
            'left_unit_id': left['id'],
            'right_unit_id': right['id'],
            'left_end_s': left_end,
            'right_start_s': right_start,
            'alignment_gap_s': separation,
            'status': 'overlapping_alignment' if separation < 0 else 'candidate',
            'window_s': None if separation < 0 else [
                max(left['start_s'], left_end - 0.4), min(right['end_s'], right_start + 0.4),
            ],
        })
    asr = {'status': transcript['status'], 'text': transcript['text'], 'transcript': reference(transcript_path)}
    if transcript.get('alignment'):
        asr['alignment'] = transcript['alignment']
    return asr, units, boundaries


def prepare(run_dir, batch_dir, output):
    def reference(path):
        path = path.resolve(strict=True)
        try:
            return Path(os.path.relpath(path, output.parent)).as_posix()
        except ValueError:  # Windows paths on different drives
            return path.as_posix()

    summary = load(run_dir / 'summary.json')
    plan = load(run_dir / 'plan.json')
    config = load(run_dir / 'config.json')
    index_path = run_dir / 'replies' / 'index.json'
    if not index_path.is_file():
        raise ValueError('缺少 replies/index.json，请先对该运行执行 export_replies.py。')
    index = load(index_path)
    if index['run_status'] != summary['status'] or index['test_mode'] != summary['test_mode']:
        raise ValueError('回复索引与运行状态不一致，请重新导出回复。')
    metrics_path = run_dir / 'metrics.json'
    metrics = load(metrics_path)
    reply_paths = [(run_dir / row['audio']).resolve() for row in index['replies']]
    if len(set(reply_paths)) != len(reply_paths):
        raise ValueError('回复索引包含重复音频')
    asr_rows = read_asr_batch(batch_dir, set(reply_paths)) if batch_dir else {}

    replies = []
    for source, audio in zip(index['replies'], reply_paths):
        duration, rate = audio_duration(audio)
        reasons = []
        if source['grouping'] == 'unassigned_chunk':
            reasons.append('unassigned_chunk')
        if not source['audio_done_received']:
            reasons.append('missing_audio_done')
        if source['canceled']:
            reasons.append('canceled')
        if source['has_unobserved_audio']:
            reasons.append('has_unobserved_audio')
        if duration <= 0:
            reasons.append('empty_audio')

        asr, units, boundaries = {'status': 'not_available'}, [], []
        if audio in asr_rows:
            asr, units, boundaries = index_transcript(batch_dir, asr_rows[audio], duration, rate, reference)
        replies.append({**source, 'audio': reference(audio),
                        'observed_audio': reference(run_dir / source['observed_audio']),
                        'audio_duration_s': duration, 'review_flags': reasons,
                        'asr': asr, 'sentence_units': units, 'sentence_boundaries': boundaries})

    return {
        'schema_version': '1.0',
        'episode': {'id': run_dir.name, 'scenario_id': plan['name'], 'model': config.get('model'),
                    'voice': config.get('voice'), 'status': summary['status'],
                    'error': summary.get('error'), 'test_mode': summary['test_mode'],
                    'playback_mode': summary['playback_mode'],
                    **({'scenario_sha256': plan['scenario_sha256']} if 'scenario_sha256' in plan else {})},
        'sources': {'summary': reference(run_dir / 'summary.json'), 'plan': reference(run_dir / 'plan.json'),
                    'replies': reference(index_path),
                    'asr_batch': reference(batch_dir / 'index.json') if batch_dir else None},
        'interaction': {**metrics, 'status': 'acoustic_candidates' if metrics['events'] else 'no_labeled_events',
                        'metrics': reference(metrics_path),
                        'user_timeline': reference(run_dir / 'user_timeline.wav'),
                        'agent_timeline': reference(run_dir / 'agent_timeline.wav')},
        'user_clips': [{**{key: clip[key] for key in ('id', 'after', 'duration_s')},
                        'events': clip.get('events', []), 'audio': reference(Path(clip['path']))} for clip in plan['clips']],
        'replies': replies,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_dir', type=Path, help='已保存的运行目录')
    parser.add_argument('--asr-batch', type=Path, help='显式指定 ASR 批次目录')
    parser.add_argument('--output', type=Path, help='默认写入运行目录下 evaluation_input.json')
    args = parser.parse_args()
    run_dir = args.run_dir.resolve()
    batch_dir = args.asr_batch.resolve() if args.asr_batch else None
    output = args.output.resolve() if args.output else run_dir / 'evaluation_input.json'
    try:
        if output.exists():
            raise FileExistsError(f'输出已存在，请指定其他路径：{output}')
        result = prepare(run_dir, batch_dir, output)
        write_new_json(output, result)
    except (OSError, ValueError, KeyError, wave.Error) as exc:
        parser.exit(1, f'构建评测输入失败：{exc}\n')
    print(f'Evaluation input: {output} ({len(result["replies"])} replies)')


if __name__ == '__main__':
    main()
