"""Import externally aligned or human-reviewed sentence and syllable boundaries."""
import argparse
import math
from pathlib import Path
import sys
import wave

from evaluation_common import write_new_json
from export_replies import load
from prepare_evaluation import read_asr_batch
from prepare_judges import digest, keyed


METHODS = ('forced_alignment', 'human_reviewed')


def checked_intervals(items, lower, upper, allow_outside_sample_s=0):
    out = []
    last = lower
    for item in items:
        start, end, text = item['start_s'], item['end_s'], item['text']
        if (type(start) not in (float, int) or type(end) not in (float, int) or
                not math.isfinite(start) or not math.isfinite(end) or
                not lower <= start < end <= upper + allow_outside_sample_s or start < last or
                not isinstance(text, str) or not text.strip()):
            raise ValueError('对齐区间须按时间排列、非重叠、有文字标签且位于所属音频或句子内')
        end = min(end, upper)
        if start >= end:
            raise ValueError('对齐区间没有有效时长')
        out.append({'start_s': start, 'end_s': end, 'text': text.strip()})
        last = end
    return out


def read_textgrid(path, sentence_tier, syllable_tier, duration, tolerance):
    packages = Path(__file__).resolve().parent / '_eval_deps'
    if packages.is_dir() and str(packages) not in sys.path:
        sys.path.append(str(packages))
    import parselmouth
    from parselmouth.praat import call

    try:
        grid = parselmouth.read(str(path))
        start, end = call(grid, 'Get start time'), call(grid, 'Get end time')
        if abs(start) > tolerance or abs(end - duration) > tolerance:
            raise ValueError(f'TextGrid 范围与原始回复 WAV 不一致：{path}')
        names = [call(grid, 'Get tier name', i) for i in range(1, call(grid, 'Get number of tiers') + 1)]

        def tier(name):
            if names.count(name) != 1:
                raise ValueError(f'TextGrid 中未找到唯一的区间层 {name}：{path}')
            index = names.index(name) + 1
            intervals = []
            for i in range(1, call(grid, 'Get number of intervals', index) + 1):
                text = call(grid, 'Get label of interval', index, i)
                if text.strip():
                    intervals.append({'text': text, 'start_s': call(grid, 'Get start time of interval', index, i),
                                      'end_s': call(grid, 'Get end time of interval', index, i)})
            return intervals

        sentences = tier(sentence_tier)
        if syllable_tier:
            syllables = tier(syllable_tier)
            assigned = 0
            for sentence in sentences:
                contained = [s for s in syllables if sentence['start_s'] <= s['start_s'] < s['end_s'] <= sentence['end_s']]
                sentence['syllables'] = contained
                assigned += len(contained)
            if assigned != len(syllables):
                raise ValueError(f'有音节跨越句界或落在句子外：{path}')
        return sentences
    except parselmouth.PraatError as exc:
        raise ValueError(f'TextGrid 无法读取为指定区间层：{path} / {exc}') from exc


def read_reply(entry, path, alignment_file):
    with wave.open(str(path), 'rb') as audio:
        frames, rate = audio.getnframes(), audio.getframerate()
    duration = frames / rate
    if entry['audio_sha256'] != digest(path):
        raise ValueError(f'对齐记录中的音频哈希与原回复不符：{path}')
    method, aligner = entry['method'], entry.get('aligner')
    if method not in METHODS or not isinstance(aligner, str) or not aligner.strip():
        raise ValueError('对齐记录需要已支持的 method 和明确的 aligner')
    source = entry.get('textgrid')
    if bool(source) == ('sentences' in entry):
        raise ValueError('每条对齐记录须指定 textgrid 或 sentences 其中之一')
    extra = {'method': method, 'aligner': aligner.strip(), 'audio_sha256': entry['audio_sha256']}
    if source:
        grid = (alignment_file.parent / source).resolve(strict=True)
        sentences = read_textgrid(grid, entry.get('sentence_tier', 'sentences'), entry.get('syllable_tier'), duration, 1 / rate)
        extra['textgrid_sha256'] = digest(grid)
    else:
        sentences = entry['sentences']
    units = checked_intervals(sentences, 0, duration, 1 / rate)
    if not units:
        raise ValueError(f'对齐记录未提供任何句子：{path}')
    for number, (raw, unit) in enumerate(zip(sentences, units), 1):
        start, end = unit['start_s'], unit['end_s']
        if round(start * rate) >= round(end * rate):
            raise ValueError(f'对齐区间短于一个音频帧：{path}')
        unit.update(id=f'sentence_{number:04d}', boundary_method=method)
        if raw.get('syllables'):
            unit['syllables'] = checked_intervals(raw['syllables'], start, end)
    return {'audio': str(path), 'timestamp_origin': 'reply_audio_start', 'timestamp_unit': 'seconds',
            'status': 'timestamped', 'duration_s': duration, 'units': units, 'alignment': extra,
            'text': ' '.join(unit['text'] for unit in units), 'words': [], 'segments': []}


def store_reply(transcript, output):
    output.mkdir()
    with wave.open(transcript['audio'], 'rb') as original:
        rate = original.getframerate()
        for unit in transcript['units']:
            first, end = (round(unit[key] * rate) for key in ('start_s', 'end_s'))
            original.setpos(first)
            frames = original.readframes(end - first)
            if len(frames) != (end - first) * original.getsampwidth() * original.getnchannels():
                raise ValueError('原回复 WAV 不完整')
            unit['audio'] = unit['id'] + '.wav'
            with wave.open(str(output / unit['audio']), 'wb') as clipped:
                clipped.setparams(original.getparams())
                clipped.writeframes(frames)
    write_new_json(output / 'transcript.json', transcript)


def import_batch(run, alignment_file, output, base=None):
    spec = load(alignment_file)
    if spec['schema_version'] != '1.0' or spec['episode_id'] != run.name:
        raise ValueError('对齐清单的版本或 Episode ID 与当前运行不匹配')
    reply_index = load(run / 'replies' / 'index.json')
    replies = {key: (run / row['audio']).resolve() for key, row in keyed(reply_index['replies'], 'reply_id').items()}
    entries = keyed(spec['replies'], 'reply_id')
    if not entries or entries.keys() - replies.keys():
        raise ValueError('对齐清单缺少有效回复或包含未知回复 ID')
    fallback = read_asr_batch(base, set(replies.values())) if base else {}
    # Validate every alignment before writing the derived transcription batch.
    aligned = {reply_id: read_reply(entry, replies[reply_id], alignment_file) for reply_id, entry in entries.items()}
    if base:
        endpoint = load(base / 'index.json').get('endpoint')
    else:
        endpoint = None
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    for number, (reply_id, audio_path) in enumerate(replies.items(), 1):
        transcript = aligned.get(reply_id)
        if transcript:
            target = output / f'{number:04d}_{audio_path.stem}'
            store_reply(transcript, target)
            rows.append({'audio': str(audio_path), 'output': str(target), 'status': transcript['status'],
                         'unit_count': len(transcript['units']), 'alignment': transcript['alignment']})
        elif audio_path in fallback:
            row = fallback[audio_path]
            rows.append({**row, 'audio': str(audio_path), 'output': str((base / row['output']).resolve())})
    methods = sorted({(row['alignment']['method'], row['alignment']['aligner']) for row in rows if row.get('alignment')})
    index = {'endpoint': endpoint, 'files': rows, 'alignment_source_sha256': digest(alignment_file),
             'alignment_protocol': [{'method': method, 'aligner': aligner} for method, aligner in methods]}
    write_new_json(output / 'index.json', index)
    return index


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('--alignment', type=Path, required=True)
    parser.add_argument('--asr-batch', type=Path)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    output = args.output_dir.resolve()
    try:
        index = import_batch(args.run.resolve(), args.alignment.resolve(), output,
                             args.asr_batch.resolve() if args.asr_batch else None)
    except (ImportError, OSError, KeyError, TypeError, ValueError, wave.Error) as exc:
        parser.exit(1, f'对齐导入失败：{exc}\n')
    print(f'Alignment batch: {output} ({len(index["files"])} replies)')


if __name__ == '__main__':
    main()
