"""Extract acoustic evidence for replies, sentence candidates, and their boundaries."""
import argparse
import math
from pathlib import Path
import re
import sys
import wave

from driver import speech_regions
from evaluation_common import load_evaluation_manifest, write_new_json


DEPS = Path(__file__).resolve().parent / '_eval_deps'
if DEPS.is_dir():
    sys.path.append(str(DEPS))

FRAME_S, HOP_S = 0.025, 0.010
PITCH_FLOOR_HZ, PITCH_CEILING_HZ = 75.0, 600.0
ACTIVITY_DBFS, MIN_PAUSE_S = -45.0, 0.12
BOUNDARY_NEAR_S, BOUNDARY_MAX_S, BOUNDARY_MIN_ACTIVITY_S = 0.4, 1.0, 0.12
TEXT_UNITS = re.compile(r'[\u3400-\u4dbf\u4e00-\u9fff\U00020000-\U000323af]|[A-Za-z]+(?:[\'’][A-Za-z]+)*')


def summarize(values, np):
    if not len(values):
        return None
    return {'mean': float(values.mean()), 'median': float(np.median(values)), 'std': float(values.std()),
            'range': float(np.ptp(values)), 'p10': float(np.quantile(values, .1)), 'p90': float(np.quantile(values, .9))}


def intersect(spans, start, end):
    return [(max(left, start), min(right, end)) for left, right in spans if left < end and right > start]


def span_duration(spans):
    return sum(right - left for left, right in spans)


def syllable_features(unit, np, track=None, *, granularity='syllable'):
    plural = f'{granularity}s'
    syllables = unit.get(plural, [])
    if not syllables:
        return {}
    values = np.asarray([row['end_s'] - row['start_s'] for row in syllables])
    report = {plural: syllables, f'{granularity}_count': len(values), f'{granularity}_durations_s': summarize(values, np),
              f'{granularity}_duration_cv': float(values.std() / values.mean()),
              f'{plural}_per_s': len(values) / (unit['end_s'] - unit['start_s']),
              f'{plural}_per_aligned_speech_s': len(values) / float(values.sum()),
              f'initial_{granularity}_s': float(values[0]), f'final_{granularity}_s': float(values[-1]),
              'final_to_previous_median_duration_ratio': float(values[-1] / np.median(values[:-1])) if len(values) > 1 else None}
    if track is not None:
        report[f'{granularity}_acoustics'] = [{**syllable, **track.edge(syllable['start_s'], syllable['end_s'])}
                                             for syllable in syllables]
    return report


class AcousticTrack:
    def __init__(self, path, np, praat):
        self.np = np
        with wave.open(str(path), 'rb') as wav:
            if wav.getnchannels() != 1 or wav.getsampwidth() != 2:
                raise ValueError(f'需要单声道 PCM16 WAV：{path}')
            self.rate = wav.getframerate()
            pcm = wav.readframes(wav.getnframes())
        self.samples = np.frombuffer(pcm, dtype='<i2').astype(np.float64) / 32768
        self.duration_s = len(self.samples) / self.rate
        self.activity = speech_regions(pcm, self.rate, threshold=ACTIVITY_DBFS, merge_ms=0)

        self.frame_size = round(self.rate * FRAME_S)
        hop = round(self.rate * HOP_S)
        self.frame_starts = np.arange(0, len(self.samples) - self.frame_size + 1, hop, dtype=int)
        self.energy_time = (self.frame_starts + self.frame_size / 2) / self.rate
        power = np.concatenate(([0], np.cumsum(self.samples ** 2)))
        rms = np.sqrt(np.maximum(0, power[self.frame_starts + self.frame_size] - power[self.frame_starts]) / self.frame_size)
        self.energy_dbfs = 20 * np.log10(np.maximum(rms, 1e-6))
        self.pitch_time = self.pitch_hz = self.hnr = np.empty(0, dtype=float)
        if self.duration_s >= 3 / PITCH_FLOOR_HZ + HOP_S and self.activity:
            sound = praat.Sound(self.samples, sampling_frequency=self.rate)
            pitch = sound.to_pitch_ac(time_step=HOP_S, pitch_floor=PITCH_FLOOR_HZ, pitch_ceiling=PITCH_CEILING_HZ)
            self.pitch_time, self.pitch_hz = pitch.xs(), pitch.selected_array['frequency']
            harmonicity = sound.to_harmonicity_cc(time_step=HOP_S, minimum_pitch=PITCH_FLOOR_HZ)
            self.hnr = harmonicity.values[0]

    def region(self, start, end, text):
        np = self.np
        spans = intersect(self.activity, start, end)
        active = span_duration(spans)
        pauses = [(left[1], right[0]) for left, right in zip(spans, spans[1:])
                  if right[0] - left[1] >= MIN_PAUSE_S - 1e-9]
        units = len(TEXT_UNITS.findall(text)) if text else 0
        duration = end - start
        return {'duration_s': duration, 'activity_s': active, 'pause_count': len(pauses), 'pauses_s': pauses,
                'pause_duration_s': span_duration(pauses), 'pause_ratio': span_duration(pauses) / duration,
                'f0_hz': summarize(self.pitch_hz[(self.pitch_time >= start) & (self.pitch_time < end) & (self.pitch_hz > 0)], np),
                'rms_dbfs': summarize(self.energy_dbfs[(self.energy_time >= start) & (self.energy_time < end)], np),
                'orthographic_unit_count': units or None,
                'orthographic_units_per_s': units / duration if units else None,
                'orthographic_units_per_active_s': units / active if units and active else None}

    def voice_quality(self):
        np = self.np
        hnr = self.hnr[self.hnr > -200]
        active_starts = self.frame_starts[self.energy_dbfs >= ACTIVITY_DBFS]
        tilt = None
        if len(active_starts):
            frames = np.lib.stride_tricks.sliding_window_view(self.samples, self.frame_size)
            window = np.hanning(self.frame_size)
            spectrum = np.zeros(self.frame_size // 2 + 1)
            for start in range(0, len(active_starts), 128):
                spectra = np.fft.rfft(frames[active_starts[start:start + 128]] * window, axis=1)
                spectrum += (np.abs(spectra) ** 2).sum(axis=0)
            frequencies = np.fft.rfftfreq(self.frame_size, 1 / self.rate)
            band = (frequencies >= 300) & (frequencies <= 5000)
            if band.sum() >= 2:
                tilt, _ = np.polyfit(np.log2(frequencies[band]), 10 * np.log10(np.maximum(spectrum[band], 1e-12)), 1)
        return {'hnr_db': summarize(hnr, np), 'spectral_tilt_db_per_octave': float(tilt) if tilt is not None else None}

    def contours(self):
        return {'pitch_hz': {'first_center_s': float(self.pitch_time[0]) if len(self.pitch_time) else None,
                             'hop_s': HOP_S, 'values': [round(float(value), 2) if value > 0 else None for value in self.pitch_hz]},
                'rms_dbfs': {'first_center_s': float(self.energy_time[0]) if len(self.energy_time) else None,
                             'hop_s': round(self.rate * HOP_S) / self.rate, 'values': self.energy_dbfs.round(2).tolist()}}

    def edge(self, start, end):
        np = self.np
        mask = (self.pitch_time >= start) & (self.pitch_time < end) & (self.pitch_hz > 0)
        pitch = self.pitch_hz[mask]
        slope = None
        if len(pitch) >= 3:
            slope = float(np.polyfit(self.pitch_time[mask], 12 * np.log2(pitch), 1)[0])
        energy = self.energy_dbfs[(self.energy_time >= start) & (self.energy_time < end)]
        return {'f0_hz': float(np.median(pitch)) if len(pitch) else None,
                'f0_slope_semitones_per_s': slope,
                'rms_dbfs': float(np.median(energy)) if len(energy) else None}

    def boundary(self, row, left, right):
        if row['window_s'] is None:
            return {**row, 'estimated_pause_s': None, 'pause_status': 'alignment_requires_review'}
        left_end, right_start = row['left_end_s'], row['right_start_s']
        start, end = row['window_s']
        left_active = intersect(self.activity, start, left_end)
        right_active = intersect(self.activity, right_start, end)
        if span_duration(left_active) < BOUNDARY_MIN_ACTIVITY_S:
            start = max(left['start_s'], left_end - BOUNDARY_MAX_S)
            left_active = intersect(self.activity, start, left_end)
        if span_duration(right_active) < BOUNDARY_MIN_ACTIVITY_S:
            end = min(right['end_s'], right_start + BOUNDARY_MAX_S)
            right_active = intersect(self.activity, right_start, end)
        result = {**row, 'window_s': [start, end], 'estimated_pause_s': None, 'pause_status': 'insufficient_edge_activity'}
        if not left_active or not right_active:
            return result
        last_active = left_active[-1][1]
        first_active = right_active[0][0]
        if right_start > left_end and intersect(self.activity, left_end, right_start):
            result['pause_status'] = 'activity_in_alignment_gap'
        else:
            result.update(estimated_pause_s=first_active - last_active, pause_status='energy_based_estimate',
                          pause_span_s=[last_active, first_active])
        left_start, right_end = max(start, last_active - .12), min(end, first_active + .12)
        left_edge = {**self.edge(left_start, last_active), 'window_s': [left_start, last_active]}
        right_edge = {**self.edge(first_active, right_end), 'window_s': [first_active, right_end]}
        result.update(left_edge=left_edge, right_edge=right_edge)
        for field in ('f0_hz', 'rms_dbfs'):
            before, after = left_edge[field], right_edge[field]
            result[f'{field}_reset'] = after - before if before is not None and after is not None else None
        before, after = left_edge['f0_hz'], right_edge['f0_hz']
        result['f0_reset_semitones'] = 12 * math.log2(after / before) if before and after else None
        return result


def extract(manifest, root, np, praat):
    replies = []
    for reply in manifest['replies']:
        row = {'reply_id': reply['reply_id'], 'asr_status': reply['asr']['status'],
               'review_flags': reply['review_flags'], 'sentences': [], 'boundaries': []}
        replies.append(row)
        if row['review_flags']:
            row['status'] = 'reply_requires_review'
            continue
        try:
            audio = AcousticTrack(root / reply['audio'], np, praat)
            text = reply['asr'].get('text') or reply.get('text')
            row.update(status='extracted', track=audio.contours(),
                       turn={**audio.region(0, audio.duration_s, text), **audio.voice_quality()})
            units = {unit['id']: unit for unit in reply['sentence_units']}
            for unit in units.values():
                features = audio.region(unit['start_s'], unit['end_s'], unit['text'])
                granularity = 'word' if unit.get('words') else 'syllable'
                row['sentences'].append({'unit_id': unit['id'], 'start_s': unit['start_s'], 'end_s': unit['end_s'],
                                         'boundary_method': unit['boundary_method'], **features,
                                         **syllable_features(unit, np, audio, granularity=granularity)})
            sentence_features = {unit['unit_id']: unit for unit in row['sentences']}
            for boundary in reply['sentence_boundaries']:
                left_id, right_id = boundary['left_unit_id'], boundary['right_unit_id']
                result = audio.boundary(boundary, units[left_id], units[right_id])
                speed = 'orthographic_units_per_active_s'
                before, after = sentence_features[left_id][speed], sentence_features[right_id][speed]
                result['active_text_rate_delta'] = after - before if before is not None and after is not None else None
                left_features, right_features = sentence_features[left_id], sentence_features[right_id]
                if left_features.get('syllable_count') or right_features.get('syllable_count'):
                    result['left_final_syllable_s'] = left_features.get('final_syllable_s')
                    result['right_initial_syllable_s'] = right_features.get('initial_syllable_s')
                    before = left_features.get('syllables_per_aligned_speech_s')
                    after = right_features.get('syllables_per_aligned_speech_s')
                    result['aligned_syllable_rate_delta'] = after - before if before is not None and after is not None else None
                row['boundaries'].append(result)
        except (OSError, ValueError, wave.Error, praat.PraatError) as exc:
            row.update(status='failed', error=str(exc))
    return replies


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--diagnostic', action='store_true')
    args = parser.parse_args()
    manifest_path = args.manifest.resolve()
    output = args.output.resolve() if args.output else manifest_path.with_name('acoustic_features.json')
    try:
        if output.exists():
            raise FileExistsError(f'输出已存在，请指定其他路径：{output}')
        manifest = load_evaluation_manifest(manifest_path, args.diagnostic)
        import numpy as np
        import parselmouth
        replies = extract(manifest, manifest_path.parent, np, parselmouth)
        write_new_json(output, {
            'metric': 'acoustic_features', 'episode': manifest['episode'], 'diagnostic': args.diagnostic,
            'timestamp_origin': 'reply_audio_start', 'praat_version': parselmouth.PRAAT_VERSION,
            'parameters': {'rms_frame_ms': FRAME_S * 1000, 'hop_ms': HOP_S * 1000,
                           'f0_method': 'praat_raw_autocorrelation', 'f0_range_hz': [PITCH_FLOOR_HZ, PITCH_CEILING_HZ],
                           'activity_frame_ms': 20, 'activity_threshold_dbfs': ACTIVITY_DBFS,
                           'min_internal_pause_s': MIN_PAUSE_S, 'initial_edge_window_s': BOUNDARY_NEAR_S,
                           'max_edge_window_s': BOUNDARY_MAX_S, 'min_edge_activity_s': BOUNDARY_MIN_ACTIVITY_S},
            'replies': replies,
        })
    except (ImportError, OSError, ValueError, KeyError) as exc:
        parser.exit(1, f'声学特征提取失败：{exc}\n')
    print(f'Acoustic features: {output} ({sum(row["status"] == "extracted" for row in replies)} replies)')
    if any(row['status'] == 'failed' for row in replies):
        parser.exit(1, '部分回复提取失败，详见报告。\n')


if __name__ == '__main__':
    main()
