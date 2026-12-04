from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from driver import save_json
from extract_acoustics import AcousticTrack
from prepare_evaluation import index_transcript, prepare, read_asr_batch
from prosody_evidence import prosody_evidence
from score_naturalness import score
from score_speaker import compare_reply_windows, compare_turns


class EvaluationInputTests(unittest.TestCase):
    def test_capture_clip_without_events_has_empty_annotations(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / 'replies').mkdir()
            for name in ('user_timeline.wav', 'agent_timeline.wav', 'input.wav'):
                (root / name).touch()
            save_json(root / 'summary.json', {'status': 'completed', 'test_mode': False, 'playback_mode': 'virtual'})
            save_json(root / 'plan.json', {'name': 'tts', 'clips': [
                {'id': 'clip1', 'after': 'response_end', 'duration_s': 1, 'path': str(root / 'input.wav')},
            ]})
            save_json(root / 'config.json', {})
            save_json(root / 'metrics.json', {'events': []})
            save_json(root / 'replies/index.json', {'run_status': 'completed', 'test_mode': False, 'replies': []})
            manifest = prepare(root, None, root / 'evaluation_input.json')
            self.assertEqual(manifest['user_clips'][0]['events'], [])

    def test_segment_overlap_stays_visible_without_inventing_a_pause(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            transcript_dir = root / 'transcript'
            transcript_dir.mkdir()
            audio = root / 'reply.wav'
            row = {'audio': str(audio), 'output': str(transcript_dir), 'status': 'timestamped'}
            save_json(transcript_dir / 'transcript.json', {
                'audio': str(audio), 'duration_s': 4.0, 'timestamp_origin': 'reply_audio_start',
                'timestamp_unit': 'seconds', 'status': 'timestamped', 'text': 'one. two. three.',
                'units': [{'id': 'one', 'start_s': 0, 'end_s': 1.1},
                          {'id': 'two', 'start_s': 1.0, 'end_s': 2.0},
                          {'id': 'three', 'start_s': 2.5, 'end_s': 4.0}],
            })
            asr, units, boundaries = index_transcript(root, row, 4.0, 24000, str)
            self.assertEqual(asr['status'], 'timestamped')
            self.assertEqual(len(units), 3)
            self.assertEqual(boundaries[0]['status'], 'overlapping_alignment')
            self.assertIsNone(boundaries[0]['window_s'])
            self.assertAlmostEqual(boundaries[0]['alignment_gap_s'], -0.1)
            self.assertEqual(boundaries[1]['window_s'], [1.6, 2.9])

    def test_asr_with_same_reply_name_from_another_run_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            save_json(root / 'index.json', {'files': [{'audio': 'other/reply_0001.wav'}]})
            with self.assertRaisesRegex(ValueError, '不属于本次运行'):
                read_asr_batch(root, {root / 'current' / 'reply_0001.wav'})


class NaturalnessTests(unittest.TestCase):
    def test_episode_mean_uses_complete_turns_and_preserves_short_diagnostics(self):
        common = {'asr': {'status': 'timestamped'}, 'audio_duration_s': 3.0}
        units = [{'id': 'long', 'audio': 'long.wav', 'start_s': 0, 'end_s': 2.0,
                  'boundary_method': 'word_punctuation'},
                 {'id': 'short', 'audio': 'short.wav', 'start_s': 2.0, 'end_s': 2.5,
                  'boundary_method': 'word_punctuation'}]
        manifest = {'replies': [
            {**common, 'reply_id': 'r1', 'audio': 'r1.wav', 'review_flags': [], 'sentence_units': units},
            {**common, 'reply_id': 'r2', 'audio': 'r2.wav', 'review_flags': [], 'sentence_units': []},
            {**common, 'reply_id': 'r3', 'audio': 'r3.wav', 'review_flags': ['has_unobserved_audio'],
             'sentence_units': units},
        ]}
        predictions = {'r1.wav': 3, 'r2.wav': 4, 'long.wav': 2}
        result = score(Path('evaluation_input.json'), manifest, lambda p: predictions[p.name], 1.0)
        self.assertEqual(result['episode_mean_turn_mos'], 3.5)
        self.assertEqual(result['scored_turn_count'], 2)
        self.assertEqual(result['replies'][0]['sentences'][1]['status'], 'short_audio')
        self.assertEqual(result['replies'][2]['status'], 'reply_requires_review')


class SpeakerTests(unittest.TestCase):
    def test_reply_windows_compare_every_valid_pair_and_measure_overlap(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest('optional NumPy evaluation dependency')

        class Encoder:
            def measure(self, samples, rate):
                if samples[0] == 10:
                    return {'status': 'insufficient_speech', 'speech_s': 0.8, 'embedding': None}
                embedding = [1, 0] if samples[0] < 30 else [0, 1]
                return {'status': 'embedded', 'speech_s': len(samples) / rate, 'embedding': embedding}

        evidence = compare_reply_windows(np.arange(55), 10, Encoder(), np.asarray)
        self.assertEqual(evidence['valid_window_count'], 3)
        self.assertEqual([p['window_ids'] for p in evidence['pairs']],
                         [['w001', 'w003'], ['w001', 'w004'], ['w003', 'w004']])
        self.assertEqual([p['cosine_similarity'] for p in evidence['pairs']], [1.0, 0.0, 0.0])
        self.assertEqual([p['overlap_ratio'] for p in evidence['pairs']], [.2, 0.0, .6])
        short = compare_reply_windows(np.arange(20), 10, Encoder(), np.asarray)
        self.assertEqual(short['valid_window_count'], 1)
        self.assertEqual(short['pairs'], [])

    def test_missing_turn_is_never_counted_as_adjacent(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest('optional NumPy evaluation dependency')
        replies = [{'reply_id': 'left', 'status': 'embedded', 'embedding': [1, 0]},
                   {'reply_id': 'missing', 'status': 'reply_requires_review'},
                   {'reply_id': 'right', 'status': 'embedded', 'embedding': [0.6, 0.8]}]
        result = compare_turns(replies, np.asarray)
        self.assertEqual(result['pair_count'], 1)
        self.assertAlmostEqual(result['mean_cosine'], 0.6)
        self.assertEqual(result['adjacent_pair_count'], 0)
        self.assertIsNone(result['adjacent_mean_cosine'])


class AcousticTests(unittest.TestCase):
    def test_judge_evidence_preserves_frame_cadence_and_skips_unavailable_local_rate(self):
        tracks = {'pitch_hz': {'first_center_s': .02, 'hop_s': .01, 'values': [210.0] * 196},
                  'rms_dbfs': {'first_center_s': .0125, 'hop_s': .01, 'values': [-24.0] * 198}}
        evidence = prosody_evidence(tracks, .2, 1.4, {'pauses_s': [[.72, .96]]})
        frame = evidence['frame_tracks']['rms_dbfs']
        self.assertEqual(frame['analysis_window_s'], .025)
        self.assertEqual(frame['hop_s'], .01)
        self.assertGreater(len(frame['values']), 48)
        self.assertGreaterEqual(frame['first_center_s'] - frame['analysis_window_s'] / 2, .2 - 1e-9)
        self.assertEqual(evidence['frame_tracks']['pitch_hz']['analysis_window_s'], .04)
        local = evidence['local_acoustics']
        self.assertEqual([window['start_s'] for window in local['windows']], [.2, .45, .7, .95])
        self.assertIsNone(local['windows'][0]['aligned_syllables_per_s'])
        self.assertEqual(local['pause_intervals'][0]['duration_s'], .24)

    def test_boundary_measures_pause_even_when_asr_intervals_touch(self):
        try:
            import numpy as np
            import parselmouth
        except ImportError:
            self.skipTest('optional NumPy and Praat evaluation dependencies')
        from export_replies import RATE, write_wav
        t = np.arange(round(RATE * 0.6)) / RATE
        pcm = np.concatenate([np.sin(2 * np.pi * 220 * t) * 8000,
                              np.zeros(round(RATE * 0.24)),
                              np.sin(2 * np.pi * 330 * t) * 8000]).astype('<i2')
        boundary = {'left_end_s': 0.72, 'right_start_s': 0.72, 'alignment_gap_s': 0,
                    'window_s': [0.32, 1.12]}
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'test.wav'
            write_wav(path, pcm.tobytes())
            track = AcousticTrack(path, np, parselmouth)
            result = track.boundary(boundary, {'start_s': 0.0}, {'end_s': 1.44})
        self.assertAlmostEqual(result['estimated_pause_s'], 0.24)
        self.assertAlmostEqual(result['pause_span_s'][0], 0.60)
        self.assertAlmostEqual(result['pause_span_s'][1], 0.84)
        self.assertAlmostEqual(result['left_edge']['f0_hz'], 220.0, delta=2)
        self.assertAlmostEqual(result['f0_reset_semitones'], 7.02, delta=0.2)
        self.assertAlmostEqual(result['right_edge']['f0_hz'], 330.0, delta=2)
