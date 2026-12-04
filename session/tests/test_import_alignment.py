from pathlib import Path
import struct
import sys
import tempfile
import unittest
import wave

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluation_common import write_new_json
from export_replies import RATE, load, write_wav
from extract_acoustics import syllable_features
from import_alignment import import_batch, read_reply
from prepare_evaluation import index_transcript
from prepare_judges import digest


class AlignmentTests(unittest.TestCase):
    def test_recut_audio_and_preserve_syllable_evidence(self):
        with tempfile.TemporaryDirectory() as temporary:
            run = Path(temporary)
            (run / 'replies').mkdir()
            reply = run / 'replies' / 'reply_0001.wav'
            sampled = struct.pack(f'<{RATE}h', *range(RATE))
            write_wav(reply, sampled)
            write_new_json(run / 'replies' / 'index.json', {'replies': [{'reply_id': 'reply_0001', 'audio': 'replies/reply_0001.wav'}]})
            annotation = {'reply_id': 'reply_0001', 'method': 'human_reviewed', 'aligner': 'fixture-review',
                          'audio_sha256': digest(reply), 'sentences': [{'text': '你好。', 'start_s': .1, 'end_s': .6, 'syllables': [
                              {'text': 'ni3', 'start_s': .12, 'end_s': .27}, {'text': 'hao3', 'start_s': .28, 'end_s': .58}]}]}
            alignment = run / 'alignment.json'
            write_new_json(alignment, {'schema_version': '1.0', 'episode_id': run.name, 'replies': [annotation]})
            output = run / 'aligned'
            batch = import_batch(run, alignment, output)
            asr, units, edges = index_transcript(output, batch['files'][0], 1., RATE, str)
            self.assertEqual(asr['alignment']['method'], 'human_reviewed')
            self.assertEqual(edges, [])
            with wave.open(units[0]['audio'], 'rb') as segment:
                self.assertEqual(segment.getnframes(), RATE // 2)
                self.assertEqual(segment.readframes(RATE), sampled[RATE // 5:6 * RATE // 5])
            try:
                import numpy as np
            except ImportError:
                return  # Audio and manifest checks are independent of the optional acoustic backend.
            features = syllable_features(units[0], np)
            self.assertEqual(features['syllable_count'], 2)
            self.assertAlmostEqual(features['syllables_per_s'], 4)
            self.assertAlmostEqual(features['final_to_previous_median_duration_ratio'], 2)

    def test_reads_praat_interval_tiers_and_rejects_wrong_source_audio(self):
        try:
            import parselmouth
            from parselmouth.praat import call
        except ImportError:
            self.skipTest('optional Praat evaluation dependency')
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            audio = root / 'reply.wav'
            write_wav(audio, b'\x00\x00' * RATE)
            grid = parselmouth.TextGrid(0, 1, ['sentences', 'syllables'], [])
            call(grid, 'Set interval text', 1, 1, '你好。')
            call(grid, 'Insert boundary', 2, .4)
            call(grid, 'Set interval text', 2, 1, 'ni3')
            call(grid, 'Set interval text', 2, 2, 'hao3')
            grid.save_as_text_file(str(root / 'reply.TextGrid'))
            record = {'method': 'forced_alignment', 'aligner': 'test-alignment', 'textgrid': 'reply.TextGrid',
                      'syllable_tier': 'syllables', 'audio_sha256': digest(audio)}
            result = read_reply(record, audio, root / 'alignment.json')
            self.assertEqual(result['units'][0]['boundary_method'], 'forced_alignment')
            self.assertEqual([s['text'] for s in result['units'][0]['syllables']], ['ni3', 'hao3'])
            self.assertEqual(result['alignment']['textgrid_sha256'], digest(root / 'reply.TextGrid'))
            with self.assertRaisesRegex(ValueError, '音频哈希'):
                read_reply({**record, 'audio_sha256': 'wrong'}, audio, root / 'alignment.json')
