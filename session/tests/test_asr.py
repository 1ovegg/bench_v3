import tempfile
from pathlib import Path
import sys
import unittest
import wave
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import driver
from transcribe_replies import normalize, process, select_audio
from test_driver import tone


class ASRTests(unittest.TestCase):
    def test_punctuation_belongs_to_previous_segment(self):
        raw = {'segments': [{'start': 0, 'end': 1, 'text': '第一句'},
                            {'start': 1, 'end': 2, 'text': '。第二句'},
                            {'start': 2, 'end': 3, 'text': '，接着说。'}]}
        result = normalize(raw, 3)
        self.assertEqual([u['text'] for u in result['units']], ['第一句。', '第二句，接着说。'])
        self.assertEqual(result['units'][1]['start_s'], 1)
        self.assertEqual(result['units'][1]['end_s'], 3)

    def test_commas_semicolons_and_colons_do_not_split(self):
        texts = ['首先，', '接着；', '例如：', '这样。', '可以吗？', '很好！']
        result = normalize({'segments': [{'start': i, 'end': i+1, 'text': text}
                                        for i, text in enumerate(texts)]}, 6)
        self.assertEqual([u['text'] for u in result['units']], ['首先，接着；例如：这样。', '可以吗？', '很好！'])

    def test_small_asr_tail_overrun_is_recorded_and_clamped(self):
        result = normalize({'segments': [{'start': 32.18, 'end': 35.24, 'text': '结尾。'}]}, 34.4396875)
        self.assertEqual(result['units'][0]['end_s'], 34.4396875)
        self.assertEqual(result['timestamp_adjustments'][0]['original_end_s'], 35.24)

    def test_word_sentences(self):
        raw = {'data': {'text': '你好。再见！', 'words': [
            {'word': '你好。', 'start': .1, 'end': .5},
            {'word': '再见！', 'start': .7, 'end': 1.0}]}}
        result = normalize(raw, 1.2)
        self.assertEqual(len(result['units']), 2)
        self.assertEqual(result['units'][1]['start_s'], .7)

    def test_segment_with_two_sentences_is_not_falsely_split(self):
        result = normalize({'segments': [{'start': 0, 'end': 2, 'text': '你好。再见。'}]}, 2)
        self.assertEqual(len(result['units']), 1)
        self.assertEqual(result['units'][0]['boundary_method'], 'asr_segment')
        self.assertEqual(normalize({'text': '你好'}, 2)['status'], 'text_only_no_timestamps')
        with self.assertRaises(ValueError):
            normalize({'segments': [{'start': 0, 'end': 2000, 'text': '你好'}]}, 2)

    def test_offline_crops_and_raw_preservation(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            path = root / 'reply.wav'
            with driver.wav_writer(path, 16000) as out:
                out.writeframes(tone(1.2))
            raw = {'segments': [{'start': .2, 'end': .6, 'text': '你好。'}]}
            result = process(path, root / 'asr', raw=raw)
            self.assertEqual(result['unit_count'], 1)
            self.assertEqual(driver.load_json(root / 'asr/raw_response.json'), raw)
            with wave.open(str(root / 'asr/sentence_0001.wav'), 'rb') as audio:
                self.assertAlmostEqual(audio.getnframes()/audio.getframerate(), .4, places=3)
            self.assertEqual(select_audio(root), [path])
