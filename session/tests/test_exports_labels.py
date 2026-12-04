import json
from pathlib import Path
import tempfile
import unittest
import wave
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import driver
from export_replies import export_replies
from standardize_inputs import standardize, standardize_directory
from test_driver import tone


class LabelTests(unittest.TestCase):
    def test_directory_natural_order_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / 'data' / 'session2'
            source.mkdir(parents=True)
            for name in ('10.wav', '2.wav', '1.wav'):
                with driver.wav_writer(source / name, 16000) as out:
                    out.writeframes(tone(.1) + bytes(1600))
            output = standardize_directory(source, project_root=root)
            config = driver.load_json(output)
            sources = [Path(driver.load_json(root / c['labels'])['source_audio']).name for c in config['clips']]
            self.assertEqual(sources, ['1.wav', '2.wav', '10.wav'])
            self.assertEqual(config['name'], 'session2')
            self.assertEqual(len(driver.prepare(config, root)), 3)
            original = output.read_bytes()
            with self.assertRaises(FileExistsError):
                standardize_directory(source, project_root=root)
            self.assertEqual(output.read_bytes(), original)

    def test_external_labels_and_validation(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            with driver.wav_writer(root / 'input.wav', 16000) as out:
                out.writeframes(tone(.1) + bytes(16000) + tone(.1))
            labels = {'schema_version': '1.0', 'clip_id': 'c1', 'audio': 'input.wav',
                      'status': 'verified', 'events': [
                          {'id': 'U1', 'kind': 'normal', 'start_s': 0, 'end_s': .7}]}
            driver.save_json(root / 'labels.json', labels)
            config = {'clips': [{'id': 'c1', 'audio': 'input.wav', 'labels': 'labels.json'}]}
            clips = driver.prepare(config, root)
            self.assertEqual(len(clips[0]['events']), 1)
            self.assertEqual(len(clips[0]['speech_regions_candidate']), 2)
            labels['status'] = 'draft'
            driver.save_json(root / 'labels.json', labels)
            with self.assertRaisesRegex(ValueError, 'draft'):
                driver.prepare(config, root)
            labels['status'] = 'verified'
            labels['events'][0]['end_s'] = .9
            driver.save_json(root / 'labels.json', labels)
            with self.assertRaisesRegex(ValueError, '录音范围'):
                driver.prepare(config, root)

    def test_standardization_preserves_silence_and_creates_draft(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            pcm = tone(.1) + bytes(32000) + tone(.1)
            with driver.wav_writer(root / 'input.wav', 16000) as out:
                out.writeframes(pcm)
            driver.save_json(root / 'session.json', {'clips': [{'id': 'c1', 'audio': 'input.wav'}]})
            standardize(root / 'session.json')
            new = driver.load_json(root / 'session.standard.json')
            label = driver.load_json(root / new['clips'][0]['labels'])
            self.assertEqual(label['status'], 'draft')
            self.assertEqual(label['events'], [])
            self.assertEqual(driver.prepare(new, root)[0]['pcm'], pcm)
            with self.assertRaises(FileExistsError):
                standardize(root / 'session.json')


class ExportTests(unittest.TestCase):
    def test_response_grouping_preserves_pauses_and_marks_unobserved(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            trace = driver.Trace(root)
            sink = driver.PlaybackTimeline(root, trace, -45)
            trace.log('clip_start', clip_id='c1')
            trace.log('server_event', data={'type': 'response.output_audio.started', 'response_id': 'R1'})
            first = tone(.1, 24000) + bytes(4800) + tone(.1, 24000)
            sink.append(first, 1, 'R1')
            sink.append(tone(.1, 24000), 2, 'R1')
            trace.log('server_event', data={'type': 'response.output_audio.done', 'response_id': 'R1'})
            trace.log('server_event', data={'type': 'response.output_audio.started', 'response_id': 'R2'})
            sink.append(tone(.2, 24000), 3, 'R2')
            trace.file.close()
            sink.close()
            driver.save_json(root / 'audio_chunks.json', sink.chunks)
            driver.save_json(root / 'summary.json', {'observed_until_s': 3.1, 'status': 'failed'})
            exported = export_replies(root)
            self.assertEqual(len(exported['replies']), 2)
            one, two = exported['replies']
            self.assertTrue(one['audio_done_received'])
            self.assertFalse(two['audio_done_received'])
            self.assertTrue(two['has_unobserved_audio'])
            self.assertAlmostEqual(one['received_duration_s'], .4)
            self.assertAlmostEqual(two['observed_duration_s'], .1)
            with wave.open(str(root / one['audio']), 'rb') as wav:
                self.assertEqual(wav.readframes(wav.getnframes()), first + tone(.1, 24000))
            export_replies(root)  # offline export can be repeated without API

    def test_lifecycle_fallback_without_response_id(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            events = [
                {'event': 'server_event', 't_wall_s': .9, 'data': {'type': 'response.output_audio.started'}},
                {'event': 'server_event', 't_wall_s': 1.2, 'data': {'type': 'response.output_audio.done'}}]
            (root / 'events.jsonl').write_text('\n'.join(json.dumps(e) for e in events), encoding='utf-8')
            pcm = tone(.1, 24000)
            (root / 'agent_received.pcm').write_bytes(pcm)
            driver.save_json(root / 'audio_chunks.json', [{'received_s': 1, 'playback_start_s': 1,
                'playback_end_s': 1.1, 'bytes': len(pcm), 'raw_byte_offset': 0, 'response_id': None}])
            driver.save_json(root / 'summary.json', {'observed_until_s': 2})
            result = export_replies(root)
            self.assertEqual(result['replies'][0]['grouping'], 'audio_lifecycle')
            self.assertTrue(result['replies'][0]['audio_done_received'])
