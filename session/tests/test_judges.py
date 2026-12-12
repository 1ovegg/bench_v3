import base64
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
from pathlib import Path
import sys
import tempfile
from threading import Thread
import unittest
import wave

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from driver import session_request
from evaluation_common import write_new_json
from export_replies import RATE, load, write_wav
from prepare_judges import digest, prepare, scenario_tasks
from run_judges import Backend, request_body, run_batch, select_jobs, summarize, transcript_quote, validate_result
from scenario import bind_scenario


def fixture(root, synthesis_fields=None):
    scene = load(Path(__file__).resolve().parents[1] / 'scenario.example.json')
    scene['turns'] = scene['turns'][:2]
    if synthesis_fields:
        scene['turns'][1].update(synthesis_fields)
    scene_path = root / 'scene.json'
    write_new_json(scene_path, scene)
    config = bind_scenario({'clips': [{'id': 'clip1'}, {'id': 'clip2'}]}, scene_path)
    episode = {'id': 'test_episode', 'status': 'completed', 'test_mode': False,
               'scenario_id': config['name'], 'scenario_sha256': config['scenario_sha256']}
    mapping = {'episode_id': episode['id'], 'verified': True,
               'turns': [{'turn_id': 'T1', 'reply_id': 'r1'}, {'turn_id': 'T2', 'reply_id': 'r2'}]}
    mapping_path = root / 'mapping.json'
    write_new_json(mapping_path, mapping)
    replies, evidence = [], []
    words = ['说得很好。', '辛苦了。']
    units = [{'id': f's{i}', 'text': text, 'start_s': start, 'end_s': end, 'boundary_method': 'word_punctuation'}
             for i, (text, start, end) in enumerate(zip(words, (0.05, 0.55), (0.45, 0.95)), 1)]
    manifest_boundary = {'id': 'b1', 'left_unit_id': 's1', 'right_unit_id': 's2', 'status': 'candidate',
                         'left_end_s': 0.45, 'right_start_s': 0.55, 'alignment_gap_s': 0.1, 'window_s': [0.25, 0.75]}
    for ref in ('r1', 'r2'):
        write_wav(root / f'{ref}.wav', b'\x01\x00' * RATE)
        replies.append({'reply_id': ref, 'audio': f'{ref}.wav', 'audio_duration_s': 1, 'review_flags': [],
                        'asr': {'text': ''.join(words), 'status': 'timestamped'}, 'sentence_units': units,
                        'sentence_boundaries': [manifest_boundary]})
        evidence.append({'reply_id': ref, 'status': 'extracted', 'review_flags': [], 'track': {}, 'turn': {'duration_s': 1},
                         'sentences': [{**unit, 'unit_id': unit['id']} for unit in units],
                         'boundaries': [{**manifest_boundary, 'estimated_pause_s': .1}]})
    manifest_path, features_path = root / 'evaluation_input.json', root / 'acoustic_features.json'
    write_new_json(manifest_path, {'episode': episode, 'schema_version': '1.0', 'user_clips': config['clips'], 'replies': replies})
    write_new_json(features_path, {'episode': episode, 'metric': 'acoustic_features', 'diagnostic': False, 'replies': evidence})
    paths = (manifest_path, features_path, root / 'judge_inputs.json', False, scene_path, mapping_path)
    return config, paths


def example_result(kind, rubric, ref, *, start=None, end=None, quote=None, user_turn=None):
    point = {'metrics': list(rubric), 'ref_id': ref, 'observation': '测试服务生成的占位证据'}
    if quote is not None:
        point['quote'] = quote
    else:
        point.update(start_s=start, end_s=end)
    result = {'status': 'scored', 'scores': dict.fromkeys(rubric, 4), 'reason': '测试服务生成的占位评分', 'evidence': [point]}
    if kind == 'emotion_turn':
        result['observations'] = {'heard_emotion': 'neutral', 'heard_intensity': 3, 'text_intent': '安慰',
                                  'audio_description': '声音平静，句尾力度放轻。'}
        result['reasons'] = {'scene_fit': '安慰符合用户的处境。', 'text_audio_match': '语气温和，支持安慰的措辞。',
                             'audio_expression': '句尾力度放轻，情感表达清楚但略克制。'}
        point['source'] = 'audio'
        if user_turn is not None:
            result['observations']['user_context_evidence'] = [{'turn_id': user_turn['turn_id'], 'quote': user_turn['user_text']}]
    if kind == 'transition':
        point['feature'] = 'acoustic_features.estimated_pause_s'
        result['problem_spans'] = []
    return result


class JudgesTests(unittest.TestCase):
    def test_emotion_labels_are_optional_and_omitted_from_judge_requests(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            _, paths = fixture(root)
            manifest, features, scene, mapping = map(load, (paths[0], paths[1], paths[4], paths[5]))
            for turn in scene['turns']:
                turn.pop('user_emotion', None)
            acoustics = {row['reply_id']: row for row in features['replies']}
            audio_paths = {row['reply_id']: row['audio'] for row in manifest['replies']}
            jobs = scenario_tasks(scene, mapping, manifest, acoustics, audio_paths)
            turn_job = next(job for job in jobs if job['task_id'] == 'emotion_turn/T2')
            episode_job = next(job for job in jobs if job['task'] == 'emotion_episode')
            for job in (turn_job, episode_job):
                self.assertNotIn('user_emotion', json.dumps(job['context']))

            turn_job['context']['turn']['user_emotion'] = 'metadata-only'
            turn_job['context']['history'][0]['user_emotion'] = 'metadata-only'
            episode_job['context']['turns'][0]['user_emotion'] = 'metadata-only'
            for job in (turn_job, episode_job):
                message = request_body(job, root, [], 'fixture')['messages'][1]['content']
                context = json.loads(message[0]['text'])['context']
                self.assertNotIn('user_emotion', json.dumps(context))
                self.assertIn('user_text', json.dumps(context))
                self.assertTrue(any(part['type'] == 'input_audio' for part in message))

    def test_prosody_request_omits_duplicated_syllable_timings(self):
        syllable = {'text': '说', 'start_s': .1, 'end_s': .3}
        acoustic_row = {**syllable, 'f0_hz': 120, 'rms_dbfs': -18}
        job = {'task': 'prosody', 'rubric': {'rhythm': '节奏'},
               'audio': [{'ref_id': 'r1', 'file': 'reply.wav', 'start_s': 0, 'end_s': .5, 'role': 'reply'}],
               'context': {'frame_tracks': {}, 'acoustic_features': {'syllables': [syllable]}}}
        result = example_result('prosody', job['rubric'], 'r1', start=.1, end=.3)
        citation = result['evidence'][0]
        features = job['context']['acoustic_features']

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            write_wav(root / 'reply.wav', b'\x01\x00' * RATE)
            features['syllable_acoustics'] = [acoustic_row]
            request = request_body(job, root, [], 'audio-fixture')
            sent = json.loads(request['messages'][1]['content'][0]['text'])['context']['acoustic_features']
            self.assertEqual(sent, {'syllable_acoustics': [acoustic_row]})
            self.assertEqual(features['syllables'], [syllable])

            citation['feature'] = 'acoustic_features.syllable_acoustics'
            self.assertEqual(validate_result(job, result, live=True)['overall_score'], 4)
            citation['feature'] = 'acoustic_features.syllables'
            with self.assertRaisesRegex(ValueError, '未提供的声学特征'):
                validate_result(job, result, live=True)
            self.assertEqual(validate_result(job, result)['status'], 'scored')

            for measured in ([], [{**acoustic_row, 'end_s': .25}]):
                with self.subTest(measured=measured):
                    features['syllable_acoustics'] = measured
                    request = request_body(job, root, [], 'audio-fixture')
                    sent = json.loads(request['messages'][1]['content'][0]['text'])['context']['acoustic_features']
                    self.assertEqual(sent['syllables'], [syllable])
                    self.assertEqual(validate_result(job, result, live=True)['status'], 'scored')

    def test_timbre_jobs_use_reply_audio_and_validate_a_window_pair(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            _, paths = fixture(root)
            manifest_path, features_path, output = paths[:3]
            windows = [{'id': 'w001', 'start_s': 0, 'end_s': .5, 'status': 'embedded', 'speech_s': .5},
                       {'id': 'w002', 'start_s': .3, 'end_s': 1, 'status': 'embedded', 'speech_s': .7}]
            pairs = [{'window_ids': ['w001', 'w002'], 'cosine_similarity': .45, 'overlap_ratio': .4}]
            speaker = root / 'speaker_consistency.json'
            write_new_json(speaker, {'episode': load(manifest_path)['episode'], 'metric': 'speaker_embedding_cosine',
                                    'diagnostic': False, 'evaluation_manifest_sha256': digest(manifest_path),
                                    'window_protocol': {'pairing': 'all_pairs'}, 'model': 'fixture', 'model_sha256': {},
                                    'vad': {}, 'min_speech_s': .5, 'sample_rate': 16000,
                                    'replies': [{'reply_id': 'r1', 'window_consistency': {
                                        'windows': windows, 'valid_window_count': 2, 'pairs': pairs}},
                                                {'reply_id': 'r2', 'window_consistency': {
                                        'windows': windows[:1], 'valid_window_count': 1, 'pairs': []}}]})
            package = prepare(manifest_path, features_path, output, speaker_path=speaker)
            first, short = [job for job in package['jobs'] if job['task'] == 'timbre_turn']
            self.assertEqual(first['audio'][0]['end_s'], 1)
            self.assertEqual(short['skip_reason'], 'insufficient_speaker_windows')
            body = request_body(first, root, [], 'test-model')
            parts = body['messages'][1]['content']
            self.assertEqual(json.loads(parts[0]['text'])['context']['speaker_windows']['pairs'], pairs)
            self.assertTrue(any(part['type'] == 'input_audio' for part in parts))
            result = example_result('timbre_turn', first['rubric'], 'r1', start=.3, end=.8)
            span = {'ref_id': 'r1', 'start_s': .35, 'end_s': .6, 'issue': '音色转暗'}
            result['problem_spans'] = [span]
            result['evidence'][0]['window_ids'] = ['w001', 'w002']
            self.assertEqual(validate_result(first, result)['problem_spans'], [span])
            result['evidence'][0]['window_ids'] = ['w001', 'w999']
            with self.assertRaisesRegex(ValueError, '一对窗口'):
                validate_result(first, result)

    def test_capture_role_prompt_excludes_expected_per_turn_judgments(self):
        with tempfile.TemporaryDirectory() as temp:
            config, paths = fixture(Path(temp))
            request = session_request(config)['session']['instructions']
            self.assertIn('课程汇报的练习伙伴', request)
            self.assertNotIn('认可进展', request)
            package = prepare(*paths)
            self.assertEqual(package['advanced_status'], 'prepared')
            self.assertEqual(len(package['jobs']), 13)
            scene_file = paths[-2]
            scene_file.write_text(scene_file.read_text(encoding='utf-8') + '\n', encoding='utf-8')
            with self.assertRaisesRegex(ValueError, '采集时登记'):
                prepare(*paths)

    def test_judge_rejects_evidence_outside_clip_or_fabricated_quote(self):
        with tempfile.TemporaryDirectory() as temp:
            _, paths = fixture(Path(temp))
            jobs = prepare(*paths)['jobs']
            sentence = next(job for job in jobs if job['task'] == 'prosody')
            result = example_result('prosody', sentence['rubric'], 'r1', start=0.1, end=0.8)
            with self.assertRaisesRegex(ValueError, '时间超出'):
                validate_result(sentence, result)
            semantic = next(job for job in jobs if job['task'] == 'persona_episode')
            result = example_result('persona_episode', semantic['rubric'], 'T1', quote='不存在的片段')
            with self.assertRaisesRegex(ValueError, '原文'):
                validate_result(semantic, result)

    def test_role_prompts_use_sound_and_text_at_the_right_scope(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            _, paths = fixture(root)
            jobs = prepare(*paths)['jobs']
            second = next(job for job in jobs if job['task'] == 'voice_turn' and job['target'] == 'T2')
            turn_request = request_body(second, root, [], 'audio-fixture')['messages']
            self.assertIn('风格要求表现得有多清楚', turn_request[0]['content'])
            turn_payload = json.loads(turn_request[1]['content'][0]['text'])
            self.assertEqual(set(turn_payload['rubric']), {'voice_fit', 'voice_style', 'context_adaptation'})
            self.assertEqual(turn_payload['context']['history'][0]['turn_id'], 'T1')
            self.assertIn('user_text', turn_payload['context']['history'][0])
            self.assertIn('acoustic_features', turn_payload['context']['turn'])
            self.assertEqual(turn_request[1]['content'][2]['type'], 'input_audio')

            episode = next(job for job in jobs if job['task'] == 'voice_episode')
            dependency = {'target': 'T1', 'scores': {'voice_style': 4}, 'reason': '语气平和'}
            episode_request = request_body(episode, root, [dependency], 'audio-fixture')['messages']
            self.assertIn('有漂移时指出始发轮次', episode_request[0]['content'])
            payload = json.loads(episode_request[1]['content'][0]['text'])
            self.assertEqual(payload['context']['first_reply_anchor'], 'r1')
            self.assertEqual(payload['prior_turn_judgments'], [dependency])
            self.assertEqual([json.loads(item['text'].split('对应区间 ', 1)[1])['ref_id']
                              for item in episode_request[1]['content'][1::2]], ['r1', 'r2'])

            semantic = next(job for job in jobs if job['task'] == 'persona_episode')
            semantic_request = request_body(semantic, root, [], 'text-fixture')['messages']
            self.assertIn('允许模型根据对话选择多种自然回应', semantic_request[0]['content'])
            payload = json.loads(semantic_request[1]['content'])
            self.assertEqual(set(payload['rubric']), {'persona_adherence'})
            self.assertEqual([turn['turn_id'] for turn in payload['context']['dialogue']], ['T1', 'T2'])
            self.assertIn('persona_profile', payload['context'])

    def test_persona_quote_restores_punctuation_and_spacing_only(self):
        original = '不客气, 按10分钟练。'
        self.assertEqual(transcript_quote(original, '不客气，按10分钟练。'), original)
        self.assertIsNone(transcript_quote(original, '不客气，按十分钟练。'))
        self.assertIsNone(transcript_quote(original, '不客气，按10分钟学。'))

    def test_emotion_audio_expression_requires_distinct_reason_and_timed_listening_evidence(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            _, paths = fixture(root)
            job = next(job for job in prepare(*paths)['jobs'] if job['task'] == 'emotion_turn')
            body = request_body(job, root, [], 'fixture-audio')
            self.assertIn('试听语调、重音、语速、力度或停顿', body['messages'][0]['content'])
            payload = json.loads(body['messages'][1]['content'][0]['text'])
            self.assertIn('audio_description', payload['observations'])
            self.assertEqual(set(payload['rubric']), {'scene_fit', 'text_audio_match', 'audio_expression'})
            self.assertEqual(body['messages'][1]['content'][2]['type'], 'input_audio')

            result = example_result('emotion_turn', job['rubric'], 'r1', start=.1, end=.3, user_turn=job['context']['turn'])
            result['scores'].update(scene_fit=5, audio_expression=3, text_audio_match=4)
            checked = validate_result(job, result)
            self.assertEqual(checked['scores']['audio_expression'], 3)
            self.assertEqual(checked['reasons']['audio_expression'], result['reasons']['audio_expression'])
            result['evidence'][0]['source'] = 'text'
            with self.assertRaisesRegex(ValueError, '引用当前回复的音频片段'):
                validate_result(job, result)
            result['evidence'][0].update(source='audio', end_s=1.1)
            with self.assertRaisesRegex(ValueError, '时间超出'):
                validate_result(job, result)
            result['evidence'][0]['end_s'] = .3
            del result['reasons']['audio_expression']
            with self.assertRaisesRegex(ValueError, '每项评分提供理由'):
                validate_result(job, result)

    def test_emotion_scene_fit_uses_current_and_past_user_utterances(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            _, paths = fixture(root)
            first, second = [job for job in prepare(*paths)['jobs'] if job['task'] == 'emotion_turn']
            body = request_body(second, root, [], 'fixture-audio')
            packet = json.loads(body['messages'][1]['content'][0]['text'])
            self.assertIn('user_context_evidence', packet['observations'])
            history, current = packet['context']['history'][0], packet['context']['turn']
            self.assertEqual(history['turn_id'], 'T1')
            self.assertEqual(history['user_text'], first['context']['turn']['user_text'])
            self.assertEqual(current['turn_id'], 'T2')
            result = example_result('emotion_turn', second['rubric'], 'r2', start=.1, end=.3, user_turn=current)
            citations = result['observations']['user_context_evidence']
            citations.append({'turn_id': 'T1', 'quote': '比我想的顺利'})
            self.assertEqual(validate_result(second, result)['observations']['user_context_evidence'], citations)
            citations[-1]['quote'] = history['reply_text']
            with self.assertRaisesRegex(ValueError, '用户原文'):
                validate_result(second, result)
            result = example_result('emotion_turn', first['rubric'], 'r1', start=.1, end=.3, user_turn=current)
            with self.assertRaisesRegex(ValueError, '当前或历史轮次'):
                validate_result(first, result)

    def test_assistant_audio_judges_omit_user_tts_controls(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            _, paths = fixture(root, {'tts_instruction': '用户读出失落感', 'tts_rate': .95})
            audited = {'emotion_turn', 'voice_turn', 'emotion_episode', 'voice_episode'}
            contexts = [job['context'] for job in prepare(*paths)['jobs'] if job['task'] in audited]
            self.assertEqual(len(contexts), 6)
            for context in contexts:
                packed = json.dumps(context, ensure_ascii=False)
                self.assertNotIn('tts_instruction', packed)
                self.assertNotIn('tts_rate', packed)
                self.assertIn('expected_intent', packed)

    def test_missing_turn_result_blocks_episode_instead_of_replacing_it_with_zero(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            _, paths = fixture(root)
            jobs = select_jobs(prepare(*paths)['jobs'], ['emotion_episode'], [])
            self.assertEqual([job['task'] for job in jobs], ['emotion_turn', 'emotion_turn', 'emotion_episode'])
            rows = run_batch(jobs, root, root, {}, {}, 5)
            self.assertEqual([row['status'] for row in rows], ['not_provided', 'not_provided', 'blocked_by_turn_results'])
            self.assertIsNone(summarize(rows)['emotion_episode']['metrics']['emotion_coherence']['mean'])

    def test_transition_request_and_result_share_boundary_feature_paths(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            _, paths = fixture(root)
            source = load(paths[1])
            source['replies'][0]['track'] = {
                'pitch_hz': {'first_center_s': .02, 'hop_s': .01, 'values': [200.0] * 97},
                'rms_dbfs': {'first_center_s': .0125, 'hop_s': .01, 'values': [-20.0] * 98},
            }
            paths[1].write_text(json.dumps(source, ensure_ascii=False), encoding='utf-8')
            job = next(job for job in prepare(*paths)['jobs'] if job['task'] == 'transition')
            request = request_body(job, root, [], 'fixture-audio')
            packet = json.loads(request['messages'][1]['content'][0]['text'])
            tracks = packet['context']['edge_tracks']
            self.assertEqual(tracks['left_tail']['pitch_hz']['hop_s'], .05)
            self.assertLess(tracks['left_tail']['pitch_hz']['first_center_s'], .45)
            self.assertGreater(tracks['right_head']['pitch_hz']['first_center_s'], .55)
            self.assertIn('edge_tracks.right_head.rms_dbfs', packet['allowed_acoustic_features'])
            self.assertNotIn('acoustic_features.right_initial_syllable_s', packet['allowed_acoustic_features'])
            result = example_result('transition', job['rubric'], 'r1', start=.43, end=.56)
            result['problem_spans'] = [{'ref_id': 'r1', 'start_s': .45, 'end_s': .55, 'issue': '停顿过长'}]
            self.assertEqual(validate_result(job, result)['problem_spans'], result['problem_spans'])
            result['evidence'][0]['feature'] = 'acoustic_features.right_initial_syllable_s'
            with self.assertRaisesRegex(ValueError, '未提供的声学特征'):
                validate_result(job, result)
            result['evidence'][0]['feature'] = 'audio'
            with self.assertRaisesRegex(ValueError, '至少须引用一项边界声学特征'):
                validate_result(job, result)

    def test_transition_accepts_decimal_roundoff_at_audio_clip_edges(self):
        with tempfile.TemporaryDirectory() as temp:
            _, paths = fixture(Path(temp))
            job = next(job for job in prepare(*paths)['jobs'] if job['task'] == 'transition')
            job['audio'][0].update(start_s=.25 + 1e-15, end_s=.75 - 1e-15)
            result = example_result('transition', job['rubric'], 'r1', start=.25, end=.75)
            self.assertEqual(validate_result(job, result)['status'], 'scored')
            result['evidence'][0]['start_s'] = .24999
            with self.assertRaisesRegex(ValueError, '时间超出'):
                validate_result(job, result)

    def test_transition_pace_uses_two_local_alignment_windows(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            _, paths = fixture(root)
            manifest, acoustics = (load(path) for path in paths[:2])
            syllables = [[{'start_s': .20, 'end_s': .25}, {'start_s': .26, 'end_s': .35},
                          {'start_s': .35, 'end_s': .44}],
                         [{'start_s': .56, 'end_s': .60}, {'start_s': .61, 'end_s': .65}]]
            for data, key in ((manifest, 'sentence_units'), (acoustics, 'sentences')):
                for row, units in zip(data['replies'][0][key], syllables):
                    row['syllables'] = units
            for path, data in zip(paths, (manifest, acoustics)):
                path.write_text(json.dumps(data, ensure_ascii=False), encoding='utf-8')
            job = next(job for job in prepare(*paths)['jobs'] if job['task'] == 'transition')
            request = request_body(job, root, [], 'fixture-audio')
            packet = json.loads(request['messages'][1]['content'][0]['text'])
            pace = packet['context']['local_pace']
            self.assertEqual(pace['left_tail']['window_s'], [.26, .44])
            self.assertEqual(pace['left_tail']['syllables_per_aligned_speech_s'], 11.11)
            self.assertEqual(pace['right_head']['syllables_per_aligned_speech_s'], 25)
            self.assertIn('local_pace.left_tail', packet['allowed_acoustic_features'])
            self.assertIn('在整体 reason 中交代语速对衔接的影响', request['messages'][0]['content'])

            result = example_result('transition', job['rubric'], 'r1', start=.43, end=.56)
            result['reason'] = '听到后句起声加快，局部音节率从 11.11 增到 25，衔接略显急促。'
            result['evidence'].extend([
                {**result['evidence'][0], 'feature': 'local_pace.left_tail', 'start_s': .26, 'end_s': .44},
                {**result['evidence'][0], 'feature': 'local_pace.right_head', 'start_s': .56, 'end_s': .65},
            ])
            checked = validate_result(job, result)
            self.assertEqual(checked['scores'], {'transition_naturalness': 4})
            self.assertEqual(checked['reason'], result['reason'])
            self.assertNotIn('pace', checked)
            result['evidence'][2].update(start_s=.26, end_s=.44)
            with self.assertRaisesRegex(ValueError, '局部窗口不重叠'):
                validate_result(job, result)
            result['scores']['pace_continuity'] = 3
            with self.assertRaisesRegex(ValueError, '指定键名'):
                validate_result(job, result)

    def test_unmapped_complete_reply_keeps_episode_ratings_pending(self):
        with tempfile.TemporaryDirectory() as temp:
            _, paths = fixture(Path(temp))
            manifest_path, features_path = paths[:2]
            for path in (manifest_path, features_path):
                source = load(path)
                source['replies'].append({**source['replies'][0], 'reply_id': 'unmapped'})
                path.write_text(json.dumps(source, ensure_ascii=False), encoding='utf-8')
            episode_jobs = [job for job in prepare(*paths)['jobs'] if job['task'].endswith('_episode')]
            self.assertEqual(len(episode_jobs), 3)
            self.assertTrue(all(job['skip_reason'] == 'unmapped_complete_replies' for job in episode_jobs))

    def test_loopback_stream_preserves_audio_coordinates_and_runs_all_tasks(self):
        received = []

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                payload = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                content = payload['messages'][1]['content']
                names, frame_counts = [], []
                if isinstance(content, list):
                    job_context = json.loads(content[0]['text'])
                    refs = [json.loads(item['text'].split('对应区间 ', 1)[1]) for item in content[1::2]]
                    for item in content[2::2]:
                        data = item['input_audio']['data'].split(',', 1)[1]
                        with wave.open(io.BytesIO(base64.b64decode(data)), 'rb') as wav:
                            frame_counts.append(wav.getnframes())
                    names = [ref['ref_id'] for ref in refs]
                    ref = refs[0]
                    result = example_result(job_context['task'], job_context['rubric'], ref['ref_id'],
                                            start=ref['start_s'], end=ref['end_s'],
                                            user_turn=job_context['context'].get('turn'))
                    if job_context['task'] in ('emotion_episode', 'voice_episode'):
                        other = refs[1]
                        result['evidence'].append({**result['evidence'][0], 'ref_id': other['ref_id'],
                                                   'start_s': other['start_s'], 'end_s': other['end_s']})
                else:
                    job_context = json.loads(content)
                    result = example_result(job_context['task'], job_context['rubric'], 'T1', quote='说得很好。')
                received.append((job_context, names, frame_counts))
                text = json.dumps(result, ensure_ascii=False)
                stream = [{'delta': {'content': text[:10]}}, {'delta': {'content': text[10:]}, 'finish_reason': 'stop'}]
                self.send_response(200)
                self.send_header('Content-Type', 'text/event-stream; charset=utf-8')
                self.end_headers()
                for choice in stream:
                    data = {'choices': [choice], 'id': 'loopback-test', 'model': payload['model']}
                    self.wfile.write(('data: ' + json.dumps(data, ensure_ascii=False) + '\n\n').encode('utf-8'))
                self.wfile.write(b'data: [DONE]\n\n')

        with tempfile.TemporaryDirectory() as temp, ThreadingHTTPServer(('127.0.0.1', 0), Handler) as server:
            root = Path(temp)
            _, paths = fixture(root)
            jobs = select_jobs(prepare(*paths)['jobs'], [], [])
            thread = Thread(target=server.serve_forever, daemon=True)
            thread.start()
            endpoint = f'http://127.0.0.1:{server.server_port}/chat/completions'
            backends = {mode: Backend(endpoint, f'fixture-{mode}', 'fixture-key') for mode in ('audio', 'text')}
            try:
                rows = run_batch(jobs, root, root, backends, None, 5)
                resumed = run_batch(jobs, root, root, backends, None, 5)
            finally:
                server.shutdown()
                thread.join()
            self.assertEqual(len(rows), 13)
            self.assertTrue(all(row['status'] == 'scored' for row in rows))
            self.assertEqual(resumed, rows)
            self.assertEqual(len(received), 13)
        transition = next(row for row in received if row[0]['task'] == 'transition')
        self.assertEqual(transition[2], [RATE // 2])
        episode = next(row for row in received if row[0]['task'] == 'emotion_episode')
        self.assertEqual(episode[1], ['r1', 'r2'])
        self.assertEqual(len(episode[0]['prior_turn_judgments']), 2)
        self.assertNotIn('raw_response', episode[0]['prior_turn_judgments'][0])
        persona = next(row for row in received if row[0]['task'] == 'persona_episode')
        self.assertEqual(persona[1], [])
