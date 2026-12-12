import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from humdial_judges import (PROSODY_CHECKS, evidence_requirements, grouped_task, parse_grouped_response,
                            quality_context, result_metrics, run_grouped)


class HumDialJudgeTests(unittest.TestCase):
    def setUp(self):
        self.ref = {'ref_id': 'r1', 'role': 'reply', 'start_s': 0, 'end_s': 6}
        self.cues = [{'id': 'b1', 'window_s': [1.5, 2.5], 'left_end_s': 1.9, 'right_start_s': 2.1},
                     {'id': 'b2', 'window_s': [3.5, 4.5], 'left_end_s': 3.9, 'right_start_s': 4.1}]
        context = {'boundary_cues': self.cues[:1], 'sentence_cues': [
            {'aligned_units': [[0.8, 1.1, '今'], [1.1, 1.4, '天'], [1.4, 1.6, '去'], [1.6, 1.9, '吧']]}]}
        self.job = grouped_task('audio_quality_turn', 'r1', context, [self.ref])
        self.good = {'level': 'good', 'reason': '停顿清晰，语义自然接续。', 'evidence': [['r1', 1.6, 2.4]]}
        self.transition = {'boundary_id': 'b1', 'score': 4, 'reason': self.good['reason'],
                           'span': [1.6, 2.4], 'issue_types': []}
        self.prosody = {'checks': dict.fromkeys(PROSODY_CHECKS, 'pass'), 'issues': [], 'reason': self.good['reason']}

    def transitions(self, candidates, items):
        job = {**self.job, 'context': {**self.job['context'], 'boundary_cues': candidates}}
        result = result_metrics(job, {'prosody': self.prosody, 'transition_naturalness': {'boundaries': items}})
        self.assertEqual(result['prosody']['score'], 4)
        return result['transition_naturalness']

    def test_individual_transition_scores_preserve_reasons_and_report_worst(self):
        issue = {'boundary_id': 'b2', 'score': 1, 'reason': '从平稳语速切到抢拍，后句开头难以听清。',
                 'span': [3.7, 4.3], 'issue_types': ['pace']}
        result = self.transitions(self.cues, [issue, self.transition])
        self.assertEqual(result['score'], 2.5)
        self.assertEqual(result['worst_score'], 1)
        self.assertEqual(result['worst_boundary_ids'], ['b2'])
        self.assertEqual(result['scored_boundary_count'], 2)
        self.assertEqual(result['boundaries'][1], {**issue, 'status': 'scored'})

    def test_each_boundary_requires_one_localized_judgment(self):
        second = {**self.transition, 'boundary_id': 'b2', 'span': [3.7, 4.3]}
        for items in ([self.transition], [self.transition, self.transition, second],
                      [self.transition, {**second, 'boundary_id': 'unexpected'}],
                      [self.transition, {**second, 'reason': ' '}],
                      [self.transition, {**second, 'span': self.transition['span']}],
                      [self.transition, {**second, 'span': [4.0, 4.3]}]):
            with self.subTest(items=items):
                self.assertEqual(self.transitions(self.cues, items)['status'], 'failed')

    def test_unscorable_boundary_has_reason_but_does_not_affect_mean(self):
        unknown = {'boundary_id': 'b2', 'score': None, 'reason': '切分重叠，无法判断后句起声。',
                   'span': [], 'issue_types': []}
        unavailable = {**self.cues[1], 'window_s': None}
        result = self.transitions([self.cues[0], unavailable], [self.transition, unknown])
        self.assertEqual(result['score'], 4)
        self.assertEqual(result['boundary_count'], 2)
        self.assertEqual(result['scored_boundary_count'], 1)
        self.assertEqual(result['boundaries'][1], {**unknown, 'status': 'insufficient_evidence'})

    def test_transition_context_keeps_candidates_and_summarizes_local_pace(self):
        units = [
            {'id': 's1', 'text': 'One two', 'start_s': 1, 'end_s': 1.9,
             'words': [{'text': 'One', 'start_s': 1.2, 'end_s': 1.4},
                       {'text': 'two', 'start_s': 1.55, 'end_s': 1.8}]},
            {'id': 's2', 'text': 'Three four', 'start_s': 2.1, 'end_s': 3.9,
             'words': [{'text': 'Three', 'start_s': 2.1, 'end_s': 2.25},
                       {'text': 'four', 'start_s': 2.3, 'end_s': 2.48}]},
            {'id': 's3', 'text': 'Five', 'start_s': 4.1, 'end_s': 5},
        ]
        first = {**self.cues[0], 'left_unit_id': 's1', 'right_unit_id': 's2'}
        second = {**self.cues[1], 'left_unit_id': 's2', 'right_unit_id': 's3', 'window_s': None}
        reply = {'asr': {'text': 'One two. Three four. Five.'},
                 'sentence_units': units, 'sentence_boundaries': [first, second]}
        result = quality_context(reply, {'boundaries': [{**first, 'estimated_pause_s': .2}]})
        before, after = result['boundary_cues']
        self.assertEqual(before['local_pace']['left_tail']['word_count'], 2)
        self.assertEqual(before['local_pace']['right_head']['word_count'], 2)
        self.assertEqual(before['estimated_pause_s'], .2)
        self.assertEqual(after['id'], 'b2')
        self.assertIsNone(after['window_s'])

    def test_severity_and_insufficient_evidence_are_independent(self):
        checks = {**self.prosody['checks'], 'pause': 'problem'}
        issues = [{'checks': ['pause'], 'severity': 'clear', 'span': [1, 2], 'reason': '短语中间停住，造成局部断续。'}]
        result = result_metrics(self.job, {'prosody': {**self.prosody, 'checks': checks, 'issues': issues},
                                          'transition_naturalness': {'boundaries': [
                                              {**self.transition, 'score': None, 'span': [],
                                               'reason': '后句起声无法辨认。'}]}})
        self.assertEqual(result['prosody']['score'], 3)
        self.assertEqual(result['transition_naturalness']['status'], 'insufficient_evidence')
        self.assertNotIn('score', result['transition_naturalness'])

    def test_prosody_does_not_count_overlapping_reports_twice(self):
        checks = {**self.prosody['checks'], 'pause': 'problem', 'pace': 'problem', 'ending': 'problem'}
        issues = [{'checks': ['pause'], 'severity': 'clear', 'span': [1, 2], 'reason': '句中异常停顿。'},
                  {'checks': ['pace'], 'severity': 'minor', 'span': [1.5, 2.5], 'reason': '停顿打断节奏。'},
                  {'checks': ['ending'], 'severity': 'minor', 'span': [3, 4], 'reason': '句尾收束略急。'}]
        result = result_metrics(self.job, {'prosody': {**self.prosody, 'checks': checks, 'issues': issues}})
        self.assertEqual(result['prosody']['score'], 2)
        self.assertEqual(result['prosody']['deduction'], 3)

    def test_prosody_highlight_must_match_aligned_phrase(self):
        highlight = {'phrase': '今天', 'span': [.75, 1.45], 'effect': '用重音凸显时间安排。'}
        row = {**self.prosody, 'highlight': highlight}
        self.assertEqual(result_metrics(self.job, {'prosody': row})['prosody']['score'], 5)
        row['highlight'] = {**highlight, 'span': [2.5, 3.5]}
        result = result_metrics(self.job, {'prosody': row})['prosody']
        self.assertEqual(result['score'], 4)
        self.assertEqual(result['adjustment'], 'standout_not_supported_by_alignment')

    def test_prosody_standout_subcheck_does_not_bypass_highlight_validation(self):
        checks = {**self.prosody['checks'], 'stress': 'standout'}
        row = {**self.prosody, 'checks': checks}
        result = result_metrics(self.job, {'prosody': row})['prosody']
        self.assertEqual(result['checks']['stress'], 'pass')
        self.assertEqual(result['score'], 4)
        row['highlight'] = {'phrase': '今天', 'span': [.75, 1.45], 'effect': '用重音凸显时间安排。'}
        self.assertEqual(result_metrics(self.job, {'prosody': row})['prosody']['score'], 5)

    def test_prosody_cannot_deduct_without_locatable_issue(self):
        checks = {**self.prosody['checks'], 'stress': 'problem'}
        result = result_metrics(self.job, {'prosody': {**self.prosody, 'checks': checks}})
        self.assertEqual(result['prosody']['status'], 'failed')
        checks = dict.fromkeys(PROSODY_CHECKS, 'unknown')
        result = result_metrics(self.job, {'prosody': {**self.prosody, 'checks': checks}})
        self.assertEqual(result['prosody']['status'], 'insufficient_evidence')

    def test_resume_requests_only_failed_metric(self):
        requests = []
        transition = {'boundaries': [self.transition]}
        prosody = self.prosody

        class Judge:
            model = 'fake'

            def request(self, job, root, dependencies, timeout):
                keys = list(job['rubric'])
                requests.append(keys)
                metrics = ({'prosody': prosody, 'transition_naturalness': {'boundaries': []}} if len(requests) == 1
                           else {'transition_naturalness': transition})
                return json.dumps(metrics), self.model, f'id{len(requests)}'

        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)
            judge = Judge()
            first, = run_grouped([self.job], path, path, judge, retry_failed=False)
            self.assertEqual(first['status'], 'partial')
            self.assertEqual(first['scores'], {'prosody': 4})
            second, = run_grouped([self.job], path, path, judge, retry_failed=True)
            self.assertEqual(second['scores'], {'prosody': 4, 'transition_naturalness': 4})
            self.assertEqual([item['request_id'] for item in second['attempts']], ['id1', 'id2'])
        self.assertEqual(requests, [['prosody', 'transition_naturalness'], ['transition_naturalness']])

    def test_single_sentence_has_one_score(self):
        job = grouped_task('audio_quality_turn', 'r1', {'boundary_cues': []}, [self.ref],
                           omitted={'transition_naturalness': 'single_sentence'})
        self.assertEqual(set(job['rubric']), {'prosody'})

    def test_scene_fit_uses_user_quote_from_the_correct_turn(self):
        turn = {'turn_id': 'T01', 'user_text': '我刚错过了火车。'}
        job = grouped_task('emotion_turn', 'T01', {'turn': turn, 'history': []}, [self.ref])
        result = result_metrics(job, {'scene_fit': {**self.good, 'evidence': [['T01', '刚错过了火车']]}})
        self.assertEqual(result['scene_fit']['score'], 4)
        result = result_metrics(job, {'scene_fit': {**self.good, 'evidence': [['T02', '刚错过了火车']]}})
        self.assertEqual(result['scene_fit']['status'], 'failed')

    def test_text_evidence_contract_uses_verifiable_quotes_from_correct_role(self):
        turn = {'turn_id': 'T01', 'reply_id': 'r1', 'user_text': '我刚错过了火车。下一班还没到。',
                'reply_text': '我们一起查一下。'}
        emotion = grouped_task('emotion_turn', 'T01', {'turn': turn, 'history': []}, [self.ref])
        persona = grouped_task('persona_episode', 'episode', {'turns': [turn]})
        contract = evidence_requirements(emotion)
        self.assertEqual(contract['scene_fit']['options']['T01.2'], ['T01', '下一班还没到。'])
        self.assertEqual(contract['text_audio_match']['allowed_reply_ids'], ['r1'])
        selected = result_metrics(persona, {'persona_adherence': {**self.good, 'quote_ids': ['T01.1']}})
        self.assertEqual(selected['persona_adherence']['evidence'], [['T01', '我们一起查一下。']])
        invalid = result_metrics(persona, {'persona_adherence': {**self.good, 'quote_ids': ['T01.2']}})
        self.assertEqual(invalid['persona_adherence']['status'], 'failed')

        legacy = result_metrics(emotion, {'scene_fit': {**self.good, 'evidence': [
            ['user_T01', '刚错过了火车'], ['r1', '我们一起查一下'], ['r1', 0.2, 0.4]]}})
        self.assertEqual(legacy['scene_fit']['evidence'], [['T01', '刚错过了火车']])
        wrong_source = result_metrics(emotion, {'scene_fit': {**self.good, 'evidence': [['r1', '我们一起查一下']]}})
        self.assertEqual(wrong_source['scene_fit']['status'], 'failed')

    def test_timbre_contract_accepts_only_an_existing_window_pair(self):
        windows = {'windows': [{'id': 'w001', 'start_s': 0.0, 'end_s': 2.5},
                               {'id': 'w002', 'start_s': 1.0, 'end_s': 3.5},
                               {'id': 'w003', 'start_s': 2.0, 'end_s': 4.5}],
                   'pairs': [{'window_ids': ['w001', 'w002']}]}
        job = grouped_task('voice_turn', 'T01', {'speaker_windows': windows}, [self.ref])
        self.assertEqual(evidence_requirements(job)['timbre_consistency']['example'], ['w001', 'w002'])
        for form in ({'window_ids': ['w002', 'w001']}, {'evidence': [['w001', 'w002']]},
                     {'evidence': [['r1', 0, 2.5], ['r1', 1, 3.49]]}):
            result = result_metrics(job, {'timbre_consistency': {**self.good, **form}})
            self.assertEqual(result['timbre_consistency']['evidence'], [['w001', 0.0, 2.5], ['w002', 1.0, 3.5]])
        for form in ({'window_ids': ['w001', 'w003']},
                     {'evidence': [['r1', 0, 2.5], ['r1', 1.15, 3.4]]},
                     {'evidence': [['different_reply', 0, 2.5], ['r1', 1, 3.5]]}):
            result = result_metrics(job, {'timbre_consistency': {**self.good, **form}})
            self.assertEqual(result['timbre_consistency']['status'], 'failed')

    def test_audio_evidence_keeps_only_current_reply_and_allows_rounding(self):
        job = grouped_task('voice_turn', 'T01', {}, [{**self.ref, 'end_s': 3.589}])
        result = result_metrics(job, {'voice_fit': {**self.good, 'reply_spans': [
            ['previous_reply', 0, 1], ['r1', 2, 3.6]]}})
        self.assertEqual(result['voice_fit']['evidence'], [['r1', 2, 3.589]])
        invalid = result_metrics(job, {'voice_fit': {**self.good, 'reply_spans': [['r1', 2, 4.0]]}})
        self.assertEqual(invalid['voice_fit']['status'], 'failed')

    def test_grouped_json_allows_a_fence_without_guessing_malformed_data(self):
        self.assertEqual(parse_grouped_response('  ```JSON\n{"first": true}\n```  '), {'first': True})
        with self.assertRaisesRegex(ValueError, '无效 JSON.*中文引号'):
            parse_grouped_response('{"first": true,}')
