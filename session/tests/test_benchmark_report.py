from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmark_report import build, markdown
from calibrate_judges import class_agreement, compare_case, reviewed_rows, score_agreement
from evaluation_common import write_new_json
from prepare_judges import digest, prepare
from score_timing import distribution, overlap_rows, reply_playback
from test_judges import example_result, fixture


class TimingReportTests(unittest.TestCase):
    def test_reply_speech_does_not_include_another_reply_between_chunks(self):
        replies = [{'reply_id': 'r1', 'review_flags': [], 'playback_start_s': .5, 'playback_end_s': 1.4}]
        windows = {'r1': [(.5, .7), (1.2, 1.4)]}
        regions = [(.5, 1.4)]
        row = reply_playback(replies, regions, 1.4, windows)[0]
        self.assertAlmostEqual(row['speech_activity_s'], .4)
        self.assertAlmostEqual(row['speech_span_s'], .9)
        self.assertEqual(row['status'], 'virtual_acoustic_candidate')

    def test_overlap_counts_activity_from_both_sides_and_percentiles_are_interpolated(self):
        row = overlap_rows([{'start_s': 0, 'end_s': 2}], [(0, .4), (1, 1.4)], [(.2, 1.3)])[0]
        self.assertAlmostEqual(row['virtual_overlap_s'], .5)
        self.assertAlmostEqual(distribution([100, 200])['p90_ms'], 190)
        self.assertIsNone(distribution([])['p95_ms'])

    def test_pending_judge_scores_and_true_zero_metrics_are_distinct(self):
        manifest = {'episode': {'id': 'test'}, 'replies': []}
        artifacts = {'timing': {'interruptions': {'yield_rate': 0, 'assessable_overlap_count': 2, 'labeled_count': 2}},
                     'judge_inputs': {'jobs': [{'task': 'prosody', 'status': 'ready'}]}}
        report = build(manifest, artifacts, {}, {}, False)
        rows = {row['metric']: row for row in report['metrics']}
        self.assertEqual(rows['virtual_interrupt_yield_rate']['value'], 0)
        self.assertIsNone(rows['pitch']['value'])
        self.assertEqual(rows['pitch']['available'], 1)


class TransitionReportTests(unittest.TestCase):
    def test_reports_all_adjacent_pairs_in_reply_order_and_locates_abnormal_boundary(self):
        sentences = [{'id': f's{i}', 'text': f'第 {i} 句。'} for i in range(1, 5)]
        boundaries = [{'id': f'b{i}', 'left_unit_id': f's{i}', 'right_unit_id': f's{i + 1}',
                       'left_end_s': float(i), 'right_start_s': i + .2} for i in range(1, 4)]
        replies = [{'reply_id': 'r1', 'review_flags': [], 'asr': {'status': 'timestamped'},
                    'sentence_units': sentences, 'sentence_boundaries': boundaries},
                   {'reply_id': 'r2', 'review_flags': [], 'asr': {'status': 'timestamped'},
                    'sentence_units': [sentences[0]], 'sentence_boundaries': []}]
        jobs = [{'task_id': f'transition/r1/b{i}', 'task': 'transition', 'status': 'ready'} for i in (1, 2)]
        jobs.append({'task_id': 'transition/r1/b3', 'task': 'transition', 'status': 'skipped',
                     'skip_reason': 'alignment_requires_review'})
        span = {'ref_id': 'r1', 'start_s': 2.0, 'end_s': 2.2, 'issue': '停顿突兀'}
        results = [{'task_id': 'transition/r1/b2', 'status': 'scored', 'scores': {'transition_naturalness': 4},
                    'reason': '第二句收束后有突兀的停顿。', 'problem_spans': [span]},
                   {'task_id': 'transition/r1/b1', 'status': 'scored', 'scores': {'transition_naturalness': 5},
                    'reason': '衔接流畅。'}]
        manifest = {'episode': {'id': 'test', 'scenario_id': 'scenario'}, 'replies': replies}
        artifacts = {'judge_inputs': {'jobs': jobs}, 'judge_report': {'results': results}}
        report = build(manifest, artifacts, {}, {}, False)
        first, second = report['transition_by_reply']
        self.assertEqual((first['sentence_count'], first['boundary_count'], first['scored_count'],
                          first['abnormal_count']), (4, 3, 2, 1))
        self.assertEqual([(row['left']['index'], row['right']['index'], row['score'], row['is_abnormal'])
                          for row in first['boundaries']], [(1, 2, 5, False), (2, 3, 4, True), (3, 4, None, None)])
        self.assertEqual(first['boundaries'][1]['problem_spans'], [span])
        self.assertEqual(first['boundaries'][2]['status'], 'skipped')
        self.assertEqual(second['boundary_count'], 0)
        rendered = '\n'.join(markdown(report))
        self.assertIn('S2 → S3（第 2 句。 → 第 3 句。） | 4/5 | **异常**', rendered)
        self.assertIn('2.00–2.20 秒 停顿突兀', rendered)
        self.assertIn('只有一句，无相邻句界。', rendered)

        results[0]['scores']['transition_naturalness'] = 3
        results[0]['problem_spans'] = []
        report = build(manifest, artifacts, {}, {}, False)
        self.assertTrue(report['transition_by_reply'][0]['boundaries'][1]['is_abnormal'])

        results[0]['reason'] = '后一句起声太快，衔接明显急促。'
        report = build(manifest, artifacts, {}, {}, False)
        rendered = '\n'.join(markdown(report))
        self.assertNotIn('| 语速衔接 |', rendered)
        self.assertIn('后一句起声太快', rendered)


class ReliabilityTests(unittest.TestCase):
    def test_ordinal_agreement_and_constant_series(self):
        exact = score_agreement([(1, 1), (2, 2), (5, 5)])
        for key in ('spearman', 'quadratic_weighted_kappa', 'icc_absolute_agreement_single'):
            self.assertAlmostEqual(exact[key], 1)
            self.assertIsNone(score_agreement([(3, 3), (3, 3)])[key])
        shifted = score_agreement([(2, 1), (3, 2), (4, 3)])
        self.assertAlmostEqual(shifted['spearman'], 1)
        self.assertAlmostEqual(shifted['quadratic_weighted_kappa'], 4 / 7)
        self.assertAlmostEqual(shifted['icc_absolute_agreement_single'], 2 / 3)
        classes = class_agreement([('happy', 'happy'), ('neutral', 'neutral'), ('sad', 'neutral')])
        self.assertAlmostEqual(classes['accuracy'], 2 / 3)
        self.assertAlmostEqual(classes['macro_f1'], (1 + 2 / 3) / 3)

    def test_compare_and_export_require_independent_review_without_leaking_splits(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            _, paths = fixture(root)
            package_path, human_path, result_path = paths[2], root / 'human.json', root / 'judged.json'
            package = prepare(*paths)
            write_new_json(package_path, package)
            job = next(row for row in package['jobs'] if row['task'] == 'prosody')
            task_id = job['task_id']
            rating = example_result('prosody', job['rubric'], 'r1', start=.1, end=.2)
            fingerprint = digest(package_path)
            write_new_json(result_path, {'input_sha256': fingerprint, 'mode': 'imported', 'results': [{**rating, 'task_id': task_id}]})
            write_new_json(human_path, {'schema_version': '1.0', 'input_sha256': fingerprint, 'split': 'test',
                                        'annotators': [{'id': label, 'results': {task_id: rating}} for label in ('one', 'two')],
                                        'adjudicated': {task_id: rating}})
            case = compare_case(package_path, result_path, human_path, 'fixture-evaluator', .5)
            self.assertEqual(case['coverage']['paired_tasks'], 1)
            self.assertEqual(case['score_pairs'][0][1], (4, 4))
            self.assertTrue(case['locations'][0][1])
            rows = reviewed_rows([case], root / 'reviewed.jsonl')
            self.assertEqual(rows[0]['split'], 'test')
            self.assertEqual(rows[0]['audio'][0]['file'], 'r1.wav')
            with self.assertRaisesRegex(ValueError, '跨越数据划分'):
                reviewed_rows([case, {**case, 'split': 'train'}], root / 'reviewed.jsonl')
