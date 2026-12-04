from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from compare_benchmark import compare, summarize_metric
from evaluation_common import write_new_json


MOS = ('utmos22_mean', 'reply', 'MOS')


class CompareTests(unittest.TestCase):
    def test_only_matched_trials_contribute_and_scenarios_are_equally_weighted(self):
        slots = [('one', 1), ('one', 2), ('two', 1), ('three', 1), ('four', 1), ('five', 1)]
        scores = {'a': [1, 3, 4, 1, 2, 3], 'b': [3, 3, 4, 2, 2, 4]}
        cases = {}
        for model_id, values in scores.items():
            for (scene, trial), value in zip(slots, values):
                cases[model_id, scene, trial] = {'status': 'completed', 'scenario_protocol': scene,
                                                'metrics': {MOS: {'value': value, 'count': 5, 'protocol': 'v1'}}}
        cases['b', 'three', 1]['scenario_protocol'] = 'different-input'
        cases['b', 'four', 1]['metrics'][MOS]['protocol'] = 'v2'
        del cases['b', 'five', 1]
        result = summarize_metric(MOS, scores, cases, slots)
        self.assertEqual(result['matched_scenarios'], 2)
        self.assertEqual(len(result['matched_trials']), 3)
        self.assertEqual(result['models'][0]['matched_scenario_mean'], 3)
        self.assertEqual(result['models'][1]['matched_scenario_mean'], 3.5)
        self.assertEqual(result['models'][0]['valid_items_in_matched_trials'], 15)
        self.assertEqual(result['exclusions'], {'scenario_inputs_or_playback_timing_differ': 1,
                                                'metric_protocol_differs_or_is_unknown': 1,
                                                'missing_or_incomplete_report': 1})

    def test_comparison_reads_artifact_provenance_and_rejects_duplicate_capture(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / 'audio.wav').write_bytes(b'test stimulus')
            write_new_json(root / 'config.json', {'clips': [{'id': 'clip'}]})
            write_new_json(root / 'summary.json', {})
            models, runs = [], []
            for number, score in enumerate((3, 4), 1):
                directory = root / f'run{number}'
                directory.mkdir()
                model_id = f'm{number}'
                episode = {'id': f'r{number}', 'scenario_id': 'same', 'model': model_id, 'voice': None,
                           'test_mode': False, 'status': 'completed'}
                write_new_json(directory / 'evaluation_input.json', {
                    'episode': episode, 'sources': {'summary': '../summary.json'}, 'user_clips': [
                        {'id': 'clip', 'audio': '../audio.wav', 'after': 'response_end', 'events': []}]})
                write_new_json(directory / 'naturalness.json', {
                    'episode': episode, 'diagnostic': False, 'metric': 'utmos22_strong', 'implementation': 'v1',
                    'backend': {}, 'min_duration_s': 1})
                write_new_json(directory / 'benchmark_report.json', {
                    'schema_version': '1.0', 'episode': episode, 'diagnostic': False,
                    'files': {'evaluation_input': 'evaluation_input.json', 'naturalness': 'naturalness.json'},
                    'metrics': [{'metric': MOS[0], 'scope': MOS[1], 'unit': MOS[2], 'value': score,
                                 'source': 'naturalness', 'count': 1}]})
                models.append({'id': model_id, 'model': model_id, 'voice': None})
                runs.append({'model_id': model_id, 'scenario_id': 'same', 'trial': 1,
                             'report': f'run{number}/benchmark_report.json'})
            plan = {'schema_version': '1.0', 'models': models, 'scenarios': [{'id': 'same', 'trials': 2}], 'runs': runs}
            write_new_json(root / 'plan.json', plan)
            result = compare(root / 'plan.json', root / 'comparison.json')
            self.assertEqual(result['status_counts'], {'completed': 2, 'missing_report': 2})
            self.assertEqual(result['metrics'][0]['matched_scenarios'], 1)
            self.assertEqual(result['metrics'][0]['models'][1]['matched_scenario_mean'], 4)
            plan['runs'].append({**runs[0], 'trial': 2})
            write_new_json(root / 'duplicate.json', plan)
            with self.assertRaisesRegex(ValueError, '同一次采集不可重复'):
                compare(root / 'duplicate.json', root / 'comparison.json')
