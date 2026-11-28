"""Regression checks for the bounded P08 orchestration and derived input grid."""
from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import sys
from types import SimpleNamespace


REPO = Path(__file__).resolve().parents[1]
MODULE = importlib.util.spec_from_file_location(
    'profit_factor_increment', REPO / 'scripts/run_profit_factor_increment_20261116.py')
runner = importlib.util.module_from_spec(MODULE)
MODULE.loader.exec_module(runner)


class ProfitFactorIncrementTests(unittest.TestCase):
    def setUp(self):
        self.plan = json.loads((REPO / 'plans/P08_FACTOR_INCREMENT_20261116.json').read_bytes())
        self.plan['state'] = 'FROZEN'

    def test_declared_pairing_and_attempt_limit(self):
        runner.validate_plan(self.plan)
        invalid = copy.deepcopy(self.plan)
        invalid['maximum_new_fits'] = 7
        with self.assertRaisesRegex(ValueError, 'SIX_ATTEMPT_BUDGET'):
            runner.validate_plan(invalid)
        invalid = copy.deepcopy(self.plan)
        invalid['cases'][1]['segments']['test'][0] = '2024-07-02'
        with self.assertRaisesRegex(ValueError, 'PAIRED_WINDOWS'):
            runner.validate_plan(invalid)

    def test_rejects_unfrozen_and_live_authority(self):
        self.plan['state'] = 'DRAFT'
        with self.assertRaisesRegex(ValueError, 'PLAN_FROZEN'):
            runner.validate_plan(self.plan)
        self.plan['state'] = 'FROZEN'
        self.plan['live_trading_enabled'] = True
        with self.assertRaisesRegex(ValueError, 'RESEARCH_AUTHORITY'):
            runner.validate_plan(self.plan)

    def test_specs_use_identical_data_and_exact_feature_order(self):
        control = runner.case_spec(self.plan, self.plan['cases'][0], 'a' * 64)
        increment = runner.case_spec(self.plan, self.plan['cases'][1], 'a' * 64)
        self.assertEqual(control['preparation_root'], increment['preparation_root'])
        self.assertEqual(control['segments'], increment['segments'])
        self.assertEqual(control['factor_ids'], list(runner.NATIVE9))
        self.assertEqual(len(increment['factor_ids']), 27)
        self.assertEqual(increment['factor_ids'][:9], ['native9.' + x for x in runner.NATIVE9])
        self.assertEqual(increment['factor_ids'][9:], ['alpha158.' + x for x in runner.ALPHA_COLUMNS])

    def test_environment_pins_safety_threads_and_memory(self):
        environment = runner.environment(self.plan)
        self.assertEqual(environment['LIVE_TRADING_ENABLED'], 'false')
        self.assertEqual(environment['OMP_NUM_THREADS'], '2')
        self.assertEqual(environment['QTRADE_COMBINATORIAL_MAX_RSS_BYTES'], str(6 * 1024**3))

    def test_joined_panel_preserves_missing_values_and_checks_overlap(self):
        import pandas as pd

        with tempfile.TemporaryDirectory() as directory:
            roots = [Path(directory) / 'a', Path(directory) / 'b']
            for root in roots:
                root.mkdir()
            dates = ['2024-01-02', '2024-01-03']
            index = pd.MultiIndex.from_product([pd.to_datetime(dates), ['SH600000', 'SZ000001']],
                                               names=['datetime', 'instrument'])
            values = pd.DataFrame({'x': [1.0, float('nan'), 3.0, 4.0]}, index=index)
            values.iloc[:2].to_parquet(roots[0] / 'table.parquet')
            values.to_parquet(roots[1] / 'table.parquet')
            joined = runner.joined_panel(roots, 'table.parquet', ['SH600000'], dates)
            self.assertTrue(joined.equals(values.loc[index.get_level_values('instrument') == 'SH600000']))
            mutated = values.copy()
            mutated.iloc[0, 0] = 99
            mutated.to_parquet(roots[1] / 'table.parquet')
            with self.assertRaisesRegex(ValueError, 'PARENT_OVERLAP_VALUES'):
                runner.joined_panel(roots, 'table.parquet', ['SH600000'], dates)

    def test_missing_source_grid_is_rejected(self):
        import pandas as pd

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            index = pd.MultiIndex.from_tuples([(pd.Timestamp('2024-01-02'), 'SH600000')],
                                               names=['datetime', 'instrument'])
            pd.DataFrame({'x': [1.0]}, index=index).to_parquet(root / 'table.parquet')
            with self.assertRaisesRegex(ValueError, 'DERIVED_COMPLETE_GRID'):
                runner.joined_panel([root], 'table.parquet', ['SH600000'],
                                   ['2024-01-02', '2024-01-03'])

    def test_native9_and_alpha_share_one_provider_and_canonical_chunk_grid(self):
        import pandas as pd

        with patch.object(sys, 'path', [str(REPO / 'src'), *sys.path]):
            from qtrade.research.qlib_core import features
            from qtrade.research import library_factors

        calls = []

        def evaluate(provider, symbols, index, definition):
            calls.append((provider, symbols, index, definition['id']))
            frame = pd.DataFrame({definition['id']: 1.0}, index=index, dtype='float32')
            frame.attrs['nonfinite_to_missing'] = 2 if definition['id'] == 'native9' else 1
            return frame

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            prepared = root / 'prepared-mainboard-v1'
            prepared.mkdir()
            runner.once(prepared / 'derivation-contract.json', {
                'decision_sessions': ['2024-01-02', '2024-01-03'],
                'instruments': ['SH600000', 'SZ000001'],
            })
            output = root / 'chunk.parquet'
            with patch.object(library_factors, 'NATIVE_SOURCES', {}), \
                    patch.object(features, 'descriptor', side_effect=lambda name: {'id': name}), \
                    patch.object(features, 'evaluate', side_effect=evaluate), \
                    patch.dict(sys.modules, {'qlib': SimpleNamespace(init=lambda **kwargs: None)}):
                runner.alpha_chunk({'root': str(root)}, '2024-01-02', '2024-01-03', output)
            self.assertEqual([row[3] for row in calls], ['alpha158', 'native9'])
            self.assertEqual(calls[0][0], calls[1][0])
            self.assertEqual(calls[0][1], calls[1][1])
            self.assertIs(calls[0][2], calls[1][2])
            self.assertTrue(pd.read_parquet(output).index.equals(
                pd.read_parquet(root / 'chunk-native9.parquet').index))
            self.assertEqual(runner.read(Path(str(output) + '.json'))['native9_nonfinite_to_missing'], 2)

    def test_report_uses_separate_output_and_pairs_costed_execution_months(self):
        import pandas as pd

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / 'sealed-study'
            output = Path(directory) / 'readonly-report'
            recovery = Path(directory) / 'separate-recovery'
            self.plan['root'] = str(root)
            case_roots = {self.plan['cases'][1]['id']: str(recovery)}
            (root / 'specs').mkdir(parents=True)
            for case in self.plan['cases']:
                run_root = Path(case_roots.get(case['id'], root / 'runs' / case['id']))
                run_root.mkdir(parents=True)
                spec = runner.case_spec(self.plan, case, 'a' * 64)
                runner.once(root / 'specs' / (case['id'] + '.json'), spec)
                runner.once(run_root / 'spec.json', spec)
                slots, files = [], {}
                for segment in ['valid', 'test']:
                    relative = 'portfolios/' + segment + '-' + runner.POLICY + '/report.parquet'
                    path = run_root / relative
                    path.parent.mkdir(parents=True)
                    increment = case['group'] == 'compact'
                    frame = pd.DataFrame({'return': [0.02, 0.01] if increment else [0.01, 0.01],
                                          'cost': [0.001, 0.003] if increment else [0.001, 0.001]},
                                         index=pd.to_datetime(['2024-01-31', '2024-02-01']))
                    frame.to_parquet(path)
                    files[relative] = {'sha256': runner.sha(path), 'bytes': path.stat().st_size}
                    net = float((1 + frame['return'] - frame['cost']).prod() - 1)
                    slots.append({'segment': segment, 'policy_id': runner.POLICY,
                                  'state': 'COMPLETE_RESEARCH_ONLY',
                                  'metrics': {'total_return_net': net}, 'market_excess_total_return_net': net})
                if case['id'] == self.plan['cases'][3]['id']:
                    slots[1].update(state='REJECTED', metrics=None, market_excess_total_return_net=None)
                provenance = {'original_training_root': 'original-failed-fit',
                              'original_recorder_state': 'FAILED', 'new_model_fit_calls': 0}
                runner.once(run_root / 'result.json', {'run_id': case['id'], 'portfolio_runs': slots,
                    'market_benchmarks': {}, 'files': files,
                    **(provenance if case['id'] in case_roots else {})})
            before = {path: runner.sha(path) for folder in (root, recovery)
                      for path in folder.rglob('*') if path.is_file()}
            with patch('scripts.audit_minimal_heads_20261114.audit_run', return_value={}), \
                    patch.object(runner, 'invoke', side_effect=AssertionError('REPORT_MUST_ONLY_READ')):
                runner.report(self.plan, output, case_roots)
            report = runner.read(output / 'factor-comparison.json')
            blocks = [row for row in report['net_time_block_pairs'] if row['fold'] == 1 and row['segment'] == 'test']
            self.assertEqual([row['month'] for row in blocks], ['2024-01', '2024-02'])
            self.assertEqual(report['case_roots'][self.plan['cases'][1]['id']], str(recovery))
            recovered_row = next(row for row in report['rows'] if row['case_id'] in case_roots)
            self.assertEqual(recovered_row['recovery_provenance']['original_recorder_state'], 'FAILED')
            self.assertEqual(recovered_row['recovery_provenance']['new_model_fit_calls'], 0)
            self.assertAlmostEqual(blocks[0]['increment_minus_control_net_return'], 0.01)
            self.assertAlmostEqual(blocks[1]['increment_minus_control_net_return'], -0.002)
            rejected = [row for row in report['pairs'] if row['fold'] == 2 and row['segment'] == 'test'][0]
            self.assertIsNone(rejected['increment_minus_control_net_return'])
            self.assertTrue(all(row['increment_minus_control_net_return'] is None
                                for row in report['net_time_block_pairs']
                                if row['fold'] == 2 and row['segment'] == 'test'))
            self.assertEqual(before, {path: runner.sha(path) for folder in (root, recovery)
                                      for path in folder.rglob('*') if path.is_file()})
            self.assertFalse((root / 'factor-report-v1').exists())
            wrong_case = {self.plan['cases'][1]['id']: str(root / 'runs' / self.plan['cases'][0]['id'])}
            with patch('scripts.audit_minimal_heads_20261114.audit_run', return_value={}), \
                    self.assertRaisesRegex(ValueError, 'REPORT_CASE_SPEC_BINDING'):
                runner.report(self.plan, Path(directory) / 'wrong-case-report', wrong_case)


if __name__ == '__main__':
    unittest.main()
