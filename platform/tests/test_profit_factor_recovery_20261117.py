from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

REPO = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('recovery', REPO / 'scripts/recover_profit_factor_increment_20261117.py')
recovery = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(recovery)


class FactorRecoveryTests(unittest.TestCase):
    def test_only_three_original_unused_cases_can_fit(self):
        plan = json.loads((REPO / 'plans/P08_FACTOR_INCREMENT_RECOVERY_20261117.json').read_bytes())
        plan['state'] = 'FROZEN'
        recovery.validate(plan)
        plan['remaining_case_ids'][0] = 'f1-compact-ridge-h5'
        with self.assertRaisesRegex(ValueError, 'ONLY_ORIGINAL_UNUSED_CASES'):
            recovery.validate(plan)

    def test_clean_cache_estimate_excludes_dirty_writeback_and_shared_memory(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'memory.limit_in_bytes').write_text('1000')
            (root / 'memory.usage_in_bytes').write_text('950')
            (root / 'memory.stat').write_text('total_cache 500\ntotal_rss 450\ntotal_dirty 30\ntotal_writeback 20\ntotal_shmem 40\n')
            state = recovery.memory_snapshot(root)
            self.assertEqual(state['clean_file_cache_estimate_bytes'], 410)
            self.assertEqual(state['estimated_headroom_with_clean_file_cache_bytes'], 460)
            self.assertFalse(state['cache_cleared'])
            self.assertFalse(state['system_limits_changed'])

    def test_model_fit_is_blocked_in_parity(self):
        with self.assertRaisesRegex(ValueError, 'MODEL_FIT_FORBIDDEN'):
            recovery.forbidden()


if __name__ == '__main__':
    unittest.main()
