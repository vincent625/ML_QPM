"""A frozen outcome audit can veto waveform references, never target labels."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import pandas as pd

from qpm_reference_performance_gate import apply_performance_gate, FILENAME, MANIFEST


class PerformanceGateTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.frame = pd.DataFrame(dict(observation_id=["a", "b", "c", "d"],
            physical_run_id=["bad", "bad", "good", "old_failure"],
            reference_eligible=[True, True, True, False],
            qualification_status=["passed", "passed", "passed", "failed"],
            qualification_reasons=["", "", "", "below_chip_lane_total_read_criterion"],
            total_read_criterion_status=["passed", "passed", "passed", "below_threshold"],
            low_performance_trigger=[False, False, False, True]))

    def audit(self, rows, status="passed"):
        path = self.root / FILENAME
        pd.DataFrame(rows, columns=["physical_run_id", "low_performance", "reasons"]).to_csv(path, index=False)
        (self.root / MANIFEST).write_text(json.dumps(dict(status=status,
            csv_sha256=hashlib.sha256(path.read_bytes()).hexdigest())))
        return path

    def test_veto_all_siblings_without_reclassifying_target_or_mutating_input(self):
        old = self.frame.copy(deep=True)
        self.audit([dict(physical_run_id="bad", low_performance=True, reasons="short_reads"),
                    dict(physical_run_id="good", low_performance=False, reasons="")])
        result, meta = apply_performance_gate(self.frame, self.root)
        self.assertEqual(result.reference_eligible.tolist(), [False, False, True, False])
        self.assertEqual(meta["newly_excluded_reference_physical_runs"], 1)
        self.assertEqual(meta["newly_excluded_reference_observations"], 2)
        pd.testing.assert_frame_equal(old, self.frame)
        self.assertEqual(old.low_performance_trigger.tolist(), result.low_performance_trigger.tolist())
        self.assertEqual(old.total_read_criterion_status.tolist(), result.total_read_criterion_status.tolist())

    def test_changed_unvalidated_duplicate_or_unresolved_audit_rejected(self):
        path = self.audit([dict(physical_run_id="bad", low_performance=True)], status="failed")
        with self.assertRaises(ValueError): apply_performance_gate(self.frame, self.root)
        self.audit([dict(physical_run_id="bad", low_performance=True)])
        path.write_text(path.read_text() + "unknown,True,test\n")
        with self.assertRaises(ValueError): apply_performance_gate(self.frame, self.root)
        self.audit([dict(physical_run_id="bad", low_performance=True)] * 2)
        with self.assertRaises(ValueError): apply_performance_gate(self.frame, self.root)
        self.audit([dict(physical_run_id="bad", low_performance="unresolved")])
        with self.assertRaises(ValueError): apply_performance_gate(self.frame, self.root)

    def test_empty_audit_and_explicit_missing_audit(self):
        unchanged, meta = apply_performance_gate(self.frame, self.root)
        pd.testing.assert_frame_equal(unchanged, self.frame)
        self.assertFalse(meta["applied"])
        with self.assertRaises(ValueError):
            apply_performance_gate(self.frame, self.root, self.root / FILENAME)
        self.audit([])
        result, meta = apply_performance_gate(self.frame, self.root)
        self.assertEqual(result.reference_eligible.tolist(), self.frame.reference_eligible.tolist())
        self.assertTrue(meta["applied"])


if __name__ == "__main__": unittest.main()
