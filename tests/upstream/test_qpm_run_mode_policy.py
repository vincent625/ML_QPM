"""Run-mode eligibility does not erase outcomes or suppress low-read review."""
from copy import deepcopy
import json
import unittest

import pandas as pd

from qpm_run_mode_policy import apply_run_mode_policy, barcode_qpm_policy


def trigger(*, dropout=False, imbalance=False, low=False, peer=False):
    reasons = (["barcode_dropout"] if dropout else []) + (["barcode_imbalance"] if imbalance else [])
    if low:
        reasons.append("below_chip_lane_total_read_criterion")
    if peer:
        reasons.append("low_peer_relative_performance")
    return dict(has_dropout=dropout, has_imbalance=imbalance,
                has_low_yield_candidates=dropout or imbalance,
                has_overrepresented_candidates=imbalance,
                below_chip_lane_read_criterion=low,
                low_outcomes=["total_reads"] if peer else [],
                reasons=reasons, run_qpm=bool(reasons),
                chip_lane_read_criterion={"nested": {"unchanged": True}})


class BarcodeQpmPolicyTests(unittest.TestCase):
    def test_sample_mode_is_eligible_after_whitespace_and_case_normalization(self):
        for value in ["sampleToReport", " SAMPLEToreport "]:
            with self.subTest(value=value):
                result = barcode_qpm_policy(value)
                self.assertTrue(result["enabled"])
                self.assertEqual(result["run_mode"], "sampleToReport")
                self.assertEqual(result["status"], "eligible_sample_to_report")

    def test_library_mode_is_not_applicable(self):
        result = barcode_qpm_policy(" LIBRARYTOREPORT ")
        self.assertFalse(result["enabled"])
        self.assertEqual(result["run_mode"], "libraryToReport")
        self.assertEqual(result["status"], "not_applicable_library_to_report")

    def test_unknown_and_missing_modes_fail_closed_and_are_json_safe(self):
        for value in [None, "", "Not recorded", "unknown", "NaN", float("nan"),
                      pd.NA, "futureWorkflow", "sample_to_report", True, 1]:
            with self.subTest(value=str(value)):
                result = barcode_qpm_policy(value)
                self.assertFalse(result["enabled"])
                self.assertEqual(result["status"], "unresolved_run_mode")
                json.dumps(result, allow_nan=False)

    def test_unknown_nonmissing_value_is_retained_without_guessing(self):
        result = barcode_qpm_policy(" futureWorkflow ")
        self.assertEqual(result["run_mode"], "futureWorkflow")
        self.assertFalse(result["enabled"])

    def test_library_dropout_and_imbalance_screen_is_retained_not_executed(self):
        original = trigger(dropout=True, imbalance=True)
        result = apply_run_mode_policy(original, "libraryToReport")
        self.assertTrue(result["has_dropout"])
        self.assertTrue(result["has_imbalance"])
        self.assertTrue(result["has_low_yield_candidates"])
        self.assertTrue(result["has_overrepresented_candidates"])
        self.assertEqual(result["screening_reasons"], original["reasons"])
        self.assertEqual(result["suppressed_barcode_qpm_reasons"], original["reasons"])
        self.assertEqual(result["reasons"], [])
        self.assertFalse(result["run_qpm"])
        self.assertFalse(result["run_historical_qpm_audit"])

    def test_sample_dropout_and_imbalance_activate_qpm(self):
        for kwargs in [dict(dropout=True), dict(imbalance=True), dict(dropout=True, imbalance=True)]:
            original = trigger(**kwargs)
            result = apply_run_mode_policy(original, "sampleToReport")
            self.assertTrue(result["run_qpm"])
            self.assertTrue(result["barcode_qpm_enabled"])
            self.assertTrue(result["run_historical_qpm_audit"])
            self.assertEqual(result["reasons"], original["reasons"])
            self.assertEqual(result["suppressed_barcode_qpm_reasons"], [])

    def test_low_performance_branch_remains_enabled_in_all_modes(self):
        for mode in ["sampleToReport", "libraryToReport", None, "futureWorkflow"]:
            for kwargs in [dict(low=True), dict(peer=True), dict(low=True, peer=True)]:
                with self.subTest(mode=mode, kwargs=kwargs):
                    original = trigger(dropout=True, imbalance=True, **kwargs)
                    result = apply_run_mode_policy(original, mode)
                    self.assertTrue(result["run_qpm"])
                    self.assertTrue(result["run_historical_qpm_audit"])
                    self.assertEqual(result["low_outcomes"], original["low_outcomes"])
                    self.assertEqual(result["below_chip_lane_read_criterion"], original["below_chip_lane_read_criterion"])
                    if mode != "sampleToReport":
                        self.assertNotIn("barcode_dropout", result["reasons"])
                        self.assertNotIn("barcode_imbalance", result["reasons"])
                        self.assertFalse(result["barcode_qpm_enabled"])

    def test_unflagged_sample_retains_independent_audit_only(self):
        result = apply_run_mode_policy(trigger(), "sampleToReport")
        self.assertFalse(result["run_qpm"])
        self.assertTrue(result["run_historical_qpm_audit"])

    def test_unflagged_library_does_not_run_audit(self):
        result = apply_run_mode_policy(trigger(), "libraryToReport")
        self.assertFalse(result["run_qpm"])
        self.assertFalse(result["run_historical_qpm_audit"])

    def test_unknown_mode_does_not_execute_a_barcode_trigger(self):
        result = apply_run_mode_policy(trigger(dropout=True), None)
        self.assertTrue(result["has_dropout"])
        self.assertFalse(result["run_qpm"])
        self.assertFalse(result["run_historical_qpm_audit"])
        self.assertEqual(result["barcode_qpm_applicability"]["status"], "unresolved_run_mode")

    def test_original_and_nested_trigger_are_not_mutated(self):
        original = trigger(dropout=True, low=True)
        snapshot = deepcopy(original)
        result = apply_run_mode_policy(original, "libraryToReport")
        result["chip_lane_read_criterion"]["nested"]["unchanged"] = False
        result["screening_reasons"].append("changed")
        self.assertEqual(original, snapshot)

    def test_repeat_application_is_idempotent(self):
        for mode in ["sampleToReport", "libraryToReport", None]:
            for kwargs in [dict(dropout=True), dict(imbalance=True, low=True), dict(peer=True)]:
                with self.subTest(mode=mode, kwargs=kwargs):
                    once = apply_run_mode_policy(trigger(**kwargs), mode)
                    twice = apply_run_mode_policy(once, mode)
                    self.assertEqual(once, twice)

    def test_reapplying_a_different_authoritative_mode_retains_original_screen(self):
        original = trigger(dropout=True, imbalance=True)
        first = apply_run_mode_policy(original, "libraryToReport")
        second = apply_run_mode_policy(first, "sampleToReport")
        self.assertEqual(second["reasons"], original["reasons"])
        self.assertTrue(second["run_qpm"])

    def test_nullable_and_false_string_flags_do_not_create_low_performance(self):
        original = trigger()
        original.update(has_dropout="False", has_imbalance=pd.NA,
                        below_chip_lane_read_criterion="False")
        result = apply_run_mode_policy(original, "libraryToReport")
        self.assertFalse(result["run_qpm"])
        self.assertFalse(result["run_historical_qpm_audit"])


if __name__ == "__main__":
    unittest.main()
