"""Guard the same-history-first, normalized-other-instrument fallback."""
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from qpm_cross_instrument_reference import normalize_shape, overlay_by_operation, scan_cross_instrument_fallback
from qpm_waveform_reference import DEFAULT_POLICY, PHYSICAL_KEYS, PROFILE_COLUMNS, load_policy
from qpm_dropout_plugin import DEFAULT_CONFIG

LEGACY_POLICY = {
    "time_policy": "retrospective",
    "prior_time_basis": "recorded_run_start_strict_before_target",
    "instrument_policy": "same_instrument_then_cross_instrument_shape",
    "cross_instrument_normalization": "baseline_center_then_unit_peak_to_peak",
    "reference_match_policy": "exact_step_then_physical_fallback",
}


def fixture(other_runs=8, reference_instruments=2, same_runs=5):
    curve = -np.linspace(0, 20, 32)
    records = []
    for index in range(1 + same_runs + other_runs):
        target = index == 0
        other = index > same_runs
        instrument = f"i{1 + (index - same_runs - 1) % reference_instruments}" if other else "i0"
        gain = 1 + (index % 3) * 4
        row = dict(observation_id="target" if target else f"obs{index}", physical_run_id="target_physical" if target else f"run{index}",
                   operation_id="target_op" if target else f"op{index}", operation_index=index, archive_id=f"archive{index}",
                   instrument_id=instrument, pipette="PIP1", operation="aspirate", programmed_volume_ul=20.0,
                   pressure_unit="raw_counts", liquid_class_fingerprint="lc", container_geometry_fingerprint="container",
                   deck_geometry_fingerprint="deck", command_settings_fingerprint="commands", chip_fluidic_context="not_chip_contact",
                   command_context_status="command_verified", workflow_stage="library", process_step="transfer", location="pcr_a1",
                   reference_eligible=True,
                   run_start_time="2026-06-10" if target else "2026-06-01")
        row.update(zip(PROFILE_COLUMNS, curve * gain))
        records.append(row)
    coverage = pd.DataFrame([dict(operation_id="target_op", reference_status="unresolved", reference_physical_runs=0,
                                  maximum_available_reference_runs=same_runs, reason="insufficient_compatible_physical_runs")])
    return pd.DataFrame(records), coverage


def scan(frame, coverage, overrides=None, operation_ids=None):
    with tempfile.TemporaryDirectory(prefix="qpm-cross-reference-test-") as temporary:
        return scan_cross_instrument_fallback(Path(temporary), "target", operation_ids or {"target_op"},
                                              {**DEFAULT_CONFIG, "minimum_reference_physical_runs": 1,
                                               "waveform_reference_policy_overrides": {**LEGACY_POLICY, **(overrides or {})}},
                                              (frame, {}), coverage)


class CrossInstrumentTests(unittest.TestCase):
    def test_normalization_removes_gain_and_offset_not_shape(self):
        curve = np.linspace(0, -20, 32)
        np.testing.assert_allclose(normalize_shape(curve), normalize_shape(curve * 4 + 100))
        with self.assertRaises(ValueError):
            normalize_shape(np.zeros(32))
        with self.assertRaises(ValueError):
            normalize_shape(np.array([1, 2]))

    def test_other_instruments_only_and_no_amplitude_claim(self):
        frame, coverage = fixture()
        scores, audit, members, metadata = scan(frame, coverage)
        self.assertEqual(scores.iloc[0].reference_physical_runs, 8)
        self.assertEqual(scores.iloc[0].reference_instruments, 2)
        self.assertEqual(scores.iloc[0].reference_scope, "cross_instrument_shape")
        self.assertEqual(scores.iloc[0].reference_profile_unit, "dimensionless_shape")
        self.assertTrue(pd.isna(scores.iloc[0].amplitude_ratio_to_reference))
        self.assertNotIn("i0", set(members.reference_instrument_id))
        self.assertFalse(metadata["calibration_validated"])
        self.assertEqual(audit.iloc[0].same_instrument_available_runs, 5)

    def test_same_instrument_history_always_wins(self):
        frame, coverage = fixture()
        coverage.loc[0, "reference_status"] = "scored"
        coverage.loc[0, "reference_physical_runs"] = 8
        scores, audit, members, metadata = scan(frame, coverage)
        self.assertTrue(scores.empty and audit.empty and members.empty)
        self.assertEqual(metadata["attempted_operations"], 0)

    def test_seven_other_runs_supply_descriptive_reference_without_percentile(self):
        frame, coverage = fixture(other_runs=7)
        scores, audit, _, _ = scan(frame, coverage)
        self.assertEqual(len(scores), 1)
        self.assertEqual(scores.iloc[0].reference_uncertainty, "sparse_reference")
        self.assertTrue(pd.isna(scores.iloc[0].qpm_anomaly_percentile))
        self.assertEqual(audit.iloc[0].cross_instrument_available_runs, 7)
        self.assertEqual(audit.iloc[0].reference_status, "scored")

    def test_single_other_instrument_supplies_labelled_nonuniversal_shape(self):
        frame, coverage = fixture(reference_instruments=1)
        scores, audit, _, _ = scan(frame, coverage)
        self.assertEqual(len(scores), 1)
        self.assertEqual(scores.iloc[0].reference_instruments, 1)
        self.assertTrue(scores.iloc[0].reference_single_instrument)

    def test_disabled_policy_keeps_same_instrument_only(self):
        frame, coverage = fixture()
        scores, audit, _, metadata = scan(frame, coverage, {"instrument_policy": "same_instrument_only"})
        self.assertTrue(scores.empty and audit.empty)
        self.assertFalse(metadata["enabled"])

    def test_every_physical_key_still_matched(self):
        for key in [key for key in PHYSICAL_KEYS if key != "instrument_id"]:
            with self.subTest(key=key):
                frame, coverage = fixture()
                frame.loc[frame.instrument_id.ne("i0"), key] = 99 if key == "programmed_volume_ul" else "different"
                scores, audit, _, _ = scan(frame, coverage)
                self.assertTrue(scores.empty)
                self.assertEqual(audit.iloc[0].cross_instrument_available_runs, 0)

    def test_cross_step_fallback_explicitly_labeled(self):
        frame, coverage = fixture()
        frame.loc[frame.instrument_id.ne("i0"), "process_step"] = "another_step"
        scores, _, _, _ = scan(frame, coverage)
        self.assertEqual(scores.iloc[0].matched_reference_level, "physical_cross_instrument_cross_step_shape")
        scores, _, _, _ = scan(frame, coverage, {"allow_cross_step_fallback": False})
        self.assertTrue(scores.empty)

    def test_missing_configuration_is_not_bypassed(self):
        frame, coverage = fixture()
        frame.loc[0, "command_context_status"] = "missing_or_conflicting_configuration_definition"
        scores, audit, _, metadata = scan(frame, coverage)
        self.assertTrue(scores.empty)
        self.assertFalse(audit.iloc[0].cross_instrument_attempted)
        self.assertEqual(metadata["attempted_operations"], 0)

    def test_target_and_sibling_physical_run_excluded(self):
        frame, coverage = fixture(other_runs=7)
        sibling = frame.iloc[[-1]].copy()
        sibling["physical_run_id"] = "target_physical"
        sibling["observation_id"] = "target_sibling"
        sibling["operation_id"] = "target_sibling_op"
        scores, audit, _, _ = scan(pd.concat([frame, sibling], ignore_index=True), coverage)
        self.assertEqual(scores.iloc[0].reference_physical_runs, 7)
        self.assertEqual(audit.iloc[0].cross_instrument_available_runs, 7)

    def test_retries_and_sibling_lanes_do_not_inflate_n(self):
        frame, coverage = fixture(other_runs=7)
        retry = frame.iloc[[-1]].copy()
        retry["operation_id"] = "retry"
        sibling = retry.copy()
        sibling["operation_id"] = "sibling"
        sibling["observation_id"] = "sibling_observation"
        scores, audit, _, _ = scan(pd.concat([frame, retry, sibling], ignore_index=True), coverage)
        self.assertEqual(scores.iloc[0].reference_physical_runs, 7)
        self.assertEqual(audit.iloc[0].cross_instrument_available_runs, 7)

    def test_qualified_members_have_equal_physical_weights(self):
        frame, coverage = fixture()
        retry = frame.iloc[[-1]].copy()
        retry["operation_id"] = "retry"
        scores, _, members, _ = scan(pd.concat([frame, retry], ignore_index=True), coverage)
        self.assertEqual(scores.iloc[0].reference_physical_runs, 8)
        self.assertEqual(len(members), 8)
        self.assertTrue(members.weight_per_physical_run.eq(1).all())

    def test_prior_policy_excludes_future_and_missing_dates(self):
        frame, coverage = fixture()
        frame.loc[len(frame) - 1, "run_start_time"] = "2026-06-20"
        scores, audit, _, _ = scan(frame, coverage, {"time_policy": "prior_only"})
        self.assertEqual(scores.iloc[0].reference_physical_runs, 7)
        self.assertEqual(audit.iloc[0].cross_instrument_available_runs, 7)
        frame.loc[0, "run_start_time"] = None
        scores, audit, _, _ = scan(frame, coverage, {"time_policy": "prior_only"})
        self.assertTrue(scores.empty)
        self.assertEqual(audit.iloc[0].cross_instrument_available_runs, 0)

    def test_retrospective_members_disclose_future(self):
        frame, coverage = fixture()
        frame.loc[len(frame) - 1, "run_start_time"] = "2026-06-20"
        scores, _, members, _ = scan(frame, coverage)
        self.assertEqual(len(scores), 1)
        self.assertEqual(members.reference_includes_future.sum(), 1)

    def test_flat_reference_and_flat_target_are_unresolved(self):
        frame, coverage = fixture()
        frame.loc[len(frame) - 1, PROFILE_COLUMNS] = 0
        scores, audit, _, _ = scan(frame, coverage)
        self.assertEqual(scores.iloc[0].reference_physical_runs, 7)
        self.assertEqual(audit.iloc[0].cross_instrument_available_runs, 7)
        frame, coverage = fixture()
        frame.loc[0, PROFILE_COLUMNS] = 0
        scores, audit, _, _ = scan(frame, coverage)
        self.assertTrue(scores.empty)
        self.assertEqual(audit.iloc[0].reason, "flat_target_no_cross_instrument_shape")

    def test_only_requested_target_operations_are_scanned(self):
        frame, coverage = fixture()
        other = frame.iloc[[0]].copy()
        other["operation_id"] = "not_underpowered"
        scores, audit, _, _ = scan(pd.concat([frame, other], ignore_index=True), coverage)
        self.assertEqual(set(scores.operation_id), {"target_op"})
        self.assertEqual(set(audit.operation_id), {"target_op"})

    def test_overlay_keeps_raw_waveform_and_changes_only_annotations(self):
        frame = pd.DataFrame({"operation_id": ["a", "b"], "observed_profile": ["raw_a", "raw_b"], "reference_physical_runs": [0, 8]})
        update = pd.DataFrame({"operation_id": ["a"], "reference_physical_runs": [12], "reference_observed_profile": ["normalized_a"]})
        result = overlay_by_operation(frame, update, ["reference_physical_runs", "reference_observed_profile"])
        self.assertEqual(result.observed_profile.tolist(), ["raw_a", "raw_b"])
        self.assertEqual(result.reference_physical_runs.tolist(), [12, 8])
        self.assertEqual(result.iloc[0].reference_observed_profile, "normalized_a")

    def test_no_universal_raw_or_unvalidated_normalization_policy(self):
        with tempfile.TemporaryDirectory() as temporary:
            for overrides in [{"instrument_policy": "universal"}, {"cross_instrument_normalization": "raw_counts"},
                              {"minimum_cross_instrument_instruments": 0}]:
                with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                    load_policy(Path(temporary), overrides)


if __name__ == "__main__":
    unittest.main()
