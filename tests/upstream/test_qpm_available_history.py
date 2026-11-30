"""Available-history references keep physical safeguards and honest uncertainty."""
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from qpm_cross_instrument_reference import scan_cross_instrument_fallback
from qpm_waveform_reference import PROFILE_COLUMNS, load_policy, reference_template, scan_references
from qpm_waveform_deviation import waveform_deviation
from validate_qpm_cross_instrument_reference import fixture, LEGACY_POLICY


CONFIG = {"minimum_reference_physical_runs": 1,
          "waveform_reference_policy_overrides": {**LEGACY_POLICY, "minimum_cross_instrument_instruments": 1}}


def complete_fixture(same_runs=0, other_runs=0, other_instruments=1):
    table, coverage = fixture(other_runs, other_instruments, same_runs)
    for field, value in dict(container_model="pcr", chip_type="GX8", chip_lane="1",
            liquid_class_index=55, legacy_liquid_class_index=55,
            container_geometry_index=1, command_container_geometry_index=1,
            deck_geometry_index=1, command_deck_geometry_index=1,
            event_time="2026-06-01T00:00:00Z", source_file="CSA/debug",
            container_geometry_name="PCR", deck_geometry_name="deck",
            liquid_class_name="transfer").items():
        table[field] = value
    return table, coverage


def scan_same(frame):
    with tempfile.TemporaryDirectory() as temporary:
        return scan_references(Path(temporary), "target", CONFIG,
                               (frame, {"parser_sha256": "synthetic", "archives": []}))


def scan_cross(frame, coverage):
    with tempfile.TemporaryDirectory() as temporary:
        return scan_cross_instrument_fallback(Path(temporary), "target", {"target_op"}, CONFIG,
                                             (frame, {}), coverage, independent=True)


class AvailableHistoryTests(unittest.TestCase):
    def test_default_policy_accepts_one_but_not_zero_or_false(self):
        with tempfile.TemporaryDirectory() as temporary:
            policy = load_policy(Path(temporary))
            self.assertEqual(policy["minimum_physical_runs"], 1)
            self.assertEqual(policy["minimum_cross_instrument_instruments"], 1)
            self.assertEqual(policy["minimum_percentile_physical_runs"], 8)
            for override in [{"minimum_physical_runs": 0}, {"minimum_physical_runs": True},
                             {"minimum_cross_instrument_instruments": 0},
                             {"minimum_percentile_physical_runs": 1}]:
                with self.subTest(override=override), self.assertRaises(ValueError):
                    load_policy(Path(temporary), override)

    def test_same_instrument_counts_zero_one_two_seven_eight(self):
        for n in (0, 1, 2, 7, 8, 24):
            with self.subTest(n=n):
                table, _ = complete_fixture(same_runs=n)
                scores, coverage, members, _ = scan_same(table)
                if n == 0:
                    self.assertTrue(scores.empty)
                    self.assertEqual(coverage.iloc[0].reference_status, "unresolved")
                    continue
                row = scores.iloc[0]
                self.assertEqual(row.reference_physical_runs, n)
                self.assertEqual(row.reference_instruments, 1)
                self.assertEqual(len(members), n)
                self.assertEqual(bool(row.reference_percentile_available), n >= 8)
                self.assertEqual(pd.notna(row.qpm_anomaly_percentile), n >= 8)
                self.assertTrue(np.isfinite(row.waveform_deviation_score))
                if n == 1:
                    self.assertEqual(row.reference_uncertainty, "single_reference")
                    self.assertEqual(row.reference_q05_profile, row.reference_q95_profile)
                    self.assertEqual(row.reference_band_status, "single_reference_no_population_band")

    def test_one_other_instrument_and_one_reference_run(self):
        table, coverage = complete_fixture(other_runs=1)
        scores, _, members, metadata = scan_cross(table, coverage)
        row = scores.iloc[0]
        self.assertEqual((row.reference_physical_runs, row.reference_instruments), (1, 1))
        self.assertEqual(row.reference_uncertainty, "single_reference")
        self.assertTrue(pd.isna(row.qpm_anomaly_percentile))
        self.assertTrue(pd.isna(row.amplitude_ratio_to_reference))
        self.assertTrue(members.reference_instrument_id.ne("i0").all())
        self.assertFalse(metadata["calibration_validated"])

    def test_no_other_instrument_history_remains_unresolved(self):
        table, coverage = complete_fixture(same_runs=20)
        scores, audit, _, _ = scan_cross(table, coverage)
        self.assertTrue(scores.empty)
        self.assertEqual(audit.iloc[0].cross_instrument_available_runs, 0)

    def test_retries_and_siblings_collapse_to_one_run(self):
        table, _ = complete_fixture(same_runs=1)
        copies = pd.concat([table.iloc[[1]]] * 10, ignore_index=True)
        copies["observation_id"] = ["sibling"] * 5 + ["obs1"] * 5
        copies["operation_id"] = [f"repeat_{n}" for n in range(10)]
        scores, _, members, _ = scan_same(pd.concat([table, copies], ignore_index=True))
        self.assertEqual(scores.iloc[0].reference_physical_runs, 1)
        self.assertEqual(len(members), 1)
        self.assertEqual(members.iloc[0].weight_per_physical_run, 1)
        self.assertEqual(members.iloc[0].reference_operation_count, 11)

    def test_bad_run_and_er72_never_enter_sparse_reference(self):
        table, _ = complete_fixture(same_runs=1)
        table.loc[1, "reference_eligible"] = False
        self.assertTrue(scan_same(table)[0].empty)
        table, _ = complete_fixture(same_runs=1)
        table["qpm_waveform_eligible"] = [True, False]
        table["qpm_trace_quality_status"] = ["checked_no_er72", "excluded_er72"]
        self.assertTrue(scan_same(table)[0].empty)

    def test_target_sibling_is_excluded_even_when_only_possible_reference(self):
        table, _ = complete_fixture(same_runs=1)
        table.loc[1, "physical_run_id"] = "target_physical"
        self.assertTrue(scan_same(table)[0].empty)

    def test_one_exact_step_precedes_more_cross_step_history(self):
        table, _ = complete_fixture(same_runs=10)
        table.loc[2:, "process_step"] = "different"
        scores, _, members, _ = scan_same(table)
        self.assertEqual(scores.iloc[0].reference_physical_runs, 1)
        self.assertEqual(scores.iloc[0].matched_reference_level, "physical_same_instrument_step_location")
        self.assertEqual(len(members), 1)

    def test_unverified_configuration_and_mismatched_volume_remain_unresolved(self):
        for field, value in [("command_context_status", "unresolved"), ("programmed_volume_ul", 21.)]:
            table, _ = complete_fixture(same_runs=1)
            table.loc[1, field] = value
            self.assertTrue(scan_same(table)[0].empty)

    def test_no_empty_template_invented(self):
        table, _ = complete_fixture()
        with self.assertRaises(ValueError):
            reference_template(table.iloc[:0], "2026-06-10")


class DeviationMetricTests(unittest.TestCase):
    def setUp(self):
        self.curve = -np.linspace(0., 100., 32)

    def test_identical_curves_have_zero_distances(self):
        row = waveform_deviation(self.curve, self.curve)
        self.assertEqual(row["waveform_deviation_score"], 0.)

    def test_raw_amplitude_difference_retained_but_shape_same(self):
        row = waveform_deviation(2 * self.curve, self.curve)
        self.assertAlmostEqual(row["waveform_shape_distance"], 0.)
        self.assertGreater(row["waveform_reference_distance"], .4)
        self.assertGreater(row["waveform_deviation_score"], .4)

    def test_cross_instrument_gain_and_offset_not_volume_evidence(self):
        row = waveform_deviation(3 * self.curve + 70, self.curve, shape_only=True)
        self.assertAlmostEqual(row["waveform_deviation_score"], 0.)
        self.assertEqual(row["waveform_deviation_status"], "normalized_shape_only")

    def test_shape_change_increases_morphology_distance(self):
        altered = -100 * np.linspace(0., 1., 32) ** 3
        row = waveform_deviation(altered, self.curve)
        self.assertGreater(row["waveform_shape_distance"], .2)
        self.assertGreater(row["waveform_deviation_score"], .2)

    def test_flat_raw_profile_keeps_amplitude_and_local_legacy_cross_abstains(self):
        row = waveform_deviation(np.zeros(32), self.curve)
        self.assertFalse(row["waveform_shape_available"])
        self.assertGreater(row["waveform_deviation_score"], 0.)
        self.assertEqual(row["waveform_deviation_status"], "amplitude_and_local_low_dynamic_range")
        with self.assertRaises(ValueError):
            waveform_deviation(np.zeros(32), self.curve, shape_only=True)

    def test_invalid_waveforms_are_rejected(self):
        for curve in [np.zeros(31), np.full(32, np.nan), np.full(32, np.inf)]:
            with self.assertRaises(ValueError):
                waveform_deviation(curve, self.curve)


if __name__ == "__main__":
    unittest.main()
