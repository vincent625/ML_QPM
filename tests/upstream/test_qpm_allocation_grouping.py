#!/usr/bin/env python3
"""Prespecified regression cases for the development allocation/gap screen.

These are software behavior tests, not a sensitivity/specificity estimate. The
examples must not be represented as independent diagnostic validation.
"""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal

from qpm_reference_qualification import (
    DEFAULT_POLICY, POLICY_FILENAME, _legacy_classify_barcode_outcomes,
    classify_barcode_outcomes, load_policy, build_reference_qualification,
)


def bars(counts, **extra):
    rows = pd.DataFrame({"observation_id": "o", "material_type": "DNA", "is_control": False,
                         "read_count": counts, "planned_order": np.arange(len(counts)) + 1})
    for name, value in extra.items():
        rows[name] = value
    return rows


class AllocationGroupingTests(unittest.TestCase):
    def test_majority_low_user_example(self):
        result = classify_barcode_outcomes(bars(np.array([.313, .825, 1.240, 30.102, 39.937]) * 1e6))
        self.assertEqual(result.grouping_label.tolist(), ["low_yield_candidate"] * 3 + ["comparison_candidate"] * 2)
        self.assertEqual(result.path_status.tolist(), ["failed"] * 3 + ["survivor"] * 2)
        self.assertTrue(result.gap_stable.all())
        self.assertAlmostEqual(result.gap_fold.iloc[0], 30.102 / 1.24)
        self.assertTrue(result.allocation_basis.eq("equal_assumed").all())
        self.assertFalse(result.apparent_dropout.any())
        self.assertFalse(result.confirmed_dropout.any())
        self.assertEqual(result.outcome_class.eq("overrepresented").sum(), 0)
        np.testing.assert_allclose(result.representation_ratio.iloc[:3], [.021610948, .05696177, .08561525], rtol=1e-6)

    def test_legacy_exact_replay_preserves_original_bad_group_as_audit(self):
        raw = bars(np.array([.313, .825, 1.240, 30.102, 39.937]) * 1e6)
        legacy = _legacy_classify_barcode_outcomes(raw)
        self.assertEqual(legacy.outcome_class.tolist(), ["partial_imbalance", "surviving", "surviving", "surviving", "overrepresented"])
        for alias in ["legacy_median", "legacy_material_median"]:
            assert_frame_equal(classify_barcode_outcomes(raw, {"barcode_grouping_method": alias}), legacy)

    def test_frozen_policy_infers_legacy_without_modifying_file(self):
        old = {key: value for key, value in DEFAULT_POLICY.items()
               if key not in {"barcode_grouping_method", "minimum_boundary_fold_gap", "minimum_upper_group_barcodes",
                              "maximum_upper_group_fold_spread", "gap_threshold_sensitivity_factors",
                              "minimum_log_gap_dominance", "relative_low_yield_ratio",
                              "severe_relative_low_yield_ratio", "expected_overrepresentation_ratio"}}
        old["policy_version"] = "user-chip-lane-qualified-reference-20261027-1.1"
        with tempfile.TemporaryDirectory() as name:
            path = Path(name) / POLICY_FILENAME
            data = json.dumps(old).encode()
            path.write_bytes(data)
            loaded = load_policy(Path(name))
            self.assertEqual(loaded["barcode_grouping_method"], "legacy_material_median")
            self.assertEqual(path.read_bytes(), data)
            self.assertEqual(load_policy(Path(name), {"barcode_grouping_method": "allocation_gap"})["barcode_grouping_method"], "allocation_gap")

    def test_validated_expected_weights_precede_gap(self):
        counts = [1000, 1000, 1000, 30000, 40000]
        raw = bars(counts, expected_allocation=counts, expected_allocation_validated=True,
                   expected_allocation_source="approved_pooling_plan")
        result = classify_barcode_outcomes(raw)
        self.assertTrue(result.grouping_label.eq("comparison_candidate").all())
        np.testing.assert_allclose(result.representation_ratio, np.ones(5))
        self.assertTrue(result.allocation_basis.eq("validated_expected_allocation").all())

    def test_expected_read_share_alias_not_destroyed_by_output_initialization(self):
        raw = bars([1000, 2000, 4000], expected_read_share=[1, 2, 4],
                   expected_allocation_validated=True, expected_allocation_source="plan")
        result = classify_barcode_outcomes(raw)
        np.testing.assert_allclose(result.expected_read_share, np.array([1, 2, 4]) / 7)
        np.testing.assert_allclose(result.representation_ratio, np.ones(3))

    def test_invalid_partial_or_unverified_allocation_fails_closed(self):
        for allocations, validated, source in [([1, 1, 100], False, "plan"), ([1, np.nan, 100], True, "plan"),
                                               ([1, 0, 100], True, "plan"), ([1, 1, 100], True, "")]:
            with self.subTest(allocations=allocations, validated=validated, source=source):
                raw = bars([1000, 1000, 100000], expected_allocation=allocations,
                           expected_allocation_validated=validated, expected_allocation_source=source)
                result = classify_barcode_outcomes(raw)
                self.assertTrue(result.grouping_label.eq("unresolved").all())
                self.assertFalse(result.path_status.eq("failed").any())

    def test_conflicting_allocation_aliases_fail_closed(self):
        raw = bars([1000, 1000, 100000], expected_allocation=[1, 1, 100], expected_read_share=[1, 1, 1],
                   expected_allocation_validated=True, expected_allocation_source="plan")
        result = classify_barcode_outcomes(raw)
        self.assertTrue(result.allocation_basis.eq("conflicting_allocation").all())

    def test_controls_and_unplanned_excluded_before_allocation(self):
        raw = bars([1000, 1000, 1000, 0, 0], is_control=[False, False, False, True, False],
                   is_planned=[True, True, True, True, False])
        result = classify_barcode_outcomes(raw)
        self.assertTrue(result.iloc[:3].grouping_label.eq("comparison_candidate").all())
        self.assertEqual(result.iloc[3].grouping_label, "control")
        self.assertFalse(result.iloc[4].grouping_eligible)
        self.assertEqual(result.iloc[4].path_status, "unresolved")

    def test_qualification_excludes_unplanned_but_not_unknown_planning(self):
        core = pd.DataFrame([dict(observation_id="o", physical_run_id="p", instrument_id="i", chip_lane="1",
                                 chip_type="GX7", total_reads=30_000_000)])
        for planned, eligible in [(False, True), (pd.NA, False)]:
            raw = bars([1000, 1000, 1000, 0], is_planned=[True, True, True, planned])
            result = build_reference_qualification(core, raw)
            self.assertEqual(bool(result.iloc[0].reference_eligible), eligible)
            self.assertEqual(classify_barcode_outcomes(raw).iloc[-1].planning_status,
                             "unplanned" if planned is False else "unresolved")

    def test_unresolved_grouping_never_qualifies_as_healthy_reference(self):
        core = pd.DataFrame([dict(observation_id="o", physical_run_id="p", instrument_id="i", chip_lane="1",
                                 chip_type="GX7", total_reads=30_000_000)])
        for raw in [bars([1000, 5500, 5500]),
                    bars([1000, 1000, 1000], expected_allocation=[1, 1, 1],
                         expected_allocation_validated=False, expected_allocation_source="unverified")]:
            result = build_reference_qualification(core, raw).iloc[0]
            self.assertFalse(result.reference_eligible)
            self.assertEqual(result.barcode_screen_status, "unresolved")
            self.assertIn("unresolved_barcode_grouping", result.qualification_reasons)

    def test_dna_rna_and_explicit_assays_not_pooled(self):
        raw = pd.concat([bars([1000] * 3), bars([100000] * 3).assign(material_type="RNA"),
                         bars([1000000] * 3).assign(assay_name="other")], ignore_index=True)
        result = classify_barcode_outcomes(raw)
        self.assertTrue(result.grouping_label.eq("comparison_candidate").all())

    def test_no_qpm_column_affects_frozen_labels(self):
        raw = bars([1000, 2000, 3000, 100000, 110000])
        result = classify_barcode_outcomes(raw)
        changed = classify_barcode_outcomes(raw.assign(qpm_score=[99, -30, 0, .1, 7], waveform_failure=True))
        assert_frame_equal(result, changed[result.columns])

    def test_high_tail_never_combined_with_low_qpm_group(self):
        result = classify_barcode_outcomes(bars([3000, 1000, 1000, 1000]))
        self.assertEqual(result.iloc[0].grouping_label, "overrepresented_candidate")
        self.assertEqual(result.iloc[0].path_status, "overrepresented")
        self.assertFalse(result.path_status.eq("failed").any())

    def test_one_high_outlier_does_not_make_majority_failed(self):
        result = classify_barcode_outcomes(bars([1000, 1000, 1000, 100000]))
        self.assertEqual(result.iloc[3].grouping_label, "overrepresented_candidate")
        self.assertFalse(result.path_status.eq("failed").any())

    def test_balanced_run_not_forced_into_groups(self):
        result = classify_barcode_outcomes(bars([10000, 11000, 9000, 12000]))
        self.assertTrue(result.grouping_label.eq("comparison_candidate").all())
        self.assertFalse(result.gap_stable.any())

    def test_near_zero_separate_from_confirmed_dropout(self):
        result = classify_barcode_outcomes(bars([0, 1, 10000, 11000]))
        self.assertEqual(result.apparent_dropout.sum(), 2)
        self.assertEqual(result.near_zero_candidate.sum(), 2)
        self.assertFalse(result.confirmed_dropout.any())

    def test_zero_still_screened_if_near_zero_floor_disabled(self):
        result = classify_barcode_outcomes(bars([0, 0]), {"absolute_dropout_read_floor": 0})
        self.assertTrue(result.near_zero_candidate.all())
        self.assertTrue(result.apparent_dropout.all())

    def test_all_zero_run_has_no_healthy_comparator(self):
        result = classify_barcode_outcomes(bars([0, 0, 0, 0]))
        self.assertTrue(result.grouping_label.eq("low_yield_candidate").all())
        self.assertFalse(result.path_status.eq("survivor").any())
        self.assertTrue(result.representation_ratio.isna().all())

    def test_single_barcode_not_self_certifying(self):
        result = classify_barcode_outcomes(bars([10000]))
        self.assertEqual(result.iloc[0].grouping_label, "unresolved")

    def test_missing_negative_nonfinite_counts_unresolved(self):
        for value in [np.nan, np.inf, -1]:
            result = classify_barcode_outcomes(bars([value, 10000, 10000, 10000]))
            self.assertEqual(result.iloc[0].grouping_label, "unresolved")

    def test_threshold_sensitive_gap_abstains(self):
        result = classify_barcode_outcomes(bars([1000, 5500, 5500]))
        self.assertFalse(result.gap_stable.any())
        self.assertTrue(result.grouping_label.eq("unresolved").all())

    def test_incoherent_upper_group_abstains(self):
        result = classify_barcode_outcomes(bars([1000, 20000, 100000]))
        self.assertTrue(result.grouping_label.eq("unresolved").all())

    def test_order_invariance_and_deterministic_repetition(self):
        raw = bars([1000, 2000, 3000, 100000, 110000])
        one = classify_barcode_outcomes(raw)
        two = classify_barcode_outcomes(raw.sample(frac=1, random_state=123)).sort_values("planned_order").reset_index(drop=True)
        assert_frame_equal(one, two)
        assert_frame_equal(one, classify_barcode_outcomes(raw))

    def test_exported_rows_can_be_reclassified_without_inventing_allocations(self):
        for raw in [bars([1000, 2000, 3000, 100000, 110000]),
                    bars([1000, 2000, 3000], expected_read_share=[1, 2, 3],
                         expected_allocation_validated=True, expected_allocation_source="plan"),
                    bars([1000, 2000, 3000], expected_allocation=[1, 2, 3],
                         expected_allocation_validated=True, expected_allocation_source="plan")]:
            one = classify_barcode_outcomes(raw)
            two = classify_barcode_outcomes(one)
            assert_frame_equal(one, two)

    def test_derived_share_without_recorded_input_provenance_is_rejected(self):
        with self.assertRaises(ValueError):
            classify_barcode_outcomes(bars([1000, 1000], expected_read_share=[.5, .5], expected_read_share_is_derived=True))

    def test_policy_load_does_not_share_mutable_default_lists(self):
        policy = load_policy()
        policy["gap_threshold_sensitivity_factors"].append(9)
        self.assertEqual(DEFAULT_POLICY["gap_threshold_sensitivity_factors"], [.8, 1., 1.2])

    def test_bad_policy_rejected(self):
        for config in [{"minimum_boundary_fold_gap": 1}, {"minimum_upper_group_barcodes": 1},
                       {"gap_threshold_sensitivity_factors": [1, 2, 3]}, {"barcode_grouping_method": "unknown"},
                       {"maximum_upper_group_fold_spread": np.nan}, {"minimum_log_gap_dominance": np.inf}]:
            with self.assertRaises(ValueError):
                classify_barcode_outcomes(bars([1000] * 3), config)


if __name__ == "__main__":
    unittest.main()
