"""Software checks for a prespecified, unvalidated moderate-separation screen.

These fixtures exercise behavior and provenance, not diagnostic sensitivity
or specificity. Barcode outcome groups must remain independent of QPM data.
"""
import copy
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal

from qpm_reference_qualification import (
    CLASSIFIER_KEYS, DEFAULT_POLICY, POLICY_FILENAME, _moderate_candidates,
    _moderate_split, build_reference_qualification, classify_barcode_outcomes,
    load_policy, load_reference_qualification,
)
from test_qpm_allocation_grouping import bars


ACTUAL_COUNTS = [6566870, 5510612, 5960024, 1093711, 1815452, 1949925]
MODERATE_KEYS = [key for key in CLASSIFIER_KEYS if key.startswith("moderate_") or key == "enable_moderate_separation"]


class ModerateGroupingTests(unittest.TestCase):
    def test_actual_run_captures_all_three_lower_barcodes(self):
        result = classify_barcode_outcomes(bars(ACTUAL_COUNTS))
        self.assertEqual(result.grouping_label.tolist(), ["comparison_candidate"] * 3 + ["low_yield_candidate"] * 3)
        self.assertEqual(result.path_status.tolist(), ["survivor"] * 3 + ["failed"] * 3)
        self.assertTrue(result.grouping_branch.eq("moderate_separation").all())
        self.assertTrue(result.grouping_reason.eq("stable_moderate_allocation_normalized_separation").all())
        self.assertTrue(result.moderate_split_status.eq("accepted").all())
        self.assertTrue(result.moderate_split_stable.all())
        self.assertFalse(result.gap_stable.any())  # Strong-gap gate was not relaxed.
        self.assertEqual(result.moderate_selected_split_size.iloc[0], 3)
        self.assertAlmostEqual(result.moderate_boundary_fold_gap.iloc[0], 5510612 / 1949925)
        self.assertAlmostEqual(result.moderate_upper_group_fold_spread.iloc[0], 6566870 / 5510612)
        self.assertEqual(result.moderate_upper_group_median_reads.iloc[0], 5960024)
        self.assertAlmostEqual(result.moderate_lower_max_to_upper_median.iloc[0], 1949925 / 5960024)
        np.testing.assert_allclose(result.relative_to_comparison_median, np.array(ACTUAL_COUNTS) / 5960024)
        self.assertEqual(json.loads(result.moderate_candidate_splits.iloc[0]), [3])
        self.assertEqual(json.loads(result.moderate_sensitivity_splits.iloc[0]), {"0.35": [3], "0.4": [3], "0.45": [3]})
        self.assertFalse(result.near_zero_candidate.any())
        self.assertFalse(result.confirmed_dropout.any())

    def test_disabled_branch_replays_prior_labels(self):
        result = classify_barcode_outcomes(bars(ACTUAL_COUNTS), {"enable_moderate_separation": False})
        self.assertEqual(result.path_status.tolist(), ["survivor"] * 3 + ["failed", "survivor", "survivor"])
        self.assertTrue(result.moderate_split_status.eq("disabled").all())
        self.assertTrue(result.grouping_branch.eq("expected_share").all())
        self.assertTrue(result.relative_to_comparison_median.isna().all())

    def test_existing_strong_majority_low_case_keeps_strong_branch(self):
        raw = bars(np.array([.313, .825, 1.240, 30.102, 39.937]) * 1e6)
        result = classify_barcode_outcomes(raw)
        self.assertEqual(result.path_status.tolist(), ["failed"] * 3 + ["survivor"] * 2)
        self.assertTrue(result.grouping_branch.eq("strong_gap").all())
        self.assertTrue(result.moderate_split_status.eq("not_needed_strong_gap").all())

    def test_moderate_lower_group_can_be_majority(self):
        result = classify_barcode_outcomes(bars([1000, 1100, 1300, 1500, 5000, 5500]))
        self.assertEqual(result.path_status.tolist(), ["failed"] * 4 + ["survivor"] * 2)
        self.assertTrue(result.grouping_branch.eq("moderate_separation").all())

    def test_balanced_and_single_high_controls_not_forced_low(self):
        for values in ([5500, 5900, 6500, 5400, 5700, 6100], [1000, 1100, 1200, 1300, 10000]):
            with self.subTest(values=values):
                result = classify_barcode_outcomes(bars(values))
                self.assertFalse(result.path_status.eq("failed").any())
                self.assertFalse(result.moderate_split_stable.any())
        high = classify_barcode_outcomes(bars([1000, 1100, 1200, 1300, 10000]))
        self.assertEqual(high.iloc[-1].path_status, "overrepresented")

    def test_sensitivity_unstable_candidate_abstains_without_mean_fallback(self):
        result = classify_barcode_outcomes(bars([1000, 2300, 6000, 6200, 6500]))
        self.assertTrue(result.grouping_label.eq("unresolved").all())
        self.assertTrue(result.grouping_branch.eq("unresolved_moderate_separation").all())
        self.assertTrue(result.grouping_reason.eq("unstable_or_ambiguous_moderate_separation").all())
        self.assertEqual(json.loads(result.moderate_sensitivity_splits.iloc[0]), {"0.35": [], "0.4": [2], "0.45": [2]})
        self.assertFalse(result.path_status.eq("survivor").any())
        self.assertTrue(result.relative_to_comparison_median.isna().all())

    def test_sensitivity_only_candidate_also_abstains(self):
        result = classify_barcode_outcomes(bars([2500, 6000, 6200, 6500]))
        self.assertTrue(result.grouping_label.eq("unresolved").all())
        self.assertEqual(json.loads(result.moderate_candidate_splits.iloc[0]), [])
        self.assertEqual(json.loads(result.moderate_sensitivity_splits.iloc[0]), {"0.35": [], "0.4": [], "0.45": [1]})

    def test_ambiguous_candidate_boundaries_with_wider_config_abstain(self):
        policy = copy.deepcopy(DEFAULT_POLICY)
        policy["moderate_maximum_upper_group_fold_spread"] = 3
        values = np.array([1000, 2200, 6000, 6500])
        self.assertEqual([item["boundary"] for item in _moderate_candidates(values, .4, policy)], [1, 2])
        boundary, audit = _moderate_split(values, policy)
        self.assertIsNone(boundary)
        self.assertEqual(audit["moderate_split_status"], "unstable_or_ambiguous")
        result = classify_barcode_outcomes(bars(values), policy)
        self.assertTrue(result.grouping_label.eq("unresolved").all())

    def test_near_zero_survives_moderate_abstention(self):
        result = classify_barcode_outcomes(bars([80, 230, 600, 620, 650]))
        self.assertEqual(result.iloc[0].outcome_class, "dropout")
        self.assertTrue(result.iloc[0].near_zero_candidate)
        self.assertEqual(result.iloc[0].path_status, "failed")
        self.assertTrue(result.iloc[1:].grouping_label.eq("unresolved").all())
        self.assertFalse(result.confirmed_dropout.any())

    def test_strong_ambiguity_does_not_get_rescued_by_moderate_branch(self):
        result = classify_barcode_outcomes(bars([1000, 5500, 5500]))
        self.assertTrue(result.grouping_label.eq("unresolved").all())
        self.assertTrue(result.moderate_split_status.eq("not_attempted_strong_gap_ambiguous").all())

    def test_threshold_boundaries_are_inclusive(self):
        result = classify_barcode_outcomes(bars([500, 1000, 2000, 3000, 3000]))
        self.assertTrue(result.moderate_split_stable.all())
        self.assertEqual(result.moderate_boundary_fold_gap.iloc[0], 2)
        result = classify_barcode_outcomes(bars([1000, 1500, 3000, 6000, 6000]))
        self.assertTrue(result.moderate_split_stable.all())
        self.assertEqual(result.moderate_upper_group_fold_spread.iloc[0], 2)

    def test_validated_allocation_prevents_false_moderate_deficit(self):
        result = classify_barcode_outcomes(bars(ACTUAL_COUNTS, expected_allocation=ACTUAL_COUNTS,
                    expected_allocation_validated=True, expected_allocation_source="verified_plan"))
        self.assertTrue(result.grouping_label.eq("comparison_candidate").all())
        self.assertFalse(result.moderate_split_stable.any())
        np.testing.assert_allclose(result.representation_ratio, 1)

    def test_invalid_or_conflicting_allocation_still_abstains(self):
        cases = [dict(expected_allocation=[1] * 5 + [np.nan], expected_allocation_validated=True),
                 dict(expected_allocation=[1] * 6, expected_allocation_validated=False),
                 dict(expected_allocation=[1] * 6, expected_read_share=[1, 1, 1, 2, 2, 2], expected_allocation_validated=True)]
        for extra in cases:
            with self.subTest(extra=extra):
                result = classify_barcode_outcomes(bars(ACTUAL_COUNTS, expected_allocation_source="plan", **extra))
                self.assertTrue(result.grouping_label.eq("unresolved").all())
                self.assertFalse(result.moderate_split_stable.any())

    def test_material_and_protocol_strata_are_respected(self):
        for extra in [dict(material_type=["DNA"] * 3 + ["RNA"] * 3),
                      dict(protocol_id=["protocol_A"] * 3 + ["protocol_B"] * 3)]:
            result = classify_barcode_outcomes(bars(ACTUAL_COUNTS, **extra))
            self.assertTrue(result.grouping_label.eq("comparison_candidate").all())
            self.assertFalse(result.moderate_split_stable.any())

    def test_controls_and_unplanned_rows_do_not_create_comparator_group(self):
        raw = bars(ACTUAL_COUNTS, is_control=[True] * 3 + [False] * 3)
        result = classify_barcode_outcomes(raw)
        self.assertTrue(result.iloc[:3].grouping_label.eq("control").all())
        self.assertTrue(result.iloc[3:].grouping_label.eq("comparison_candidate").all())
        result = classify_barcode_outcomes(bars(ACTUAL_COUNTS, is_planned=[False] * 3 + [True] * 3))
        self.assertFalse(result.path_status.eq("failed").any())

    def test_invalid_counts_do_not_become_comparators(self):
        for bad in [np.nan, np.inf, -1]:
            result = classify_barcode_outcomes(bars([bad] + ACTUAL_COUNTS))
            self.assertEqual(result.iloc[0].path_status, "unresolved")
            self.assertEqual(result.iloc[1:].path_status.tolist(), ["survivor"] * 3 + ["failed"] * 3)

    def test_all_zero_and_sparse_groups_keep_existing_guards(self):
        result = classify_barcode_outcomes(bars([0, 0, 0]))
        self.assertTrue(result.near_zero_candidate.all())
        self.assertFalse(result.path_status.eq("survivor").any())
        result = classify_barcode_outcomes(bars([6000]))
        self.assertEqual(result.iloc[0].grouping_label, "unresolved")
        self.assertFalse(result.moderate_split_stable.any())

    def test_order_invariance_reclassification_and_qpm_independence(self):
        raw = bars(ACTUAL_COUNTS)
        result = classify_barcode_outcomes(raw)
        for seed in range(8):
            permuted = classify_barcode_outcomes(raw.sample(frac=1, random_state=seed)).sort_values("planned_order").reset_index(drop=True)
            assert_frame_equal(result, permuted)
        assert_frame_equal(result, classify_barcode_outcomes(result))
        with_qpm = classify_barcode_outcomes(raw.assign(qpm_score=[10, 20, 100, 0, 0, 0], predicted_volume=[0] * 6))
        assert_frame_equal(result, with_qpm[result.columns])

    def test_frozen_allocation_policy_disables_new_branch_until_explicit_override(self):
        old = {key: value for key, value in DEFAULT_POLICY.items() if key not in MODERATE_KEYS}
        old["policy_version"] = "allocation-gap-development-screen-20261112-1.2"
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / POLICY_FILENAME
            saved = json.dumps(old).encode()
            path.write_bytes(saved)
            loaded = load_policy(Path(directory))
            self.assertFalse(loaded["enable_moderate_separation"])
            self.assertEqual(loaded["policy_version"], old["policy_version"])
            self.assertEqual(path.read_bytes(), saved)
            self.assertTrue(load_policy(Path(directory), {"enable_moderate_separation": True})["enable_moderate_separation"])
        self.assertTrue(load_policy()["enable_moderate_separation"])

    def test_moderate_policy_lists_are_not_shared(self):
        policy = load_policy()
        policy["moderate_ratio_sensitivity_cutoffs"].append(.9)
        self.assertEqual(DEFAULT_POLICY["moderate_ratio_sensitivity_cutoffs"], [.35, .4, .45])

    def test_invalid_moderate_policy_rejected(self):
        bad = [dict(enable_moderate_separation="False"), dict(moderate_minimum_boundary_fold_gap=True),
               dict(moderate_minimum_boundary_fold_gap=1), dict(moderate_minimum_upper_group_barcodes=1),
               dict(moderate_minimum_upper_group_barcodes=True), dict(moderate_minimum_upper_group_barcodes=2.5),
               dict(moderate_maximum_upper_group_fold_spread=np.inf), dict(moderate_maximum_upper_group_fold_spread=1),
               dict(moderate_maximum_lower_to_upper_median_ratio=0), dict(moderate_maximum_lower_to_upper_median_ratio=1),
               dict(moderate_ratio_sensitivity_cutoffs=[.4, .4, .45]), dict(moderate_ratio_sensitivity_cutoffs=[.3, .35, .45]),
               dict(moderate_ratio_sensitivity_cutoffs=[.4, .45, .5]), dict(moderate_ratio_sensitivity_cutoffs=[.35, True, .4, .45]),
               dict(moderate_ratio_sensitivity_cutoffs=[.35, np.nan, .4, .45])]
        for config in bad:
            with self.subTest(config=config), self.assertRaises(ValueError):
                classify_barcode_outcomes(bars(ACTUAL_COUNTS), config)

    def test_qualification_rejects_moderate_ambiguity_as_reference(self):
        core = pd.DataFrame([dict(observation_id="o", physical_run_id="p", instrument_id="i", chip_lane="1",
                                  chip_type="GX7", total_reads=30_000_000)])
        result = build_reference_qualification(core, bars([1000, 2300, 6000, 6200, 6500])).iloc[0]
        self.assertFalse(result.reference_eligible)
        self.assertEqual(result.barcode_screen_status, "unresolved")

    def test_qualification_cache_separates_enabled_and_disabled_policies(self):
        core = pd.DataFrame([dict(observation_id="o", physical_run_id="p", instrument_id="i", chip_lane="1",
                                  chip_type="GX7", total_reads=30_000_000)])
        with tempfile.TemporaryDirectory() as directory:
            project = Path(directory)
            (project / "qpm_failure_examples").mkdir()
            core.to_parquet(project / "csa_ml_dataset.parquet", index=False)
            bars(ACTUAL_COUNTS).to_csv(project / "qpm_failure_examples/dna_rna_barcode_counts.csv", index=False)
            enabled, em = load_reference_qualification(project, {"enable_moderate_separation": True})
            disabled, dm = load_reference_qualification(project, {"enable_moderate_separation": False})
            self.assertNotEqual(em["policy_sha256"], dm["policy_sha256"])
            self.assertEqual(enabled.iloc[0].partial_imbalance_barcode_count, 3)
            self.assertEqual(disabled.iloc[0].partial_imbalance_barcode_count, 1)


if __name__ == "__main__":
    unittest.main()
