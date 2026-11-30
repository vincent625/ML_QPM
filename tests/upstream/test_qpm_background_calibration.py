"""Independent historical calibration, sparse abstention and full-family BY."""
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control
from qpm_background_calibration import (BACKGROUND_FIELDS, _batch_scores, by_adjust, excess_score,
    finalize_historical_tests, fit_background, historical_positive, score_background,
    split_physical_runs, write_background_audit)
from qpm_elapsed_comparison import elapsed_comparison, historical_elapsed_summary
from qpm_waveform_reference import PROFILE_COLUMNS, reference_template, scan_references
from qpm_cross_instrument_reference import scan_cross_instrument_fallback
from qpm_waveform_deviation import waveform_deviation
from test_qpm_available_history import complete_fixture
from test_qpm_command_elapsed_scoring import interval


def reference_fixture(runs=12, repeats=1):
    base, _ = complete_fixture(same_runs=runs)
    reference = base.loc[base.observation_id.ne("target")].copy()
    for col, value in interval(8.).items():
        reference[col] = value
    x = np.linspace(0, 1, 32)
    reference[PROFILE_COLUMNS] = np.array([-100*(1+.03*i)*x**(1+.01*i) for i in range(runs)])
    frames = []
    for n in range(repeats):
        copy = reference.copy()
        copy.operation_id = copy.operation_id.astype(str) + f"_repeat{n}"
        copy[PROFILE_COLUMNS] *= 1 + .01*n
        frames.append(copy)
    return pd.concat(frames, ignore_index=True)


def fitted(reference, count=1, scope="same_instrument"):
    return fit_background(reference, family_id="test_family", template=reference_template(reference, "2026-12-01"),
                          target_block_operations=count, reference_scope=scope)


def target_score(model, factor=3.):
    observed = -100*factor*np.linspace(0, 1, 32)
    row = interval(8.)
    args = elapsed_comparison(row, {"command_elapsed_reference_median_s": 8.})[1]
    descriptive = waveform_deviation(observed, -100*np.linspace(0, 1, 32), **args)
    return score_background(row, observed, descriptive, model)


class BackgroundTests(unittest.TestCase):
    def test_excess_arithmetic_and_boundary(self):
        values = [0., 1., 2., 3., 4.]
        q95 = np.quantile(values, .95)
        self.assertAlmostEqual(excess_score(q95, values)["historical_excess_e"], 1.)
        self.assertAlmostEqual(excess_score(2., values)["historical_excess_e"], 0.)
        self.assertGreater(excess_score(10., values)["historical_excess_e"], 1.)
        self.assertLess(excess_score(0., values)["historical_excess_e"], 0.)

    def test_sparse_flat_and_nearflat_are_unresolved(self):
        for values in ([], [1.], [1., 2.], [1., 1., 1.], [1., 1.00000001, 1.00000002]):
            with self.subTest(values=values):
                score = excess_score(999., values)
                self.assertEqual(score["historical_background_status"], "unresolved")
                self.assertIsNone(score["historical_excess_e"])

    def test_batch_matches_scalar_all_masks_and_timing(self):
        reference = reference_fixture(runs=10)
        reference.loc[0, PROFILE_COLUMNS] = 0.
        reference.loc[1, PROFILE_COLUMNS] = np.r_[np.zeros(31), 100.]
        reference.loc[2, "command_elapsed_verified"] = False
        reference.loc[3, "command_elapsed_s"] = .001
        baseline = -100*np.linspace(0, 1, 32)
        settings = {"scales": dict(amplitude=.4, shape=.3, timing=.2, local=.6),
                    "weights": dict(amplitude=1, shape=2, timing=3, local=4)}
        summary = historical_elapsed_summary(reference)
        for timing in (False, True):
            batch = _batch_scores(reference, baseline, settings, summary, use_timing=timing)
            for position, (_, row) in enumerate(reference.iterrows()):
                args = elapsed_comparison(row, summary)[1] if timing else {}
                scalar = waveform_deviation(row[PROFILE_COLUMNS].to_numpy(float), baseline, calibration=settings, **args)
                self.assertAlmostEqual(batch.iloc[position].d, scalar["waveform_deviation_score"], places=12)
                self.assertEqual(batch.iloc[position]["mask"], scalar["waveform_component_mask"])

    def test_split_stable_disjoint_and_independent_of_order(self):
        runs = [f"run_{n}" for n in range(19)]
        train, calibration = split_physical_runs(runs)
        self.assertFalse(set(train) & set(calibration))
        self.assertEqual(set(train) | set(calibration), set(runs))
        self.assertEqual((train, calibration), split_physical_runs(runs[::-1] + runs[:4]))

    def test_calibration_changes_do_not_change_fitted_reference_or_scales(self):
        reference = reference_fixture(20)
        first = fitted(reference)
        changed = reference.copy()
        changed.loc[changed.physical_run_id.isin(first["calibration_ids"]), PROFILE_COLUMNS] *= 500
        changed.loc[changed.physical_run_id.isin(first["calibration_ids"]), "command_elapsed_s"] = 999
        second = fitted(changed)
        np.testing.assert_array_equal(first["training_median"], second["training_median"])
        self.assertEqual(first["settings"], second["settings"])
        self.assertEqual(first["training_elapsed"], second["training_elapsed"])
        self.assertEqual(target_score(first)["historical_calibration_target_d"],
                         target_score(second)["historical_calibration_target_d"])

    def test_run_maxima_not_median_waveforms_and_repeats_not_extra_n(self):
        reference = reference_fixture(12, repeats=4)
        model = fitted(reference, count=4)
        score = target_score(model)
        self.assertEqual(score["historical_background_physical_runs"], 12)
        self.assertEqual(score["historical_background_operations"], 48)
        self.assertEqual(score["historical_calibration_runs"], 6)
        self.assertEqual(score["historical_calibration_min_p"], 1/7)
        batch = _batch_scores(reference, model["training_median"], model["settings"], model["training_elapsed"])
        cal = batch.loc[batch.physical_run_id.isin(model["calibration_ids"])]
        maxima = cal.groupby("physical_run_id").d.max()
        saved = model["split_background"][True].set_index("physical_run_id").d
        np.testing.assert_allclose(maxima.sort_index(), saved.sort_index())

    def test_wrong_block_size_or_component_history_abstains(self):
        model = fitted(reference_fixture(12, repeats=4), count=3)
        score = target_score(model)
        self.assertIsNone(score["historical_calibration_p"])
        self.assertEqual(score["historical_calibration_runs"], 0)
        self.assertIsNotNone(score["historical_excess_e"])

    def test_rank_tail_ties_and_small_sample_limit(self):
        model = fitted(reference_fixture(36))
        score = target_score(model, factor=1e8)
        self.assertEqual(score["historical_calibration_runs"], 18)
        self.assertAlmostEqual(score["historical_calibration_p"], 1/19)
        self.assertEqual(score["historical_calibration_exceedances"], 0)
        self.assertGreater(score["historical_calibration_p"], .05)

    def test_floating_point_near_ties_count_as_exceedances(self):
        model = fitted(reference_fixture(12))
        preliminary = target_score(model)
        value = preliminary["historical_calibration_target_d"]
        for table in model["split_background"].values():
            table["d"] = value - 1e-14
        tied = target_score(model)
        self.assertEqual(tied["historical_calibration_p"], 1.)
        self.assertEqual(tied["historical_calibration_exceedances"], tied["historical_calibration_runs"])
        self.assertLess(tied["historical_calibration_comparison_threshold"], value)

    def test_pooled_sensor_uncertainty_withholds_p_but_not_effect(self):
        model = fitted(reference_fixture(12), scope="all_instruments_pooled")
        score = target_score(model)
        self.assertIsNone(score["historical_calibration_p"])
        self.assertEqual(score["historical_calibration_reason"], "pooled_raw_sensor_comparability_unverified")
        self.assertIsNotNone(score["historical_excess_e"])

    def test_timing_precision_must_match_frozen_and_calibration_data(self):
        reference = reference_fixture(12)
        model = fitted(reference)
        observed = -300*np.linspace(0, 1, 32)
        target = interval(8., resolution=1.)
        descriptive = waveform_deviation(observed, -100*np.linspace(0, 1, 32),
            target_duration_s=8., reference_duration_s=8., timing_verified=True)
        result = score_background(target, observed, descriptive, model)
        self.assertIsNone(result["historical_calibration_p"])
        self.assertEqual(result["historical_calibration_reason"], "target_or_training_timing_precision_unknown_or_mismatched")
        self.assertIsNotNone(result["historical_excess_e"])
        changed = reference.copy()
        changed.loc[changed.physical_run_id.isin(model["calibration_ids"]), "command_elapsed_timestamp_resolution_s"] = 1.
        result = target_score(fitted(changed))
        self.assertIsNone(result["historical_calibration_p"])
        self.assertEqual(result["historical_calibration_runs"], 0)

    def test_invalid_waveform_cannot_silently_become_zero(self):
        reference = reference_fixture(3)
        reference.loc[0, PROFILE_COLUMNS[0]] = np.nan
        with self.assertRaises(ValueError):
            _batch_scores(reference, -100*np.linspace(0, 1, 32), None, {})


class MultiplicityTests(unittest.TestCase):
    def test_by_matches_primary_library_implementation(self):
        p = np.r_[.0001, .03, .9, np.random.default_rng(4).uniform(size=50)]
        np.testing.assert_allclose(by_adjust(p), false_discovery_control(p, method="by"))
        for invalid in ([None], [1.1], [-.01], [[.2]], [np.nan]):
            with self.assertRaises((TypeError, ValueError)):
                by_adjust(invalid)

    def test_full_family_includes_below_background_and_missing_p(self):
        same = pd.DataFrame([dict(operation_id="a", historical_calibration_p=.001, historical_excess_e=4.),
                             dict(operation_id="b", historical_calibration_p=.02, historical_excess_e=.5)])
        cross = pd.DataFrame([dict(operation_id="a", historical_calibration_p=None, historical_excess_e=10.)])
        s, c, manifest = finalize_historical_tests(same, cross)
        expected = by_adjust([.001, .02, 1.])
        self.assertEqual(manifest["family_size"], 3)
        self.assertTrue(manifest["adjustment_before_evidence_filter"])
        np.testing.assert_allclose(s.historical_calibration_q_by.astype(float), expected[:2])
        self.assertIsNone(c.iloc[0].historical_calibration_q_by)
        self.assertTrue(historical_positive(s.iloc[0]))
        self.assertFalse(historical_positive(s.iloc[1]))
        self.assertEqual(c.iloc[0].historical_evidence_category, "exploratory_above_background")

    def test_empty_family_and_missing_fields_safe(self):
        same, cross, manifest = finalize_historical_tests(pd.DataFrame(), pd.DataFrame())
        self.assertEqual(manifest["family_size"], 0)
        self.assertTrue(set(BACKGROUND_FIELDS) <= set(same))
        self.assertFalse(historical_positive({"waveform_deviation_score": 999}))


class IntegrationTests(unittest.TestCase):
    def test_scans_exclude_bad_future_sibling_and_keep_both_views(self):
        frame, coverage = complete_fixture(same_runs=12, other_runs=12)
        for col, value in interval(8.).items():
            frame[col] = value
        frame.loc[1, "reference_eligible"] = False
        frame.loc[2, "run_start_time"] = "2030-01-01"
        frame.loc[3, "physical_run_id"] = "target_physical"
        frame.loc[3, "operation_id"] = "target_sibling"
        with tempfile.TemporaryDirectory() as tmp:
            same, _, members, smeta = scan_references(Path(tmp), "target", {}, (frame, {"parser_sha256":"x", "archives":[]}))
            cross, _, _, cmeta = scan_cross_instrument_fallback(Path(tmp), "target", {"target_op"}, {}, (frame, {}), coverage, independent=True)
            self.assertEqual(same.iloc[0].reference_physical_runs, 9)
            self.assertEqual(same.iloc[0].historical_target_block_operations, 2)
            self.assertNotIn("target_physical", set(members.reference_physical_run_id))
            s, c, manifest = finalize_historical_tests(same, cross)
            write_background_audit(tmp, s, c, manifest, smeta, cmeta)
            audit = pd.read_csv(Path(tmp)/"qpm_historical_background_audit.csv")
            self.assertEqual(len(audit), 2)
            saved = json.loads((Path(tmp)/"qpm_historical_background_manifest.json").read_text())
            self.assertEqual(len(saved["families"]), 2)
            for family in saved["families"]:
                self.assertFalse(set(family["training_physical_run_ids"]) & set(family["calibration_physical_run_ids"]))
                self.assertEqual(set(family["component_scale_training_ids"]), set(family["training_physical_run_ids"]))


if __name__ == "__main__":
    unittest.main()
