"""Relative command elapsed propagation, uncertainty and leakage guards."""
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
import pandas as pd
from qpm_elapsed_comparison import (ELAPSED_FIELDS, collapse_path_elapsed, elapsed_comparison,
    historical_elapsed_summary, physical_run_elapsed, verified_elapsed)
from qpm_internal_comparison import collapse_paths, internal_operation_frame
from qpm_ranked_discovery import same_run_distances
from qpm_waveform_deviation import waveform_deviation
from qpm_waveform_reference import load_policy, scan_references
from qpm_cross_instrument_reference import scan_cross_instrument_fallback
from qpm_deviation_calibration import attach_component_calibration, fit_family_calibration, write_calibration_audit
from test_qpm_available_history import complete_fixture
from test_qpm_sparse_display import example
CACHE = {"parser_sha256": "synthetic", "archives": []}

def interval(value, *, resolution=.001, verified=True, status="matched_command_reply"):
    return dict(command_elapsed_s=value, command_elapsed_verified=verified, command_elapsed_status=status,
        command_elapsed_timestamp_resolution_s=resolution,
        command_elapsed_lower_s=max(0, value-resolution), command_elapsed_upper_s=value+resolution,
        command_elapsed_provenance_json=json.dumps({"send_line": 10, "reply_line": 14}))

def timed_fixture(same=3, other=2):
    frame, coverage = complete_fixture(same_runs=same, other_runs=other)
    for name, value in interval(3.105).items(): frame[name] = value
    for name, value in interval(6.210).items(): frame.loc[0, name] = value
    return frame, coverage

class IntervalPropagationTests(unittest.TestCase):
    def setUp(self): self.curve = -100*np.linspace(0, 1, 32)

    def test_command_interval_activates_t_not_normalized_progress(self):
        reference = historical_elapsed_summary(pd.DataFrame([
            dict(physical_run_id="r", observation_id="o", instrument_id="i", **interval(3.105))]))
        fields, args = elapsed_comparison(interval(6.210), reference)
        score = waveform_deviation(self.curve, self.curve, **args)
        self.assertEqual(score["waveform_component_coverage"], "4/4")
        self.assertAlmostEqual(json.loads(score["waveform_component_raw_json"])["timing"], 1.)
        self.assertEqual(fields["command_elapsed_duration_ratio"], 2.)
        self.assertEqual(fields["command_elapsed_pct_difference"], 100.)
        self.assertEqual(fields["command_elapsed_reference_physical_runs"], 1)

    def test_missing_ambiguous_and_subresolution_are_not_zero_t(self):
        baseline = waveform_deviation(self.curve*1.4, self.curve)
        for target in [interval(12, verified=False), interval(12, status="ambiguous_multiple_motion_commands"),
                       interval(.5, resolution=1), interval(1, resolution=1), {}]:
            fields, args = elapsed_comparison(target, {"command_elapsed_reference_median_s": 6.})
            score = waveform_deviation(self.curve*1.4, self.curve, **args)
            self.assertEqual(score["waveform_component_coverage"], "3/4")
            self.assertIsNone(score["waveform_timing_component"])
            for key in ["waveform_deviation_score", "waveform_amplitude_component", "waveform_shape_component", "waveform_local_component"]:
                self.assertEqual(score[key], baseline[key])
            if target.get("command_elapsed_s") == .5:
                self.assertEqual(fields["command_elapsed_target_s"], .5)
                self.assertIn("timestamp_resolution", fields["command_elapsed_comparison_status"])

    def test_coarse_precision_and_equal_intervals_are_not_effect_size_missingness(self):
        for reference in [3., 7.]:
            fields, args = elapsed_comparison(interval(7, resolution=1),
                {"command_elapsed_reference_median_s": reference, "command_elapsed_reference_resolution_s": 1.})
            score = waveform_deviation(self.curve, self.curve, **args)
            self.assertTrue(args["timing_verified"])
            self.assertEqual(score["waveform_component_coverage"], "4/4")
            self.assertEqual(fields["command_elapsed_target_lower_s"], 6)
            self.assertEqual(fields["command_elapsed_target_upper_s"], 8)
            self.assertIn("1 s", fields["command_elapsed_precision_note"])
            if reference == 7.: self.assertEqual(score["waveform_timing_component"], 0.)
        self.assertIsNone(verified_elapsed({**interval(2), "command_elapsed_s": True}))

    def test_history_one_physical_run_vote_and_timing_subset_counts(self):
        entries = [dict(physical_run_id="a", observation_id="a1", instrument_id="i1", **interval(2)),
            dict(physical_run_id="a", observation_id="a1", instrument_id="i1", **interval(4)),
            dict(physical_run_id="a", observation_id="a2", instrument_id="i1", **interval(7)),
            dict(physical_run_id="b", observation_id="b1", instrument_id="i2", **interval(9)),
            dict(physical_run_id="c", observation_id="c1", instrument_id="i3", **interval(99, verified=False)),
            dict(physical_run_id="d", observation_id="d1", instrument_id="i3", **interval(1, resolution=1))]
        frame = pd.DataFrame(entries)
        per_run, _ = physical_run_elapsed(frame)
        self.assertEqual(per_run.to_dict(), {"a": 5., "b": 9.})
        result = historical_elapsed_summary(frame)
        self.assertEqual(result["command_elapsed_reference_median_s"], 7)
        self.assertEqual(result["command_elapsed_reference_physical_runs"], 2)
        self.assertEqual(result["command_elapsed_reference_instruments"], 2)
        self.assertEqual(result["command_elapsed_reference_operations"], 4)
        self.assertAlmostEqual(result["command_elapsed_reference_q05_s"], 5.2)
        self.assertAlmostEqual(result["command_elapsed_reference_q95_s"], 8.8)

    def test_retry_collapse_and_same_run_one_path_vote(self):
        _, mapped = example(failed=1, survivors=2)
        for name, value in interval(6).items(): mapped[name] = value
        for name, value in interval(12).items(): mapped.loc[0, name] = value
        retries = pd.concat([mapped.iloc[[0]], mapped.iloc[[0]]], ignore_index=True)
        retries.operation_id = ["retry_verified", "retry_ambiguous"]
        retries.command_elapsed_s = [16., 999.]
        retries.command_elapsed_verified = [True, False]
        paths = collapse_paths(pd.concat([mapped, retries], ignore_index=True))
        affected = paths.loc[paths.path_status.eq("failed")].iloc[0]
        self.assertEqual(affected.command_elapsed_s, 14.)
        self.assertEqual(affected.command_elapsed_path_valid_operations, 2)
        self.assertEqual(affected.command_elapsed_path_total_operations, 3)
        self.assertIsNone(affected.command_sent_timestamp)
        self.assertEqual(len(json.loads(affected.command_elapsed_provenance_json)), 2)
        score = same_run_distances(paths)
        self.assertEqual(score["waveform_component_coverage"], "4/4")
        self.assertEqual(score["command_elapsed_reference_paths"], 2)
        self.assertAlmostEqual(score["command_elapsed_duration_ratio"], 14/6)

    def test_path_only_subresolution_stays_descriptive(self):
        row = collapse_path_elapsed(pd.DataFrame([dict(operation_id="a", **interval(1, resolution=1))]))
        self.assertEqual(row["command_elapsed_s"], 1)
        self.assertEqual(row["command_elapsed_path_valid_operations"], 0)
        self.assertIsNone(verified_elapsed(row))

    def test_path_provenance_never_inherits_arbitrary_first_command(self):
        entries = pd.DataFrame([
            dict(operation_id="invalid", command_elapsed_command_id=1, **interval(99, verified=False)),
            dict(operation_id="valid", command_elapsed_command_id=2, **interval(6))])
        single = collapse_path_elapsed(entries)
        self.assertEqual(single["command_elapsed_command_id"], 2)
        self.assertAlmostEqual(single["command_elapsed_lower_s"], 5.999)
        third = dict(operation_id="second_valid", command_elapsed_command_id=3, **interval(8))
        multiple = collapse_path_elapsed(pd.concat([entries, pd.DataFrame([third])], ignore_index=True))
        self.assertIsNone(multiple["command_elapsed_command_id"])
        self.assertIsNone(multiple["command_elapsed_attempt_count"])
        self.assertEqual(multiple["command_elapsed_s"], 7)
        self.assertAlmostEqual(multiple["command_elapsed_lower_s"], 6.999)
        self.assertAlmostEqual(multiple["command_elapsed_upper_s"], 7.001)

class HistoricalTimingTests(unittest.TestCase):
    def test_empty_target_writes_schema_and_explicit_abstention(self):
        frame, _ = timed_fixture()
        frame = frame.loc[frame.observation_id.ne("target")]
        with tempfile.TemporaryDirectory() as tmp:
            _, families, members, manifest = attach_component_calibration((frame, {}), "target", load_policy(Path(tmp)))
            write_calibration_audit(Path(tmp), families, members, manifest)
            self.assertTrue(pd.read_csv(Path(tmp)/"qpm_component_calibration.csv").empty)
            self.assertTrue(pd.read_csv(Path(tmp)/"qpm_component_calibration_members.csv").empty)
        self.assertEqual(manifest["reason"], "no_compatible_target_operations")
        self.assertFalse(manifest["timing_used"])
        self.assertFalse(manifest["timing_available"])

    def test_same_and_pooled_share_t_definition(self):
        frame, coverage = timed_fixture()
        with tempfile.TemporaryDirectory() as tmp:
            profiles, _, _, _ = attach_component_calibration((frame, CACHE), "target", load_policy(Path(tmp)))
            same = scan_references(Path(tmp), "target", {}, profiles)[0].iloc[0]
            pooled = scan_cross_instrument_fallback(Path(tmp), "target", {"target_op"}, {}, profiles,
                coverage, independent=True)[0].iloc[0]
        for record, count in [(same, 3), (pooled, 5)]:
            self.assertEqual(record.waveform_component_coverage, "4/4")
            self.assertEqual(record.command_elapsed_reference_physical_runs, count)
            self.assertEqual(record.command_elapsed_duration_ratio, 2.)
            self.assertAlmostEqual(json.loads(record.waveform_component_raw_json)["timing"], 1.)
            self.assertTrue(set(ELAPSED_FIELDS) <= set(record.index))
        self.assertEqual(pooled.command_elapsed_reference_instruments, 2)

    def test_missing_timing_keeps_waveform_reference(self):
        frame, _ = timed_fixture()
        frame.loc[1:, "command_elapsed_verified"] = False
        with tempfile.TemporaryDirectory() as tmp:
            scores, _, members, _ = scan_references(Path(tmp), "target", {}, (frame, CACHE))
        self.assertEqual(scores.iloc[0].waveform_component_coverage, "3/4")
        self.assertEqual(scores.iloc[0].reference_physical_runs, 3)
        self.assertEqual(scores.iloc[0].command_elapsed_reference_physical_runs, 0)
        self.assertFalse(members.reference_command_elapsed_included.any())
        self.assertTrue(pd.isna(scores.iloc[0].waveform_timing_component))

    def test_historical_merge_keeps_original_target_elapsed_and_source(self):
        frame, _ = timed_fixture()
        with tempfile.TemporaryDirectory() as tmp:
            scores, coverage, _, _ = scan_references(Path(tmp), "target", {}, (frame, CACHE))
        result = internal_operation_frame(frame, "target", scores, coverage)
        self.assertEqual(result.iloc[0].command_elapsed_s, 6.210)
        self.assertEqual(result.iloc[0].command_elapsed_provenance_json, frame.iloc[0].command_elapsed_provenance_json)
        self.assertFalse(any(name.endswith("_x") or name.endswith("_y") for name in result))

    def test_elapsed_loo_scale_is_reference_only(self):
        values = np.array([3., 4., 5., 6.])
        references = np.array([np.median(np.delete(values, n)) for n in range(len(values))])
        expected = max(.10, np.quantile(np.abs(np.log2(values/references)), .9))
        result = fit_family_calibration(np.tile(np.linspace(0, 100, 32), (4, 1)), family_id="family",
            runs=["a", "b", "c", "d"], elapsed_s=values, elapsed_runs=["a", "b", "c", "d"])
        self.assertAlmostEqual(result["scales"]["timing"], expected)
        self.assertEqual(result["component_training_run_counts"]["timing"], 4)
        self.assertIn("timing", result["empirical_components"])

    def test_reference_quantization_floor_and_provenance(self):
        result = fit_family_calibration(np.tile(np.linspace(0, 100, 32), (3, 1)), family_id="family",
            elapsed_s=[3., 3., 3.], elapsed_resolution_s=[1., 1., 1.])
        self.assertAlmostEqual(result["scales"]["timing"], np.log2(1+1/3))
        self.assertEqual(result["timing_reference_timestamp_resolution_s"], 1.)
        self.assertEqual(result["timing_reference_median_elapsed_s"], 3.)
        self.assertIn("reference_only", result["timing_scale_floor_definition"])

    def test_target_sibling_future_bad_units_and_ambiguous_excluded_from_scale(self):
        frame, _ = timed_fixture(same=5, other=5)
        frame.loc[1, "reference_eligible"] = False
        frame.loc[2, "run_start_time"] = "2027-01-01"
        frame.loc[3, "pressure_unit"] = "kPa"
        frame.loc[4, "physical_run_id"] = "target_physical"
        frame.loc[5, "command_elapsed_verified"] = False
        with tempfile.TemporaryDirectory() as tmp:
            policy = load_policy(Path(tmp))
            first, families, members, manifest = attach_component_calibration((frame, {}), "target", policy)
            first_settings = first[0].loc[0, "waveform_component_calibration_json"]
            frame.loc[0, "command_elapsed_s"] = 1e6
            frame.loc[0, "command_elapsed_timestamp_resolution_s"] = 100.
            repeat = attach_component_calibration((frame, {}), "target", policy)
        self.assertEqual(first_settings, repeat[0][0].loc[0, "waveform_component_calibration_json"])
        self.assertEqual(families.iloc[0].calibration_physical_runs, 6)
        self.assertEqual(families.iloc[0].calibration_timing_physical_runs, 5)
        self.assertFalse(manifest["target_elapsed_used_for_scale_fitting"])
        self.assertEqual(int(members.reference_command_elapsed_included.sum()), 5)

if __name__ == "__main__": unittest.main()
