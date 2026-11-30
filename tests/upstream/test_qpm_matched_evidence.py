"""Aligned target-event display is not extra analysis or independent evidence."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from matplotlib.figure import Figure
import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal

from qpm_cross_instrument_reference import normalize_shape
from qpm_discovery_timeline import build_discovery_timeline
from qpm_matched_evidence import build_matched_events, write_matched_comparison, html_section, plot_matched_comparison
from test_qpm_sparse_display import example, PALETTE


def history(mapped, mode, positions=None):
    positions = list(range(len(mapped))) if positions is None else positions
    rows = []
    for position in positions:
        source = mapped.iloc[position]
        raw = np.asarray(json.loads(source.observed_profile), dtype=float)
        observed = raw if mode == "same_instrument" else normalize_shape(raw)
        rows.append(dict(operation_id=source.operation_id, operation_index=source.operation_index,
            operation=source.operation, pipette=source.pipette, programmed_volume_ul=source.programmed_volume_ul,
            observed_profile=source.observed_profile, reference_observed_profile=observed.tolist(),
            reference_median_profile=(observed*.8).tolist(), reference_q05_profile=(observed*1.2-1).tolist(),
            reference_q95_profile=(observed*.5+1).tolist(), qpm_has_er72=False,
            qpm_waveform_eligible=True, qpm_trace_quality_status="checked_no_er72",
            command_context_status="command_verified", instrument_id="inst_target",
            reference_instrument_ids="inst_target" if mode == "same_instrument" else "inst_other1|inst_other2",
            reference_instruments=1 if mode == "same_instrument" else 2,
            reference_physical_runs=8, reference_scope="same_instrument" if mode == "same_instrument" else "cross_instrument_shape",
            reference_profile_unit="raw_sensor_counts" if mode == "same_instrument" else "dimensionless_shape",
            reference_positive=True, qpm_anomaly_percentile=.99, outside_90pct_envelope_fraction=.75,
            historical_excess_e=2., historical_evidence_category="exploratory_above_background",
            historical_background_status="resolved_descriptive", historical_background_physical_runs=8,
            matched_reference_level="physical_same_instrument_cross_step" if mode == "same_instrument" else "physical_cross_instrument_shape_step_location",
            workflow_stage="library_preparation", process_step="reaction_transfer", location=source.location,
            liquid_class_index=55, pressure_unit=source.pressure_unit, volume_proxy_status="not_evaluated",
            evidence_role="earliest_covered_reference_anomaly" if position == positions[0] else "later_reference_anomaly"))
    return pd.DataFrame(rows)


def mark_background(frame, mask=None, positive=True):
    """Explicit current-policy fixture; legacy percentile flags do not select."""
    mask = pd.Series(True, index=frame.index) if mask is None else mask
    frame.loc[mask, "reference_positive"] = positive
    frame.loc[mask, "historical_excess_e"] = 2. if positive else .5
    frame.loc[mask, "historical_evidence_category"] = "exploratory_above_background" if positive else "within_background"


def case(eligible=True, failed=3, survivors=3):
    tests, mapped = example(failed=failed, survivors=survivors, eligible=eligible,
        role="initial_candidate" if eligible else "insufficient_replication")
    return tests, mapped, {mode: history(mapped, mode) for mode in ["same_instrument", "cross_instrument"]}


class MatchedEvidenceTests(unittest.TestCase):
    def test_exact_same_target_in_all_three_views_and_no_input_mutation(self):
        tests, mapped, histories = case()
        original = [tests.copy(deep=True), mapped.copy(deep=True),
                    {key: value.copy(deep=True) for key, value in histories.items()}]
        events, coverage = build_matched_events(tests, mapped, histories)
        self.assertEqual(len(events), 1)
        self.assertEqual(len(coverage), 3)
        event = events[0]
        self.assertEqual(event["target_operation_id"], "g1_op0")
        self.assertTrue(event["representative_is_affected"])
        self.assertTrue(all(view["available"] for view in event["views"].values()))
        self.assertEqual({view["target_operation_id"] for view in event["views"].values()}, {"g1_op0"})
        self.assertEqual(event["views"]["within_run"]["failed_path_deviation_auc"], .99)
        self.assertTrue(event["same_run_comparison_anchor"])
        self.assertTrue(event["same_run_anchor_qualified"])
        self.assertEqual(event["matched_selection"]["anchor_group_id"], "g1")
        self.assertEqual(event["matched_selection"]["selection_status"], "earliest_measurable_same_run_anchor")
        assert_frame_equal(tests, original[0]); assert_frame_equal(mapped, original[1])
        for key in histories: assert_frame_equal(histories[key], original[2][key])

    def test_missing_exact_target_never_borrows_another_operation(self):
        tests, mapped, histories = case()
        histories["same_instrument"] = history(mapped, "same_instrument", [1, 2])
        events, _ = build_matched_events(tests, mapped, histories)
        event = events[0]
        # First failed operation has other-instrument coverage. A later same-
        # instrument-covered operation is not substituted to fill the column.
        self.assertEqual(event["target_operation_id"], "g1_op0")
        self.assertFalse(event["views"]["same_instrument"]["available"])
        self.assertTrue(event["views"]["cross_instrument"]["available"])
        self.assertGreater(event["views"]["same_instrument"]["other_group_operations_with_compatible_history"], 0)

    def test_first_covered_failed_operation_is_not_largest_anomaly(self):
        tests, mapped, histories = case()
        for mode in histories:
            mark_background(histories[mode], histories[mode].index == 0, positive=False)
            histories[mode].loc[0, "qpm_anomaly_percentile"] = .1
            histories[mode].loc[1, "qpm_anomaly_percentile"] = 1.0
        events, _ = build_matched_events(tests, mapped, histories)
        self.assertEqual(events[0]["target_operation_id"], "g1_op0")
        self.assertFalse(events[0]["views"]["same_instrument"]["reference_positive"])

    def test_when_first_operation_uncovered_next_failed_is_explicit_anchor(self):
        tests, mapped, histories = case()
        for mode in histories: histories[mode] = history(mapped, mode, [1, 2])
        events, _ = build_matched_events(tests, mapped, histories)
        self.assertEqual(events[0]["target_operation_id"], "g1_op0")
        self.assertIn("history_not_used", events[0]["representative_selection_rule"])
        self.assertFalse(events[0]["views"]["same_instrument"]["available"])

    def test_no_history_preserves_within_group_and_explicit_absence(self):
        tests, mapped, _ = case()
        events, _ = build_matched_events(tests, mapped, {})
        self.assertTrue(events[0]["views"]["within_run"]["available"])
        self.assertFalse(events[0]["views"]["same_instrument"]["available"])
        self.assertFalse(events[0]["views"]["cross_instrument"]["available"])

    def test_sparse_curves_retain_missing_auc_p_q(self):
        tests, mapped, histories = case(eligible=False, failed=1, survivors=7)
        events, _ = build_matched_events(tests, mapped, histories)
        within = events[0]["views"]["within_run"]
        self.assertTrue(within["available"])
        self.assertTrue(within["descriptive_only"])
        self.assertIsNone(within["failed_path_deviation_auc"])
        self.assertIsNone(within["permutation_p"])
        self.assertIsNone(within["bh_fdr_q"])

    def test_er72_target_cannot_supply_anchor_or_historical_curve(self):
        tests, mapped, histories = case(failed=1, survivors=3, eligible=False)
        mapped.loc[0, ["qpm_has_er72", "qpm_waveform_eligible"]] = [True, False]
        for mode in histories:
            histories[mode] = histories[mode].iloc[:1].copy()
            histories[mode].loc[histories[mode].index[0], ["qpm_has_er72", "qpm_waveform_eligible"]] = [True, False]
        events, coverage = build_matched_events(tests, mapped, histories)
        self.assertEqual(events, [])
        self.assertFalse(coverage.available.any())

    def test_reference_replication_units_and_population_fail_closed(self):
        changes = [dict(reference_physical_runs=0), dict(reference_profile_unit="kPa"),
                   dict(reference_instrument_ids="inst_target|inst_other1"),
                   dict(command_context_status="unresolved"),
                   dict(qpm_trace_quality_status="unresolved")]
        for change in changes:
            with self.subTest(change=change):
                tests, mapped, histories = case()
                histories["cross_instrument"] = histories["cross_instrument"].assign(**change)
                events, _ = build_matched_events(tests, mapped, histories)
                self.assertFalse(events[0]["views"]["cross_instrument"]["available"])

    def test_target_trace_mismatch_not_hidden_by_matching_operation_id(self):
        tests, mapped, histories = case()
        histories["same_instrument"]["reference_observed_profile"] = [[7.]*32 for _ in range(len(mapped))]
        events, _ = build_matched_events(tests, mapped, histories)
        self.assertFalse(events[0]["views"]["same_instrument"]["available"])
        self.assertIn("target_trace_mismatch", events[0]["views"]["same_instrument"]["unavailable_reason"])

    def test_shared_unmapped_history_remains_discovery_only_not_a_matched_event(self):
        _, mapped, histories = case()
        histories = {mode: frame.iloc[:2].drop(columns="observed_profile").copy() for mode, frame in histories.items()}
        events, coverage = build_matched_events(pd.DataFrame(), pd.DataFrame(), histories)
        self.assertEqual(events, [])
        self.assertEqual(len(coverage), 0)
        self.assertFalse(coverage.available.any())
        timeline = build_discovery_timeline(pd.DataFrame(), pd.DataFrame(), histories)
        independent = [row for row in timeline["summary"] if row["discovery_mode"] == "independent"
                       and row["baseline_id"] != "within_run"]
        self.assertTrue(all(row["status"] == "exploratory_above_background" for row in independent))
        self.assertTrue(all(row["evidence_scope"] == "shared_or_unmapped_reference_only" for row in independent))
        self.assertTrue(all(row["operation_index"] is None for row in timeline["summary"]
                            if row["discovery_mode"] == "matched"))

    def test_cross_only_unmapped_discovery_uses_shape_but_never_supplies_matched_anchor(self):
        _, mapped, histories = case()
        histories = {"cross_instrument": histories["cross_instrument"].iloc[:2].drop(columns="observed_profile")}
        events, coverage = build_matched_events(pd.DataFrame(), pd.DataFrame(), histories)
        self.assertEqual(events, [])
        self.assertFalse(coverage.available.any())
        timeline = build_discovery_timeline(pd.DataFrame(), pd.DataFrame(), histories)
        cross = next(row for row in timeline["summary"] if row["discovery_mode"] == "independent"
                     and row["baseline_id"] == "cross_instrument")
        self.assertEqual(cross["profile_unit"], "dimensionless_shape")
        self.assertEqual(cross["status"], "exploratory_above_background")
        self.assertFalse(cross["causal"])

    def test_all_affected_history_cannot_replace_missing_same_run_comparison_anchor(self):
        tests, mapped, histories = case(failed=1, survivors=0, eligible=False)
        events, coverage = build_matched_events(tests, mapped, histories)
        self.assertEqual(events, [])
        self.assertFalse(coverage.available.any())
        timeline = build_discovery_timeline(tests, mapped, histories)
        affected = [row for row in timeline["summary"] if row["discovery_mode"] == "matched"
                    and row["baseline_id"] != "within_run"]
        self.assertTrue(all(row["evidence_scope"] == "affected_path_reference_only" for row in affected))
        self.assertTrue(all(row["operation_index"] == 10 for row in affected))

    def test_coverage_retains_insufficient_reference_count_for_exact_target(self):
        tests, mapped, histories = case()
        histories["same_instrument"] = pd.DataFrame()
        histories["same_instrument_coverage"] = pd.DataFrame([dict(operation_id="g1_op0",
            maximum_available_reference_runs=3, reason="insufficient_compatible_physical_runs")])
        events, _ = build_matched_events(tests, mapped, histories)
        view = events[0]["views"]["same_instrument"]
        self.assertFalse(view["available"])
        self.assertEqual(view["available_reference_physical_runs"], 3)
        self.assertIn("insufficient_compatible_physical_runs", view["unavailable_reason"])

    def test_duplicate_history_target_abstains_instead_of_picking_score(self):
        tests, mapped, histories = case()
        histories["same_instrument"] = pd.concat([histories["same_instrument"], histories["same_instrument"].iloc[:1]], ignore_index=True)
        events, _ = build_matched_events(tests, mapped, histories)
        self.assertFalse(events[0]["views"]["same_instrument"]["available"])
        self.assertIn("duplicate", events[0]["views"]["same_instrument"]["unavailable_reason"])

    def test_empty_inputs_have_no_padded_evidence_cells(self):
        events, coverage = build_matched_events(pd.DataFrame(), pd.DataFrame(), {})
        self.assertEqual(events, [])
        self.assertEqual(len(coverage), 0)
        self.assertFalse(coverage.available.any())

    def test_matched_legends_do_not_cover_statistics_or_reference_notes(self):
        tests, mapped, histories = case()
        events, _ = build_matched_events(tests, mapped, histories)
        checks = []

        def inspect(fig, filename, *args, **kwargs):
            fig.canvas.draw()
            renderer = fig.canvas.get_renderer()
            for axis in fig.axes:
                legend = axis.get_legend()
                notes = [text for text in axis.texts if text.get_bbox_patch() is not None]
                if legend is not None and notes:
                    bounds = legend.get_window_extent(renderer)
                    for note in notes:
                        checks.append((bounds, note.get_window_extent(renderer), str(filename)))

        with tempfile.TemporaryDirectory() as directory, patch.object(Figure, "savefig", autospec=True, side_effect=inspect):
            plot_matched_comparison(Path(directory), pd.DataFrame(), tests, mapped, histories, events, PALETTE)
        self.assertEqual(len(checks), 9)  # Three populated panels × three exports.
        for legend_bounds, note_bounds, filename in checks:
            self.assertFalse(legend_bounds.overlaps(note_bounds), filename)

    def test_new_artifacts_and_html_are_distinct_and_do_not_rewrite_old_tables(self):
        tests, mapped, histories = case()
        def fake_plot(output, *args, **kwargs):
            for suffix in ["png", "pdf", "svg"]:
                (Path(output) / f"qpm_matched_evidence.{suffix}").write_bytes(b"test-render-only")
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            old = output / "qpm_displayed_evidence.csv"
            old.write_text("independent,unchanged\n")
            with patch("qpm_matched_evidence.plot_matched_comparison", side_effect=fake_plot):
                payload = write_matched_comparison(output, pd.DataFrame(), tests, mapped, histories, {}, PALETTE)
            self.assertEqual(old.read_text(), "independent,unchanged\n")
            self.assertEqual(payload["barcode_y_scale"], "linear")
            self.assertFalse(payload["group_statistics_recomputed"])
            self.assertFalse(payload["independent_selections_changed"])
            self.assertTrue(payload["same_run_anchored_matched_comparison"])
            self.assertTrue(payload["historical_discoveries_do_not_select_matched_rows"])
            self.assertFalse(payload["each_views_earliest_group_retained"])
            self.assertEqual(payload["matched_selection"]["anchor_group_id"], "g1")
            self.assertEqual(payload["matched_selection"]["anchor_group_start_operation_index"], 10)
            self.assertEqual(payload["matched_selection"]["selection_status"], "earliest_measurable_same_run_anchor")
            self.assertTrue((output / "qpm_matched_evidence.csv").is_file())
            document = html_section(output, payload)
            self.assertIn("Matched-event comparison", document)
            self.assertIn("not three independent biological", document)
            self.assertIn("exact same group and target path-operation IDs", document)

    def test_no_paired_same_run_group_manifest_is_unavailable_not_a_historical_substitute(self):
        tests, mapped, histories = case(eligible=False, failed=1, survivors=0)
        originals = {mode: frame.copy(deep=True) for mode, frame in histories.items()}

        def fake_plot(output, *args, **kwargs):
            for suffix in ["png", "pdf", "svg"]:
                (Path(output) / f"qpm_matched_evidence.{suffix}").write_bytes(b"test-only-empty-comparison")

        with tempfile.TemporaryDirectory() as directory, patch(
                "qpm_matched_evidence.plot_matched_comparison", side_effect=fake_plot):
            payload = write_matched_comparison(Path(directory), pd.DataFrame(), tests, mapped,
                                               histories, {}, PALETTE)
            document = html_section(Path(directory), payload)
        self.assertEqual(payload["status"], "no_available_anchor_event")
        self.assertEqual(payload["events"], [])
        self.assertTrue(payload["same_run_anchored_matched_comparison"])
        self.assertTrue(payload["historical_discoveries_do_not_select_matched_rows"])
        self.assertEqual(payload["matched_selection"]["selection_status"], "unavailable_no_paired_same_run_curves")
        self.assertIsNone(payload["matched_selection"]["anchor_group_id"])
        self.assertTrue(all(not row["available"] for row in payload["coverage"]))
        self.assertIn("No paired same-run operation group is available", document)
        for mode in histories:
            assert_frame_equal(histories[mode], originals[mode])


if __name__ == "__main__":
    unittest.main()
