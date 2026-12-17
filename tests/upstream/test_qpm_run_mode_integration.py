"""Run-mode restrictions apply to execution and reporting, not outcome labels."""
from __future__ import annotations

from contextlib import ExitStack
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd

import qpm_dropout_plugin as plugin
from qpm_diagnostic_extensions import diagnostic_trigger
from qpm_run_mode_policy import apply_run_mode_policy
from test_qpm_diagnostic_routing import csa, lineage, trigger


def mapped_calls():
    """Deliberately include valid-looking paths so the mode gate must act first."""
    frame = lineage(["dropout", "partial_imbalance"] + ["surviving"] * 6)
    frame["observation_id"] = "obs_test"
    frame["path_status"] = ["failed", "failed"] + ["survivor"] * 6
    frame["positional_join_validated"] = True
    frame["barcode_plate_well"] = [f"A{i + 1}" for i in range(len(frame))]
    frame["sample_plate_well"] = frame.barcode_plate_well
    frame["workflow_block"] = 1
    return frame


class RunModeWorkflowTests(unittest.TestCase):
    def workflow(self, mode, *, low=False, peer=False):
        flags = apply_run_mode_policy(trigger(dropout=True, imbalance=True,
            absolute_low=low, low_outcomes=["total_reads"] if peer else []), mode)
        return plugin.build_diagnostic_workflow(mapped_calls(), flags, csa())

    def test_sample_to_report_retains_both_barcode_investigations(self):
        result = self.workflow("sampleToReport")
        for key in ("barcode_dropout", "barcode_imbalance"):
            self.assertTrue(result[key]["detected"])
            self.assertTrue(result[key]["qpm_analysis_enabled"])
            self.assertTrue(result[key]["qpm_requested"])
            self.assertEqual(result[key]["explanation_sources"], ["qpm"])

    def test_library_screen_labels_remain_without_qpm_explanation(self):
        result = self.workflow("libraryToReport")
        for key in ("barcode_dropout", "barcode_imbalance"):
            self.assertTrue(result[key]["detected"])
            self.assertEqual(result[key]["status"], "detected")
            self.assertFalse(result[key]["qpm_analysis_enabled"])
            self.assertFalse(result[key]["qpm_requested"])
            self.assertEqual(result[key]["qpm_status"], "not_applicable_library_to_report")
            self.assertEqual(result[key]["explanation_sources"], [])
            self.assertEqual(result[key]["evidence_scope"], "barcode_screen_only_qpm_not_applicable")
        self.assertFalse(result["run_historical_qpm_audit"])
        self.assertFalse(result["report_parts"][0]["required"])

    def test_missing_unknown_and_unsupported_modes_abstain(self):
        for mode in (None, "", "unknown", "sampleToReport_reanalysis", "Not recorded"):
            with self.subTest(mode=mode):
                result = self.workflow(mode)
                self.assertEqual(result["barcode_dropout"]["qpm_status"], "unresolved_run_mode")
                self.assertFalse(result["barcode_dropout"]["qpm_analysis_enabled"])
                self.assertEqual(result["barcode_dropout"]["explanation_sources"], [])

    def test_library_absolute_low_performance_keeps_both_other_parts(self):
        result = self.workflow("libraryToReport", low=True)
        self.assertTrue(result["low_performance"]["triggered"])
        self.assertEqual(result["low_performance"]["report_parts"], [1, 2])
        self.assertEqual(result["low_performance"]["explanation_sources"], ["qpm", "total_read_ml_metrics"])
        self.assertTrue(result["run_historical_qpm_audit"])
        self.assertFalse(result["barcode_dropout"]["qpm_requested"])

    def test_library_peer_low_performance_is_separate_from_barcode_flag(self):
        result = self.workflow("libraryToReport", peer=True)
        self.assertEqual(result["low_performance"]["triggers"], ["total_reads"])
        self.assertTrue(result["run_historical_qpm_audit"])
        self.assertFalse(result["barcode_imbalance"]["qpm_analysis_enabled"])

    def test_unknown_mode_still_allows_independent_low_performance(self):
        result = self.workflow(None, low=True)
        self.assertTrue(result["low_performance"]["triggered"])
        self.assertFalse(result["barcode_dropout"]["qpm_requested"])

    def test_workflow_rechecks_stale_enabled_flag_against_recorded_mode(self):
        flags = apply_run_mode_policy(trigger(dropout=True), "libraryToReport")
        flags["barcode_qpm_enabled"] = True
        flags["barcode_qpm_applicability"]["enabled"] = True
        result = plugin.build_diagnostic_workflow(mapped_calls(), flags, csa())
        self.assertFalse(result["barcode_dropout"]["qpm_analysis_enabled"])

    def test_unenriched_legacy_trigger_does_not_default_to_sample_to_report(self):
        flags = dict(has_dropout=True, has_imbalance=True, reasons=["barcode_dropout"],
                     run_qpm=True, low_outcomes=[], below_chip_lane_read_criterion=False)
        result = plugin.build_diagnostic_workflow(mapped_calls(), flags, {})
        self.assertFalse(result["barcode_dropout"]["qpm_analysis_enabled"])
        self.assertEqual(result["barcode_dropout"]["qpm_status"], "unresolved_run_mode")

    def test_real_trigger_does_not_activate_library_barcode_only_scan(self):
        outcomes = pd.DataFrame([dict(status="insufficient_peers", outcome="total_reads",
                                     target_value=30_000_000, reference_q05=None)])
        flags = diagnostic_trigger(mapped_calls(), outcomes, plugin.DEFAULT_CONFIG,
            dict(total_read_criterion_status="passed", low_performance_trigger=False),
            run_mode="libraryToReport")
        self.assertTrue(flags["has_dropout"])
        self.assertTrue(flags["has_imbalance"])
        self.assertFalse(flags["run_qpm"])
        self.assertEqual(flags["reasons"], [])
        self.assertEqual(flags["screening_reasons"], ["barcode_dropout", "barcode_imbalance"])

    def test_routing_html_names_applicability_without_erasing_detection(self):
        document = plugin.diagnostic_workflow_html(self.workflow("libraryToReport"))
        self.assertIn("Barcode screening only", document)
        self.assertIn("libraryToReport", document)
        self.assertIn("not applicable", document)
        self.assertIn("sampleToReport", document)


class _ReachedConclusions(Exception):
    """Stop after real execution routing, before unrelated rendering/export."""


class RunModeLineageTests(unittest.TestCase):
    def build(self, mode):
        source = mapped_calls().drop(columns=["positional_join_validated", "barcode_plate_well",
                                             "sample_plate_well", "workflow_block"])
        source["archive_id"] = "test_archive"
        mapping = pd.DataFrame([dict(observation_id="obs_test", planned_order=i + 1,
            positional_join_validated=True, barcode_plate_well=f"A{i + 1}",
            sample_plate_well=f"B{i + 1}", workflow_block=1) for i in range(len(source))])
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with patch("qpm_dropout_plugin.pd.read_csv", return_value=source), \
                 patch("qpm_dropout_plugin.locate_archive", return_value=(root / "input.CSA.txz", {})), \
                 patch("qpm_dropout_plugin.classify_barcode_outcomes", side_effect=lambda frame, *args: frame), \
                 patch("plot_dropout_workflow_curves.positional_mapping", return_value=mapping) as mapper:
                result, warnings, _, _ = plugin.build_barcode_lineage(root, "obs_test",
                    dict(plugin.DEFAULT_CONFIG), run_mode=mode)
        return result, mapper.call_count

    def test_library_and_unknown_modes_do_not_attempt_positional_mapper(self):
        for mode in ("libraryToReport", None, "unknown"):
            with self.subTest(mode=mode):
                result, count = self.build(mode)
                self.assertEqual(count, 0)
                self.assertTrue(result.barcode_plate_well.isna().all())
                self.assertEqual(result.outcome_class.tolist(), mapped_calls().outcome_class.tolist())

    def test_sample_to_report_calls_and_preserves_validated_mapping(self):
        result, count = self.build("sampleToReport")
        self.assertEqual(count, 1)
        self.assertTrue(result.positional_join_validated.all())
        self.assertEqual(result.barcode_plate_well.tolist(), [f"A{i + 1}" for i in range(8)])


class RunModeReportTests(unittest.TestCase):
    def render(self, mode, *, low=False, stale_initial=False, stale_baseline=False):
        calls = mapped_calls()
        flags = apply_run_mode_policy(trigger(dropout=True, imbalance=True, absolute_low=low), mode)
        diagnostics = csa()
        materials = {}
        if stale_initial:
            materials["DNA"] = dict(initial_candidate=dict(step="SHOULD_NOT_LEAK_STALE_BARCODE_STEP",
                failed_path_deviation_auc=1., permutation_p=.01, bh_fdr_q=.02))
        conclusions = dict(materials=materials,
            run_metadata=dict(run_mode=mode), barcode_qpm_applicability=flags["barcode_qpm_applicability"],
            shared_path_reference=dict(earliest_reference_deviation=None),
            qpm_trigger=flags, report_branch="within_run_barcode_comparison",
            causal_guardrail="Potential diagnostic evidence is not a proven cause.",
            baseline_comparison=({} if stale_baseline else dict(
                within_run_analysis_applicable=flags["barcode_qpm_enabled"],
                barcode_qpm_applicability=flags["barcode_qpm_applicability"])),
            csa_low_performance_diagnostics=diagnostics,
            diagnostic_workflow=plugin.build_diagnostic_workflow(calls, flags, diagnostics))
        marker = '<section id="csa-low-performance-diagnostics">UNIQUE_LOW_PERFORMANCE_SECTION</section>'
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            image = root / "figure.png"
            image.write_bytes(b"mock-local-test-image")
            with patch("qpm_dropout_plugin.baseline_html_section", return_value="INDEPENDENT_HISTORY_MARKER"), \
                 patch("qpm_dropout_plugin.csa_low_performance_html", return_value=marker), \
                 patch("qpm_dropout_plugin.run_metadata_html", return_value="Run metadata"), \
                 patch("qpm_run_mode_report.baseline_html_section", return_value="INDEPENDENT_HISTORY_MARKER"), \
                 patch("qpm_run_mode_report.csa_low_performance_html", return_value=marker), \
                 patch("qpm_run_mode_report.run_metadata_html", return_value="Run metadata"):
                report = plugin.make_html_report(root, "obs_test", calls, "DNA", pd.DataFrame(),
                    conclusions, [], image, pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), None)
                return report.read_text()

    def test_library_barcode_only_report_does_not_show_historical_investigation(self):
        document = self.render("libraryToReport")
        self.assertTrue("not applicable" in document)
        self.assertTrue("libraryToReport" in document)
        self.assertFalse("INDEPENDENT_HISTORY_MARKER" in document)
        self.assertFalse("UNIQUE_LOW_PERFORMANCE_SECTION" in document)
        self.assertFalse("<h2>Chronological QPM evidence</h2>" in document)
        self.assertFalse("<h2>Barcode-path reference fallback for insufficient replication</h2>" in document)

    def test_library_low_report_keeps_history_and_csa_but_not_selective_claims(self):
        document = self.render("libraryToReport", low=True, stale_initial=True)
        self.assertTrue("INDEPENDENT_HISTORY_MARKER" in document)
        self.assertTrue("UNIQUE_LOW_PERFORMANCE_SECTION" in document)
        self.assertFalse("SHOULD_NOT_LEAK_STALE_BARCODE_STEP" in document)
        self.assertFalse("<h2>Chronological QPM evidence</h2>" in document)

    def test_stale_sample_conclusion_is_not_reused_for_library_report(self):
        document = self.render("libraryToReport", stale_initial=True)
        self.assertFalse("SHOULD_NOT_LEAK_STALE_BARCODE_STEP" in document)
        self.assertFalse("Earliest localized DNA divergence" in document)

    def test_legacy_baseline_cannot_reintroduce_selective_library_evidence(self):
        document = self.render("libraryToReport", low=True, stale_initial=True, stale_baseline=True)
        self.assertFalse("INDEPENDENT_HISTORY_MARKER" in document)
        self.assertFalse("SHOULD_NOT_LEAK_STALE_BARCODE_STEP" in document)
        self.assertTrue("UNIQUE_LOW_PERFORMANCE_SECTION" in document)

    def test_unknown_mode_report_abstains_instead_of_showing_stale_failure(self):
        document = self.render(None, stale_initial=True)
        self.assertFalse("SHOULD_NOT_LEAK_STALE_BARCODE_STEP" in document)
        self.assertFalse("INDEPENDENT_HISTORY_MARKER" in document)

    def test_sample_report_keeps_qualified_existing_divergence(self):
        document = self.render("sampleToReport", stale_initial=True)
        self.assertTrue("SHOULD_NOT_LEAK_STALE_BARCODE_STEP" in document)
        self.assertTrue("Earliest localized DNA divergence" in document)
        self.assertTrue("INDEPENDENT_HISTORY_MARKER" in document)


class RunModeExecutionTests(unittest.TestCase):
    def execute_until_conclusions(self, mode, *, low=False):
        calls = mapped_calls()
        row = dict(observation_id="obs_test", operation_id="op_test", operation_index=1,
            qpm_has_er72=False, qpm_waveform_eligible=True,
            qpm_trace_quality_status="checked_no_er72")
        profiles = (pd.DataFrame([row]), {})
        qualification = pd.DataFrame([dict(observation_id="obs_test", reference_eligible=False,
            total_read_criterion_status="below_threshold" if low else "passed",
            low_performance_trigger=low, total_reads_value=10_000_000 if low else 30_000_000,
            total_reads_threshold=25_000_000)])
        outcomes = pd.DataFrame([dict(status="insufficient_peers", outcome="total_reads",
            target_value=30_000_000, reference_q05=None)])
        empty_scores = pd.DataFrame(columns=["operation_id", *plugin.REFERENCE_FIELDS])
        empty_coverage = pd.DataFrame(columns=plugin.COVERAGE_FIELDS)
        empty_reference = pd.DataFrame(columns=plugin.BARCODE_REFERENCE_COLUMNS)
        empty_summary = pd.DataFrame(columns=plugin.BARCODE_REFERENCE_SUMMARY_COLUMNS)
        qpm_quality = dict(target_er72_excluded_waveforms=0, target_other_unresolved_waveforms=0,
                           target_eligible_waveforms=1, bank_excluded_waveforms=0)
        mocks = {}
        with tempfile.TemporaryDirectory() as directory, ExitStack() as stack:
            root = Path(directory)
            for name, kwargs in {
                "qpm_reference_bank.resolve_reference_bank": dict(return_value=root),
                "qpm_reference_bank.reference_bank_info": dict(return_value={}),
                "build_run_metadata": dict(return_value=dict(run_mode=mode, warnings=[])),
                "build_barcode_lineage": dict(return_value=(calls, [], root / "input.CSA.txz", {})),
                "annotate_outcome_history": dict(return_value=(calls, pd.DataFrame(), {})),
                "load_runtime_qualification": dict(return_value=(qualification, {})),
                "build_outcome_benchmark": dict(return_value=(outcomes, pd.DataFrame(), pd.DataFrame(), {"warnings": []})),
                "write_benchmark": {},
                "build_low_performance_diagnostics": dict(return_value=dict(status="test", warnings=[])),
                "load_profiles": dict(return_value=profiles),
                "apply_runtime_qualification": dict(side_effect=lambda loaded, *args: loaded),
                "qpm_deviation_calibration.attach_component_calibration": dict(return_value=(profiles,
                    pd.DataFrame(), pd.DataFrame(), {"warning":"mocked calibration for routing test"})),
                "qpm_deviation_calibration.write_calibration_audit": {},
                "scan_references": dict(return_value=(empty_scores, empty_coverage, pd.DataFrame(), {"warnings": []})),
                "scan_cross_instrument_fallback": dict(return_value=(empty_scores, empty_coverage, pd.DataFrame(), {"warnings": []})),
                "write_trace_quality_audit": dict(return_value=qpm_quality),
                "internal_operation_frame": dict(return_value=pd.DataFrame([row])),
                "map_operations_to_paths": dict(return_value=(pd.DataFrame(), pd.DataFrame())),
                "summarize_step_evidence": dict(return_value=pd.DataFrame()),
                "build_barcode_reference_fallback": dict(return_value=(empty_reference, empty_summary)),
                "write_reference_audit": {},
                "add_volume_proxies": dict(return_value=(pd.DataFrame(), {"warning": "test only"})),
                "choose_focus_material": dict(return_value=None),
                "write_comparison": dict(return_value={}),
                "conclusion_payload": dict(side_effect=_ReachedConclusions),
            }.items():
                target = name if name.startswith(("qpm_reference_bank.", "qpm_deviation_calibration.")) else f"qpm_dropout_plugin.{name}"
                mocks[name] = stack.enter_context(patch(target, **kwargs))
            with self.assertRaises(_ReachedConclusions):
                plugin.run_plugin(root, "obs_test", root / "output", dict(plugin.DEFAULT_CONFIG))
        return mocks

    def assert_no_selective_analysis(self, mocks):
        for name in ("internal_operation_frame", "map_operations_to_paths",
                     "summarize_step_evidence", "build_barcode_reference_fallback"):
            mocks[name].assert_not_called()

    def test_library_barcode_only_skips_all_qpm_scans_even_with_fake_lineage(self):
        mocks = self.execute_until_conclusions("libraryToReport")
        self.assert_no_selective_analysis(mocks)
        for name in ("load_profiles", "scan_references", "scan_cross_instrument_fallback"):
            mocks[name].assert_not_called()

    def test_library_low_performance_runs_history_but_never_barcode_contrast(self):
        mocks = self.execute_until_conclusions("libraryToReport", low=True)
        self.assert_no_selective_analysis(mocks)
        mocks["scan_references"].assert_called_once()
        mocks["scan_cross_instrument_fallback"].assert_called_once()
        self.assertTrue(mocks["build_low_performance_diagnostics"].call_args.args[4]["below_chip_lane_read_criterion"])

    def test_unknown_mode_barcode_only_fails_closed_during_execution(self):
        mocks = self.execute_until_conclusions(None)
        self.assert_no_selective_analysis(mocks)
        mocks["load_profiles"].assert_not_called()

    def test_sample_to_report_still_reaches_internal_comparison(self):
        mocks = self.execute_until_conclusions("sampleToReport")
        mocks["internal_operation_frame"].assert_called_once()
        mocks["map_operations_to_paths"].assert_called_once()
        mocks["summarize_step_evidence"].assert_called_once()
        mocks["scan_references"].assert_called_once()
        mocks["scan_cross_instrument_fallback"].assert_called_once()


if __name__ == "__main__":
    unittest.main()
