"""Offline live-publication checks: tiny CSA, real manifest and retained scope."""
import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq

import qpm_compact_fleet_report as report
import qpm_sequencing_flow as flow
from run_manual_csa_plugin import digest, sequencing_flow_cache_valid


class LiveFlow(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.project = Path(folder.name)
        self.dest = self.project / "report"
        self.dest.mkdir()
        self.archive = self.project / "fixture.CSA.txz"
        with zipfile.ZipFile(self.archive, "w") as z:
            z.writestr("CSA/plugins/ValkyrieWorkflow/results.json",
                       json.dumps({"flow_rate": {"mean": 80, "true_active": 4}}))
        self.ids = dict(observation_id="Obs", physical_run_id="Run")
        self.row = dict(**self.ids, archive_id="A", archive_sha256=digest(self.archive))
        self.screen = dict(**self.ids, archive_id="A", evaluated_lane_count=1)
        self.manifest = self.project / "csa_transfer_manifest.csv"
        self.manifest.write_text("archive_id,local_path,sha256\nA,fixture.CSA.txz," + digest(self.archive) + "\n")
        self.core = self.project / "csa_ml_dataset.parquet"
        pq.write_table(pa.Table.from_pylist([self.row]), self.core)
        self.write("run_metadata.json", dict(**self.ids, run_mode="sampleToReport"))
        self.write("qpm_command_elapsed_audit.json", dict(target_waveform_operations=0,
                   counts_apply_to_loaded_quality_eligible_waveforms_only=True, status="not_loaded_or_not_requested"))
        (self.dest / "qpm_command_elapsed_target.csv").write_text("operation_id\n")
        (self.dest / "barcode_dropout_calls.csv").write_text("material_type\n")
        self.html = self.dest / "qpm_dropout_report.html"
        self.details = self.dest / "qpm_csa_details.html"

    def write(self, name, data):
        (self.dest / name).write_text(json.dumps(data))

    def publish(self, low=False, dropout=False, live=True, rows=(), length_only=False):
        from qpm_v30_metrics import _result

        ranked = _result(list(rows), {}, self.ids["observation_id"])
        self.write("qpm_v30_manifest.json", dict(**self.ids, low=low, dropout=dropout, metric_rows=len(rows),
                   source_directory=str(self.dest), version=report.SCORE_VERSION, issue=ranked["hypothesis"]))
        trigger = dict(chip_lane_read_criterion=self.screen, below_chip_lane_read_criterion=low,
                       has_dropout=dropout, barcode_qpm_enabled=True)
        if length_only:
            trigger.update(below_chip_lane_read_criterion=False, low_outcomes=["mean_read_length_bp"])
        self.write("initial_failure_candidates.json", {"qpm_trigger": trigger})
        if low:
            self.write("qpm_top10_plugin_metrics.json", ranked)
        with patch("qpm_compact_fleet_evidence.render", return_value=("<p>QPM evidence</p>", "", "", [])):
            return report.publish_case(self.dest, self.dest, self.dest,
                                       image_target_project=self.project if live else None)

    def test_all_branches_and_no_branch(self):
        for low, dropout in ((False, False), (False, True), (True, False), (True, True)):
            with self.subTest(low=low, dropout=dropout):
                result = self.publish(low, dropout)
                self.assertEqual(result["branches"], ["dropout"] * dropout + ["low"] * low)
                self.assertFalse(result["scoring_changed"])
                self.assertEqual(result["sequencing_flow"]["normalized_mean"], 20)
                self.assertEqual(result["sequencing_flow"]["severity"], "high")
                self.assertEqual(result["sequencing_flow"]["module_sha256"], digest(flow.__file__))
                html = self.html.read_text()
                self.assertEqual(html.count('id="csa-diagnostic-evidence"'), 1)
                self.assertEqual(html.count('href="qpm_csa_details.html">Detailed report →'),1)
                self.assertIn('href="qpm_csa_details.html#coverage"',html)
                self.assertNotIn("Methods, run information &amp; source data",html)
                self.assertNotIn("All metrics &amp; rules",html)
                self.assertNotIn('id="combined-diagnosis"', html)
                self.assertNotIn("CSA diagnostic metrics · Read yield", html)
                self.assertNotIn("CSA diagnostic metrics · Sequencing flow rate", html)
                self.assertNotIn("Top 10 CSA Plugin Metrics", html)
                self.assertEqual(result["csa_details"], self.details.name)
                self.assertEqual(result["csa_details_sha256"], digest(self.details))
                detail = self.details.read_text()
                qpm, csa = detail.split('<section id="csa-diagnostics"',1)
                self.assertLess(qpm.index('id="stat-priority"'),qpm.index('id="coverage"'))
                self.assertIn("Coverage, step counts and methods",qpm)
                self.assertNotIn("qpm_top10_plugin_metrics.json",qpm)
                self.assertEqual('href="qpm_dropout_report.html#evidence-low"' in qpm,low)
                self.assertEqual('href="qpm_dropout_report.html#evidence-dropout"' in qpm,dropout)
                self.assertEqual(csa.count('id="metrics"'),int(low))
                self.assertLess(csa.index('id="csa-comparison-audit"'),csa.index('id="csa-flow-rate"'))
                self.assertLess(csa.index('id="csa-flow-rate"'),csa.index('id="process-checks"'))
                if low:
                    self.assertLess(csa.index('id="csa-flow-rate"'),csa.index('id="metrics"'))
                    self.assertLess(csa.index('id="metrics"'),csa.index('id="process-checks"'))
                self.assertEqual((result["plugin_name"],result["author"]),("SeqClue","Yan Zhu"))
                for page in (html,detail):
                    self.assertNotIn("QPM Sentinel",page)
                    self.assertIn("SeqClue",page)
                    self.assertEqual(page.count('<meta name="author" content="Yan Zhu">'),1)
                    self.assertEqual(page.count("Author: Yan Zhu"),1)
                self.assertIn('id="csa-comparison-audit"', detail)
                self.assertIn('href="qpm_dropout_report.html#csa-diagnostic-evidence"', detail)
                self.assertNotIn('id="csa-signals"', detail)
                self.assertNotIn("CSA diagnostic metrics · Read yield", detail)
                self.assertNotIn("data-csa-metric=", detail)
                self.assertIn('href="#process-checks"',detail)
                self.assertIn('id="process-checks"',detail)
                self.assertEqual(detail.count('id="vacuum-integrity"'),1)
                self.assertIn("How the comparisons work",detail)
                for name in ("C Int75","RawTrace · image contrast SD","NucStep · middle, first G"):
                    self.assertEqual(detail.count(name+"</td>"),1)
                self.assertIn('id="csa-flow-rate"', detail)
                self.assertEqual(detail.count("<h3>Top 10 plugin metrics for total reads</h3>"),int(low))
                self.assertEqual('href="qpm_top10_plugin_metrics.json"' in detail, low)
                self.assertNotIn('id="csa-flow-rate"',html)
                self.assertIn('href="qpm_csa_details.html#csa-flow-rate"',html)
                self.assertIn("only 1 of 4 active lanes", detail)
                self.assertTrue(sequencing_flow_cache_valid(self.dest, result, self.row))

    def test_supporting_rows_only_with_unbroken_image_and_peer_links(self):
        from test_qpm_metric_peer_detail import sample, Markup
        from test_qpm_native_image_html import asset

        supported = dict(sample(), direction_for_lower_reads="agrees with grouped-model sign")
        opposing = dict(sample("plugin.chip_diagnostics.structured.example"), rank=2,
                        family="chip_diagnostics", plugin="ChipDiagnostics", label="Opposite comparison")
        target = dict(observation_id="Obs", physical_run_id="Run", instrument="test", date="2026-09-11",
                      value=1., source_count=1, images=[asset("a"*64,"rawTrace/signal.png")])
        gallery = dict(observation_id="Obs", features={
            supported["feature"]:dict(status="target_only", target=target),
            opposing["feature"]:dict(status="unavailable")})
        for length_only in (True, False):
            with self.subTest(length_only=length_only), patch("qpm_native_image_bank.build_gallery", return_value=gallery):
                result = self.publish(low=True, rows=(supported, opposing), length_only=length_only)
                a = result["combined_diagnosis"]
                self.assertEqual(a["ranked_coverage"], dict(compared=2,total=10,applicable=not length_only,
                                                          supports=int(not length_only)))
                html = self.html.read_text()
                self.assertEqual(html.count("<p>QPM evidence</p>"),1)
                self.assertLess(html.index("QPM evidence"),html.index('id="csa-diagnostic-evidence"'))
                self.assertNotIn("Opposite comparison",html)
                detail = self.details.read_text()
                self.assertIn("Opposite comparison",detail)
                self.assertNotIn("Possible Nuc/Salt",detail)
                self.assertIn('href="qpm_original_plugin_images.json"',detail)
                self.assertIn('src="../../original_images/'+"a"*64+'.png"',detail)
                links = [p["href"] for tag,p in Markup(html).elements if tag=="a"
                         and p.get("href","").startswith("qpm_csa_details.html#metric-")]
                self.assertEqual(len(links),0 if length_only else 2)
                for link in links:
                    self.assertIn('id="'+link.split("#")[1]+'"',detail)
                if length_only:
                    self.assertIn("this model does not explain short reads", detail)
                else:
                    self.assertIn("data-metric-rank=\"1\"",html)

    def test_wrong_or_ambiguous_source_is_not_interpreted(self):
        self.assertEqual(report._live_flow(self.project, {**self.ids, "physical_run_id": "other"},
                                          self.screen)["status"], "unverified_archive")
        pq.write_table(pa.Table.from_pylist([{**self.row, "archive_sha256": "0" * 64}]), self.core)
        self.assertEqual(self.publish()["sequencing_flow"]["status"], "unverified_archive")
        # Legacy projects only carry the hash in the transfer manifest.
        pq.write_table(pa.Table.from_pylist([dict(**self.ids, archive_id="A")]), self.core)
        self.assertEqual(self.publish()["sequencing_flow"]["status"], "ok")
        self.manifest.write_text(self.manifest.read_text() + "A,different," + digest(self.archive) + "\n")
        result = self.publish()
        self.assertEqual(result["sequencing_flow"]["status"], "unverified_archive")
        self.assertNotIn('id="csa-flow-rate"', self.html.read_text())
        self.assertIn('data-flow-severity="unresolved"', self.details.read_text())
        self.assertFalse(sequencing_flow_cache_valid(self.dest, result, self.row))

    def test_abnormal_trace_inside_summary_before_top_ten(self):
        fragment = ('<section class="panel" id="flow-trace"><h2>Sequencing flow trace</h2>'
                    '<p>Matched median</p></section>')
        for value, severity in ((24, "high"), (25, "medium"), (35, "low")):
            measured = flow.classify_flow(value * 4, 4, 1)
            with self.subTest(severity=severity), patch.object(flow, "from_archive", return_value=measured), \
                    patch("qpm_flow_trace.live_trace", return_value=(fragment, {"peers": 9})) as trace, \
                    patch("qpm_flow_trace.reference_sha", return_value="a" * 64):
                result = self.publish(low=True)
                trace.assert_called_once()
                project, meta, screen, target, path, sha = trace.call_args.args
                self.assertEqual((project, path, sha), (self.project, self.archive.resolve(), self.row["archive_sha256"]))
                self.assertEqual((meta["observation_id"], screen, target["severity"]), ("Obs", self.screen, severity))
                diagnostic = result["sequencing_flow"]
                self.assertEqual(diagnostic["trace"], {"peers": 9})
                self.assertEqual(diagnostic["trace_reference_sha256"], "a" * 64)
                self.assertEqual(set(diagnostic["trace_module_sha256"]),
                                 {"qpm_flow_trace.py", "qpm_flow_series.py", "qpm_flow_log.py",
                                  "qpm_flow_trace_chart.py", "qpm_flow_panel.py"})
                detail = self.details.read_text()
                self.assertNotIn('id="flow-trace"',self.html.read_text())
                self.assertEqual(detail.count('id="flow-trace"'), 1)
                self.assertIn('<h4 id="flow-trace-heading"', detail)
                start = detail.index('id="csa-flow-rate"')
                chart = detail.index('id="flow-trace"')
                self.assertNotIn('</section>', detail[start:chart])
                self.assertLess(detail.index("Matched median"), detail.index("flow_rate.true_active"))
                self.assertLess(detail.index("flow_rate.true_active"), detail.index("Top 10 plugin metrics for total reads"))
                self.assertTrue(sequencing_flow_cache_valid(self.dest, result, self.row))
                with patch("qpm_flow_trace.reference_sha", return_value="b" * 64):
                    self.assertFalse(sequencing_flow_cache_valid(self.dest, result, self.row))
                for name, original in diagnostic["trace_module_sha256"].items():
                    diagnostic["trace_module_sha256"][name] = "0" * 64
                    self.write("qpm_compact_manifest.json", result)
                    self.assertFalse(sequencing_flow_cache_valid(self.dest, result, self.row))
                    diagnostic["trace_module_sha256"][name] = original
                diagnostic.pop("trace")
                self.write("qpm_compact_manifest.json", result)
                self.assertFalse(sequencing_flow_cache_valid(self.dest, result, self.row))

    def test_missing_trace_keeps_flow_measurement(self):
        with patch("qpm_flow_trace.live_trace", return_value=("", {"status": "missing"})), \
                patch("qpm_flow_trace.reference_sha", return_value=None):
            result = self.publish()
            diagnostic = result["sequencing_flow"]
            self.assertEqual(diagnostic["trace"]["status"], "missing")
            self.assertIsNone(diagnostic["trace_reference_sha256"])
            self.assertIn('data-flow-severity="high"', self.details.read_text())
            self.assertIn('>View flow measurement →</a>', self.html.read_text())
            self.assertTrue(sequencing_flow_cache_valid(self.dest, result, self.row))
            with patch("qpm_flow_trace.reference_sha", return_value="c" * 64):
                self.assertFalse(sequencing_flow_cache_valid(self.dest, result, self.row))

    def test_archive_trace_and_prior_lane_median_in_live_report(self):
        import qpm_flow_trace as trace

        with zipfile.ZipFile(self.archive, "w") as z:
            z.writestr("CSA/plugins/ValkyrieWorkflow/results.json",
                       json.dumps({"flow_rate": {"mean": 20, "true_active": 1}}))
            z.writestr("CSA/plugins/flowRate/flowRate.csv", "0,10,20,50\n0,1,2,3\n")
        sha = digest(self.archive)
        self.manifest.write_text("archive_id,local_path,sha256\nA,fixture.CSA.txz," + sha + "\n")
        self.screen.update(chip_type="GX9", evaluated_lane_tokens="2")
        self.row.update(archive_sha256=sha, run_start_time="2026-12-01T00:00:00Z",
                        **{"ion_params_00.flow_order": "TACG", "ion_params_00.flows": 4,
                           "planned_run.object_resequencing": False})
        pq.write_table(pa.Table.from_pylist([self.row]), self.core)
        prior = dict(run="Prior", chip="GX9", lanes="2", active=1, count=4, order="TACG", reseq="false",
                     instrument="I1", date="2026-11-30T00:00:00+00:00", rates=[42, 44, 46, 48])
        donor_file = self.project / trace.DONORS
        donor_file.write_text(json.dumps([prior, dict(prior, lanes="1", run="OtherLane"),
                                          dict(prior, date="2026-12-02T00:00:00+00:00", run="Later"),
                                          dict(prior, run="Run")]))
        with patch.object(trace, "EDITION", self.project), \
                patch.object(trace, "reference_sha", return_value=digest(donor_file)):
            result = self.publish()
            audit = result["sequencing_flow"]["trace"]
            self.assertEqual(audit["status"], "matched")
            self.assertEqual(audit["points"], 4)
            self.assertEqual(audit["peer_ids"], ["Prior"])
            html = self.details.read_text()
            self.assertEqual(html.count('id="flow-trace"'), 1)
            self.assertIn("Lane-matched median", html)
            self.assertNotIn(str(self.archive), html)
            self.assertTrue(sequencing_flow_cache_valid(self.dest, result, self.row))

    def test_unflagged_and_unavailable_do_not_compare(self):
        for mean in (180, None):
            with self.subTest(mean=mean), patch.object(flow, "from_archive", return_value=flow.classify_flow(mean, 4, 1)), \
                    patch("qpm_flow_trace.live_trace") as trace:
                result = self.publish()
                trace.assert_not_called()
                self.assertNotIn("trace", result["sequencing_flow"])
                self.assertTrue(sequencing_flow_cache_valid(self.dest, result, self.row))

    def test_cache_rejects_old_or_changed_outputs(self):
        frozen = self.publish(live=False)
        self.assertNotIn("sequencing_flow", frozen)
        self.assertNotIn("csa_details_sha256", frozen)
        self.assertFalse(self.details.exists())
        self.assertFalse(sequencing_flow_cache_valid(self.dest, frozen, self.row))
        result = self.publish()
        self.assertFalse(sequencing_flow_cache_valid(self.dest, result, {**self.row, "archive_sha256": "0" * 64}))
        self.html.write_text("stale")
        self.assertFalse(sequencing_flow_cache_valid(self.dest, result, self.row))


if __name__ == "__main__":
    unittest.main()
