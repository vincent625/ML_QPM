"""Numerical-only SeqClue v0.37 report tests. No bank directory or CSA files needed."""
import json
import re
import unittest

from qpm_process_checks import combine
from qpm_sequencing_flow import classify_flow
from seqclue_pipeline.csa_bank import _compare
from seqclue_pipeline.csa_view import render
from seqclue_pipeline.csa_priority import range_excess


def metric(key, target=24, n=20, rank=None):
    row = dict(values={key:target}, archive_id="example", chip_type="GX5",
               assay_type="demo", timestamp="2026-01-02")
    peers = [dict(values={key:i}, physical_run_id=f"run_{i}", instrument_id=f"inst_{i%2}")
             for i in range(n)]
    info = dict(feature=key, rank=rank, unit="units", family="chip_diagnostics",
                plugin="ChipDiagnostics", label="Control", importance_reads=1000000,
                direction="negative_conditional_association") if rank else None
    return _compare(row, peers, key, info)


def case():
    return dict(metrics=dict(rows=[metric("ml_b", rank=3), metric("ml_a", rank=1),
                                   metric("ml_c", rank=2, target=0)]),
                comparisons={k:metric(k) for k in ("nikf","int75","ref_dimer")},
                process_comparisons={"flow_per_lane":metric("flow_per_lane", target=48)},
                sequencing_flow=classify_flow(48, 1), flow_trace={},
                process_checks=combine({}, mode="librarytoreport", vacuum={}, quality={}, sha="s"),
                provenance=dict(match_fields=["chip_type","assay_type"],
                                eligible_runs=24,eligible_instruments=3))


class NumericPanelTests(unittest.TestCase):
    def test_ranked_leads_and_unranked_context(self):
        short, detail, audit = render(case(), low_reads=True)
        self.assertLess(short.index("ML #1"), short.index("ML #3"))
        self.assertLess(short.index("ML #3"), short.index("NIKF"))
        self.assertNotIn("ML #2", short)
        self.assertNotIn("Dimer", short)
        self.assertIn("Dimer", detail)
        self.assertIn("Opposes low reads",detail)
        self.assertIn("24 earlier qualified physical runs across 3 instruments",detail)
        self.assertIn("20 / 2",detail)
        self.assertEqual(audit["leads"], ["signal"])
        self.assertEqual(audit["ranked_coverage"]["supports"], 2)
        json.dumps(audit, allow_nan=False)
        ids = re.findall(' id="([^"]*)"', detail)
        links = re.findall('href="(?:detail.html)?#([^"]*)"',short + detail)
        self.assertEqual(len(set(ids)), len(ids))
        self.assertTrue(set(links).issubset(ids))
        for forbidden in ("<img", "original_images/", "data:image/", "/rhome/", "qpm_dropout_report.html"):
            self.assertNotIn(forbidden, short + detail)

    def test_no_yield_inference_without_low_reads(self):
        short, detail, audit = render(case(), low_reads=False)
        self.assertFalse(short)
        self.assertNotIn("Supports low reads",detail)
        self.assertIn("No low-read trigger",detail)
        self.assertEqual(audit["hypotheses"],[])

    def test_sparse_peers_cannot_trigger_summary_or_combined_evidence(self):
        for n in (0,1,2,7,8,19,20):
            with self.subTest(n=n):
                data = case()
                data["metrics"]["rows"] = [metric("ml_a", n=n, rank=1)]
                data["comparisons"]["int75"] = metric("int75", n=n)
                short, detail, audit = render(data,low_reads=True)
                self.assertEqual(bool(audit["leads"]), n >= 8)
                self.assertEqual("ML #1" in short, n >= 8)
                if 0 < n < 8:
                    self.assertIn("Descriptive only", detail)
        row = metric("nikf", n=5)
        row.update(status="compared",flag="above range")
        data["comparisons"]["nikf"] = row
        with self.assertRaisesRegex(ValueError, "Unverified CSA comparison"):
            render(data,low_reads=True)

    def test_flow_chart_counts_only_compatible_physical_runs(self):
        data = case()
        data["sequencing_flow"] = classify_flow(34,1)
        ctx = dict(run="target", date="2026-01-02", lanes="1", count=2, order="TA",
                   chip="GX5", active=1, reseq="false")
        prior = dict(ctx,run="old",date="2026-01-01",rates=[46,45],instrument="one")
        data["flow_trace"] = dict(ctx=ctx, values=[33,35], donors=[
            prior, prior.copy(), dict(prior,run="late",date="2026-01-03"),
            dict(prior,run="lane",lanes="2"),dict(prior,run="target")])
        short, detail, audit = render(data,low_reads=True)
        self.assertIn("Medium severity",short)
        self.assertEqual(audit["flow_trace"]["peers"],1)
        self.assertFalse(audit["flow_trace"]["band"])
        self.assertIn('class="flow-trace-chart"', detail)
        self.assertIn("flow_response", audit["leads"])
        data["sequencing_flow"] = classify_flow(35,1)
        self.assertNotIn("flow_response",render(data,low_reads=True)[2]["leads"])

    def test_process_warnings_without_low_reads(self):
        data = case()
        v = dict(archive_sha256="s",vacuum_state="partial_zero",events=8,zero_events=1)
        p = dict(archive_sha256="s", lanes=["1"],script=dict(error_events=1))
        data["process_checks"] = combine(p, mode="sampletoreport", vacuum=v, quality={}, sha="s")
        short, detail, audit = render(data, low_reads=False)
        self.assertLess(short.index("Library preparation"), short.index("Vacuum"))
        self.assertEqual(re.findall('class="sc-flag" data-level="(.*?)"',short), ["High", "Medium"])
        self.assertNotIn("ML #1",short)
        self.assertIn("1 of 8 matched events",detail)
        self.assertIn("temperatures unavailable", detail)
        self.assertFalse(audit["hypotheses"])

    def test_severity_order_across_sources_and_flat_vacuum(self):
        data = case()
        data["metrics"]["rows"] = [metric("a", target=19, rank=1), metric("b", target=30, rank=2)]
        data["comparisons"] = {"int75":metric("int75",target=125)}
        data["sequencing_flow"] = classify_flow(-.28, 1)
        data["process_comparisons"] = {"flow_per_lane":metric("flow_per_lane",target=-.28),
                                        "vacuum_per_lane":metric("vacuum_per_lane",target=1)}
        vac = data["process_comparisons"]["vacuum_per_lane"]
        vac.update(q05=0,q25=0,median=0,q75=0,q95=0,flag="above range")
        data["process_checks"]["vacuum"].update(state="warning", flagged_lanes=["1"], lanes=["1"],
            lane_records={"1":dict(count=1,leaks=1,clogs=0,stages=["PAT"])})
        short, detail, _ = render(data,low_reads=True)
        self.assertEqual(re.findall('data-finding="(.*?)"',short),
                         ["flow_per_lane","int75","ml-2","vacuum_per_lane","ml-1"])
        self.assertEqual(re.findall('class="sc-flag" data-level="(.*?)"',short),
                         ["High","High","Medium","Medium","Mild"])
        self.assertEqual(short.count('class="sc-flag"'),5)
        self.assertEqual(short.count("<svg"),5)
        self.assertIn("Verify nonpositive recording",short)
        self.assertIn("0–0 · 20 prior runs",short)
        self.assertIsNone(range_excess(vac))
        self.assertLess(detail.index("#1 Chip"),detail.index("#2 Chip"))

    def test_priority_is_scale_free_and_does_not_score_sparse_data(self):
        for scale in (.01,1,100):
            for value in (5,35):
                row = dict(q05=10*scale, q95=30*scale, target=value*scale, status="compared", peer_runs=8)
                self.assertAlmostEqual(range_excess(row),.25)
                self.assertIsNone(range_excess(dict(row,peer_runs=7)))
        data = case()
        data["sequencing_flow"] = classify_flow(33,1)
        data["process_comparisons"]["flow_per_lane"] = metric("flow_per_lane",target=33,n=1)
        short, _, _ = render(data, low_reads=False)
        self.assertIn("1 prior run", short)
        self.assertIn("Peer range unavailable", short)
        self.assertNotIn("<svg", short)
