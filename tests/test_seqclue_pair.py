"""Offline checks of release pairing and numeric-only replay, without fleet data."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from seqclue_pipeline.banks import csa_case, open_banks
from seqclue_pipeline.fleet import check_plan, refresh_layout
from seqclue_pipeline.reference import file_sha256


class ReleaseTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.case = dict(observation_id="obs", physical_run_id="target", archive_sha256="sha",
                         trigger={}, metrics={"old": True}, donors={"plugin_metric_peers": 999})
        self.bank = SimpleNamespace(source_digest="core", good={"first","second"}, digest="csa",
                                    targets={"obs": self.case})
        self.ref = SimpleNamespace(digest="core", good={"first","second"}, csa=self.bank,
                                   tasks={"obs": ("target", None, "sha")}, times={"target": 1},
                                   qpm_digest="packaged")

    def open(self):
        with patch("seqclue_pipeline.qpm_bank.activate", return_value=self.root), \
                patch("seqclue_pipeline.csa_bank.CSABank", return_value=self.bank), \
                patch("seqclue_pipeline.banks.Reference", return_value=self.ref), \
                patch("seqclue_pipeline.banks.file_sha256", return_value="packaged"):
            return open_banks(self.root, targets=self.root / "targets")

    def test_pairing(self):
        self.assertIs(self.open().csa, self.bank)
        self.bank.good = {"first"}
        with self.assertRaisesRegex(ValueError, "qualified"):
            self.open()
        self.bank.good = self.ref.good
        self.bank.source_digest = "other core"
        with self.assertRaisesRegex(ValueError, "source roster"):
            self.open()

    def test_replay_identity(self):
        self.case["archive_sha256"] = "bad"
        with self.assertRaisesRegex(ValueError, "identity"):
            self.open()

    def test_numeric_comparisons_are_new(self):
        rows = [{"peer_run_ids":["first"]}, {"peer_run_ids":["first","second"]}]
        new = dict(observation_id="obs", rows=rows)
        self.bank.compare = lambda *a, **kw: dict(metrics=new, target=self.case.copy())
        bundle, count = csa_case(self.ref, self.case)
        self.assertEqual(count, 2)
        self.assertIs(bundle["metrics"], new)
        for pid in ["target", "unknown"]:
            rows[0]["peer_run_ids"] = [pid]
            with self.assertRaisesRegex(ValueError, "donor"):
                csa_case(self.ref, self.case)

    def test_unknown_measurement_plan(self):
        (self.root / "plan.json").write_text(json.dumps(dict(bank="core", scopes=1, runs=1)))
        with self.assertRaisesRegex(ValueError, "unknown checkpoint"):
            check_plan(self.root, self.ref)

    def test_layout_refresh_rejects_changed_measurements_or_edits(self):
        dest = self.root / "obs"
        dest.mkdir()
        for name in ("report.html", "detail.html", "results.json"):
            (dest / name).write_text("old")
        hashes = {f.stem+"_sha256": file_sha256(f) for f in dest.iterdir()}

        def render(source, out, *_):
            out.mkdir()
            for f in dest.iterdir():
                (out/f.name).write_text(source if f.suffix == ".json" else "new")

        with patch("seqclue_pipeline.fleet.case_info", return_value=hashes), \
                patch("seqclue_pipeline.fleet._counts", {}), \
                patch("seqclue_pipeline.fleet.render_case", side_effect=render):
            with self.assertRaisesRegex(ValueError, "modified"):
                refresh_layout("old", dest, dict(hashes, report_sha256="different"))
            with self.assertRaisesRegex(ValueError, "Results changed"):
                refresh_layout("different", dest, hashes)
            self.assertEqual((dest / "report.html").read_text(), "old")
            refresh_layout("old", dest, hashes)
            self.assertEqual((dest / "report.html").read_text(), "new")
            self.assertEqual((dest / "detail.html").read_text(), "new")
            self.assertEqual((dest / "results.json").read_text(), "old")
