"""Two-bank inference: donor eligibility, sparse strata and source guards."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import pandas as pd

from seqclue_pipeline import csa_bank as cb
from seqclue_pipeline import csa_target as live
from seqclue_pipeline.coverage import _audit_votes


def example(i, value=10, **kw):
    record = dict(physical_run_id=f"pid{i}", observation_id=f"obs{i}", archive_id=f"arc{i}",
                  archive_sha256=f"sha{i}", chip_type="GX8", assay_type="Germline",
                  instrument_id=f"I{i % 3}", timestamp="2026-10-01T00:00:00+00:00",
                  run_mode="sampleToReport", measurements={"signature": "compat"},
                  signatures={"rawtrace": [[[".png", 3]], 1., 0., 1., 1., 0., 1.]},
                  values={"nikf": value, "contrast": value, "plugin.rawtrace.image.pixel_median.std": value},
                  trace={}, flow={}, process={})
    return {**record, **kw}


RANK = dict(rank=1, feature="plugin.rawtrace.image.pixel_median.std",
            family="rawtrace", direction="negative_conditional_association")


class NumericBankTests(unittest.TestCase):
    def setUp(self):
        self.target = example(333, 100, timestamp="2026-11-01T00:00:00+00:00")
        self.prior = [example(i, i) for i in range(32)]

    def test_sparse_does_not_flag_then_uses_all_history(self):
        for n, expected in ((0, "unavailable"), (1, "single"), (2, "exploratory"),
                            (7, "exploratory"), (8, "limited"), (19, "limited"),
                            (20, "standard"), (32, "standard")):
            row = cb._compare(self.target, self.prior[:n], "nikf")
            with self.subTest(n=n):
                self.assertEqual(row["strength"], expected)
                self.assertEqual(row["peer_runs"], n)
                self.assertEqual(row["flag"], "unresolved" if n < 8 else "above range")
                self.assertEqual(row["direction_for_lower_reads"], "none" if n < 8 else "supports")
                self.assertEqual(row["median"], None if not n else (n-1)/2)
                self.assertEqual(row["q05"] is not None, n >= 2)
                self.assertEqual(row["q95"] is not None, n >= 2)
                _audit_votes(row, {p["physical_run_id"] for p in self.prior})

    def test_siblings_vote_once_before_quantiles(self):
        scopes = self.prior[:7] + [example(7, 1), example(7, 3), example(7, 20)]
        row = cb._compare(self.target, scopes, "nikf")
        self.assertEqual(row["peer_runs"], 8)
        self.assertEqual(row["peer_instruments"], 3)
        self.assertEqual(row["peer_values"][-1], 3)
        row["peer_run_ids"][-1] = row["peer_run_ids"][0]
        with self.assertRaises(ValueError):
            _audit_votes(row, {p["physical_run_id"] for p in scopes})

    def test_image_composition_and_target_absence(self):
        peers = self.prior[:7] + [example(8, signatures={"rawtrace": None}, measurements={"signature": "other"})]
        self.assertEqual(cb._compare(self.target, peers, "contrast")["peer_runs"], 7)
        row = cb._compare(self.target, peers, RANK["feature"], RANK)
        self.assertEqual(row["peer_runs"], 7)
        self.assertEqual(row["flag"], "unresolved")
        full = cb._compare(self.target, self.prior, RANK["feature"], RANK)
        self.assertEqual(full["direction_for_lower_reads"], "agrees with grouped-model sign")
        self.assertEqual(cb._compare(example(9, None), self.prior, "nikf")["status"], "target not measured")

    def test_process_requires_full_coverage_and_valid_windows(self):
        checks = dict(vacuum=dict(lane_records={"1": {"count":2}, "2": {"count": 4}}, complete=False),
                      preparation=dict(temperature=dict(full_window=False,
                          channels={"PCRTemp1":dict(valid=30, median=19), "PCRTemp2":dict(valid=1, median=23)})))
        values = cb._process_values(checks, {"normalized_mean": 20})
        self.assertIsNone(values["vacuum_per_lane"])
        self.assertIsNone(values["PCRTemp1"])
        checks["vacuum"]["complete"] = True
        checks["preparation"]["temperature"]["full_window"] = True
        values = cb._process_values(checks, {"normalized_mean": 20})
        self.assertEqual(values["vacuum_per_lane"], 3)
        self.assertEqual(values["PCRTemp1"], 19)
        self.assertIsNone(values["PCRTemp2"])

    def test_source_boundaries_and_live_view_exclusions(self):
        bank = object.__new__(cb.CSABank)
        bank.digest, bank.source_digest = "a", "b"
        bank.ranks = [RANK]
        bank.targets = {"obs333": self.target}
        bank.traces = []
        # 0: valid; 1: future sibling; 2: same time; 3: duplicate hash; 333: self
        peers = self.prior[:3] + [example(3, archive_sha256="sha333"), self.target, self.prior[4]]
        bank.groups = {("GX8", "Germline"): peers, ("GX7", "Germline"): self.prior[5:]}
        bank.last = {p["physical_run_id"]:p["timestamp"] for p in peers}
        bank.last.update(pid1="2026-11-15T00:00:00+00:00", pid2=self.target["timestamp"])
        result = bank.compare("obs333")
        self.assertEqual(result["comparisons"]["nikf"]["peer_run_ids"], ["pid0", "pid4"])
        with patch("seqclue_pipeline.csa_target.extract", return_value=(self.target, {"obs4"})):
            live = bank.compare("obs333", project=Path("incoming"))
        self.assertEqual(live["comparisons"]["nikf"]["peer_run_ids"], ["pid4"])
        self.assertEqual(live["metrics"]["rows"][0]["peer_run_ids"], ["pid4"])
        self.assertEqual(live["provenance"]["eligible_runs"], 1)

    def test_unknown_image_provenance_and_wrong_source(self):
        meta = dict(self.target, _sig=self.target["signatures"], _raw_guard="unverified",
                    ts=self.target["timestamp"])
        meta.update(self.target["values"])
        data = dict(archive_sha256=meta["archive_sha256"])
        with self.assertRaises(ValueError):
            cb.make_record(meta, [RANK], data, {}, data, {}, {}, None)
        record = cb.make_record(meta, [RANK], data, data, data, {}, {"normalized_mean": 1}, None)
        self.assertIsNone(record["values"][RANK["feature"]])

    def test_tampered_manifest_rejected_before_decoding(self):
        with patch.object(Path, "is_symlink", return_value=False), \
                patch.object(Path, "is_file", return_value=True), \
                patch.object(Path, "read_bytes", return_value=b"{}"):
            with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                cb.CSABank("untrusted")

    def test_isolated_intake_only_decodes_target(self):
        project, path = Path("/scratch"), Path("/scratch/target.txz")
        bank = SimpleNamespace(ranks=[RANK], source_digest="verified",
                               manifest={"inputs":{"quality_parser":"parser"}})
        fixture = dict(self.target, chip_lane="1", run_start_time=self.target["timestamp"],
                       _sig=self.target["signatures"], _raw_guard="verified_original")
        fixture.update(fixture["values"])
        parent = Path("/core")
        verified = {"archive_sha256":fixture["archive_sha256"]}
        table = pd.DataFrame([dict(archive_id="arc333", sha256="sha333", local_path=str(path)),
                              dict(archive_id="arc2", sha256="sha2", local_path="/offline/donor.txz")])
        def source_digest(name):
            if name == path:
                return "sha333"
            if name == parent / live.MANIFEST:
                return "verified"
            raise AssertionError("Unexpected resource")
        def decode(name, digest, lanes, *, process):
            self.assertEqual((name,digest,lanes), (path,"sha333",(1,)))
            process.update(verified)
            return dict(verified, nikf=10)
        with patch.object(live, "file_sha256", side_effect=source_digest), \
                patch.object(live, "combined_source", return_value=(parent, {"obs2"})), \
                patch.object(live, "_metadata", return_value=pd.DataFrame([fixture])), \
                patch.object(pd, "read_csv", return_value=table), \
                patch.object(live, "decode_source_metrics", return_value=fixture) as decode_top10, \
                patch.object(live.extra,"extract",return_value=verified), \
                patch.object(live.mechanisms,"extract",side_effect=decode), \
                patch.object(live,"_quality",return_value=None), \
                patch.object(live,"from_archive",return_value={"severity":"no_flag","normalized_mean":50}):
            target, allowed = live.extract(bank,project,"obs333",{})
            self.assertEqual(allowed, {"obs2"})
            self.assertEqual(target["values"]["nikf"], 10)
            self.assertEqual(target["values"][RANK["feature"]], 100)
            self.assertEqual(decode_top10.call_args.args[0], path)
            with self.assertRaisesRegex(ValueError, "lane"):
                live.extract(bank,project,"obs333",{"chip_lane_read_criterion":{"evaluated_lane_tokens":"2"}})
            decode_top10.assert_called_once()


if __name__ == "__main__":
    unittest.main()
