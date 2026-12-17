"""Synthetic guards plus a read-only replay when the reviewed fleet is present."""
import csv
from hashlib import sha256
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import pandas as pd

import qpm_mechanism_peers as peers
from test_qpm_extra_peers import index, inputs, scope


class TestMechanismPeers(unittest.TestCase):
    def setUp(self):
        donors = [scope(str(i)) for i in range(8)] + [
            scope("same", physical_run_id="0"), scope("veto"), scope("later",
                  ts=pd.Timestamp("2026-11-02", tz="UTC")), scope("wrong", panel_signature="other")]
        self.base = index(donors, exclude=("veto",))
        self.review = {oid: dict.fromkeys(peers.FIELDS, 2.) for oid in self.base.rows}
        self.review["same"]["nikf"] = 6.
        self.review["target"].update(nikf=9., ref_lib=0., ref_dimer=9., beads=1., drift=1.)
        self.review["1"]["loading"] = None
        self.idx = peers.MechanismIndex(self.base, self.review)

    def test_one_vote_and_metric_specific_minimum(self):
        rows = self.idx.compare("target")
        self.assertEqual(rows["nikf"]["peer_values"], [4.] + [2.] * 7)
        self.assertEqual(rows["nikf"]["peer_runs"], 8)
        self.assertEqual(rows["loading"]["peer_runs"], 7)
        self.assertEqual(rows["loading"]["flag"], "unresolved")
        self.assertIsNone(rows["loading"]["median"])
        for name in ("nikf", "ref_lib", "beads"):
            self.assertEqual(rows[name]["direction_for_lower_reads"], "supports")
        self.assertEqual(rows["drift"]["direction_for_lower_reads"], "opposes")
        self.assertEqual(rows["ref_dimer"]["flag"], "above range")
        self.assertEqual(rows["ref_dimer"]["direction_for_lower_reads"], "none")
        self.assertNotIn("nikf", self.base.rows["0"])
        self.assertEqual(rows["int75"], self.base.compare("target")["int75"])

    def test_view_restrictions_and_scope(self):
        frame, _, measures = inputs([], target={"evaluated_lane_count": None})
        raw = dict(measures["target"], **self.review["target"], lanes=["1"],
                   physical_run_id="0", instrument_id="ignored")
        allowed = frozenset(str(i) for i in range(7))
        with patch.object(peers.policy, "combined_source", return_value=(self.idx.bank, allowed)), \
                patch.object(peers.policy, "_metadata", return_value=frame):
            target, retained = self.idx.live_target("view", "target", raw)
            self.assertEqual(retained, allowed)
            self.assertEqual(target["physical_run_id"], "target")
            self.assertEqual(target["instrument_id"], "a")
            row = self.idx.compare_live("view", "target", raw)["beads"]
            self.assertEqual(row["peer_runs"], 7)
            self.assertEqual(row["flag"], "unresolved")
            for bad in ({"lanes": ["2"]}, {"archive_sha256": "other"}, {"observation_id": "other"}):
                with self.assertRaises(ValueError):
                    self.idx.live_target("view", "target", raw | bad)

    def test_direct_bank_does_not_supply_missing_target_values(self):
        with patch.object(peers.policy, "combined_source", return_value=(self.idx.bank, None)):
            raw = {"archive_sha256": self.idx.rows["target"]["archive_sha256"]}
            rows = self.idx.compare_live("direct", "target", raw)
            self.assertTrue(all(r["target"] is None and r["flag"] == "unresolved" for r in rows.values()))

    def test_bad_seal(self):
        with self.assertRaises(ValueError):
            peers._verified(Path(__file__), "not a matching digest")


OUT = peers.source.ROOT / "combined_diagnostics_20261216"


@unittest.skipUnless((OUT / "peer_manifest.json").exists(), "Offline replay not built")
class TestReviewedReplay(unittest.TestCase):
    def test_fleet_and_reviewed_subset(self):
        manifest = json.loads((OUT / "peer_manifest.json").read_bytes())
        data = (OUT / "peer_comparisons.jsonl").read_bytes()
        self.assertEqual(manifest["sha256"], sha256(data).hexdigest())
        self.assertEqual(manifest["input_hashes"], peers.input_hashes())
        base = peers.source.peer_index(expected=peers.EXTRA_SEAL)
        seen = {}
        for line in data.splitlines():
            item = json.loads(line)
            oid = item["observation_id"]
            self.assertNotIn(oid, seen)
            self.assertEqual(item["archive_sha256"], base.rows[oid]["archive_sha256"])
            rows = seen[oid] = item["comparisons"]
            self.assertEqual(set(rows), set(peers.METRICS))
            for metric, original in base.compare(oid).items():
                self.assertEqual(rows[metric], original)
            for row in rows.values():
                if row["status"] == "compared":
                    self.assertGreaterEqual(row["peer_runs"], 8)
                    self.assertNotIn(base.rows[oid]["physical_run_id"], row["peer_run_ids"])
                    for donor in row["peer_observation_ids"]:
                        self.assertTrue(base.rows[donor]["good"])
                        self.assertLess(base.rows[donor]["latest_sibling"], base.rows[oid]["ts"])
        self.assertEqual(set(seen), set(base.rows))
        self.assertEqual(len(seen), 2738)
        with (peers.REVIEW / "refcheck_peers.csv").open() as handle:
            reviewed = list(csv.DictReader(handle))
        self.assertEqual(len(reviewed), 4042)
        for prior in reviewed:
            row = seen[prior["observation_id"]][prior["metric"].removesuffix("_pct")]
            for key in ("status", "flag", "reference_mode", "peer_runs", "peer_instruments"):
                self.assertEqual(str(row[key]), prior[key])
            for key in ("target", "q05", "median", "q95"):
                self.assertEqual(row[key], float(prior[key]) if prior[key] else None)


if __name__ == "__main__":
    unittest.main()
