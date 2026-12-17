"""Checks for earlier good-run references; these fixtures do not require a bank."""
import hashlib
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import pandas as pd

import qpm_extra_peers as qp


def scope(oid, **fields):
    row = dict.fromkeys(qp.MATCH, "protocol")
    row.update(observation_id=oid, archive_sha256="digest-" + oid, physical_run_id=oid,
               instrument_id="a", chip_lane="ChipLane1", evaluated_lane_count="1",
               ts=pd.Timestamp("2026-10-01", tz="UTC"), good=True,
               total_read_criterion_status="passed")
    row.update(fields)
    return row


def inputs(peers, changes=None, target=None):
    rows = [scope("target", good=False, ts=pd.Timestamp("2026-11-01", tz="UTC")), *peers]
    rows[0].update(target or {})
    measures = {}
    for row in rows:
        key = row["observation_id"]
        measures[key] = dict(observation_id=key, archive_sha256=row["archive_sha256"],
                             int75=2., contrast=.1, middle_g=-1., signature="verified")
        measures[key].update((changes or {}).get(key, {}))
    veto = pd.DataFrame({"physical_run_id": sorted({r["physical_run_id"] for r in rows}),
                         "exclude_from_waveform_reference": False})
    return pd.DataFrame(rows), veto, measures


def index(peers, changes=None, target=None, exclude=()):
    frame, veto, measures = inputs(peers, changes, target)
    veto.loc[veto.physical_run_id.isin(exclude), "exclude_from_waveform_reference"] = True
    p = qp.PeerIndex.__new__(qp.PeerIndex)
    p.measurements = measures
    p.bank = Path("bank").resolve()
    p._index(frame, veto)
    return p


class TestExtraPeers(unittest.TestCase):
    def setUp(self):
        self.same = [scope(str(i), chip_lane="1") for i in range(8)]
        self.others = [scope("cross-" + str(i), instrument_id="b" if i < 6 else "c") for i in range(8)]

    def test_scope_preference_and_per_metric_matching(self):
        peers = self.same + [scope("other-lane", chip_lane="2")] + self.others
        p = index(peers, {"0": {"middle_g": None, "signature": "different"},
                          "other-lane": {"signature": None}})
        rows = p.compare("target")
        self.assertEqual(rows["int75"]["reference_mode"], "same instrument, same lane")
        self.assertEqual(rows["middle_g"]["reference_mode"], "same instrument, all lanes")
        self.assertEqual(rows["contrast"]["reference_mode"], "other instruments")
        for key in rows:
            self.assertEqual(rows[key]["peer_runs"], 8)
        self.assertEqual(rows["contrast"]["peer_instrument_ids"], ["b", "c"])
        self.assertNotIn("0", rows["contrast"]["peer_observation_ids"])

    def test_one_vote_per_run_and_real_representative(self):
        peers = self.same + [scope("sibling", physical_run_id="0")]
        p = index(peers, {"sibling": {"int75": 6.}, "target": {"int75": 4.}})
        result = p.compare("target")["int75"]
        self.assertEqual(result["peer_runs"], 8)
        self.assertEqual(result["peer_values"], [4.] + [2.] * 7)
        self.assertEqual(result["peer_run_ids"], result["peer_observation_ids"])
        self.assertAlmostEqual(result["q95"], 3.3)
        self.assertEqual(result["direction_for_lower_reads"], "supports")

    def test_missing_insufficient_and_unverified_are_not_normal(self):
        peers = self.same[:-1] + [dict(r, instrument_id="b") for r in self.others]
        p = index(peers, {"target": {"signature": None, "middle_g": float("inf")}})
        rows = p.compare("target")
        self.assertEqual(rows["contrast"]["status"], "unverified image composition")
        self.assertEqual(rows["middle_g"]["status"], "target not measured")
        self.assertEqual(rows["int75"]["status"], "insufficient compatible good runs")
        self.assertEqual(rows["int75"]["peer_runs"], 8)
        for row in rows.values():
            self.assertIsNone(row["median"])
            self.assertEqual(row["flag"], "unresolved")
            self.assertFalse(row["peer_values"])

    def test_no_sibling_leakage_or_context_relaxation(self):
        peers = self.same + [
            scope("unstable", physical_run_id="0", good=False),
            scope("future", physical_run_id="1", ts=pd.Timestamp("2026-11-01", tz="UTC")),
            scope("unknown", physical_run_id="2", ts=pd.NaT),
            scope("my-sibling", physical_run_id="target"),
            scope("wrong-panel", panel_signature="other"),
            scope("bad-count", chip_lane="1_2"),
            scope("bad-lane", chip_lane="unknown"),
            scope("unknown-key", dna_barcode_count=None),
        ]
        p = index(peers, exclude=["3"])
        row = p.compare("target")["int75"]
        self.assertEqual(row["peer_runs"], 4)
        self.assertEqual(row["flag"], "unresolved")
        p = index(self.same, target={"panel_signature": None})
        self.assertEqual(p.compare("target")["int75"]["status"], "incomplete matching metadata")

    def test_signs_and_numerical_noise(self):
        p = index(self.same, {"target": {"int75": 2 + 1e-15, "contrast": .05, "middle_g": -2.}})
        rows = p.compare("target")
        self.assertEqual(rows["int75"]["flag"], "within range")
        self.assertEqual(rows["contrast"]["direction_for_lower_reads"], "supports")
        self.assertEqual(rows["middle_g"]["direction_for_lower_reads"], "opposes")

    def test_manual_donor_subset_and_target_identity(self):
        p = index(self.same)
        frame, _, measurements = inputs([], target={"evaluated_lane_count": None})
        allowed = frozenset(str(i) for i in range(7))
        with patch.object(qp, "combined_source", return_value=(p.bank, allowed)), \
             patch.object(qp, "_metadata", return_value=frame):
            result = p.compare_live("manual", "target", measurements["target"])["int75"]
            self.assertEqual(result["peer_runs"], 7)
            self.assertEqual(result["flag"], "unresolved")
            with self.assertRaises(ValueError):
                p.compare_live("manual", "target", measurements["target"] | {"archive_sha256": "wrong"})
        with self.assertRaises(ValueError):
            index(self.same, {"2": {"observation_id": "3"}})

    def test_seals_and_total_reads_only_trigger(self):
        frame, veto, measures = inputs(self.same, target={"total_read_criterion_status": "below_threshold"})
        screen = frame[["observation_id", "physical_run_id", "total_read_criterion_status"]].copy()
        screen["low_outcomes"] = ["", "mean_read_length_bp", "dna_median_reads;total_reads"] + [""] * 6
        bank = {"bank_id": "bank", "validation_status": "passed",
                "artifacts": {f: {"sha256": "sealed"} for f in qp.BANK_INPUTS}}
        data = b"\n".join(json.dumps(m).encode() for m in measures.values())
        meta = {"schema": "qpm-extra-sources-v1", "bank_sha256": "sealed",
                "sha256": hashlib.sha256(data).hexdigest(), "n": len(measures)}
        files = [json.dumps(bank).encode(), json.dumps(meta).encode(), data]
        with patch.object(Path, "read_bytes", side_effect=files * 2), \
             patch.object(qp, "file_sha256", return_value="sealed"), \
             patch.object(qp, "_metadata", return_value=frame), \
             patch.object(pd, "read_csv", side_effect=[veto, screen]):
            p = qp.PeerIndex("bank", "metrics.jsonl", expected_sha256=meta["sha256"])
            self.assertTrue(p.is_low_reads("target"))
            self.assertFalse(p.is_low_reads("0"))
            self.assertTrue(p.is_low_reads("1"))
            with self.assertRaises(ValueError):
                qp.PeerIndex("bank", "metrics.jsonl", expected_sha256="mismatch")


if __name__ == "__main__":
    unittest.main()
