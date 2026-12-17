import json
from pathlib import Path
import tempfile
import unittest

from qpm_mechanism_history import build_history, load_support


def row(name, ts, **changes):
    return {"physical_run_id": name, "observation_id": name, "instrument_id": "A",
            "chip_type": "C", "workflow": "W", "ts": ts, "leads": ["x"],
            "evaluated": ["x"], **changes}


class HistoryTest(unittest.TestCase):
    def test_earlier_runs_once_and_evaluated_only(self):
        rows = [
            row("target", 10), row("future", 12), row("tie", 10),
            row("self", 1, physical_run_id="target"), row("other", 1, instrument_id="B"),
            row("one", 2, leads=[]), row("two", 3, physical_run_id="one"),
            row("three", 4, leads=[]), row("skip", 5, leads=[], evaluated=["y"]),
            row("wrong", 6, workflow="W2"), row("chip", 7, chip_type="C2"),
            row("invalid", "NaT"), row("unmatched", 8, workflow="unknown"),
            row("now", 3), row("later", 13, physical_run_id="now")]
        result = build_history(rows)
        self.assertEqual(result, build_history(reversed(rows)))
        self.assertEqual(result["target"]["x"]["same_instrument"],
                         {"k": 1, "n": 2, "instruments": 1})
        self.assertEqual(result["target"]["x"]["other_instruments"],
                         {"k": 1, "n": 1, "instruments": 1})
        self.assertEqual(result["three"], {})
        self.assertEqual(result["invalid"]["x"]["same_instrument"]["n"], 0)
        self.assertIn("unavailable", result["unmatched"]["x"]["notes"][0])

    def test_iso_offset_and_per_issue(self):
        t = row("t", "2026-01-01T00:00:00Z", leads=["x", "y"], evaluated=["x", "y"])
        tied = row("b", "2026-01-01T01:00:00+01:00")
        earlier = row("a", "2025-12-31T23:59:59")
        result = build_history([tied, earlier, t])["t"]
        self.assertEqual(result["x"]["same_instrument"]["k"], 1)
        self.assertEqual(result["y"]["same_instrument"]["n"], 0)

    def test_lot_contrasts_exclude_unknowns_and_keep_annotation_separate(self):
        rows = [row("a", 1, chip_lot="lot_other", reagent_lot="r"),
                row("b", 2, instrument_id="B", chip_lot="lot_match"),
                row("c", 3, instrument_id="B", chip_lot="lot_match", leads=[]),
                row("d", 4, instrument_id="C", chip_lot="lot_match"),
                row("e", 5, chip_lot="unknown"), row("target", 6)]
        support = [{"observation_id": "target", "verified": True, "chip_lot": "lot_match",
                    "reagent_lot": "r", "service": {"x": "refuted"}, "control": {"cf1": "fail"}}]
        baseline = build_history(rows)["target"]["x"]
        self.assertEqual(baseline["same_chip_lot_other_instruments"]["n"], 0)
        self.assertEqual(baseline["control"], "unknown")
        self.assertEqual(baseline["service"], "unknown")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "support.json"
            path.write_text(json.dumps(support))
            result = build_history(rows, load_support(path))["target"]["x"]
        self.assertNotIn("lot_match", json.dumps(result))
        self.assertEqual(result["same_instrument"], baseline["same_instrument"])
        self.assertEqual(result["same_chip_lot_other_instruments"], {"k": 2, "n": 3, "instruments": 2})
        self.assertEqual(result["same_instrument_different_chip_lot"]["k"], 1)
        self.assertEqual(result["same_instrument_different_chip_lot"]["n"], 1)
        self.assertEqual(result["same_instrument_different_reagent_lot"]["n"], 0)
        self.assertEqual(result["same_instrument_same_reagent_lot"]["n"], 1)
        self.assertEqual(result["service"], "refuted")
        self.assertEqual(result["controls"], {"cf1": "fail", "inline": "unknown"})

    def test_fail_closed_for_ambiguous_or_unverified_joins(self):
        rows = [row("a", 1, chip_lot="l1")]
        valid = {"observation_id": "a", "verified": True}
        for bad in ([valid, valid], [{**valid, "verified": "false"}],
                    [{**valid, "chip_lot": "l2"}], [{**valid, "control": {"cf1": "predicted"}}],
                    [{**valid, "service": {"x": "likely"}}], [{**valid, "observation_id": "missing"}]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                build_history(rows, bad)
        with self.assertRaises(ValueError):
            build_history(rows + rows)
        with self.assertRaises(ValueError):
            build_history([row("a", 2, evaluated=[])])

    def test_service_is_observation_and_issue_specific(self):
        rows = [row("a", 1, evaluated=["x", "y"], leads=["x", "y"]),
                row("b", 1, physical_run_id="a"), row("c", 2)]
        support = [{"observation_id": "a", "verified": True, "service": {"x": "confirmed"}}]
        result = build_history(rows, support)
        self.assertEqual(result["a"]["x"]["service"], "confirmed")
        self.assertEqual(result["a"]["y"]["service"], "unknown")
        self.assertEqual(result["b"]["x"]["service"], "unknown")
        self.assertEqual(result["c"]["x"]["service"], "unknown")
        self.assertEqual(result["c"]["x"]["same_instrument"]["n"], 1)

    def test_uncertain_lot_on_sibling_is_not_a_lot_match(self):
        rows = [row("a", 1, chip_lot="lot_A"),
                row("b", 1, physical_run_id="a", chip_lot=None),
                row("c", float("nan"), chip_lot="lot_A"),
                row("d", 2, chip_lot="lot_A")]
        result = build_history(rows)["d"]["x"]
        self.assertEqual(result["same_instrument"]["n"], 1)
        self.assertEqual(result["same_instrument_same_chip_lot"]["n"], 0)
        self.assertEqual(result["same_instrument_different_chip_lot"]["n"], 0)
