"""Synthetic archives only. No fleet or analysis dependencies."""
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import qpm_mechanism_sources as sources


REF = "ReferenceCheck/results.json"
BLOCK = "ReferenceCheck/ReferenceCheck_block.html"
LOAD = "Lane_Diagnostics/results.json"
DRIFT = "PixelDriftV2/results.json"


def archive(entries):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as writer:
        for path, data in entries:
            writer.writestr(path, data if isinstance(data, str) else json.dumps(data))
    return buf.getvalue()


def read(entries, lanes=(1,)):
    values = sources._read(archive(entries), lanes)
    json.dumps(values, allow_nan=False)
    return values


def composition(lib, dimer, tf, clean):
    return dict(reference_percent_library=lib, reference_percent_dimer=dimer,
                reference_percent_tf=tf, reference_percent_clean=clean)


class MechanismSources(unittest.TestCase):
    def test_exact_lane_scope_and_run_scope(self):
        entries = [
            ("NIKF_SignalHistograms/results.json", {"summary": {"zeromer": {
                "lane1": {"G": {"stdv_data": 1}, "T": {"stdv_data": 20}},
                "lane3": {"G": {"stdv_data": 5}}}}}),
            ("True_loading/results.json", {"lane1": {"true": {"bead": [10]}},
                                           "lane3": {"true": {"bead": [14]}}}),
            ("edgeEffects/results.json", {"lane1": {"bead": {"center": 5}},
                                          "lane3": {"bead": {"center": 9}}}),
            (LOAD, {"lane_1": {"loading": 20}, "lane_3": {"loading": 70},
                    "lane_4": {"loading": 100}, "lane_12": {"loading": 1}}),
            (DRIFT, {"w2_drift": {"prerun_0003": {"q2": -0.3, "q1": 15}}}),
        ]
        self.assertEqual(read(entries, ["3", 1]), dict(nikf=3, beads=12, edge_center=7,
                         loading=45, drift=-0.3, ref_lib=None, ref_dimer=None))
        for lanes in ([1, 2], [1, 1], [12], [0], [], None):
            result = read(entries, lanes)
            self.assertEqual(result.pop("drift"), -0.3)
            self.assertTrue(all(v is None for v in result.values()))

    def test_reference_lanes_and_display_precision(self):
        refs = dict(has_all_inputs=True, lane_1=composition(10.125, 2, 5, 82.875),
                    lane_3=composition(30, 4, 6, 60), **composition(80, 5, 5, 10))
        html = ("<tr><th>% Lib in Reference</th><td>10.13%</td><td>-</td>"
                "<td>30</td><td>-</td><td>80</td></tr>"
                "<tr><th>% Dimer in Reference</th><td>2</td><td>-</td>"
                "<td>4</td><td>-</td><td>5</td></tr>")
        for entries in ([(REF, refs)], [(BLOCK, html), (REF, refs)]):
            result = read(entries, [1, 3])
            self.assertEqual((result["ref_lib"], result["ref_dimer"]), (20.0625, 3))
            self.assertIsNone(read(entries, [1, 2])["ref_lib"])
        for bad in (html.replace("10.13", "10.14"), html.replace(">4<", ">5<")):
            result = read([(REF, refs), (BLOCK, bad)], [1, 3])
            self.assertIsNone(result["ref_lib"])
            self.assertIsNone(result["ref_dimer"])
        ambiguous = [(REF, refs), (REF.lower(), refs), (BLOCK, html)]
        self.assertIsNone(read(ambiguous)["ref_lib"])

    def test_invalid_reference_composition(self):
        for bad in (composition(10, 2, 5, 80), composition(-1, 1, 30, 70),
                    composition(10, 2, True, 87), composition(10, 2, None, 88)):
            result = read([(REF, dict(has_all_inputs=True, lane_1=bad))])
            self.assertIsNone(result["ref_lib"])
            self.assertIsNone(result["ref_dimer"])
        for flag in (None, False, 1):
            doc = dict(has_all_inputs=flag, lane_1=composition(40, 30, 20, 10))
            self.assertIsNone(read([(REF, doc)])["ref_lib"])

    def test_invalid_member_and_unconfirmed_loading(self):
        valid = {"lane_1": {"loading": 4}}
        for entries in ([(LOAD, dict(valid, has_all_inputs=False))],
                        [(LOAD, valid), (LOAD.lower(), valid)],
                        [(LOAD, '{"lane_1":{"loading":2,"loading":4}}')],
                        [(LOAD, '{"lane_1":{"loading":NaN}}')],
                        [(LOAD, {"lane_1": {"loading": [1, 2]}})],
                        [("../" + LOAD, valid), ("CSA/" + LOAD, valid),
                         (LOAD.replace("/", "/block_X0_Y0/"), valid)]):
            self.assertIsNone(read(entries)["loading"])
        with patch.object(sources.src, "MAX_FILE", 1):
            self.assertIsNone(read([(LOAD, valid)])["loading"])
        with patch.object(sources.src, "MAX_TOTAL", 1), self.assertRaises(ValueError):
            read([(LOAD, valid)])

    def test_archive_identity_and_return_fields(self):
        blob = archive([(LOAD, {"lane_1": {"loading": 0}})])
        sha = hashlib.sha256(blob).hexdigest()
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "fixture.zip"
            path.write_bytes(blob)
            result = sources.extract(path, sha, [1])
            self.assertEqual(result, dict(archive_sha256=sha, loading=0, beads=None, nikf=None,
                                          drift=None, edge_center=None, ref_lib=None, ref_dimer=None))
            with self.assertRaisesRegex(ValueError, "digest mismatch"):
                sources.extract(path, "0" * 64, [1])
