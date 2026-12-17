"""End-to-end invariants of the common renderer; no fleet data required."""
import io
import json
import tempfile
import unittest
import zipfile
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image

import qpm_extra_diagnostics as diag
import qpm_extra_maps as maps
from qpm_extra_panel import render


def record(state="no_pattern"):
    return dict(vacuum_state=state, zero_events=4 if state=="all_zero" else int(state=="partial_zero"),
                events=4, archive_sha256="c"*64)


def values():
    high = dict(status="compared", flag="above range", direction_for_lower_reads="supports",
                target=90, q05=5, q25=9, median=10, q75=11, q95=20, peer_runs=9,
                peer_instruments=1, reference_mode="same instrument, same lane")
    return dict(int75=high, contrast=dict(high, direction_for_lower_reads="opposes"), middle_g=high)


class Panel(unittest.TestCase):
    def test_concordance_is_not_two_independent_votes(self):
        html, audit = render(record(), values(), True, None)
        self.assertEqual((audit["lead"],audit["supporting"],audit["opposing"]), ("nucleotide",2,1))
        self.assertEqual(html.count('class="csig-metric"'),3)
        self.assertIn("Opposite to the low-read pattern", html)
        self.assertNotIn("<img ", html)
        self.assertIn('class="csig-inspect" open', html)

    def test_non_yield_case_gets_no_attribution(self):
        html, audit = render(record(), values(), False, None)
        self.assertEqual((audit["lead"],audit["supporting"],audit["opposing"]), ("none",0,0))
        self.assertNotIn("Consistent with low reads",html)
        self.assertNotIn('class="csig-inspect" open', html)
        for state in ("all_zero","partial_zero"):
            html,audit = render(record(state),values(),False,None)
            self.assertIn('class="csig-inspect" open', html)
            self.assertIn("zero-pressure pattern",html)

    def test_unverified_live_target_abstains(self):
        with patch.object(diag,"live_fingerprint",return_value={"comparison_inputs":None}):
            html, audit = diag.live_case(None, {"observation_id":"test"}, {}, None)
        self.assertEqual(audit["compared"],0)
        self.assertIn("Not assessable",html)
        self.assertNotIn("No matching warning",html)
        self.assertNotIn("<svg ",html)
        json.dumps(audit, allow_nan=False)

    def test_live_triggers_and_earlier_donors(self):
        meta = {"observation_id":"T", "chip_lane":"ChipLane1"}
        trigger = {"chip_lane_read_criterion":{"evaluated_lane_tokens":"1","evaluated_lane_count":1},
                   "low_outcomes":["mean_read_length_bp"]}
        sha = "c"*64
        peer_data = values()
        peer_data["int75"].update(peer_observation_ids=[])
        idx = SimpleNamespace(compare_live=lambda project, oid, raw:peer_data)
        with patch.object(diag,"live_fingerprint",return_value={"comparison_inputs":"v"}), \
             patch.object(diag,"extract",return_value=record()) as extract, \
             patch.object(diag,"peer_index",return_value=idx):
            html, audit = diag.live_case(".", meta, trigger, ("target",sha),"high")
            self.assertIn("no low-read trigger", html)
            self.assertEqual(audit["supporting"],0)
            extract.assert_called_with("target",sha,(1,))
            trigger["low_outcomes"] = ["total_reads"]
            html, audit = diag.live_case(".",meta,trigger,("target",sha),"high")
            self.assertIn("Multiple clues",html)
            self.assertIn('href="#csa-flow-rate"',html)
            self.assertEqual(audit["status"],"checked")
            self.assertEqual(audit["supporting"],2)
            self.assertEqual(audit["opposing"],1)
            json.dumps(audit, allow_nan=False)
            trigger["chip_lane_read_criterion"]["evaluated_lane_tokens"]="2"
            html, audit = diag.live_case(".", meta, trigger, ("target",sha))
            self.assertEqual(audit["compared"],0)
            self.assertEqual(audit["status"],"unavailable")

    def test_informational_flow_flag_is_not_corroboration(self):
        html, _ = render(record(), values(), True, None, "low")
        self.assertNotIn("Multiple clues",html)
        self.assertNotIn('href="#csa-flow-rate"',html)
        html, _ = render(record("all_zero"), values(), True, None, "medium")
        self.assertIn('href="#vacuum-integrity"',html)
        self.assertIn("Multiple clues",html)

    def test_cache_bound_to_edition_and_target(self):
        row = dict(archive_sha256="c"*64)
        audit = dict(**row,status="checked", fingerprint={"version":"one"})
        with patch.object(diag,"live_fingerprint",return_value={"version":"one"}):
            self.assertTrue(diag.cache_valid({"csa_signals":audit},row))
            self.assertFalse(diag.cache_valid({},row))
            self.assertFalse(diag.cache_valid({"csa_signals":audit},dict(archive_sha256="b"*64)))
            audit["fingerprint"] = {}
            self.assertFalse(diag.cache_valid({"csa_signals":audit},row))

    def test_maps_require_exact_scope_and_valid_digest(self):
        self.assertIsNone(maps.member((2,3)))
        self.assertIn("multilane_all_",maps.member((1,2,3,4)))
        im = io.BytesIO()
        Image.new("RGB",(10,10)).save(im,format="PNG")
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/"test.txz"
            with zipfile.ZipFile(path,"w") as z:
                z.writestr(maps.member((3,)),im.getvalue())
            sha=sha256(path.read_bytes()).hexdigest()
            self.assertIsNone(maps.read_map(path,"f"*64,(3,)))
            self.assertIsNone(maps.read_map(path,sha,(4,)))
            verified=maps.read_map(path,sha,(3,))
            self.assertEqual(verified["original_sha256"],sha256(im.getvalue()).hexdigest())
            html,audit=render(record(),values(),True,(verified,verified,"peer",6.1))
            self.assertTrue(audit["maps"])
            self.assertEqual(html.count('src="data:image/png;base64,'),2)

    def test_peer_selection_respects_lane(self):
        idx=SimpleNamespace(rows={"x":{"chip_lane":"3"},"y":{"chip_lane":"1"}},
                            measurements={"x":{"int75":4},"y":{"int75":8}})
        row=dict(flag="above range",median=8,peer_observation_ids=["x","y"])
        self.assertEqual(maps.choose(idx,(3,),row),"x")
        self.assertIsNone(maps.choose(idx,(2,),row))
        self.assertIsNone(maps.choose(idx,(3,),dict(row,flag="within range")))


if __name__ == "__main__":
    unittest.main()
