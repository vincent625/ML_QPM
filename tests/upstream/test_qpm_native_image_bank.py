import csv
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from qpm_native_image_bank import (_candidates, _count_proof, _matched_pairs, _resolve, _side,
                                   build_gallery)
from qpm_v30_metrics import MATCH


class NativeImageBankTests(unittest.TestCase):
    f = "plugin.rawtrace.image.entropy.std"
    sig = (((".png", 2),), 1., 2., 3.)

    def observation(self, oid, run, v, *, inst="A", lane="1", ts=1, latest=1, good=True):
        return {**{k:"match" for k in MATCH}, "good":good, "physical_run_id":run,
                "observation_id":oid, "instrument_id":inst,"ts":ts, "latest_sibling":latest,
                "chip_lane":lane, self.f:v,"_raw_guard":"verified_original",
                "_sig":{"rawtrace":self.sig},"archive_id":"archive-"+oid,"archive_sha256":"b"*64,
                "metric_source":"hash-matched archived feature matrix"}

    def row(self, **kwargs):
        return {"feature":self.f,"family":"rawtrace","median":4.25,"peer_runs":2,
                "reference_mode":"same instrument, all lanes","peer_run_ids":["R1","R2"],
                "peer_values":[4.,5.], **kwargs}

    def test_no_future_nonqualified_or_median_interpolated_scope(self):
        target=self.observation("target","TARGET",99,ts=8,latest=8)
        def eligible(*observations):
            return SimpleNamespace(groups={tuple(target[k] for k in MATCH):list(observations)})
        a=self.observation("a","R1",4.,lane="2"); b=self.observation("b","R2",5.)
        self.assertEqual([(x["observation_id"],v) for x,v in _candidates(target,self.row(),eligible(a,b),lane_specific=True)],
                         [("b",5.),("a",4.)])
        self.assertEqual([x["observation_id"] for x,_ in _candidates(target,self.row(),eligible(a,b),lane_specific=False)],["a","b"])
        # Median 4.0 is not an observed value for siblings with 1 and 7.
        self.assertEqual(_candidates(target,self.row(),eligible(dict(a,**{self.f:1}),dict(a,**{self.f:7})),lane_specific=False),[])
        for attr in ({"latest_sibling":8}, {"ts":8}, {"good":False}, {"instrument_id":"X"},
                     {"_raw_guard":"unverified"},{"_sig":{}},{self.f:6}, {"physical_run_id":"TARGET"}):
            self.assertEqual(_candidates(target,self.row(),eligible({**a,**attr}),lane_specific=False),[])

    def test_same_view_only_and_preset_order(self):
        side=lambda keys:{"images":[{"match_key":k,"member":k} for k in keys]}
        a=side(["rawtrace/plots_lane_1/nucSteps.inlet.bead.png","rawtrace/plots_lane_1/nucSteps.middle.bead.png","legend","x","x"])
        b=side(["rawtrace/plots_lane_1/nucSteps.middle.bead.png","rawtrace/plots_lane_2/nucSteps.inlet.bead.png","legend","x"])
        self.assertEqual(_matched_pairs(a,b),[{"target_index":1,"peer_index":0},{"target_index":2,"peer_index":2}])

    def test_scalar_and_untriggered_rows_skip_context_and_source_io(self):
        m={"feature":"plugin.chip_diagnostics.structured.results_offset_pixel_in_range.mean","family":"chip_diagnostics",
           "status":"compared","flag":"above range","peer_runs":8}
        with patch("qpm_native_image_bank.load_metric_context",side_effect=AssertionError):
            r=build_gallery({"observation_id":"A","rows":[m]},report_dir=".")
            self.assertEqual(r["features"][m["feature"]]["status"],"not_image_metric")
            self.assertIsNone(r["features"][m["feature"]]["target"])
            self.assertEqual(build_gallery({"rows":[{**m,"flag":"within range"}]},report_dir=".")["features"],{})

    def test_resolve_trusted_id_and_digest_required(self):
        with tempfile.TemporaryDirectory() as temp:
            d=Path(temp)
            p=d/"archive.CSA";p.touch()
            with (d/"csa_transfer_manifest.csv").open("w") as fp:
                writer=csv.writer(fp);writer.writerow(["archive_id","sha256","local_path","state"])
                writer.writerow(["id","digest1",p.name,"already_present"])
                writer.writerow(["id","digest2",p.name,"failed"])
            with patch("qpm_native_image_bank.DEFAULT_BANK",d):
                self.assertEqual(_resolve({"archive_id":"id","archive_sha256":"digest1"},d),p)
                with self.assertRaises(ValueError): _resolve({"archive_id":"id","archive_sha256":"digest2"},d)

    def test_no_unrelated_substitute_in_gallery(self):
        target=self.observation("a","R",1.)
        with tempfile.TemporaryDirectory() as directory:
            d=Path(directory)
            fake={"status":"available","images":[{},{}],"family":"rawtrace","archive_sha256":"b"*64,
                  "study_inventory_extensions":{".png":2}}
            with patch("qpm_native_plugin_images.feature_value",return_value=2):
                with self.assertRaisesRegex(ValueError,"reproduce"): _side(target,self.row(),d,d,extraction=fake)
            with self.assertRaisesRegex(ValueError,"reconcile"): _side(target,self.row(),d,d,extraction={**fake,"images":[{}]})
            with self.assertRaisesRegex(ValueError,"Original RawTrace"): _side({**target,"_raw_guard":"unverified"},self.row(),d,d,extraction=fake)

    def test_recipe_specific_inventory_and_extension_verification(self):
        target=self.observation("a","R",1.)
        x={"images":[{},{}],"family":"rawtrace","archive_sha256":"b"*64,
           "recipe_excluded_counts":{"pre_inventory_final_report":19},
           "study_inventory_extensions":{".png":2},"live_inventory_extensions":{".png":3},"live_eligible":False}
        self.assertEqual(_count_proof(target,self.row(),x)["inventory_count"],2)
        live={**target,"metric_source":"Verified source CSA; frozen descriptor recipe, no refit"}
        with self.assertRaisesRegex(ValueError,"live image-extraction policy"):
            _count_proof(live,self.row(),x)
        with self.assertRaisesRegex(ValueError,"Per-extension source"):
            _count_proof(live,self.row(),{**x,"live_eligible":True})
        with self.assertRaisesRegex(ValueError,"Per-extension source"):
            _count_proof(target,self.row(),{**x,"study_inventory_extensions":{".jpg":2}})
        x["images"]=[{}];x["recipe_excluded_counts"]["post_inventory_target_named"]=1
        self.assertEqual(_count_proof(target,self.row(),x)["recipe_excluded_count"],1)
        with self.assertRaisesRegex(ValueError,"source archive"):
            _count_proof(target,self.row(),{**x,"archive_sha256":"0"*64})


if __name__ == "__main__":
    unittest.main()
