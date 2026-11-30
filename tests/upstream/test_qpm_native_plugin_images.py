"""Original means exact file bytes and actual contributors, not nearby pictures or plots."""
import hashlib
import io
import os
import stat
import tarfile
import tempfile
import unittest
import warnings
import zipfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image, PngImagePlugin
import qpm_native_plugin_images as src
from train_multimodal_csa import image_descriptors


def raster(seed, metadata=None):
    image=Image.fromarray(np.random.default_rng(seed).integers(0,256,size=(38,64),dtype="uint8"))
    out=io.BytesIO(); meta=PngImagePlugin.PngInfo()
    for k,v in (metadata or {}).items():meta.add_text(k,v)
    image.save(out,format="PNG",pnginfo=meta)
    return out.getvalue()


class NativeImages(unittest.TestCase):
    def setUp(self):
        temp=tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root=Path(temp.name); self.archive=self.root/"source.CSA.txz"; self.assets=self.root/"assets"
        self.a=raster(3);self.b=raster(7)
        self.raw=[("rawTrace/plots_lane_2/step.inlet.png", self.a),("rawTrace/plots_lane_2/step.outlet.png",self.b)]
        self.cal=[("autoCal/chip_dac.png", self.a),("autoCal/temperature.png",self.b)]

    def pack(self,entries,kind="zip"):
        if kind=="zip":
            with warnings.catch_warnings(),zipfile.ZipFile(self.archive,"w") as z:
                warnings.simplefilter("ignore",UserWarning)
                for name,blob in entries:z.writestr(name,blob)
        else:
            with tarfile.open(self.archive,"w:gz") as t:
                for name,data in entries:
                    m=tarfile.TarInfo(name);m.size=len(data)
                    t.addfile(m, io.BytesIO(data))
        return hashlib.sha256(self.archive.read_bytes()).hexdigest()

    def test_exact_tar_and_zip_members_all_contributors_and_excluded_sources(self):
        for kind in ("zip","tar"):
            with self.subTest(kind=kind):
                sha=self.pack(self.raw+[("rawTrace/histogram.png",self.b),("CSA/rawTrace/ignored.png",self.b)]+self.cal,kind)
                got=src.extract_families(self.archive,sha,["rawtrace","autocal","unknown"],self.assets)
                self.assertEqual(got["unknown"]["status"],"unavailable")
                for f,entries in (("rawtrace",self.raw),("autocal",self.cal)):
                    r=got[f]; self.assertEqual(r["status"],"available",r)
                    self.assertEqual(r["archive_sha256"],sha)
                    self.assertEqual(len(r["images"]),len(entries))
                    for image,(member,data) in zip(r["images"],entries):
                        self.assertEqual((self.assets/image["filename"]).read_bytes(),data)
                        self.assertEqual(image["archive_member_sha256"],hashlib.sha256(member.encode()).hexdigest())
                        self.assertEqual(image["sha256"],hashlib.sha256(data).hexdigest())
                        self.assertEqual((image["width"],image["height"]),(64,38))
                    for op,fn in (("std",np.std),("max",np.max),("mean",np.mean)):
                        v=src.feature_value(r["images"],"plugin."+f+".image.entropy."+op)
                        self.assertEqual(v, float(fn([image_descriptors(b)["entropy"] for _,b in entries])))
                self.assertEqual(got["rawtrace"]["recipe_excluded_counts"],{"pre_inventory_final_report":1})
                self.assertEqual(got["rawtrace"]["study_inventory_extensions"],{".png":2})
                self.assertEqual(got["rawtrace"]["live_inventory_extensions"],{".png":2})
                self.assertTrue(got["rawtrace"]["live_eligible"])
                self.assertFalse((self.assets/"rawTrace").exists())

    def test_distinct_inventory_stages_never_make_excluded_images_contributors(self):
        lim=max(len(self.a),len(self.b))+10
        sha=self.pack(self.cal+[("autoCal/histogram.PNG",b"pre-filter, never read"),
                                ("autoCal/q20_mrl.jpg",b"post-inventory, never read"),
                                ("autoCal/large.GIF",b"z"*(lim+1))])
        with patch.object(src,"MAX_MEMBER",lim),patch.object(src,"_descriptor",wraps=src._descriptor) as decoder:
            got=src.extract_family(self.archive,sha,"autocal",self.assets)
        self.assertEqual(got["status"],"available",got)
        self.assertEqual(got["study_inventory_extensions"],{".png":2,".jpg":1})
        self.assertEqual(got["live_inventory_extensions"],{".png":2,".jpg":1,".gif":1})
        self.assertFalse(got["live_eligible"])
        self.assertEqual(got["recipe_excluded_counts"],{"pre_inventory_final_report":1,
                         "study_pre_inventory_oversize":1,"post_inventory_target_named":1})
        self.assertEqual(decoder.call_count,2)
        self.assertEqual({r["sha256"] for r in got["images"]},
                         {hashlib.sha256(self.a).hexdigest(),hashlib.sha256(self.b).hexdigest()})
        self.assertEqual(len(list(self.assets.iterdir())),2)

    def test_hash_mismatch_hides_all_and_writes_nothing(self):
        self.pack(self.raw)
        r=src.extract_family(self.archive,"0"*64,"rawtrace",self.assets)
        self.assertEqual(r["images"],[]);self.assertIn("mismatch",r["reason"]);self.assertFalse(self.assets.exists())

    def test_rawtrace_ambiguity_does_not_release_or_contaminate_other_families(self):
        entries=["rawTrace_reseq/reseq.png","rawTrace/reseq-image.png","unexpected/raw_trace.png",
                 "rawTrace/../unsafe.png","/rawTrace/absolute.png","rawTrace/plots_lane_2/step.inlet.png"]
        for bad in entries:
            with self.subTest(name=bad):
                sha=self.pack(self.raw+self.cal+[(bad,self.b)])
                result=src.extract_families(self.archive,sha,{"autocal","rawtrace"},self.assets)
                self.assertEqual(result["rawtrace"]["status"],"unavailable")
                self.assertEqual(result["rawtrace"]["images"],[])
                self.assertEqual(result["autocal"]["status"],"available")

    def test_embedded_sensitive_metadata_invalid_and_no_partial_gallery(self):
        sha=self.pack(self.raw+[("rawTrace/extra.png",raster(4,{"Description":"patient identifier"}))])
        r=src.extract_family(self.archive,sha,"rawtrace",self.assets)
        self.assertIn("metadata",r["reason"]);self.assertFalse(self.assets.exists())

    def test_corrupt_or_nondiagnostic_container_members_invalid(self):
        for value in (b"not an image",b"<svg><script>alert(1)</script></svg>"):
            sha=self.pack(self.cal+[("autoCal/extra.png",value)])
            r=src.extract_family(self.archive,sha,"autocal",self.assets)
            self.assertEqual(r["images"],[]);self.assertFalse(self.assets.exists())
        link=zipfile.ZipInfo("autoCal/link.png");link.create_system=3
        link.external_attr=(stat.S_IFLNK|0o777)<<16
        sha=self.pack(self.cal+[(link,b"not a file")])
        self.assertIn("Non-regular",src.extract_family(self.archive,sha,"autocal",self.assets)["reason"])

    def test_evidence_corruption_cannot_replace_trusted_file(self):
        sha=self.pack(self.raw);r=src.extract_family(self.archive,sha,"rawtrace",self.assets)
        path=self.assets/r["images"][0]["filename"]; path.write_bytes(b"x"*len(self.a))
        self.assertEqual(src.extract_family(self.archive,sha,"rawtrace",self.assets)["status"],"unavailable")
        self.assertEqual(path.read_bytes(),b"x"*len(self.a))
        path.unlink(); secret=self.root/"else";secret.write_bytes(b"preserved");os.symlink(secret,path)
        self.assertEqual(src.extract_family(self.archive,sha,"rawtrace",self.assets)["status"],"unavailable")
        self.assertEqual(secret.read_bytes(),b"preserved")

    def test_member_and_read_bounds(self):
        sha=self.pack(self.raw)
        for var,limit in (("MAX_IMAGES",1),("MAX_MEMBER",60),("MAX_MEMBERS",1),
                          ("MAX_READ_BYTES",100),("MAX_IMAGE_PIXELS",16)):
            with self.subTest(bound=var),patch.object(src,var,limit):
                self.assertEqual(src.extract_family(self.archive,sha,"rawtrace",self.assets)["status"],"unavailable")

    def test_bubbleplots_keep_flow_identity_not_run_name(self):
        sha=self.pack([("bubblePlots/a-redacted-run-lag-100.png",self.a),
                       ("bubblePlots/a-redacted-run-lag-200.png",self.b)])
        r=src.extract_family(self.archive,sha,"bubbleplots",self.assets)
        self.assertEqual(r["status"],"available",r)
        self.assertEqual([im["match_key"] for im in r["images"]],["bubbleplots/lag-100.png","bubbleplots/lag-200.png"])
        self.assertNotIn("redacted",str(r))
        self.assertIsNone(src.feature_value(r["images"],"plugin.chip_diagnostics.structured.results_offset_pixel_in_range.mean"))

    def test_distinct_source_names_cannot_share_display_key(self):
        sha=self.pack([("bubblePlots/first-lag-100.png",self.a),("bubblePlots/second-lag-100.png",self.b)])
        self.assertIn("Ambiguous",src.extract_family(self.archive,sha,"bubbleplots",self.assets)["reason"])


if __name__=="__main__":unittest.main()
