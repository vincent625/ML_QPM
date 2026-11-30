import copy
import unittest

from qpm_v30_metrics import _result, metrics_html
from test_qpm_metric_peer_detail import sample, Markup


def asset(digest, member, *, ext="png"):
    return dict(member=member,href=f"../../original_images/{digest}.{ext}",sha256=digest,width=640,height=340)


class NativeImageReportTests(unittest.TestCase):
    def setUp(self):
        self.row=sample()
        t=dict(observation_id="o1", physical_run_id="target",instrument="GNXS-test",date="2026-09-02",
               value=1.,source_count=2,images=[asset("a"*64,"RawTrace/nucSteps.middle.bead.png"),
                                               asset("b"*64,"RawTrace/inlet.png")])
        p=dict(observation_id="o2",physical_run_id="2",instrument="GNXS-test",date="2026-08-02",
               value=4.,physical_run_value=4.,source_count=2,images=[asset("c"*64,"RawTrace/nucSteps.middle.bead.png"),
                                                                    asset("d"*64,"RawTrace/inlet.png")])
        self.entry=dict(status="available",target=t,peer=p,pairs=[dict(target_index=0,peer_index=0),
                                                                 dict(target_index=1,peer_index=1)])
    def render(self,entry=None,*,row=None,oid="o1"):
        r=self.row if row is None else row
        native=dict(observation_id=oid,features={r["feature"]:self.entry if entry is None else entry})
        return metrics_html(_result([r],{},"o1"),native)

    def test_offline_two_anchors_raw_byte_files_aggregate_counts_and_filenames(self):
        s=self.render(); m=Markup(s)
        act=m.css("a","metric-original-action")
        self.assertEqual([a["href"] for a in act], ["#metric-original-plugin-rawtrace-image-entropy-std"])
        self.assertEqual(act[0]["href"][1:],m.css("section","metric-original-detail")[0]["id"])
        self.assertEqual(len(m.css("a","metric-peer-link")),1)
        self.assertEqual(len(m.css("a","source-file-link")),4)
        self.assertEqual(len(m.css("img","source-original-image")),4)
        for img,ref in zip(m.css("img","source-original-image"),["a","c","b","d"]):
            self.assertEqual(img["src"],f"../../original_images/{ref*64}.png")
            self.assertIn(img["src"],[a["href"] for a in m.css("a","source-full-original")])
            self.assertIn("original RawTrace",img["alt"])
        self.assertIn("summarizes 2 source images",s)
        self.assertIn("from the 10-run reference",s)
        self.assertIn("The image is not an average",s)

    def test_original_not_shown_for_structured_field_missing_target_or_wrong_archive(self):
        r={**self.row,"feature":"plugin.chip_diagnostics.structured.results_edge_metrics_pixels_center"}
        s=self.render(row=r)
        self.assertIn("structured plugin result",s)
        m=Markup(s); self.assertEqual(len(m.css("img","source-original-image")),0)
        self.assertEqual(len(m.css("a","metric-peer-link")),1)
        for s in (self.render(dict(status="unavailable",reason="not measured")),
                  self.render(oid="another"),self.render({**self.entry,"target":{**self.entry["target"],"value":999}})):
            self.assertIn("Original plugin image unavailable",s)
            self.assertEqual(len(Markup(s).css("img","source-original-image")),0)
            self.assertEqual(len(Markup(s).css("a","metric-peer-link")),1)

    def test_target_only_instead_of_wrong_peer_or_ambiguous_match(self):
        for changes in ({"status":"target_only","reason":"no enrollment"},
                        {"peer":{**self.entry["peer"],"physical_run_id":"not in the pool"}},
                        {"peer":{**self.entry["peer"],"value":1.5}},
                        {"pairs":[]},{"pairs":[{"target_index":-1,"peer_index":0}]},
                        {"pairs":[{"target_index":0,"peer_index":0}]*2}):
            with self.subTest(changes=changes):
                s=self.render({**self.entry,**changes});m=Markup(s)
                self.assertEqual(len(m.css("a","source-file-link")),2)
                self.assertEqual(len(m.css("img","source-original-image")),1)
                self.assertIn("No verified matching peer image",s)

    def test_no_markup_or_external_or_incorrect_assets(self):
        entry=copy.deepcopy(self.entry); entry["target"]["images"][0]["member"]='evidence<svg onload=bad>.png'
        s=self.render(entry);self.assertIn('evidence&lt;svg onload=bad&gt;.png',s)
        for bad in ("/etc/passwd",'https://example.org/raw.png','javascript:bad',
                    '../../../../original_images/'+('a'*64)+'.png','original_images/'+('0'*64)+'.png',
                    'original_images/'+('a'*64)+'.svg','original_images/../'+('a'*64)+'.png'):
            with self.subTest(bad=bad):
                entry=copy.deepcopy(self.entry);entry["target"]["images"][0]["href"]=bad
                self.assertNotIn('class="source-original-image"', self.render(entry))

    def test_tiff_offers_the_native_file_no_false_browser_decoding(self):
        entry=copy.deepcopy(self.entry)
        entry["target"]["images"][0]=asset("a"*64,"RawTrace/source.tiff",ext="tiff")
        s=self.render(entry)
        self.assertIn("TIFF image",s)
        self.assertIn('href="../../original_images/'+('a'*64)+'.tiff"',s)
        self.assertNotIn('src="../../original_images/'+('a'*64)+'.tiff"',s)

    def test_gallery_absent_keeps_numeric_drilldowns_and_no_synthetic_source(self):
        s=metrics_html(_result([self.row],{},"o1"))
        self.assertIn('class="metric-peer-link"',s)
        self.assertNotIn('class="metric-original-action"',s)

if __name__=="__main__":
    unittest.main()
