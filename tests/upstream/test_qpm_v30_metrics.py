import unittest
import pandas as pd
from qpm_v30_metrics import MATCH, MetricContext, _result, compare_metrics, metrics_html

T=pd.Timestamp("2026-11-01T00:00:00Z")
R="plugin.rawtrace.image.pixel_median.std"
C="plugin.chip_diagnostics.structured.results_offset_pixel_in_range.mean"
SIG=(((".png",5),),1.,0.,1.,1.,0.,1.)
def row(run,inst="GNX-1",value=10.,time=T-pd.Timedelta(days=1)):
    return {**{f:"exact" for f in MATCH},"physical_run_id":run,"archive_id":"a-"+run,
            "instrument_id":inst,"chip_lane":"1","latest_sibling":time,"ts":time,
            R:value,C:value,"_sig":{"rawtrace":SIG},"_raw_guard":"verified_original","metric_source":"checked"}

def ranked(name,pos):
    f=name.split(".")[1]
    return dict(feature=name,rank=pos,family=f,geometry_proxy=(name==C),plugin=f,label="metric",
                unit="counts",importance_reads=1e6,direction="negative_conditional_association")

class MetricEvidenceTests(unittest.TestCase):
    def setup(self,peers,v=20):
        self.target=row("target",value=v,time=T)
        self.context=MetricContext({"obs":self.target},{tuple(self.target[k] for k in MATCH):peers},[ranked(R,1),ranked(C,2)],{}, {})
        return self.context
    def test_good_siblings_one_vote_no_target_or_later(self):
        peers=[row(f"good{i}",value=i) for i in range(8)]
        peers += [row("good0",value=4),row("target",value=100),row("equal-time",value=100,time=T),
                  row("future",value=100,time=T+pd.Timedelta(seconds=1))]
        x=compare_metrics(self.setup(peers),"obs");r=x["rows"][0]
        self.assertEqual(r["peer_runs"],8); self.assertEqual(r["peer_values"][0],2.)
        self.assertEqual(r["reference_mode"],"same instrument, same lane")
        self.assertEqual(r["flag"],"above range")
        self.assertEqual(x["hypothesis"],"Possible Nuc/Salt and Chip issues")
        self.assertTrue(x["geometry_only_chip_flag"])
        self.assertIn("empirical 5th–95th",metrics_html(x))
    def test_inadequate_peers_descriptive_never_normal(self):
        x=compare_metrics(self.setup([row("r"+str(i)) for i in range(7)]),"obs")
        self.assertEqual(x["rows"][0]["peer_runs"],7)
        self.assertEqual(x["outside_count"],0); self.assertEqual(x["rows"][0]["flag"],"unresolved")
        self.assertNotIn("within range",metrics_html(x))
    def test_other_instrument_minimum_two_distinct(self):
        peers=[row(str(i),"X") for i in range(8)]
        self.assertEqual(compare_metrics(self.setup(peers),"obs")["comparable_count"],0)
        peers.append(row("y","Y"))
        self.assertEqual(compare_metrics(self.setup(peers),"obs")["rows"][0]["reference_mode"],"other instruments")
    def test_missing_target_composition_and_data_do_not_label_normal(self):
        self.setup([row(str(i)) for i in range(9)])
        self.target["_sig"]={}; self.target[C]=None
        x=compare_metrics(self.context,"obs")
        self.assertEqual(x["rows"][0]["status"],"unresolved target image composition")
        self.assertEqual(x["rows"][1]["status"],"target not measured")
        self.assertEqual(x["comparable_count"],0)
        self.assertFalse(x["causal_conclusion"])
    def test_measurement_coverage_does_not_pool_incompatible_image_formats(self):
        peers=[row(str(i)) for i in range(8)]
        peers[0]["_sig"]={"rawtrace":(((".gif",5),),*SIG[1:])}
        x=compare_metrics(self.setup(peers),"obs")
        self.assertEqual(x["rows"][0]["peer_runs"],7); self.assertEqual(x["rows"][1]["peer_runs"],8)
        self.assertEqual(x["hypothesis"],"Possible Chip issue")
    def test_missing_frozen_id_or_matching_metadata(self):
        ctx=self.setup([row("p")])
        self.assertIn("No hash-matched target feature",compare_metrics(ctx,"unknown")["rows"][0]["status"])
        self.target["chip_type"]=None
        self.assertIn("chip_type",compare_metrics(ctx,"obs")["rows"][0]["status"])
    def test_resequencing_and_unverified_sources_never_supply_target_or_reference(self):
        peers=[row(str(i)) for i in range(8)]
        peers[1]["_raw_guard"]="mixed_or_resequencing_rawtrace_excluded"
        ctx=self.setup(peers);x=compare_metrics(ctx,"obs")
        self.assertEqual(x["rows"][0]["peer_runs"],7);self.assertNotIn("Nuc/Salt",x["hypothesis"])
        self.target["_raw_guard"]="unverified original RawTrace source"
        r=compare_metrics(ctx,"obs")["rows"][0]
        self.assertIsNone(r["target"]);self.assertEqual(r["status"],"unverified original RawTrace source")
    def test_no_fabricated_missing_ranking_rows(self):
        x=_result([],{},"id")
        self.assertEqual(x["rows"],[]); self.assertIn("Unresolved",x["hypothesis"])

if __name__=="__main__": unittest.main()
