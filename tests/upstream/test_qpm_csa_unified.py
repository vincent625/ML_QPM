"""Behavioral checks on the shared report section, independent of the private bank."""
from unittest import TestCase
from unittest.mock import patch

import qpm_mechanisms as m
import qpm_csa_unified as panel
from test_qpm_mechanisms import measurement


class Unified(TestCase):
    def test_order_and_inventory(self):
        a = m.assessment(m.interpret({"beads":measurement(),"loading":measurement()},{}),True,False,[])
        ranks = [(7,"BubblePlots"),(5,"RawTrace"),(3,"chip_diagnostics"),(2,"New family"),(1,"RawTrace")]
        a["ranked_coverage"] = dict(applicable=True,compared=10,supports=len(ranks))
        rows = [dict(family=f, rank=i, label="label", html=f'<b>card{i}</b>') for i,f in ranks]
        page = panel.render(a,ranked=rows,signals_html="",flow_html="",detail_href="audit.html")
        order = ["signal","other","sensor","fluidics","loading"]
        offsets = [page.index(f'data-category="{key}"') for key in order]
        self.assertEqual(offsets, sorted(offsets))
        self.assertIn('data-best-ml-rank="1"',page)
        self.assertIn("#1 RawTrace · #5 RawTrace",page)
        self.assertNotIn("All 10 ML metrics",page)
        self.assertNotIn("All metrics &amp; rules",page)
        self.assertIn('id="csa-comparison-audit"',panel.audit(a))
        self.assertLess(page.index("card1"),page.index("card5"))
        self.assertNotIn("Related flags",page)
        self.assertNotIn('data-category="vacuum"',page)
        self.assertNotIn('data-category="preparation"',page)
        for i,_ in ranks:
            self.assertEqual(page.count(f'card{i}'),1)
        self.assertIn('data-category="other"',page)
        self.assertNotIn("Run-level QPM",page)
        self.assertIn("Combined patterns",panel.audit(a))

    def test_no_rank_inference(self):
        a = m.assessment(m.interpret({},{}),True,False,[])
        a["ranked_coverage"] = dict(applicable=True,compared=0)
        def render():
            return panel.render(a,ranked=[],signals_html="",flow_html="",detail_href="a")
        self.assertIn("Coverage was incomplete",render())
        self.assertNotIn("data-category=",render())
        self.assertNotIn('data-best-ml-rank=',render())
        a["ranked_coverage"]["compared"] = 7
        self.assertIn("7/10 ML metrics compared",render())
        a["low_reads"] = False
        hidden = panel.render(a,ranked=[dict(rank=1,family="RawTrace",html="not applicable")],
                              signals_html="",flow_html="",detail_href="a")
        self.assertNotIn("ML-ranked findings",hidden)
        self.assertNotIn("data-best-ml-rank=",hidden)
        self.assertNotIn("not applicable",hidden)

    def test_invalid_rank_is_not_published(self):
        for ranks in ([1,1],[11],[0]):
            with self.assertRaises(ValueError):
                panel._ranked_groups([dict(family="RawTrace",rank=i) for i in ranks])

    def test_partial_and_no_trigger(self):
        a = m.assessment(m.interpret({"beads":measurement()},{}),True,False,[])
        page = panel.render(a,ranked=[],signals_html="",flow_html="",detail_href="audit.html")
        self.assertIn('data-category="loading"',page)
        self.assertNotIn("Lane loading unavailable",page)
        self.assertNotIn("Reduced bead occupancy",page)
        a = m.assessment(m.interpret({"beads":measurement(),"loading":measurement()},{}),False,True,[])
        page = panel.render(a,ranked=[],signals_html="",flow_html="",detail_href="audit.html")
        self.assertNotIn("Reduced bead occupancy",page)
        self.assertNotIn('data-category=',page)
        self.assertNotIn("Combined patterns",panel.audit(a))

    def test_issue_only_even_inside_an_expanded_group(self):
        rows = {"beads":measurement(),"loading":measurement("within range"),
                "edge_center":measurement("above range"),"ref_dimer":measurement("above range")}
        a = m.assessment(m.interpret(rows,dict(mean=47,active_lanes=1,status="ok")),True,False,[])
        page = panel.render(a,ranked=[],signals_html="",flow_html="",detail_href="audit.html")
        self.assertEqual(page.count("data-category="),1)
        self.assertIn(m.LABEL["beads"],page)
        for key in ("loading","edge_center","ref_dimer","flow"):
            self.assertNotIn(m.LABEL[key],page)
            if key != "flow":
                self.assertIn(m.LABEL[key],panel.audit(a))

    def test_complete_no_flags(self):
        rows = {k:measurement("within range") for k in m.LABEL if k!="flow"}
        a = m.assessment(m.interpret(rows,dict(mean=50,active_lanes=1,status="ok")),True,False,[])
        a["process_checks"] = {"vacuum":{"state":"clear"},"preparation":{"state":"not_applicable"}}
        a["ranked_coverage"] = dict(applicable=True,compared=10)
        page = panel.render(a,ranked=[],signals_html="",flow_html="",detail_href="audit.html")
        self.assertIn("No CSA flags in the checks performed.",page)
        self.assertNotIn('data-category=',page)

    def test_independent_source_coverage(self):
        flow = dict(source_sha256="sha",status="ok",mean=15,active_lanes=1)
        audit = dict(archive_sha256="sha",status="checked",
                     comparisons={"int75":measurement("above range")},measurements={"archive_sha256":"sha"})
        with patch.object(m,"fingerprint",side_effect=OSError):
            def check(digest):
                return m.live_assessment(None,{"observation_id":"O","chip_lane":"1"},
                            {"below_chip_lane_read_criterion":True},("file",digest),audit,flow,[],False)
            a = check("sha")
            self.assertEqual(a["compared"],1)
            self.assertEqual(a["history_status"],"unavailable")
            self.assertEqual(a["status"],"unavailable")
            self.assertFalse(check("unrelated")["leads"])
            self.assertEqual(check("unrelated")["compared"],0)
