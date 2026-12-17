import unittest
from unittest.mock import patch

import qpm_mechanisms as m
from qpm_extra_peers import MODES


def measurement(flag="below range", n=8, instruments=1, mode=MODES[0]):
    return dict(status="compared", flag=flag, q05=1., median=2., q95=3., peer_runs=n,
                peer_instruments=instruments, reference_mode=mode,
                target={"above range":4., "below range":.5, "within range":2.}[flag])


class Combined(unittest.TestCase):
    def test_concordance_not_alternate_gate(self):
        hits = {"edge_center":measurement(),"beads":measurement(),"ref_dimer":measurement("above range")}
        a = m.interpret(hits,{})
        self.assertEqual(a["leads"],[])
        self.assertNotIn("loading",a["evaluated"])
        self.assertEqual(a["metrics"]["ref_dimer"]["state"],"context")
        hits["loading"] = measurement("above range")
        a = m.interpret(hits,{})
        self.assertIn("loading",a["evaluated"])
        self.assertNotIn("loading",a["leads"])
        self.assertEqual(a["metrics"]["loading"]["state"],"opposite")
        hits["loading"] = measurement()
        a = m.interpret(hits,{})
        self.assertEqual(a["leads"],["loading"])
        self.assertEqual(m.assessment(a,True,False,[])["hypotheses"][0]["concordant"],["edge_center"])

    def test_history_and_spurious_data_guards(self):
        for invalid in [measurement(n=7),measurement(mode=MODES[2]),
                        dict(measurement(),target=2),dict(measurement(),q05=float("nan"))]:
            a = m.interpret({"ref_lib":invalid, "nikf":measurement("above range")},{})
            self.assertEqual(a["leads"],[])
            self.assertEqual(a["metrics"]["ref_lib"]["state"],"unresolved")

    def test_runwide_flow_and_spatial(self):
        for mean,expected in ((69.99,True),(70,False),(89.99,False),(90,False),(0,False),(-1,False)):
            a = m.interpret({"int75":measurement("above range")},
                            dict(status="ok",mean=mean,active_lanes=2,analyzed_lanes=1))
            self.assertEqual("flow_response" in a["leads"],expected)
        self.assertEqual(m.interpret({"middle_g":measurement("above range"),
                                      "int75":measurement("above range")},{})["leads"],[])

    def test_no_trigger_no_attribution(self):
        raw = m.interpret({"beads":measurement(), "loading":measurement()},{})
        for bc in (True,False):
            a = m.assessment(raw,False,bc,[])
            self.assertEqual(a["hypotheses"],[])
            self.assertNotIn("Reduced bead occupancy",m.render(a))
            self.assertEqual(a["attribution"],"unresolved")
        a = m.live_assessment(None,dict(observation_id="oid"),dict(low_outcomes=["mean_read_length_bp"]),
                              None,{}, {},[],False)
        self.assertFalse(a["low_reads"])
        self.assertEqual(a["status"],"unavailable")

    def test_branch_and_replication(self):
        r = dict(display="independent",branch="dropout",op=32,step="<script>",view="same_run",
                 p=.01,q=.04,auc=1,d=1,e=1.01,n_affected=1,n_surviving=4)
        self.assertIsNone(m.best_qpm([r],False))
        self.assertFalse(m.best_qpm([r],True)["corrected"])
        self.assertIsNone(m.best_qpm([dict(r,e=1)],True))
        good = dict(r,n_affected=3,op=88)
        low = dict(r,branch="low",view="all_instruments",q=1)
        a = m.assessment(m.interpret({},{}),True,True,[r,good,low])
        self.assertEqual(a["qpm"]["barcode"]["op"],88)
        self.assertTrue(a["qpm"]["barcode"]["corrected"])
        self.assertFalse(a["qpm"]["low"]["corrected"])
        self.assertNotIn("<script>",m.render(a))
        self.assertIn("Origin unresolved",m.render(a))

    def test_isolation_and_cache(self):
        a = dict(version=m.VERSION,archive_sha256="abc",observation_id="O",
                 status="checked",fingerprint={"x":1})
        with patch.object(m,"fingerprint",return_value={"x":1}):
            self.assertTrue(m.cache_valid({"combined_diagnosis":a},a))
            self.assertFalse(m.cache_valid({"combined_diagnosis":a},dict(a,archive_sha256="wrong")))
            self.assertFalse(m.cache_valid({"combined_diagnosis":a},dict(a,observation_id="different")))
        with patch.object(m,"fingerprint",return_value={"x":2}):
            self.assertFalse(m.cache_valid({"combined_diagnosis":a},a))

    def test_signed_drift_and_reference(self):
        a = m.interpret({"drift":dict(measurement("above range"),q05=-3.,median=-2.,q95=-1.,target=-.5),
                         "nikf":measurement("above range"),"ref_lib":measurement(),
                         "ref_dimer":measurement("above range")},{})
        self.assertEqual(a["leads"],["readout","composition"])
        self.assertEqual(a["metrics"]["ref_dimer"]["state"],"context")


if __name__ == "__main__":
    unittest.main()
