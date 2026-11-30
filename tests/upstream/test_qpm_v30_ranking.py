"""Regression coverage for full-scan stratification, abstentions and ties."""
import csv
from pathlib import Path
import unittest

from qpm_v30_ranking import _base, _bh, _check_by, _interpret, select, _enrich, rank_scope


def r(i,d,e,*,p=None,q=None,view="same_instrument",g=None):
    row=_base({"operation_id":f"op{i}","operation_index":i},view)
    row.update(d=d,e=e,p=p,q=q,group=g or f"g{i}",group_screen="screen_positive")
    return _interpret(row)


class DERanking(unittest.TestCase):
    def test_reciprocal_ties_and_earliest(self):
        a,b,c=r(189,8,4),r(190,7,5),r(35,2,2)
        s=select([b,c,a],limit=1)
        self.assertEqual([(x["op"],x["rank"],x["tie_n"]) for x in s["ranked"]],[(189,1,2),(190,1,2)])
        self.assertEqual(s["earliest"]["op"],35)

    def test_separate_support_then_rank(self):
        a,b,c=r(1,1.1,1.01,p=.001,q=.05),r(2,80,50,p=.01,q=.06),r(3,9,40)
        s=select([b,c,a],limit=99)
        self.assertEqual([(x["op"],x["tier"],x["test_status"]) for x in s["ranked"]],
            [(1,"supported","supported"),(2,"exploratory","tested_not_supported"),(3,"exploratory","not_testable")])
        self.assertEqual(a["d_rank"],1)

    def test_no_artificial_scores_and_strict_screen(self):
        rs=[r(1,19,None),r(2,30,1),r(3,.9999,120),r(4,1,1.00001),r(5,None,None)]
        s=select(rs,limit=5)
        self.assertEqual([x["op"] for x in s["ranked"]],[4])
        self.assertEqual([x["op"] for x in s["unranked"]],[1])
        self.assertIsNone(s["unranked"][0]["rank"])
        self.assertIsNone(rs[4]["d"])

    def test_independent_workflow_groups_not_retries(self):
        rs=[r(10,98,8,g="g"),r(11,92,7,g="g"),r(12,45,3,g="h")]
        self.assertEqual([x["op"] for x in select(rs,limit=5,nonredundant=True)["ranked"]],[10,12])
        self.assertEqual([x["op"] for x in select(rs,limit=5)["ranked"]],[10,11,12])

    def test_bh_one_test_per_group_and_material(self):
        data={}
        for g,mat,p,na in [("a","DNA",.035,3),("b","DNA",.8,4),("c","RNA",.03,3),("d","DNA",.01,1)]:
            data[g]=dict(eligible_internal_comparison=True,permutation_p=p,n_failed=na,n_survivor=3,material_type=mat)
        adj=_bh(data)
        self.assertEqual(adj,{"a":.07,"b":.8,"c":.03})

    def test_historical_family_cannot_be_prefiltered(self):
        a,b=r(1,20,20,p=.01,q=.03),r(2,0,0)
        a["family_size"]=b["family_size"]=2
        _check_by({"all_instruments":{"op1":a,"op2":b}})
        with self.assertRaisesRegex(ValueError,"family mismatch"):
            _check_by({"all_instruments":{"op1":a}})

    def test_adjusted_p_must_not_be_copied_from_another_view(self):
        with self.assertRaisesRegex(ValueError,"Invalid raw/adjusted"):r(1,2,2,p=None,q=.02)

    def test_adjusted_association_not_overridden_by_direction_or_time_warning(self):
        x=r(1,5,3,p=.01,q=.02,view="same_run")
        x["group_screen"]="time_or_block_confounded"
        _interpret(x)
        self.assertEqual(x["tier"],"supported")
        self.assertEqual(x["group_screen"],"time_or_block_confounded")

    def test_repeated_same_run_anchor_keeps_target(self):
        a=r(1,2,2,view="same_run");a["_curve"]=[float(i) for i in range(32)]
        groups={"g1":{"surviving":[0.]*32,"affected":[1.]*32}}
        out={"dropout":{"views":{"same_run":{"ranked":[a],"unranked":[],"earliest":a}},
                         "matched":[{"same_run":a}]}}
        _enrich(out,{},groups,{"op1":a})
        self.assertEqual(a["wave"]["target"][-1],31)
        self.assertNotIn("_curve",a)


if __name__=="__main__":unittest.main()
