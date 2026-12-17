"""Library-stage signal-quality counts never imply successful or failed transfers."""
from pathlib import Path
import unittest
from unittest.mock import patch

import pandas as pd

import qpm_preparation_coverage as c


class Coverage(unittest.TestCase):
    def setUp(self):
        self.sha = "a" * 64
        self.core = pd.DataFrame([("O","R","A",self.sha,"sampleToReport")], columns=c.COLUMNS)
        self.waves = pd.DataFrame([("O","R","A",1,"PIP1"),("O","R","A",2,"PIP1"),
                                   ("O","R","A",3,"PIP1")], columns=c.IDENTITY+c.KEY[1:])
        self.audit = dict(input_signatures={"A":[self.sha,0,0]},
                          archives=[dict(archive_id="A",sha256=self.sha,status="parsed",
                                         operations=3,er72_operations=1)])
        self.quality = pd.DataFrame([("A",1,"PIP1",True,False,"excluded_er72"),
                                     ("A",2,"PIP1",False,True,"checked_no_er72"),
                                     ("A",3,"PIP1",False,False,"unresolved_er72_association")],
                                     columns=c.KEY+["qpm_has_er72","qpm_waveform_eligible",
                                                    "qpm_trace_quality_status"])

    def aggregate(self):
        return c._aggregate(self.core,self.waves,self.quality,self.audit)

    def test_count_once_and_separate_unknowns(self):
        self.assertEqual(self.aggregate(),{"O":dict(archive_sha256=self.sha,operations=3,excluded=1,unresolved=1)})
        self.waves.loc[1,"pipette"]="PIP2"
        self.assertEqual(self.aggregate()["O"]["unresolved"],2)
        self.waves = self.waves.head(0)
        self.assertEqual(self.aggregate(),{})

    def test_stale_status_not_zero(self):
        self.audit["archives"][0]["sha256"]="b"*64
        self.assertEqual(self.aggregate(),{})
        self.audit["archives"][0]["sha256"]=self.sha
        self.audit["archives"][0]["operations"]=4
        self.assertEqual(self.aggregate(),{})

    def test_unambiguous_operation_and_run(self):
        self.quality = pd.concat([self.quality,self.quality.head(1)])
        with self.assertRaises(ValueError):
            self.aggregate()
        self.quality = self.quality.head(3)
        self.waves.loc[1,"physical_run_id"]="other"
        with self.assertRaises(ValueError):
            self.aggregate()

    def test_live_scope_binding(self):
        meta=dict(observation_id="O",physical_run_id="R",run_mode="sampleToReport")
        with patch.object(c,"_bank_core",return_value=self.core), patch.object(c,"_read",return_value=self.aggregate()):
            self.assertEqual(c.target(c.BANK,meta,self.sha)["excluded"],1)
            self.assertIsNone(c.target(c.BANK,dict(meta,physical_run_id="other"),self.sha))
            self.assertIsNone(c.target(c.BANK,dict(meta,archive_id="other"),self.sha))
            self.assertIsNone(c.target(c.BANK,dict(meta,run_mode="libraryToReport"),self.sha))
            self.assertIsNone(c.target(c.BANK,meta,"b"*64))

    def test_foreign_bank_abstains(self):
        with patch.object(c,"PIN","invalid"):
            self.assertEqual(c.fleet(),{})
        self.assertIsNone(c.target(Path(__file__),{"observation_id":"O"},self.sha))


if __name__ == "__main__":
    unittest.main()
