import json
import unittest

import qpm_csa_unified as panel
import qpm_process_checks as checks


class ProcessTests(unittest.TestCase):
    sha = "a"*64

    def source(self, complete=True):
        records = {"lane "+i: dict(abnormal_process_count=int(i=="4"), suspected_leaks_count=int(i=="4"),
                      suspected_clogs_count=0,suspected_leaks="PRESEQUENCE:private, <extra>:no") for i in "1234"}
        parts = dict(workflow=json.dumps(dict(has_all_inputs=complete,vacLog=records)).encode(),
                     script=b"module,time,status\nLibrary Preparation,2026_01_01-12:00:00,started\n"
                            b"LibPrep,2026_01_01-12:30:00,completed\nSequencing,other,failed\n",
                     telemetry=b"time,PCRTemp1\n2026-01-01 12:20:00,30\ntime,PCRTemp1\n2026-01-01 14:00:00,40\n")
        return dict(checks.decode(parts,"1234"),archive_sha256=self.sha)

    def combine(self, src, stage="sampleToReport", integrity="no_pattern", excluded=1, unknown=0):
        return checks.combine(src, mode=stage, sha=self.sha,
               vacuum=dict(archive_sha256=self.sha,vacuum_state=integrity,events=48,zero_events=0),
               quality=dict(archive_sha256=self.sha,operations=25,excluded=excluded,unresolved=unknown))

    def test_one_flag_in_four_lanes_is_retained(self):
        data = self.combine(self.source())
        self.assertEqual(data["vacuum"]["flagged_lanes"],["4"])
        self.assertEqual(data["vacuum"]["lane_records"]["4"]["stages"],["Presequencing"])
        self.assertNotIn("private",json.dumps(data))
        self.assertNotIn("<extra>",json.dumps(data))
        self.assertEqual(data["preparation"]["samples"],1)
        self.assertEqual(data["preparation"]["script"],dict(starts=1,completions=1,error_events=0))
        page = panel._process_rows(data,'<div id="vacuum-integrity">yes</div>',False)
        self.assertEqual(page.count('data-process-state="warning"'),2)
        self.assertNotIn('id="vacuum-integrity"',page)
        self.assertNotIn('Lane 1',page)
        self.assertNotIn('0 error events',page)
        self.assertNotIn('libPrep_log.csv',page)
        self.assertIn("libPrep_log.csv",panel._preparation_row(data["preparation"],full=True))
        self.assertIn('Lane 4: 1 suspected leak · Presequencing',page)
        self.assertIn("1 of 25 operations excluded for Er72 (4.00%)",page)

    def test_incomplete_workflow_and_recording_issue_are_distinct(self):
        src = self.source(False)
        self.assertEqual(self.combine(src)["vacuum"]["state"],"unavailable")
        data = self.combine(src,"libraryToReport","all_zero")
        self.assertEqual(data["vacuum"]["state"],"warning")
        self.assertEqual(data["vacuum"]["flagged_lanes"],[])
        self.assertEqual(data["preparation"]["state"],"not_applicable")
        self.assertIsNone(data["preparation"]["excluded"])
        page = panel._process_rows(data,'<div id="vacuum-integrity">yes</div>',True)
        self.assertEqual(page.count('id="vacuum-integrity"'),1)
        self.assertNotIn('data-category="preparation"',page)

    def test_partial_evidence_not_marked_clear(self):
        src = self.source()
        src["lane_records"].pop("4")
        self.assertEqual(self.combine(src)["vacuum"]["state"],"unavailable")
        src["lanes"] = list("123")
        self.assertEqual(self.combine(src,excluded=0)["preparation"]["state"],"unavailable")
        src["temperature"] = dict(state="no_flag",flagged=[])
        data = self.combine(src,excluded=0)
        self.assertEqual([e["state"] for e in data.values()],["clear","clear"])
        self.assertEqual(self.combine(src,integrity="unavailable")["vacuum"]["state"],"unavailable")
        self.assertEqual(self.combine(src,excluded=0,unknown=1)["preparation"]["state"],"unavailable")
        src["script"]["error_events"] = 1
        self.assertEqual(self.combine(src,excluded=0)["preparation"]["state"],"warning")

    def test_mismatch_or_unverified_inputs(self):
        self.assertEqual(checks._vacuum(b'{"has_all_inputs":true,"plugin_error":true,"vacLog":{}}',["1"]),({},False))
        data = checks.combine(self.source(),mode="sampleToReport",vacuum={"vacuum_state":"all_zero"},
            quality=dict(archive_sha256=self.sha,operations=25,excluded=1,unresolved=0),sha="b"*64)
        self.assertTrue(all(row["state"]=="unavailable" for row in data.values()))
        data = checks.decode(dict(workflow=b'{"vacLog":{},"vacLog":{}}',script=b'invalid'),"4")
        self.assertFalse(data["workflow_complete"])
        self.assertFalse(data["script"])
