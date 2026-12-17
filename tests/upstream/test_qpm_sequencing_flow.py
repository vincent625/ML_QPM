"""Synthetic regression checks for the independent CSA flow diagnostic."""
import hashlib
import io
import json
from pathlib import Path
import stat
import tarfile
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import qpm_sequencing_flow as flow


class FlowTests(unittest.TestCase):
    def test_exact_boundaries_for_every_lane_count(self):
        for active in range(1, 5):
            for value, severity in ((0, "high"), (24.999, "high"), (25, "medium"),
                                    (34.999, "medium"), (35, "low"), (44.999, "low"),
                                    (45, "no_flag"), (100, "no_flag")):
                with self.subTest(active=active, value=value):
                    r = flow.classify_flow(str(value * active), f"{active}.0", active)
                    self.assertEqual(r["severity"], severity)
                    self.assertEqual(r["status"], "ok")
                    self.assertAlmostEqual(r["normalized_mean"], value)
                    self.assertIn(f'data-flow-severity="{severity}"', flow.render_flow(r))
        html = flow.render_flow(flow.classify_flow(44.999, 1))
        self.assertIn("44.999 native units per lane", html)
        self.assertIn("informational", html)

    def test_missing_invalid_and_unverified_are_unresolved(self):
        for bad in (None, True, False, "", "NaN", float("inf"), "malformed", "4_5", {}, []):
            for r in (flow.classify_flow(bad, 2, 1), flow.classify_flow(50, bad, 1)):
                json.dumps(r, allow_nan=False)
                self.assertEqual(r["severity"], "unresolved")
                self.assertIsNone(r["normalized_mean"])
        for bad in (0, 1.1, 5, -1):
            self.assertEqual(flow.classify_flow(50, bad, 1)["status"], "invalid_active_lanes")
            self.assertEqual(flow.classify_flow(50, 4, bad)["status"], "invalid_analyzed_lanes")
        r = flow.classify_flow(200, 4, 1, status="unverified_archive")
        self.assertIsNone(r["mean"])
        self.assertIn("Unresolved", flow.render_flow(r))

    def test_normalize_using_active_count_even_on_partial_reports(self):
        r = flow.classify_flow(120, 4, 1)
        self.assertEqual(r["normalized_mean"], 30)
        self.assertEqual(r["severity"], "medium")
        html = flow.render_flow(r)
        self.assertIn("only 1 of 4 active lanes", html)
        self.assertIn("120.00 ÷ 4 active lanes", html)
        self.assertIn("analyzed lane count unknown", flow.render_flow(flow.classify_flow(120, 4)))
        self.assertEqual(flow.classify_flow(120, 1, 4)["severity"], "unresolved")

    def test_negative_not_interpreted_as_reverse_flow(self):
        r = flow.classify_flow(-0.17, 1, 1)
        self.assertEqual(r["severity"], "high")
        self.assertIn("does not establish reverse flow", flow.render_flow(r))

    def test_no_untrusted_content_in_html(self):
        bad = '<script>alert("input")</script>'
        for key in ("status", "severity", "mean", "active_lanes", "analyzed_lanes", "normalized_mean"):
            r = flow.classify_flow(80, 2, 2)
            r[key] = bad
            html = flow.render_flow(r)
            self.assertNotIn("<script", html)
            self.assertEqual(html.count('id="csa-flow-rate"'), 1)
            self.assertIn("CSA diagnostic metrics · Sequencing flow rate", html)


class SourceTests(unittest.TestCase):
    member = "CSA/ValkyrieWorkflow/results.json"
    payload = b'{"flow_rate":{"mean":120,"true_active":4,"avg_per_lane":36}}'

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "test.CSA.txz"

    def extract(self):
        expected = hashlib.sha256(self.path.read_bytes()).hexdigest()
        return flow.from_archive(self.path, expected, 1)

    def archive(self, members):
        with zipfile.ZipFile(self.path, "w") as z:
            for name, data in members:
                z.writestr(name, data)
        return self.extract()

    def test_content_based_zip_and_tar_xz_match(self):
        expected = flow.classify_flow(120, 4, 1)
        self.assertEqual(self.archive([("NotValkyrieWorkflow/results.json", b"{}"),
                                       (self.member, self.payload)]), expected)
        with tarfile.open(self.path, "w:xz") as t:
            entry = tarfile.TarInfo("./" + self.member)
            entry.size = len(self.payload)
            t.addfile(entry, io.BytesIO(self.payload))
        self.assertEqual(self.extract(), expected)
        self.assertEqual(list(self.path.parent.iterdir()), [self.path])

    def test_no_hash_no_result(self):
        self.archive([(self.member, self.payload)])
        for digest in ("", None, "0" * 64):
            self.assertEqual(flow.from_archive(self.path, digest)["status"], "unverified_archive")

    def test_missing_ambiguous_and_malformed_results(self):
        for payload in (b'[]', b'{}', b'{"flow_rate":{"mean":60}}', b'{"flow_rate":1}',
                        b'{"flow_rate":{"mean":1,"mean":2,"true_active":1}}', b'{'):
            self.assertEqual(self.archive([(self.member, payload)])["severity"], "unresolved")
        self.assertEqual(self.archive([("results.json", self.payload)])["status"], "no_workflow_results")
        self.assertEqual(self.archive([(self.member, self.payload), ("Other/" + self.member, self.payload)])
                         ["status"], "ambiguous_result")
        with patch.object(flow, "MAX_RESULT_BYTES", 8):
            self.assertEqual(self.archive([(self.member, self.payload)])["status"], "invalid_result")

    def test_unsafe_members(self):
        for prefix in ("../", "/", "C:/"):
            self.assertEqual(self.archive([(prefix + self.member, self.payload)])["status"], "invalid_result")
        link = zipfile.ZipInfo(self.member)
        link.external_attr = stat.S_IFLNK << 16
        self.assertEqual(self.archive([(link, self.payload)])["status"], "invalid_result")
        with tarfile.open(self.path, "w:gz") as t:
            item = tarfile.TarInfo(self.member)
            item.type = tarfile.SYMTYPE
            item.linkname = "somewhere"
            t.addfile(item)
        self.assertEqual(self.extract()["status"], "invalid_result")


if __name__ == "__main__":
    unittest.main()
