import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
import verify_v035_baseline as check


def digest(data):
    return hashlib.sha256(data).hexdigest()


class VerifyTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.bank = Path(self.tmp.name) / "fixture"
        self.bank.mkdir()
        self.child = self.bank / "nested" / "features.dat"
        self.child.parent.mkdir()
        self.child.write_bytes(b"abc")
        cat = self.bank / check.CATALOGUE_RECEIPT
        cat.write_text(json.dumps({"status":"passed","catalogues":{"eligible_reference_instruments":1,
                        "eligible_reference_physical_runs":1, "eligible_reference_waveforms":2}}))
        files = {f.relative_to(self.bank).as_posix():
                 {"size_bytes":f.stat().st_size,"sha256":digest(f.read_bytes())} for f in (cat,self.child)}
        counts = {"observations":2, "physical_runs":2, "source_archives":2, "instruments":1,
                  "eligible_reference_physical_runs":1,"eligible_waveforms":2}
        self.m = dict(version="fixture-bank", bank_id="fixture", validation_status="passed",
                      outcome_qualified_reference=True, source_collection_read_only=True, artifacts=files, **counts)
        self.r = dict(schema="qpm-external-bank-receipt-1",plugin_version="0.35.0",
                      bank_id="fixture",bank_schema="fixture-bank",sealed_artifacts=len(files),
                      sealed_artifact_bytes=sum(f["size_bytes"] for f in files.values()),
                      eligible_reference_instruments=1, **counts)
        self.pin()

    def pin(self):
        raw = (json.dumps(self.m, sort_keys=True, indent=2) + "\n").encode()
        (self.bank / check.MANIFEST).write_bytes(raw)
        self.r["manifest_sha256"] = digest(raw)

    def test_parse_valid_and_reject_duplicate_metadata(self):
        self.assertEqual(check.parse_json(b'{"a":1}'), {"a":1})
        with self.assertRaisesRegex(ValueError, "Duplicate key"):
            check.parse_json(b'{"a":1,"a":2}')

    def test_pinned_full_check(self):
        result=check.verify(self.bank, self.r)
        self.assertEqual((result["status"],result["artifacts_verified"]), ("verified",2))
        self.assertEqual(result["manifest_sha256"], self.r["manifest_sha256"])

    def test_real_receipt_rejects_even_valid_synthetic_bank(self):
        with self.assertRaisesRegex(ValueError, "pinned"):
            check.verify(self.bank, check.parse_json(check.RECEIPT.read_bytes()))

    def test_missing_or_same_size_modified_member(self):
        self.child.write_bytes(b"abd")
        with self.assertRaisesRegex(ValueError,"Artifact SHA-256"):
            check.verify(self.bank,self.r)
        self.child.unlink()
        self.assertEqual(check.verify(self.bank,self.r,manifest_only=True)["artifacts_verified"],0)
        with self.assertRaises((ValueError,OSError)):check.verify(self.bank,self.r)

    def test_modified_source_hash_is_rejected_before_following_members(self):
        (self.bank / check.MANIFEST).write_text('{"artifacts":{"../../x":{}}}')
        with self.assertRaisesRegex(ValueError,"pinned"):
            check.verify(self.bank,self.r)

    def test_unsafe_names_rejected_even_with_synthetic_trusted_receipt(self):
        files=self.m["artifacts"]; old=files.pop("nested/features.dat")
        for name in ("/private", "../private", "dir/./other", "a//b", "x\\y", "A:/x"):
            with self.subTest(name=name):
                files[name]=old
                self.pin()
                with self.assertRaisesRegex(ValueError,"Unsafe member"):
                    check.verify(self.bank,self.r)
                del files[name]

    def test_symlink_is_not_a_bank_member(self):
        outside=Path(self.tmp.name)/"foreign.dat"
        outside.write_bytes(self.child.read_bytes())
        self.child.unlink()
        try:self.child.symlink_to(outside)
        except OSError:self.skipTest("Symlinks not supported")
        with self.assertRaisesRegex(ValueError,"Links"):
            check.verify(self.bank,self.r)

    def test_valid_sha_must_agree_with_donor_catalogue(self):
        self.r["eligible_reference_instruments"]=2
        with self.assertRaisesRegex(ValueError,"donor"):
            check.verify(self.bank,self.r)


if __name__=="__main__":
    unittest.main()
