"""Offline checks for the one-CSA boundary; no private archives are needed."""
import hashlib
import io
import json
from pathlib import Path
import tarfile
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from seqclue_pipeline import extract


def payload():
    data = io.BytesIO()
    with tarfile.open(fileobj=data, mode="w:xz") as stream:
        info = tarfile.TarInfo("CSA/ion_params_00.json")
        info.size = 2
        stream.addfile(info, io.BytesIO(b"{}"))
    return data.getvalue()


class ExtractionTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.stage = self.root / "stage"
        self.bank = self.root / "bank"
        self.bank.mkdir()
        (self.bank / "combined_bank_receipt.json").write_text("{}")
        activation = patch.object(extract.references, "DEPLOYMENT", self.bank)
        activation.start()
        self.addCleanup(activation.stop)

    def test_private_single_tar_target(self):
        archive = self.root / "run.ChipLane2_3_Final.CSA.txz"
        archive.write_bytes(payload())
        (self.root / "not_selected.txz").write_bytes(b"corrupt")
        record, lane = extract._stage(archive, self.stage)
        self.assertEqual(record["archive_sha256"], hashlib.sha256(archive.read_bytes()).hexdigest())
        self.assertEqual(lane, "2_3")

    def test_zip_content_not_suffix_and_lane_from_inner_member(self):
        archive = self.root / "download.txz"
        with zipfile.ZipFile(archive, "w") as bundle:
            bundle.writestr("data/run.ChipLane4.CSA.txz", payload())
        record, lane = extract._stage(archive, self.stage)
        self.assertEqual(lane, "4")
        self.assertEqual(record["input_filename"], "run.ChipLane4.CSA.txz")
        self.assertEqual(record["input_path"], str(archive))
        self.assertNotEqual(record["archive_sha256"], record["input_sha256"])
        self.assertEqual(json.loads((self.stage / "input_bundles.json").read_text())["archives"], [record])

    def test_bad_scopes(self):
        for name in ("no_lane", "ChipLane0", "ChipLane2_2", "ChipLane1_5", "ChipLane3.ChipLane2"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                extract._scope(dict(input_filename=name))
        with self.assertRaisesRegex(ValueError, "conflicting"):
            extract._scope(dict(input_filename="a.ChipLane1.txz", embedded_member="b.ChipLane2.txz"))

    def test_scratch_never_reuses_material_or_writes_in_bank(self):
        archive = self.root / "run.ChipLane2.txz"
        archive.write_bytes(payload())
        self.stage.mkdir()
        (self.stage / "stale.joblib").touch()
        for work in (self.stage, self.bank / "case"):
            with self.subTest(work=work), self.assertRaisesRegex(ValueError, "empty scratch"):
                extract.prepare_csa(archive, work)
        self.assertFalse((self.bank / "case").exists())

    def test_view_identity_and_donor_exclusion_required(self):
        archive = self.root / "run.ChipLane1.zip"
        archive.write_bytes(payload())
        oid = "obs_abc123"

        def prepare(bank, stage):
            case, = json.loads((stage / "input_bundles.json").read_text())["archives"]
            project = stage / oid / "project"
            project.mkdir(parents=True)
            config = project.parent / "case_config.json"
            config.write_text("{}")
            case.update(observation_id=oid, project=str(project), config=str(config), chip_lane="1")
            (stage / "cases.json").write_text(json.dumps([case]))

        with patch.object(extract.manual, "prepare_cases", side_effect=prepare), \
                patch.object(extract.references, "combined_source") as verify:
            verify.return_value = self.bank, {oid}
            with self.assertRaisesRegex(ValueError, "verification"):
                extract.prepare_csa(archive, self.stage)
            verify.return_value = self.bank, {"obs_123"}
            result = extract.prepare_csa(archive, self.root / "fresh")
            verify.assert_called_with(result.project, oid, verify_view_files=True)
            self.assertEqual(result.archive, archive)
            self.assertEqual(result.observation_id, oid)
