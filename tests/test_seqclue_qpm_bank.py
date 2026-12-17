"""Portable bank tests; tiny inert files stand in for proprietary model assets."""
import json
from pathlib import Path
import tempfile
from unittest import TestCase
from unittest.mock import patch

import qpm_reference_bank as ref
from seqclue_pipeline import qpm_bank as bank


def write(path, doc):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc))
    return ref.file_sha256(path)


class PortableQPMTests(TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.addCleanup(ref._packaged.reset, ref._packaged.set(None))
        self.root = Path(tmp.name).resolve()
        self.source = self.root / bank.CORE_ID
        self.dest = self.root / "QPM_Bank"
        self.study = self.root / "study"
        self.model = "tasks/qpm_abc123/nominal_volume_model.joblib"
        model_sha = write(self.study / self.model, "inert model")
        table_sha = {name: write(self.study / name, "inert table") for name in bank.TABLES}
        log_sha = write(self.study / "analysis_run_log.json",
                        dict(format_version="all-operations-nominal-v1",
                             models=[dict(path=self.model, sha256=model_sha)]))
        seal_sha = write(self.study / "artifact_validation.json", dict(status="passed",
                         artifact_sha256={**table_sha, "analysis_run_log.json": log_sha}))
        self.registry = dict(analysis_run_log_sha256=log_sha, artifact_validation_sha256=seal_sha,
                             actual_volume_prediction_validated=False, study_path=str(self.study))
        registry_sha = write(self.source / bank.REGISTRY, self.registry)
        write(self.source / "combined_bank_receipt.json", dict(status="passed",
              nominal_models=dict(models_verified=1, registry_sha256=registry_sha,
                                  model_payloads_sha256={self.model: model_sha})))
        write(self.source / "waveform_reference_qualification.csv", "frozen good runs")
        write(self.source / "cache.json", dict(input_signatures={"donor": ["abc", 2, 1]}))
        self.config = dict(reference_low_performance_exclusions="/old/known_low_performance_runs.csv")
        write(self.source / "qpm_dropout_plugin_config.json", self.config)
        write(self.source / "known_low_performance_runs.csv", "frozen exclusions")
        artifacts = {p.name: dict(sha256=ref.file_sha256(p), size_bytes=p.stat().st_size)
                     for p in self.source.iterdir()}
        pin = write(self.source / ref.MANIFEST, dict(validation_status="passed", bank_id=bank.CORE_ID,
                    eligible_waveforms=3, eligible_reference_physical_runs=1, artifacts=artifacts))
        change = patch.object(bank, "CORE_SHA256", pin)
        change.start()
        self.addCleanup(change.stop)

    def test_relocatable_with_original_study_unavailable(self):
        write(self.study / "training_dataset.parquet", "never package")
        bank.build(self.source, self.dest)
        self.study.rename(self.root / "removed-study")
        self.source.rename(self.root / "removed-source")
        moved = self.dest.rename(self.root / "relocated")
        core = bank.activate(moved)
        self.assertEqual(ref.resolve_reference_bank(ref.DEPLOYMENT), core)
        self.assertEqual(ref.combined_source(core, "example"), (core, None))
        models = ref.nominal_study(core / bank.REGISTRY, self.registry)
        self.assertTrue((models / self.model).is_file())
        self.assertFalse((models / "training_dataset.parquet").exists())
        self.assertEqual(bank.bind_config(self.config)["reference_low_performance_exclusions"],
                         str(core / "known_low_performance_runs.csv"))
        with self.assertRaises(ValueError):
            bank.bind_config(dict(reference_low_performance_exclusions="other"))

    def test_donor_archive_not_required_but_target_is_checked(self):
        bank.build(self.source, self.dest)
        core = bank.activate(self.dest)
        donor = dict(archive_id="donor", sha256="abc", local_path="absent")
        self.assertEqual(ref.archive_signatures(core, [donor], "cache.json")[0],
                         {"donor": ["abc", 2, 1]})
        view = self.root / "isolated"
        write(view / "reference_bank_origin.json", dict(path=str(core),
              manifest_sha256=bank.CORE_SHA256, isolated_target_archive_sha256="def"))
        target = dict(archive_id="target", sha256="def", local_path=view / "target")
        with self.assertRaises(FileNotFoundError):
            ref.archive_signatures(view, [donor, target], "cache.json")
        target["local_path"].write_bytes(b"input")
        result, sealed, _ = ref.archive_signatures(view, [donor, target], "cache.json")
        self.assertEqual(sealed, {"donor"})
        self.assertEqual(result["target"][:2], ["def", 5])
        with self.assertRaises(ValueError):
            ref.archive_signatures(view, [{**donor, "sha256": "changed"}], "cache.json")
        with self.assertRaises(ValueError):
            ref.nominal_study(core / bank.REGISTRY, {**self.registry, "study_path": "other"})

    def test_corrupt_model_prevents_publication_or_activation(self):
        bank.build(self.source, self.dest)
        with self.assertRaises(FileExistsError):
            bank.build(self.source, self.dest)
        model = self.dest / bank.MODEL_DIR / self.model
        model.chmod(0o600)
        model.write_text("wrong")
        with self.assertRaisesRegex(ValueError, "checksum mismatch"):
            bank.activate(self.dest)
        self.assertIsNone(ref._packaged.get())
        (self.study / self.model).write_text("wrong")
        with self.assertRaisesRegex(ValueError, "checksum mismatch"):
            bank.build(self.source, self.root / "second")
        self.assertFalse((self.root / "second").exists())

    def test_core_must_match_independent_release_pin(self):
        (self.source / ref.MANIFEST).write_text("{}")
        with self.assertRaisesRegex(ValueError, "checksum mismatch"):
            bank.build(self.source, self.dest)

    def test_preparation_receives_target_audit_only_in_scratch(self):
        from concurrent.futures import ThreadPoolExecutor
        import zipfile
        import pandas as pd
        import qpm_trace_quality as quality

        def stage(path, ids):
            path.mkdir(exist_ok=True)
            rows = []
            for aid in ids:
                raw = path / f"{aid}.zip"
                with zipfile.ZipFile(raw, "w") as z:
                    z.writestr("CSA/debug", b"in PIP.Aspirate id=2 vol=10\n"
                               b"PipSndV1 id:2,pipCmd:GAid0010ai00100\n"
                               b"pipette response, id = 2, ret = GAid0010er00\n")
                rows.append(dict(archive_id=aid, sha256=ref.file_sha256(raw), local_path=str(raw)))
            pd.DataFrame(rows).to_csv(path / "csa_transfer_manifest.csv", index=False)
            pd.DataFrame({"archive_id": ids}).to_parquet(path / "qpm_operation_waveforms.parquet")

        # Run the same parser with synthetic files; keep workers in-process.
        self.source = self.root / "quality-core"
        scratch = self.root / "isolated"
        stage(self.source, ["prior"])
        stage(scratch, ["prior", "target"])
        name = "qpm_trace_quality_manifest.json"
        with patch.object(quality, "ProcessPoolExecutor", lambda **kw: ThreadPoolExecutor(1)):
            _, first = quality.ensure_trace_quality_cache(self.source)
            for filename in (name, "qpm_trace_quality.parquet"):
                path = scratch / filename
                path.write_bytes((self.source / filename).read_bytes())
                path.chmod(0o400)
            signature = first["input_signatures"]["prior"]
            original = ref.file_sha256(self.source / name)
            expected = ref.file_sha256(scratch / "target.zip")
            (scratch / "prior.zip").rename(self.root / "prior-offline.zip")
            def sealed(*args):
                st = (scratch / "target.zip").stat()
                return ({"prior": signature, "target": [expected, st.st_size, st.st_mtime_ns]},
                        {"prior"}, self.source)
            with patch.object(ref, "archive_signatures", sealed):
                quality.ensure_trace_quality_cache(scratch)
            self.assertEqual(ref.file_sha256(self.source / name), original)
            audit = json.loads((scratch / name).read_bytes())
            self.assertEqual(set(audit["input_signatures"]), {"target", "prior"})
            self.assertTrue(all(r["status"] == "parsed" for r in audit["archives"]))
            table = pd.read_parquet(scratch / "qpm_trace_quality.parquet")
            self.assertEqual(set(table.archive_id), {"prior", "target"})
