"""Portable, private SeqClue QPM bank: frozen reference core + inference files.

Use `python -m seqclue_pipeline.qpm_bank --source CORE --output NEW_BANK`.
Building is offline; scoring never follows the study path recorded at training.
The core is copied verbatim to preserve its provenance and replay contract.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import shutil
import tempfile

import qpm_reference_bank as reference


# Independent release pin: do not trust a hash supplied by the bank containing
# the serialized estimators. Updating a release requires reviewing the new pin.
CORE_SHA256 = "3bc0ad1c4e615114e3e8bdd4923ada733849d6b3c18a074590d4c52b2f69c78a"
COMPACT_SHA256 = "5386d8827b8be8d5913e482b67184ded6a364cf098daeedd99356c47fe771fd3"
CORE_ID = "20261201_fleet_combined"
MODEL_DIR = "volume_ml_models"
REGISTRY = "qpm_nominal_volume_model.json"
TABLES = ("training_run_membership.parquet", "inference_context_scope.parquet",
          "model_performance.csv")


def _regular(root, name):
    path = root / name
    if not path.is_relative_to(root) or path.resolve() != path or not path.is_file():
        raise ValueError(f"Missing or indirect QPM asset: {name}")
    return path


def _sealed_json(root, name, digest):
    path = _regular(root, name)
    if reference.file_sha256(path) != digest:
        raise ValueError(f"QPM release checksum mismatch: {name}")
    return json.loads(path.read_bytes())


def roster_digest(digest):
    """Only this independently pinned projection shares the full bank's CSA roster."""
    return CORE_SHA256 if digest == COMPACT_SHA256 else digest


def _core(path, digest=None):
    digest = CORE_SHA256 if digest is None else digest
    if digest not in (CORE_SHA256, COMPACT_SHA256):
        raise ValueError("Unverified QPM release checksum")
    doc = _sealed_json(path, reference.MANIFEST, digest)
    if digest == COMPACT_SHA256 and (doc.get("compact_source_sha256") != CORE_SHA256
            or doc.get("compact_revision") != "seqclue-qpm-compact-v1"):
        raise ValueError("Incorrect compact bank lineage")
    if (doc["validation_status"] != "passed" or doc["bank_id"] != CORE_ID
            or path.name != CORE_ID):
        raise ValueError("Unverified source QPM bank")
    return doc


def _models(core, doc, study=None):
    """Obtain the exact allowlist for scoped inference, without loading pickle."""
    artifacts = doc["artifacts"]
    registry = _sealed_json(core, REGISTRY, artifacts[REGISTRY]["sha256"])
    receipt = "combined_bank_receipt.json"
    audit = _sealed_json(core, receipt, artifacts[receipt]["sha256"])
    models = audit["nominal_models"]
    if (audit["status"] != "passed" or models["registry_sha256"] != artifacts[REGISTRY]["sha256"]
            or registry["actual_volume_prediction_validated"] is not False):
        raise ValueError("Unverified nominal-volume registry")
    if study is None:  # Only the offline builder follows the trusted training location.
        study = Path(registry["study_path"]).resolve(strict=True)
    log_sha = registry["analysis_run_log_sha256"]
    seal_sha = registry["artifact_validation_sha256"]
    log = _sealed_json(study, "analysis_run_log.json", log_sha)
    seal = _sealed_json(study, "artifact_validation.json", seal_sha)
    files = {r["path"]: r["sha256"] for r in log["models"]}
    if (seal["status"] != "passed" or log["format_version"] != "all-operations-nominal-v1"
            or seal["artifact_sha256"]["analysis_run_log.json"] != log_sha
            or len(files) != len(log["models"]) or len(files) != models["models_verified"]
            or files != models["model_payloads_sha256"]
            or not all(re.fullmatch(r"tasks/qpm_[0-9a-f]+/nominal_volume_model\.joblib", n)
                       for n in files)):
        raise ValueError("Nominal-volume model inventory differs from validation receipt")
    files.update({name: seal["artifact_sha256"][name] for name in TABLES})
    files.update({"analysis_run_log.json": log_sha, "artifact_validation.json": seal_sha})
    return study, files


def _inventory(root):
    """Reconstruct the release inventory from pinned evidence, not its own manifest."""
    core = root / "core" / CORE_ID
    digest = reference.file_sha256(_regular(core, reference.MANIFEST))
    doc = _core(core, digest)
    _, files = _models(core, doc, root / MODEL_DIR)
    expected = {str(Path("core") / CORE_ID / name): r["sha256"]
                for name, r in doc["artifacts"].items()}
    expected[str(Path("core") / CORE_ID / reference.MANIFEST)] = digest
    expected.update({str(Path(MODEL_DIR) / name): sha for name, sha in files.items()})
    for name, sha in expected.items():
        if reference.file_sha256(_regular(root, name)) != sha:
            raise ValueError(f"QPM asset checksum mismatch: {name}")
    for path in root.rglob("*"):
        if path.is_symlink() or (not path.is_dir() and path != root / "manifest.json"
                                 and str(path.relative_to(root)) not in expected):
            raise ValueError(f"Unexpected QPM asset: {path.name}")
    version = "seqclue-qpm-bank-v2" if digest == COMPACT_SHA256 else "seqclue-qpm-bank-v1"
    return dict(format=version, core_id=CORE_ID, core_sha256=digest,
                eligible_waveforms=doc["eligible_waveforms"],
                waveform_reference_runs=doc["eligible_reference_physical_runs"],
                qualification_sha256=doc["artifacts"]["waveform_reference_qualification.csv"]["sha256"],
                nominal_models=sum(n.endswith(".joblib") for n in files),
                label_basis="nominal_command_not_measured_delivery", sha256=expected)


def validate(dest: Path) -> Path:
    """Verify all bank files and return the immutable core, without activating it."""
    root = Path(dest).resolve(strict=True)
    doc = json.loads(_regular(root, "manifest.json").read_bytes())
    if doc != _inventory(root):
        raise ValueError("QPM bank inventory does not match the release")
    return root / "core" / CORE_ID


def build(source: Path, dest: Path) -> Path:
    """Assemble and validate a new bank before making the directory visible."""
    source = Path(source).resolve(strict=True)
    dest = Path(dest).absolute()
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(dest)
    if dest.resolve().is_relative_to(source):
        raise ValueError("Build outside the original bank")
    doc = _core(source)
    study, models = _models(source, doc)
    if dest.resolve().is_relative_to(study):
        raise ValueError("Build outside the model study")
    dest.parent.mkdir(mode=0o700, exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(prefix=".seqclue-qpm-", dir=dest.parent) as scratch:
        stage = Path(scratch).resolve() / "bank"
        stage.mkdir(mode=0o700)
        for src, out, names in (
                (source, stage / "core" / CORE_ID, [*doc["artifacts"], reference.MANIFEST]),
                (study, stage / MODEL_DIR, models)):
            for name in names:
                path = out / name
                path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
                shutil.copyfile(_regular(src, name), path)
                path.chmod(0o400)
        manifest = stage / "manifest.json"
        manifest.write_text(json.dumps(_inventory(stage), indent=2, sort_keys=True) + "\n")
        manifest.chmod(0o400)
        if dest.exists() or dest.is_symlink():
            raise FileExistsError(dest)
        stage.rename(dest)
    return dest.resolve() / "core" / CORE_ID


def activate(dest: Path) -> Path:
    """Process-local only: no changes to the legacy active_reference_bank.json."""
    core = validate(dest)
    digest = reference.file_sha256(core / reference.MANIFEST)
    _core(core, digest)
    reference._packaged.set((core, digest, core.parents[1] / MODEL_DIR))
    return core


def bind_config(config: dict) -> dict:
    """Resolve the launch-time exclusion file to the bank's identical sealed copy."""
    active = reference._packaged.get()
    if active is None:
        return config
    core = active[0]
    name = "reference_low_performance_exclusions"
    original = json.loads((core / "qpm_dropout_plugin_config.json").read_bytes())[name]
    bound = str(core / "known_low_performance_runs.csv")
    if config.get(name) not in (original, bound):
        raise ValueError("Unexpected reference exclusion table")
    return {**config, name: bound}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="If omitted, validate the existing output")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(build(args.source, args.output) if args.source else validate(args.output))
