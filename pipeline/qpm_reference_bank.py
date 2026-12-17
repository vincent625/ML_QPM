"""Explicit, validated routing to a versioned local QPM reference bank."""
from __future__ import annotations

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from contextvars import ContextVar
from pathlib import Path

VERSION = "qpm-reference-bank-routing-1.0.0"
POINTER = "active_reference_bank.json"
MANIFEST = "reference_bank_manifest.json"
DEPLOYMENT = Path(__file__).resolve().parent
# Set only by seqclue_pipeline.qpm_bank.activate after verification of the
# complete release. The context is inherited by fleet workers forked here.
_packaged = ContextVar("seqclue_qpm_bank", default=None)
# Fixed inputs of a prepared manual view; mutable runtime cache sidecars are
# deliberately excluded. The source bank is separately pinned by the active pointer.
VIEW_INPUTS = ("csa_ml_dataset.parquet", "qpm_operation_waveforms.parquet", "csa_transfer_manifest.csv",
               "qpm_failure_examples/dna_rna_barcode_counts.csv", "qpm_failure_examples/dna_rna_balance_by_run.csv",
               "qpm_physical_operation_context.parquet", "qpm_waveform_reference_policy.json",
               "reference_qualification_policy.json", "outcome_reference_policy.json")


def file_sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def resolve_reference_bank(project):
    """No pointer means an explicit project/snapshot remains unchanged.

    An invalid pointer fails closed: never silently fall back to an older bank.
    Isolated manual-case projects have no pointer and never add other targets.
    """
    project = Path(project).resolve()
    pointer = project / POINTER
    active = _packaged.get()
    if active and project == DEPLOYMENT:
        bank, expected, _ = active
    else:
        if not pointer.exists():
            return project
        chosen = json.loads(pointer.read_text())
        bank = Path(chosen["bank_path"])
        expected = chosen.get("manifest_sha256")
    if not bank.is_absolute() or not bank.is_dir():
        raise ValueError("Active QPM reference bank is missing or not an absolute local directory")
    manifest = bank / MANIFEST
    if not manifest.is_file() or file_sha256(manifest) != expected:
        raise ValueError("Active QPM reference-bank manifest does not match validated activation")
    info = json.loads(manifest.read_text())
    if info.get("validation_status") != "passed":
        raise ValueError("QPM reference bank has not passed validation")
    for filename, record in info.get("artifacts", {}).items():
        path = bank / filename
        if not path.is_file() or path.stat().st_size != record["size_bytes"]:
            raise ValueError(f"Validated QPM reference-bank artifact changed or missing: {filename}")
    return bank.resolve()


def nominal_study(registry, selected):
    """Packaged inference cannot follow an old training-directory pointer."""
    active = _packaged.get()
    if not active:
        return Path(selected["study_path"])
    core, expected, models = active
    manifest = core / MANIFEST
    if file_sha256(manifest) != expected:
        raise ValueError("QPM release identity changed")
    pinned = json.loads(manifest.read_bytes())["artifacts"]["qpm_nominal_volume_model.json"]["sha256"]
    data = registry.read_bytes()
    if hashlib.sha256(data).hexdigest() != pinned or json.loads(data) != selected:
        raise ValueError("Unverified nominal-volume registry")
    return models


def archive_signatures(project, records, manifest_name):
    """Return source signatures, immutable donor IDs and their packaged core.

    Standalone historical evidence comes from sealed numeric tables. Only the
    independently verified input may be read locally. Preserve live file-stat
    invalidation for ordinary unpackaged analysis and legacy cache generation.
    """
    def local(record):
        info = Path(record["local_path"]).stat()
        return record["archive_id"], [record["sha256"], info.st_size, info.st_mtime_ns]

    active = _packaged.get()
    if not active:
        with ThreadPoolExecutor(max_workers=16) as readers:
            return dict(readers.map(local, records)), frozenset(), None
    core, expected, _ = active
    target = None
    if project.resolve() != core:
        origin = json.loads((project / "reference_bank_origin.json").read_bytes())
        if origin["manifest_sha256"] != expected or origin["path"] != str(core):
            raise ValueError("Wrong QPM donor source")
        target = origin["isolated_target_archive_sha256"]
    source = core / MANIFEST
    if file_sha256(source) != expected:
        raise ValueError("QPM release identity changed")
    sidecar = core / manifest_name
    if file_sha256(sidecar) != json.loads(source.read_bytes())["artifacts"][manifest_name]["sha256"]:
        raise ValueError("QPM archive signature manifest changed")
    historical = json.loads(sidecar.read_bytes())["input_signatures"]
    signatures, sealed = {}, set()
    for rec in records:
        aid = rec["archive_id"]
        if target and rec["sha256"] == target:
            signatures[aid] = local(rec)[1]
            continue
        signature = historical.get(aid)
        if not signature or signature[0] != rec["sha256"]:
            raise ValueError("QPM donor differs from the sealed archive roster")
        sealed.add(aid)
        signatures[aid] = signature
    return signatures, sealed, core


def reference_bank_info(project):
    path = Path(project) / MANIFEST
    if not path.is_file():
        origin = Path(project) / "reference_bank_origin.json"
        if origin.is_file():
            return {**json.loads(origin.read_text()), "status": "isolated_target_view", "project_path": str(project)}
        return {"status": "explicit_project_snapshot", "path": str(project)}
    info = json.loads(path.read_text())
    return {"status": info.get("validation_status"), "path": str(project),
            "bank_id": info.get("bank_id"), "manifest_sha256": file_sha256(path),
            "observations": info.get("observations"), "physical_runs": info.get("physical_runs"),
            "instruments": info.get("instruments"), "eligible_waveforms": info.get("eligible_waveforms")}


def combined_project(project):
    """This chooses which verification to run; a marker alone never authorizes scoring."""
    project = Path(project)
    origin = project / "reference_bank_origin.json"
    cfg = project / "qpm_dropout_plugin_config.json"
    return ((project / "combined_bank_receipt.json").is_file() or
            (origin.is_file() and cfg.is_file() and json.loads(cfg.read_text()).get("combined_fleet_release") is True))


def combined_source(project, observation_id, *, verify_view_files=False):
    """A direct candidate or one isolated CSA view of the independently activated bank.

    Never follow the bank path in an isolated project's self-reported metadata.
    For a view, return its retained donor scope IDs as well as its certified source.
    """
    project = Path(project).resolve()
    origin = project / "reference_bank_origin.json"
    isolated = origin.is_file() and not (project / MANIFEST).is_file()
    source = resolve_reference_bank(DEPLOYMENT) if isolated else project
    manifest_path = source / MANIFEST
    if not manifest_path.is_file():
        raise ValueError("Combined-fleet scoring requires a validated source bank")
    manifest = json.loads(manifest_path.read_text())
    receipt = source / "combined_bank_receipt.json"
    if (manifest.get("validation_status") != "passed" or manifest.get("bank_id") != source.name
            or not receipt.is_file() or file_sha256(receipt) != manifest.get("artifacts", {}).get(receipt.name, {}).get("sha256")
            or json.loads(receipt.read_text()).get("status") != "passed"):
        raise ValueError("Combined-fleet bank receipt is not sealed by its validated manifest")
    if not isolated:
        return source, None
    record = json.loads(origin.read_text())
    if ((_packaged.get() is None and not (DEPLOYMENT / POINTER).is_file()) or record.get("path") != str(source)
            or record.get("bank_id") != source.name or record.get("manifest_sha256") != file_sha256(manifest_path)
            or record.get("isolated_target_observation_id") != observation_id
            or record.get("other_manual_targets_excluded") is not True
            or record.get("target_physical_run_removed_from_bank") is not True):
        raise ValueError("Isolated target does not match the activated combined bank and target identity")
    if verify_view_files:
        if record.get("view_input_sha256") != {n: file_sha256(project / n) for n in VIEW_INPUTS}:
            raise ValueError("Prepared manual-view inputs have changed")
        for n in ("qpm_waveform_reference_policy.json", "reference_qualification_policy.json", "outcome_reference_policy.json"):
            if record["view_input_sha256"][n] != manifest["artifacts"].get(n, {}).get("sha256"):
                raise ValueError("Manual-view reference policy differs from the activated bank")
    import pandas as pd
    keys = ["observation_id", "archive_id", "archive_sha256", "physical_run_id"]
    name = "csa_ml_dataset.parquet"
    if file_sha256(source / name) != manifest["artifacts"].get(name, {}).get("sha256"):
        raise ValueError("Activated reference roster has changed")
    columns = [*keys, "instrument_id", "run_start_time"]
    bank = pd.read_parquet(source / name, columns=columns)
    view = pd.read_parquet(project / name, columns=columns)
    target = view[view.observation_id.eq(observation_id)]
    donors = view[~view.observation_id.eq(observation_id)]
    if (view[keys].isna().any().any() or view.observation_id.duplicated().any() or len(target) != 1
            or record.get("isolated_target_archive_sha256") != target.iloc[0].archive_sha256
            or target.iloc[0].physical_run_id in set(donors.physical_run_id)):
        raise ValueError("Invalid isolated target identity or sibling in donor scope")
    if verify_view_files:
        tf = pd.read_csv(project / "csa_transfer_manifest.csv", usecols=["archive_id", "sha256", "local_path"], dtype=str)
        entry = tf[tf.archive_id.eq(target.iloc[0].archive_id)].drop_duplicates()
        if (len(entry) != 1 or entry.iloc[0].sha256 != target.iloc[0].archive_sha256
                or not Path(entry.iloc[0].local_path).is_absolute()
                or file_sha256(entry.iloc[0].local_path) != target.iloc[0].archive_sha256):
            raise ValueError("Manual target archive no longer matches its verified source digest")
    # All siblings of any retained physical run must be intact and match the
    # bank's archive SHA. A view may omit entire runs (including other inputs).
    retained = bank[bank.physical_run_id.isin(donors.physical_run_id)]
    if set(donors[keys].itertuples(index=False, name=None)) != set(retained[keys].itertuples(index=False, name=None)):
        raise ValueError("Isolated donor scope identities differ from the sealed reference roster")
    stamp = pd.to_datetime(target.iloc[0].run_start_time, utc=True, errors="coerce")
    timestamps = pd.to_datetime(retained.run_start_time, utc=True, errors="coerce", format="mixed")
    if (retained.archive_sha256.eq(target.iloc[0].archive_sha256).any() or
            (pd.notna(stamp) and (retained.instrument_id.eq(target.iloc[0].instrument_id) & timestamps.eq(stamp)).any())):
        raise ValueError("A renamed target archive or acquisition is present among manual-view donors")
    return source, frozenset(donors.observation_id)
