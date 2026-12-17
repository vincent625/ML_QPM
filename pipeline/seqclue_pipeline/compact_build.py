"""Derive a private, inference-only QPM bank from the sealed 0.37 release.

Run offline with --source OLD_RELEASE --output NEW_RELEASE. Neither the
source nor an existing destination is modified. A new core pin must be
reviewed independently before a different set of bytes is accepted.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import tempfile

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from qpm_reference_bank import MANIFEST, file_sha256
from qpm_trace_quality import eligible_waveforms
from qpm_waveform_reference import PHYSICAL_KEYS
from . import qpm_bank
from .csa_bank import CSABank

SOURCE_CORE = qpm_bank.CORE_SHA256
REVISION = "seqclue-qpm-compact-v1"
KEYS = ["archive_id", "operation_index", "pipette"]
WAVE, CONTEXT, QUALITY, TIME = ("qpm_operation_waveforms", "qpm_physical_operation_context",
                                "qpm_trace_quality", "qpm_command_elapsed")
TABLES = (WAVE, CONTEXT, QUALITY, TIME)


def _require(ok, msg):
    if not ok:
        raise ValueError(msg)


def _save(path, value):
    with path.open("x", encoding="utf8") as handle:
        json.dump(value, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")


def _eligible(tables, source):
    """Match the original command and waveform checks, retaining repeats."""
    def frame(name, extra):
        return tables[name].select(KEYS + extra).to_pandas()

    wave = frame(WAVE, ["observation_id", "physical_run_id", "instrument_id", "operation_id", "operation",
                        "programmed_volume_ul", "qpm_available", "qpm_profile", "loc", "pressure_unit"])
    wave = wave[wave.qpm_available.fillna(False) & wave.programmed_volume_ul.gt(0)
                & wave.qpm_profile.str.len().eq(32)]
    audit = frame(QUALITY, ["qpm_has_er72", "qpm_trace_quality_status", "qpm_waveform_eligible",
                            "qpm_exclusion_reason"])
    wave = eligible_waveforms(wave.merge(audit, on=KEYS, validate="1:1"))
    wave = wave[wave.qpm_profile.map(lambda x: np.isfinite(x).all())]
    settings = frame(CONTEXT, [k for k in PHYSICAL_KEYS if k.endswith("_fingerprint")]
                     + ["command_operation", "command_volume_ul", "command_context_status", "container_model"])
    wave = wave.merge(settings, on=KEYS, validate="1:1")
    wave = wave[wave.command_context_status.eq("command_verified") & wave.operation.eq(wave.command_operation)
                & np.isclose(wave.programmed_volume_ul, wave.command_volume_ul)].copy()
    wave["programmed_volume_ul"] = wave.programmed_volume_ul.round(3)
    chips = pd.read_parquet(source / "csa_ml_dataset.parquet",
                            columns=["observation_id", "ion_params_00.chip_info_chip_type"])
    coupler = (wave.container_model.fillna("").str.contains("chipCoupler", case=False)
               | wave["loc"].fillna("").str.contains("chip_coupler", case=False))
    chip = wave.observation_id.map(chips.set_index("observation_id").iloc[:, 0]).fillna("missing_chip_context")
    wave["chip_fluidic_context"] = np.where(coupler, chip, "not_chip_contact")
    wave = wave[wave.chip_fluidic_context.ne("missing_chip_context")]
    elapsed = frame(TIME, ["command_elapsed_s", "command_elapsed_verified", "command_elapsed_status"])
    result = wave.merge(elapsed, on=KEYS, validate="1:1")
    result["timed"] = (result.command_elapsed_verified.eq(True)
                       & result.command_elapsed_status.eq("matched_command_reply")
                       & np.isfinite(result.command_elapsed_s) & result.command_elapsed_s.gt(0))
    return result


def _verify_catalogs(source, rows):
    counts = len(rows), rows.physical_run_id.nunique(), rows.instrument_id.nunique(), int(rows.timed.sum())
    _require(counts == (157126, 372, 20, 157011), "Unexpected eligible command or timing set")
    for scope, fields in [("same", PHYSICAL_KEYS), ("all", PHYSICAL_KEYS[1:])]:
        catalog = pd.read_csv(source / f"qpm_{scope}_instrument_reference_catalog.csv",
                              dtype={k: str for k in fields if k.endswith("_fingerprint")})
        actual = rows.groupby(fields, dropna=False).agg(
            waveform_operations=("operation_id", "size"), physical_runs=("physical_run_id", "nunique"),
            instruments=("instrument_id", "nunique"), observations=("observation_id", "nunique")).reset_index()
        _require(not catalog.duplicated(fields).any(), "Duplicated signature in reference catalog")
        pd.testing.assert_frame_equal(actual[catalog.columns].sort_values(fields).reset_index(drop=True),
                                      catalog.sort_values(fields).reset_index(drop=True),
                                      check_dtype=False, check_exact=True)


def _write_selected(table, wanted, path):
    """Use a membership mask, never a sorted join: ordering affects calibration."""
    ix = pd.MultiIndex.from_frame(table.select(KEYS).to_pandas())
    _require(ix.is_unique and wanted.is_unique, "Duplicate physical operation key")
    idx = np.flatnonzero(ix.isin(wanted))
    _require(len(idx) == len(wanted), "Missing selected operation")
    subset = table.take(pa.array(idx))
    pq.write_table(subset, path, compression="zstd", compression_level=6, row_group_size=65536)
    restored = pq.read_table(path, use_threads=False)
    _require(restored.schema.equals(subset.schema, check_metadata=True), "Stored schema mismatch")
    if not restored.equals(subset):
        # Arrow considers NaN unequal to itself. Also check nullable data in pandas.
        pd.testing.assert_frame_equal(restored.to_pandas(), subset.to_pandas(), check_exact=True)


def _audit(source, core, name, rows):
    """Only retained archive signatures belong in the packaged donor cache."""
    filename = name + "_manifest.json"
    doc = json.loads((source / filename).read_bytes())
    counts = rows.groupby("archive_id").size().to_dict()
    timed = rows.groupby("archive_id").timed.sum().to_dict()
    archives = [a for a in doc["archives"] if a["archive_id"] in counts]
    _require(len(archives) == len(counts) and {a["archive_id"] for a in archives} == set(counts),
             "Source archive audit is incomplete")
    for entry in archives:
        aid = entry["archive_id"]
        entry["operations"] = int(counts[aid])
        if name == TIME:
            entry["verified_operations"] = int(timed[aid])
        elif name == QUALITY:
            entry["er72_operations"] = 0
    doc.update(archives=archives, operations=len(rows), compact_revision=REVISION,
               coverage="eligible donor operations only; incoming targets require independent extraction")
    if "input_signatures" in doc:
        doc["input_signatures"] = {aid: doc["input_signatures"][aid] for aid in counts}
    if "missing_archive_records" in doc:
        doc["missing_archive_records"] = sorted(set(doc["missing_archive_records"]) & set(counts))
        _require(not doc["missing_archive_records"], "Missing selected archive provenance")
    if name == QUALITY:
        doc["er72_operations"] = 0
    if name == TIME:
        doc.update(cache_sha256=file_sha256(core / (TIME + ".parquet")), verified_operations=int(rows.timed.sum()),
                   operation_status_counts=rows.command_elapsed_status.value_counts().to_dict())
    _save(core / filename, doc)


def _project(source, core, good):
    qualified = pd.read_csv(source / "waveform_reference_qualification.csv")
    qualified = qualified[qualified.reference_eligible.eq(True)]
    _require(set(qualified.physical_run_id) == good and len(qualified) == 395,
             "Source and CSA donor rosters differ")
    donor_ids = qualified.archive_id.unique().tolist()
    tables = {n: pq.read_table(source / (n + ".parquet"), filters=[("archive_id", "in", donor_ids)],
                              use_threads=False) for n in TABLES}
    rows = _eligible(tables, source)
    _verify_catalogs(source, rows)
    wanted = pd.MultiIndex.from_frame(rows[KEYS])
    for name, table in tables.items():
        _write_selected(table, wanted, core / (name + ".parquet"))
        if name != WAVE:
            _audit(source, core, name, rows)
    receipt = json.loads((source / "combined_bank_receipt.json").read_bytes())
    receipt.update(compact_revision=REVISION, compact_source_sha256=SOURCE_CORE,
                   source_cache=receipt["cache"],
                   cache=dict(timing_rows=len(rows), verified_command_intervals=int(rows.timed.sum()),
                              unavailable_or_unverified_command_intervals=int((~rows.timed).sum()),
                              waveform_archives=rows.archive_id.nunique(), waveform_rows=len(rows)))
    _save(core / "combined_bank_receipt.json", receipt)


def _build(source, stage):
    old_qpm, new_qpm = source / "QPM_Bank", stage / "QPM_Bank"
    old_core = qpm_bank.validate(old_qpm)
    _require(file_sha256(old_core / MANIFEST) == SOURCE_CORE, "Expected the full v0.37 release")
    old_csa = source / "CSA_Bank"
    csa = CSABank(old_csa)
    _require(csa.source_digest == SOURCE_CORE, "Unexpected CSA source")
    members = qpm_bank._inventory(old_qpm)["sha256"]
    prefix = Path("core") / old_core.name
    core = new_qpm / prefix
    core.mkdir(mode=0o700, parents=True)
    _project(old_core, core, csa.good)
    doc = json.loads((old_core / MANIFEST).read_bytes())
    doc.update(compact_source_sha256=SOURCE_CORE, compact_revision=REVISION)
    for path in core.iterdir():
        _require(path.name in doc["artifacts"], "Unrecognized new artifact")
        sha = file_sha256(path)
        doc["artifacts"][path.name] = dict(sha256=sha, size_bytes=path.stat().st_size)
    _save(core / MANIFEST, doc)
    digest = file_sha256(core / MANIFEST)
    _require(digest == qpm_bank.COMPACT_SHA256,
             "Compact release bytes differ from the reviewed build; check the pinned environment")
    for name in members:
        path = new_qpm / name
        if not path.exists():
            path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            shutil.copyfile(old_qpm / name, path)
        path.chmod(0o400)
    outer = qpm_bank._inventory(new_qpm)
    _save(new_qpm / "manifest.json", outer)
    (new_qpm / "manifest.json").chmod(0o400)
    new_csa = stage / "CSA_Bank"
    new_csa.mkdir(mode=0o700)
    for name in [*csa.manifest["artifacts"], "manifest.json"]:
        shutil.copyfile(old_csa / name, new_csa / name)
        (new_csa / name).chmod(0o400)
    _require(CSABank(new_csa).digest == csa.digest, "Changed CSA bank")
    return dict(core_sha256=digest, bank_sha256=file_sha256(new_qpm / "manifest.json"),
                bytes=sum(p.stat().st_size for p in new_qpm.rglob("*") if p.is_file()),
                operations=outer["eligible_waveforms"], runs=outer["waveform_reference_runs"])


def build(source, output):
    source = Path(source).resolve(strict=True)
    output = Path(output).absolute()
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    _require(not output.resolve().is_relative_to(source), "Build outside the source release")
    output.parent.mkdir(mode=0o700, exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(prefix=".compact-", dir=output.parent) as scratch:
        stage = Path(scratch) / "release"
        stage.mkdir(mode=0o700)
        result = _build(source, stage)
        if output.exists() or output.is_symlink():
            raise FileExistsError(output)
        stage.rename(output)
    return result


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(build(args.source, args.output), sort_keys=True))
