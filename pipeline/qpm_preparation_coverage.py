"""Count recorded, library-stage command quality exclusions without scoring waveforms.

Counts refer to the run log in the retained CSA, not to a particular barcode or
physical lane. Each recorded aspirate/dispense counts once, including commands
with no retrievable waveform. Er72 on a command or retry is a quality warning,
not evidence of unsuccessful delivery. Unknown associations are not passes.
"""
import json
from pathlib import Path
import re

import pandas as pd
import pyarrow.parquet as pq

from qpm_extra_diagnostics import BANK, PIN
from qpm_reference_bank import MANIFEST, combined_source, file_sha256

CORE = "csa_ml_dataset.parquet"
WAVES = "qpm_operation_waveforms.parquet"
QUALITY = "qpm_trace_quality.parquet"
AUDIT = "qpm_trace_quality_manifest.json"
ROSTER = "reference_observations.csv"
MODE = "planned_run.object_run_type"
IDENTITY = ["observation_id", "physical_run_id", "archive_id"]
KEY = ["archive_id", "operation_index", "pipette"]
COLUMNS = IDENTITY + ["archive_sha256", MODE]
STAGE = "library_preparation_started"
ERRORS = (LookupError, OSError, ValueError, TypeError, RuntimeError, AttributeError, OverflowError)


def _verify(project, names):
    if file_sha256(BANK / MANIFEST) != PIN:
        raise ValueError("Preparation roster not verified")
    seal = json.loads((BANK / MANIFEST).read_bytes())
    if seal["validation_status"] != "passed" or seal["bank_id"] != BANK.name:
        raise ValueError("Unexpected preparation bank")
    for name in names:
        if project != BANK or file_sha256(project / name) != seal["artifacts"][name]["sha256"]:
            raise ValueError("Unverified preparation input")
    return seal


def _aggregate(core, waves, quality, audit):
    """Require one scope and one quality association per operation."""
    if (core[IDENTITY].isna().any().any() or core.observation_id.duplicated().any()
            or core.archive_id.duplicated().any() or core.archive_sha256.duplicated().any()):
        raise ValueError("Ambiguous scope identity")
    if waves.empty:
        return {}
    if (waves[KEY].isna().any().any() or waves.duplicated(KEY).any()
            or quality.duplicated(KEY).any() or quality[KEY].isna().any().any()):
        raise ValueError("Ambiguous operation association")
    scope = core.loc[core[MODE].eq("sampleToReport")]
    eligible = waves.merge(scope, on=IDENTITY, how="inner", validate="m:1")
    if len(eligible) != len(waves):
        raise ValueError("Stage and planned workflow mismatch")
    docs = {r["archive_id"]: r for r in audit["archives"]}
    if len(docs) != len(audit["archives"]):
        raise ValueError("Duplicate quality audit")
    sizes = quality.groupby("archive_id", sort=False).size()
    excluded = (quality.qpm_has_er72.eq(True) & quality.qpm_waveform_eligible.eq(False)
                & quality.qpm_trace_quality_status.eq("excluded_er72")).fillna(False)
    checked = (quality.qpm_has_er72.eq(False) & quality.qpm_waveform_eligible.eq(True)
               & quality.qpm_trace_quality_status.eq("checked_no_er72")).fillna(False)
    quality = quality[KEY].assign(excluded=excluded, unresolved=~(checked | excluded))
    totals = quality.groupby("archive_id", sort=False).excluded.sum()
    joined = eligible.merge(quality, on=KEY, how="left", validate="1:1")
    # Absent or contradictory status never enters the 'checked' count.
    joined["unresolved"] = joined.unresolved.ne(False) | joined.unresolved.isna()
    joined["excluded"] = joined.excluded.eq(True)
    counts = joined.groupby("archive_id", sort=False).agg(
        operations=("operation_index", "size"), excluded=("excluded","sum"),
        unresolved=("unresolved","sum")).to_dict("index")
    result = {}
    for oid, _, aid, sha, _ in scope[COLUMNS].itertuples(index=False,name=None):
        if aid not in counts:
            continue
        doc = docs.get(aid)
        signature = audit["input_signatures"].get(aid)
        if (not isinstance(sha, str) or not re.fullmatch("[0-9a-f]{64}",sha)
                or not doc or doc.get("status") != "parsed" or doc.get("sha256") != sha
                or not signature or signature[0] != sha
                or doc.get("operations") != sizes.get(aid)
                or doc.get("er72_operations") != totals.get(aid)):
            continue
        result[oid] = dict(archive_sha256=sha, **{k:int(v) for k,v in counts[aid].items()})
    return result


def _read(project, core):
    ids = core.loc[core[MODE].eq("sampleToReport"), "archive_id"].tolist()
    if not ids:
        return {}
    waves = pq.read_table(project / WAVES, columns=IDENTITY + KEY[1:],
        filters=[("workflow_stage","=",STAGE), ("operation","in",["aspirate","dispense"]),
                 ("archive_id","in",ids)], use_threads=False).to_pandas()
    if waves.empty:
        return {}
    quality = pq.read_table(project / QUALITY,
        columns=KEY + ["qpm_has_er72","qpm_waveform_eligible","qpm_trace_quality_status"],
        filters=[("archive_id","in",waves.archive_id.unique().tolist())], use_threads=False).to_pandas()
    return _aggregate(core,waves,quality,json.loads((project / AUDIT).read_bytes()))


def _bank_core():
    _verify(BANK, (CORE, ROSTER, WAVES, QUALITY, AUDIT))
    core = pq.read_table(BANK / CORE,columns=COLUMNS,use_threads=False).to_pandas()
    roster = pd.read_csv(BANK / ROSTER,usecols=COLUMNS,dtype=str)
    if len(core) != len(roster) or len(core.merge(roster,on=COLUMNS,validate="1:1")) != len(core):
        raise ValueError("Roster and core disagree")
    return core


def fleet():
    """Verified December preparation coverage by observation, omitting unavailable scopes."""
    try:
        return _read(BANK, _bank_core())
    except ERRORS:
        return {}


def target(project, meta, sha):
    """Read a sealed scope or its isolated view; never build or repair a cache.

    Manual quality files are runtime sidecars; check their source hash, parser
    signature and per-archive totals rather than treating them as sealed donors.
    """
    try:
        project = Path(project).resolve()
        oid = meta["observation_id"]
        if meta.get("run_mode","sampleToReport") != "sampleToReport":
            return None
        if project == BANK:
            core = _bank_core()
        else:
            source, allowed = combined_source(project, oid, verify_view_files=True)
            if source != BANK or allowed is None:
                return None
            _verify(BANK,(AUDIT,))
            original = json.loads((BANK / AUDIT).read_bytes())
            local = json.loads((project / AUDIT).read_bytes())
            if any(original[k] != local[k] for k in ("version","parser_sha256")):
                return None
            core = pq.read_table(project / CORE,columns=COLUMNS,use_threads=False).to_pandas()
        scope = core.loc[core.observation_id.eq(oid)]
        if len(scope) != 1:
            return None
        row = scope.iloc[0]
        if (row[MODE] != "sampleToReport" or row.physical_run_id != meta["physical_run_id"]
                or row.archive_sha256 != sha or row.archive_id != meta.get("archive_id",row.archive_id)
                or core.archive_id.eq(row.archive_id).sum() != 1 or core.archive_sha256.eq(sha).sum() != 1):
            return None
        return _read(project,scope).get(oid)
    except ERRORS:
        return None
