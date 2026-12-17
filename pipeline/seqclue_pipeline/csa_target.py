"""Acquire the isolated target only. All earlier comparisons use CSA_Bank numbers."""
from __future__ import annotations

import json
from pathlib import Path
import tarfile
import zipfile

import pandas as pd
import pyarrow.parquet as pq

import qpm_extra_sources as extra
import qpm_flow_trace as trace
import qpm_mechanism_sources as mechanisms
import qpm_preparation_coverage as preparation
from qpm_reference_bank import combined_source, file_sha256, MANIFEST
from qpm_reference_qualification import lane_tokens
from qpm_sequencing_flow import from_archive
from qpm_trace_quality import VERSION as QUALITY_VERSION
from qpm_v30_metrics import decode_source_metrics, _metadata

from .csa_bank import make_record
from .qpm_bank import roster_digest


def _quality(project, meta, parser):
    """Keep the legacy exclusion audit without following its hardcoded bank path."""
    if meta["run_mode"] != "sampleToReport":
        return None
    try:
        oid = meta["observation_id"]
        audit = json.loads((project / preparation.AUDIT).read_bytes())
        if audit["version"] != QUALITY_VERSION or audit["parser_sha256"] != parser:
            return None
        scope = pq.read_table(project / preparation.CORE, columns=preparation.COLUMNS,
                              filters=[("observation_id", "=", oid)], use_threads=False).to_pandas()
        if len(scope) != 1 or any(scope.iloc[0][k] != meta[k] for k in
                                  ("archive_id", "archive_sha256", "physical_run_id")):
            return None
        return preparation._read(project, scope).get(oid)
    except preparation.ERRORS:
        return None


def _trace(meta, screen, flow, path):
    if flow["severity"] not in trace.FLAGS:
        return None
    context = trace.context(meta, screen, flow["active_lanes"])
    try:
        values, source = trace.extract_live(path, meta["archive_sha256"], flow["mean"], context)
        return dict(ctx=context, values=values, source=source, reason="ok")
    except (KeyError, ValueError, TypeError, OSError, EOFError, tarfile.TarError, zipfile.BadZipFile):
        return dict(ctx=context, values=None, source="unavailable",
                    reason="reseq" if context.get("reseq") == "true" else "missing")


def extract(bank, project, oid, trigger):
    """Only trust a target already verified and isolated by the SeqClue intake."""
    source, allowed = combined_source(project, oid, verify_view_files=True)
    if roster_digest(file_sha256(source / MANIFEST)) != bank.source_digest or allowed is None or oid in allowed:
        raise ValueError("Wrong or unverified single-CSA view")
    df = _metadata(project)
    scope = df.loc[df.observation_id.eq(oid)]
    if len(scope) != 1:
        raise ValueError("Target scope must be unique")
    meta = scope.iloc[0].to_dict()
    sha = meta["archive_sha256"]
    screen = (trigger or {}).get("chip_lane_read_criterion") or {}
    if any(screen.get(k) is not None and meta[k] != screen[k] for k in
           ("observation_id", "archive_id", "physical_run_id")):
        raise ValueError("Scope/trigger identity mismatch")
    # Avoid pandas' inference from other cohort rows for mixed timestamp formats.
    meta["ts"] = pd.to_datetime(meta["run_start_time"], utc=True, errors="coerce")
    transfers = pd.read_csv(project / "csa_transfer_manifest.csv", dtype=str)
    source = transfers.loc[transfers.archive_id.eq(meta["archive_id"])].drop_duplicates()
    if len(source) != 1 or source.iloc[0].sha256 != sha:
        raise ValueError("Missing unique archive id and SHA")
    path = Path(source.iloc[0].local_path)
    if path.is_symlink() or not path.is_absolute() or file_sha256(path) != sha:
        raise ValueError("Changed manual target")

    tokens = screen.get("evaluated_lane_tokens")
    if isinstance(tokens, (list, tuple)):
        tokens = "_".join(map(str, tokens))
    lanes = lane_tokens(tokens) or lane_tokens(meta.get("chip_lane"))
    if lanes and lane_tokens(meta.get("chip_lane")) not in (None, lanes):
        raise ValueError("Workflow and CSA lanes differ")
    count = screen.get("evaluated_lane_count")
    if lanes and count and len(lanes) != float(count):
        raise ValueError("Workflow and CSA lane counts differ")
    meta = decode_source_metrics(path, meta, {r["family"] for r in bank.ranks})
    process = {}
    more = extra.extract(path, sha, lanes or ())
    measurements = mechanisms.extract(path, sha, lanes or (), process=process)
    quality = _quality(project, meta, bank.manifest["inputs"]["quality_parser"])
    flow = from_archive(path, sha, analyzed_lanes=count)
    trace_record = _trace(meta, dict(screen, evaluated_lane_tokens=tokens), flow, path)
    if file_sha256(path) != sha:
        raise ValueError("Target changed during numeric extraction")
    return make_record(meta, bank.ranks, {**measurements, **more}, more, process, quality,
                       flow, trace_record), allowed
