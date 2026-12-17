"""Offline conversion of the reviewed fleet into a numeric-only SeqClue bank.

Only this builder reads the original studies. Private replay targets are never
stored under the deployable reference directory.
"""
from __future__ import annotations

import csv
import gzip
from hashlib import sha256
import json
import os
from pathlib import Path
import tempfile

import pandas as pd

from qpm_reference_bank import file_sha256
import qpm_extra_diagnostics as source
import qpm_mechanism_peers as mechanism
import qpm_preparation_coverage as coverage
import qpm_v30_metrics as ml
from qpm_sequencing_flow import classify_flow
from . import csa_diagnostics as inputs
from .csa_bank import SCHEMA, RULES, make_record, CSABank, encoded


def _load():
    """Reject mismatched rosters, changed caches, or different good-run policies."""
    from all_csa_review_20261216.extract_fleet import tasks

    bank = source.BANK
    print("Checking qualified roster and ML study", flush=True)
    index = mechanism.build_index()
    raw = source.peer_index(expected=mechanism.EXTRA_SEAL).measurements
    records = index.rows
    ctx = ml.load_metric_context(bank=bank)
    qualified = pd.read_csv(bank / "waveform_reference_qualification.csv", dtype=str)
    eligible = qualified.reference_eligible.map(ml.truth).groupby(qualified.physical_run_id).all()
    allowed = set(eligible[eligible].index)
    print("Checking recorded flow profiles and preparation summaries", flush=True)
    items = list(tasks())
    process = inputs._cached_process(items, None)
    if not process:
        raise ValueError("Missing verified process cache. Prepare numeric process inputs first.")
    quality = coverage.fleet()
    if not quality:
        raise ValueError("Missing verified preparation quality")
    flow, traces, donors = inputs._trace_inputs()
    donors_hash = sha256(inputs._encoded(donors)).hexdigest()
    if donors_hash != "2d63b67ab159496b9c740136ea24eefb4d921ab6af670f7ce00188739f968df3":
        raise ValueError("Changed verified flow donor data")
    if not (ctx.rows.keys() == records.keys() == flow.keys() == process.keys()
            == set(qualified.observation_id) == raw.keys()):
        raise ValueError("Inconsistent numeric scope inventory")
    if index.bank != bank or len(allowed) != 375:
        raise ValueError("Unexpected release or eligibility roster")
    data = {}
    for oid in sorted(records):
        m = ctx.rows[oid]
        r = records[oid]
        f = flow[oid]
        sha = r["archive_sha256"]
        pid = r["physical_run_id"]
        if (pid != f["physical_run_id"] or sha != f["archive_sha256"]
                or sha != process[oid]["archive_sha256"]
                or (r["good"], m["good"]) != (pid in allowed, pid in allowed)
                or any(r[k] != m[k] for k in ("physical_run_id", "archive_sha256", "archive_id",
                                            "instrument_id", "chip_type", "assay_type"))):
            raise ValueError("Inconsistent CSA identity or good-run gate: " + oid)
        measured = classify_flow(f["mean"], f["active_lanes"], f["analyzed_lanes"], status=f["status"])
        if measured["severity"] in {"high", "medium", "low"} and oid not in traces:
            raise ValueError("Incomplete flow trace checks: " + oid)
        data[oid] = make_record(m, ctx.ranks, r, raw[oid],
                                process[oid], quality.get(oid), measured, traces.get(oid))
    proof = {Path(k).name: v for k, v in ctx.policy["source_sha256"].items()}
    proof.update(flow_donors=donors_hash, extra_metrics=mechanism.EXTRA_SEAL,
                 reviewed_extract=mechanism.REVIEW_SEAL, process_reader=inputs._process_signature(),
                 process_sha256=sha256(inputs._encoded(process)).hexdigest())
    quality_log = json.loads((bank / coverage.AUDIT).read_text())
    proof["quality_parser"] = quality_log["parser_sha256"]
    return ctx.ranks, allowed, data, donors, proof


def _write(folder, name, obj):
    content = encoded(obj)
    if name.endswith(".gz"):
        content = gzip.compress(content, compresslevel=6, mtime=0)
    (folder / name).write_bytes(content)
    return sha256(content).hexdigest()


def build(bank, targets):
    """One-time build. Publish into two *new* sibling-independent directories."""
    bank, targets = Path(bank).resolve(), Path(targets).resolve()
    if (bank.exists() or targets.exists() or bank.is_relative_to(targets)
            or targets.is_relative_to(bank)):
        raise ValueError("Use two new, disjoint bank and private replay directories")
    for folder in (bank, targets):
        folder.parent.mkdir(parents=True, mode=0o700, exist_ok=True)

    ranks, allowed, data, donors, proof = _load()
    references = {oid: r for oid, r in data.items() if r["physical_run_id"] in allowed}
    if set(r["physical_run_id"] for r in references.values()) != allowed:
        raise ValueError("Missing qualified runs")
    if {r["run"] for r in donors} - allowed:
        raise ValueError("Ineligible flow reference")
    with (ml.DEFAULT_STUDY / "model_performance.csv").open(newline="") as handle:
        performance = [row for row in csv.DictReader(handle)
                       if row["model"] == "elastic_net" and row["outcome"] == "total_reads"]
    if file_sha256(ml.DEFAULT_STUDY / "model_performance.csv") != proof["model_performance.csv"]:
        raise ValueError("Model validation changed during construction")

    with tempfile.TemporaryDirectory(dir=bank.parent, prefix=".csa_bank_") as stage, \
            tempfile.TemporaryDirectory(dir=targets.parent, prefix=".csa_targets_") as cases:
        a, b = Path(stage), Path(cases)
        contents = {"metric_references.json.gz": references, "flow_traces.json.gz": donors,
                    "model_summary.json": dict(ranks=ranks, performance=performance),
                    "diagnostic_rules.json": RULES}
        digests = {name: _write(a, name, v) for name, v in contents.items()}
        manifest = dict(schema=SCHEMA, source_sha256=source.PIN, inputs=proof,
                        good_runs=len(allowed), scopes=len(references), traces=len(donors),
                        instruments=len({r["instrument_id"] for r in references.values()}),
                        qualified_sha256=sha256(encoded(sorted(allowed))).hexdigest(),
                        artifacts=digests)
        digest = _write(a, "manifest.json", manifest)
        private_hash = _write(b, "targets.json.gz", data)
        _write(b, "manifest.json", dict(schema=SCHEMA, bank_sha256=digest,
                                        count=len(data), targets_sha256=private_hash))
        verified = CSABank(a, b)
        if verified.good != allowed or verified.targets.keys() != data.keys():
            raise ValueError("Incomplete build after verification")
        os.rename(b, targets)
        os.rename(a, bank)
    print(f"Verified {len(allowed)} qualified physical runs, {len(references)} scopes, "
          f"{len(donors)} flow traces and {len(data)} separate replay targets.", flush=True)
    print(f"CSA manifest SHA256: {digest}", flush=True)
