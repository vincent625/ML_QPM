"""Exclude independently recorded low-performance runs from QPM references.

This is a read-only veto over current read/balance qualification. It does not
change target outcomes, barcode labels, or the separate outcome-peer algorithm.
The source audit is frozen before waveform discovery to avoid circular grouping.
"""
from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path

import pandas as pd

VERSION = "qpm-reference-performance-veto-1.0.0"
FILENAME = "known_low_performance_runs.csv"
MANIFEST = "known_low_performance_runs_manifest.json"


def apply_performance_gate(qualification, project, configured_path=None):
    path = Path(configured_path) if configured_path else Path(project) / FILENAME
    metadata = dict(version=VERSION, applied=False, targets_reclassified=False,
                    outcome_peer_algorithm_changed=False, source=str(path.resolve()))
    if not path.is_file():
        if configured_path:
            raise ValueError("Configured low-performance reference audit is missing")
        return qualification.copy(deep=True), {**metadata, "status": "no_recorded_performance_audit",
            "limitation": "Only the chip/lane read and barcode-balance gate is available."}
    manifest_path = path.with_name(MANIFEST)
    manifest = json.loads(manifest_path.read_text())
    payload = path.read_bytes()
    digest = hashlib.sha256(payload).hexdigest()
    if manifest.get("status") != "passed" or manifest.get("csv_sha256") != digest:
        raise ValueError("Low-performance reference audit is unvalidated or changed")
    veto = pd.read_csv(io.BytesIO(payload), dtype=str, keep_default_na=False)
    if not {"physical_run_id", "low_performance"} <= set(veto):
        raise ValueError("Low-performance audit lacks physical-run identity or flag")
    if veto.physical_run_id.str.strip().eq("").any() or veto.physical_run_id.duplicated().any():
        raise ValueError("Low-performance audit requires unique nonmissing physical runs")
    flags = veto.low_performance.str.lower().str.strip()
    if not flags.isin(["true", "false", "1", "0"]).all():
        raise ValueError("Low-performance audit contains an unresolved flag")
    selected = veto.loc[flags.isin(["true", "1"])].set_index("physical_run_id")
    result = qualification.copy(deep=True)
    mask = result.physical_run_id.astype(str).isin(selected.index)
    previously_eligible = result.reference_eligible.eq(True)
    result["recorded_low_performance_run"] = mask
    reasons = selected.get("reasons", pd.Series("recorded_low_performance", index=selected.index))
    result["recorded_low_performance_reasons"] = result.physical_run_id.astype(str).map(reasons).fillna("")
    result.loc[mask, "reference_eligible"] = False
    result.loc[mask & previously_eligible, "qualification_status"] = "excluded_by_recorded_low_performance"
    for index in result.index[mask]:
        old = str(result.loc[index, "qualification_reasons"] or "")
        result.loc[index, "qualification_reasons"] = ";".join(dict.fromkeys(filter(None,
            [*old.split(";"), "recorded_low_performance_physical_run"])))
    return result, {**metadata, "status": "applied", "applied": True,
        "csv_sha256": digest, "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        "audited_low_performance_physical_runs": len(selected),
        "matching_low_performance_physical_runs": int(result.loc[mask, "physical_run_id"].nunique()),
        "newly_excluded_reference_physical_runs": int(result.loc[mask & previously_eligible, "physical_run_id"].nunique()),
        "newly_excluded_reference_observations": int((mask & previously_eligible).sum()),
        "source_audit_manifest": str(manifest_path.resolve()),
        "source_audit_status": manifest["status"],
        "limitation": "Recorded low-performance flags veto references; missing peer evidence does not certify health."}
