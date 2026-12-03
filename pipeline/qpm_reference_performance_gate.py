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

VERSION = "qpm-reference-performance-veto-1.1.0-independent-coverage"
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
    is_low = flags.isin(["true", "1"])
    selected = veto.loc[is_low].set_index("physical_run_id")
    # A certified combined bank may explicitly withhold sources for missing peer
    # coverage. This is a donor restriction, never evidence of low performance.
    stricter = "exclude_from_waveform_reference" in veto
    if stricter:
        if set(veto.physical_run_id) != set(qualification.physical_run_id.dropna().astype(str)):
            # Isolated new-target views legitimately add a target not in the
            # frozen audit. Unknown IDs cannot donate and must not score as low.
            metadata["donor_audit_does_not_cover_all_project_runs"] = True
        excluded = veto.exclude_from_waveform_reference.str.strip().str.lower()
        if not excluded.isin(["true", "false", "1", "0"]).all():
            raise ValueError("Waveform donor audit contains an unresolved exclusion flag")
        excluded = excluded.isin(["true", "1"])
        if (is_low & ~excluded).any():
            raise ValueError("Known low-performance run cannot donate waveforms")
        withheld = veto.loc[excluded & ~is_low].set_index("physical_run_id")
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
    if stricter:
        ids = result.physical_run_id.astype(str)
        uncertain = ids.isin(withheld.index) | ~ids.isin(veto.physical_run_id)
        barcode = pd.Series(False, index=result.index)
        labels = {"previously_published_barcode_flag", "peer_coverage_unresolved"}
        if labels.intersection(veto.columns):
            if not labels.issubset(veto.columns):
                raise ValueError("Incomplete historical donor reason flags")
            reason_flags = {}
            for name in sorted(labels):
                values = veto[name].str.strip().str.lower()
                if not values.isin(["true", "false", "1", "0"]).all():
                    raise ValueError("Invalid historical donor reason flag")
                reason_flags[name] = values.isin(["true", "1"])
            bar = reason_flags["previously_published_barcode_flag"]
            missing = reason_flags["peer_coverage_unresolved"]
            if not excluded.eq(is_low | bar | missing).all():
                raise ValueError("Historical donor exclusion contradicts its reasons")
            barcode = ids.isin(veto.loc[bar, "physical_run_id"])
            uncertain = ids.isin(veto.loc[missing, "physical_run_id"]) | ~ids.isin(veto.physical_run_id)
            result["previously_published_barcode_flag"] = barcode
            result.loc[barcode, "reference_eligible"] = False
            result.loc[barcode & previously_eligible & ~mask, "qualification_status"] = "excluded_by_published_barcode_flag"
            for index in result.index[barcode]:
                result.at[index, "qualification_reasons"] = ";".join(dict.fromkeys(filter(None, [
                    *str(result.at[index, "qualification_reasons"] or "").split(";"), "previously_published_barcode_flag"])))
            metadata["published_barcode_flag_physical_runs"] = int(result.loc[barcode, "physical_run_id"].nunique())
        result.loc[uncertain, "reference_eligible"] = False
        result.loc[uncertain & previously_eligible & ~mask & ~barcode, "qualification_status"] = "excluded_by_donor_coverage"
        result["donor_peer_coverage_withheld"] = uncertain
        for index in result.index[uncertain]:
            reason = "waveform_peer_coverage_unresolved"
            result.at[index, "qualification_reasons"] = ";".join(dict.fromkeys(filter(None, [
                *str(result.at[index, "qualification_reasons"] or "").split(";"), reason])))
        metadata["coverage_withheld_physical_runs"] = int(result.loc[uncertain, "physical_run_id"].nunique())
    return result, {**metadata, "status": "applied", "applied": True,
        "csv_sha256": digest, "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        "audited_low_performance_physical_runs": len(selected),
        "matching_low_performance_physical_runs": int(result.loc[mask, "physical_run_id"].nunique()),
        "newly_excluded_reference_physical_runs": int(result.loc[mask & previously_eligible, "physical_run_id"].nunique()),
        "newly_excluded_reference_observations": int((mask & previously_eligible).sum()),
        "source_audit_manifest": str(manifest_path.resolve()),
        "source_audit_status": manifest["status"],
        "limitation": "Recorded low-performance flags veto references; missing peer evidence does not certify health."}
