#!/usr/bin/env python3
"""Prior outcome-peer support for frozen barcode groups, never QPM-derived labels.

This is a separate outcome comparison, not a historical waveform reference.
Unknown allocations may be compared only under the same explicitly documented
equal-allocation assumption. Such support never confirms unintended dropout.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from outcome_reference import SOURCES, normalize, panel_signature
from qpm_reference_qualification import classify_barcode_outcomes, build_reference_qualification

VERSION = "barcode-outcome-history-1.0.0"
_CACHE = {}
AUDIT_COLUMNS = ["target_observation_id", "material_type", "observation_id", "physical_run_id",
                 "instrument_id", "run_start_time", "same_instrument", "metadata_matches",
                 "mismatched_fields", "time_eligible", "reference_eligible", "eligible_peer", "selected"]


def _planned_noncontrol(frame):
    keep = frame.is_control.eq(False).fillna(False)
    if "is_planned" in frame:
        keep &= frame.is_planned.eq(True).fillna(False)
    return keep


def _allocation(rows):
    """Return documented fractions; never infer an allocation from observed reads."""
    for field in ["barcode_comparison_group", "assay_type", "assay_name", "panel_name", "protocol_id"]:
        if field in rows and rows[field].dropna().nunique() > 1:
            return pd.Series(np.nan, index=rows.index), None, "unresolved_multiple_comparison_strata"
    candidates = ["expected_read_share", "expected_allocation_fraction", "expected_read_fraction", "expected_fraction"]
    basis = rows.get("allocation_basis", pd.Series("equal_assumed", index=rows.index)).astype(str)
    column = next((name for name in candidates if name in rows), None)
    fractions = pd.to_numeric(rows[column], errors="coerce") if column else pd.Series(np.nan, index=rows.index)
    validated = basis.str.contains("validated|verified", case=False, regex=True).all() and not basis.str.contains("unverified|not_verified", case=False, regex=True).any()
    if validated and np.isfinite(fractions).all() and fractions.gt(0).all() and np.isfinite(fractions.sum()):
        fractions = fractions / fractions.sum()
        signature = "validated:" + ",".join(f"{v:.9g}" for v in sorted(fractions))
        return fractions, signature, "validated_expected_allocation"
    if validated:
        return fractions * np.nan, None, "unresolved_invalid_validated_allocation"
    if basis.str.contains("invalid|partial|conflict|unresolved|unverified", case=False, regex=True).any():
        return fractions * np.nan, None, "unresolved_allocation"
    fractions = pd.Series(1.0 / len(rows), index=rows.index) if len(rows) else fractions
    return fractions, f"equal_assumed:n={len(rows)}", "equal_allocation_assumed_not_verified"


def prepare_history_table(core, classified, qualification):
    """Build one per-material outcome per scope; physical runs vote only once later."""
    table = core.copy()
    for name, source in SOURCES.items():
        table[name] = table[source].map(normalize) if source in table else None
    table["panel_signature"] = table.apply(panel_signature, axis=1)
    q = qualification.set_index("observation_id")
    table["reference_eligible"] = table.observation_id.map(q.reference_eligible).eq(True)
    table["evaluated_lane_count"] = table.observation_id.map(q.evaluated_lane_count).map(normalize)
    stats = []
    for observation, scope in classified.groupby("observation_id", sort=False):
        samples = scope[_planned_noncontrol(scope)]
        counts = {m: int(samples.material_type.eq(m.upper()).sum()) for m in ["dna", "rna"]}
        for material, rows in samples[samples.material_type.isin(["DNA", "RNA"])].groupby("material_type", sort=False):
            fractions, signature, basis = _allocation(rows)
            equivalent = pd.to_numeric(rows.read_count, errors="coerce") / fractions
            stats.append(dict(observation_id=observation, material_type=material,
                allocation_signature=signature, history_allocation_basis=basis,
                dna_barcode_count=str(counts["dna"]), rna_barcode_count=str(counts["rna"]),
                expected_allocation_normalized_reads=float(equivalent.median()) if equivalent.notna().all() else np.nan))
    if not stats:
        return pd.DataFrame()
    return pd.DataFrame(stats).merge(table, on="observation_id", how="left", validate="many_to_one")


def annotate_history_table(classified, table, minimum_physical_runs=8):
    """Annotate without changing grouping/outcome/path labels; strictly earlier peers."""
    if isinstance(minimum_physical_runs, bool) or int(minimum_physical_runs) < 3:
        raise ValueError("History support requires at least three independent physical runs")
    result = classified.copy()
    result["history_confirmation_status"] = "not_applicable"
    result["history_reference_tier"] = "none"
    result["history_reference_physical_runs"] = 0
    result["history_same_instrument_available_runs"] = 0
    result["history_other_instrument_available_runs"] = 0
    result["history_unresolved_reason"] = ""
    result["history_reference_q05"] = np.nan
    result["history_reference_median"] = np.nan
    result["history_reference_q95"] = np.nan
    result["history_normalized_target_reads"] = np.nan
    result["history_ratio_to_reference_median"] = np.nan
    result["history_allocation_assumption"] = ""
    audits = []
    fields = [*SOURCES, "panel_signature", "dna_barcode_count", "rna_barcode_count",
              "evaluated_lane_count", "allocation_signature"]
    for (observation, material), group in result[_planned_noncontrol(result) &
            result.material_type.isin(["DNA", "RNA"])].groupby(["observation_id", "material_type"], sort=False):
        idx = group.index
        target_rows = table[table.observation_id.eq(observation) & table.material_type.eq(material)] if len(table) else table
        if len(target_rows) != 1:
            result.loc[idx, "history_confirmation_status"] = "missing_required_metadata"
            result.loc[idx, "history_unresolved_reason"] = "target_context_unavailable"
            continue
        target = target_rows.iloc[0]
        fractions, _, allocation_basis = _allocation(group)
        result.loc[idx, "history_allocation_assumption"] = allocation_basis
        target_time = pd.to_datetime(target.get("run_start_time"), utc=True, errors="coerce")
        missing = [field for field in fields if normalize(target.get(field)) is None]
        missing += [field for field in ["physical_run_id", "instrument_id"] if normalize(target.get(field)) is None]
        if pd.isna(target_time):
            missing.append("run_start_time")
        candidates = table[table.material_type.eq(material) & ~table.physical_run_id.eq(target.physical_run_id)].copy()
        mismatch = pd.Series("", index=candidates.index, dtype=object)
        for field in fields:
            if field not in candidates or field in missing:
                mismatch += field + ":missing_target_or_column;"
            else:
                match = candidates[field].map(normalize).eq(normalize(target[field]))
                mismatch.loc[~match] += field + ";"
        times = pd.to_datetime(candidates.run_start_time, utc=True, errors="coerce")
        time_ok = times.notna() & times.lt(target_time)
        same = candidates.instrument_id.eq(target.instrument_id)
        eligible = mismatch.eq("") & time_ok & candidates.reference_eligible.eq(True)
        eligible &= np.isfinite(pd.to_numeric(candidates.expected_allocation_normalized_reads, errors="coerce"))
        for identity in ["physical_run_id", "instrument_id"]:
            eligible &= candidates[identity].map(normalize).notna()
        same_runs = candidates.loc[eligible & same].physical_run_id.nunique()
        other_runs = candidates.loc[eligible & ~same].physical_run_id.nunique()
        result.loc[idx, "history_same_instrument_available_runs"] = same_runs
        result.loc[idx, "history_other_instrument_available_runs"] = other_runs
        selected = pd.Series(False, index=candidates.index)
        tier = "none"
        if not missing:
            if same_runs >= minimum_physical_runs:
                selected = eligible & same
                tier = "same_instrument"
            elif other_runs >= minimum_physical_runs:
                selected = eligible & ~same
                tier = "other_instruments"
        # Every rejected candidate receives an auditable reason, but no sample
        # names or raw filesystem paths are copied into this table.
        audit = candidates[["observation_id", "physical_run_id", "instrument_id", "run_start_time"]].copy()
        audit["target_observation_id"], audit["material_type"] = observation, material
        audit["same_instrument"], audit["metadata_matches"] = same, mismatch.eq("")
        audit["mismatched_fields"], audit["time_eligible"] = mismatch, time_ok
        audit["reference_eligible"], audit["eligible_peer"], audit["selected"] = candidates.reference_eligible, eligible, selected
        audits.append(audit[AUDIT_COLUMNS])
        if not selected.any():
            result.loc[idx, "history_confirmation_status"] = "missing_required_metadata" if missing else "insufficient_peers"
            result.loc[idx, "history_unresolved_reason"] = ";".join(missing) if missing else "fewer_than_minimum_independent_prior_qualified_runs"
            continue
        votes = candidates.loc[selected].groupby("physical_run_id").expected_allocation_normalized_reads.median()
        q05, median, q95 = (float(votes.quantile(v)) for v in [.05, .50, .95])
        normalized = pd.to_numeric(group.read_count, errors="coerce") / fractions
        result.loc[idx, "history_reference_tier"] = tier
        result.loc[idx, "history_reference_physical_runs"] = len(votes)
        result.loc[idx, "history_reference_q05"] = q05
        result.loc[idx, "history_reference_median"] = median
        result.loc[idx, "history_reference_q95"] = q95
        result.loc[idx, "history_normalized_target_reads"] = normalized
        result.loc[idx, "history_ratio_to_reference_median"] = normalized / median if median > 0 else np.nan
        result.loc[idx, "history_confirmation_status"] = "within_prior_peer_range"
        result.loc[idx[normalized.lt(q05)], "history_confirmation_status"] = "below_prior_peer_range"
        low = group.get("grouping_label", pd.Series("", index=idx)).eq("low_yield_candidate")
        result.loc[idx[normalized.lt(q05) & low], "history_confirmation_status"] = "supported_relative_low_yield"
        result.loc[idx[normalized.gt(q95)], "history_confirmation_status"] = "above_prior_peer_range"
        result.loc[idx[normalized.isna()], "history_confirmation_status"] = "target_outcome_missing"
    audit_frame = pd.concat(audits, ignore_index=True) if audits else pd.DataFrame(columns=AUDIT_COLUMNS)
    # Keep the classifier's original placeholder field synchronized; report
    # consumers may use either spelling from the initial development API.
    result["historical_confirmation_status"] = result["history_confirmation_status"]
    metadata = dict(version=VERSION, minimum_physical_runs=int(minimum_physical_runs), time_policy="prior_only",
        reference_hierarchy=["same_instrument", "other_instruments"], matching_fields=fields,
        physical_run_vote="median_of_compatible_retained_scopes", target_and_siblings_excluded=True,
        labels_frozen_before_history=True, qpm_not_used=True, confirmed_unintended_dropout=False,
        statuses=result.history_confirmation_status.value_counts().to_dict(),
        limitations=["Equal allocation, when unrecorded, remains an explicit unverified assumption.",
        "Empirical 5th–95th percentiles are not acceptance limits or confidence intervals.",
        "Loading concentration, input quality and unintended-loss ground truth are unverified.",
        "Recorded archive run times are not independently verified instrument availability times."])
    return result, audit_frame, metadata


def annotate_outcome_history(project, classified, config=None):
    """Plugin entry point; read-only cached per-bank context, target may be isolated."""
    project = Path(project)
    config = config or {}
    from qpm_grouping_runtime import qualification_overrides
    policy = dict(config.get("reference_qualification_overrides", {}))
    policy.update(qualification_overrides(config))
    policy["barcode_grouping_method"] = config.get("barcode_grouping_method", policy.get("barcode_grouping_method", "allocation_gap"))
    core_path = project / "csa_ml_dataset.parquet"
    bars_path = project / "qpm_failure_examples/dna_rna_barcode_counts.csv"
    signature = (str(project.resolve()), core_path.stat().st_mtime_ns, bars_path.stat().st_mtime_ns,
                 json.dumps(policy, sort_keys=True), bool(config.get("combined_fleet_release")))
    if signature not in _CACHE:
        core = pd.read_parquet(core_path)
        raw_bars = pd.read_csv(bars_path)
        bars = classify_barcode_outcomes(raw_bars, config)
        from qpm_reference_qualification import load_policy
        allowed = set(load_policy())
        qualification_policy = load_policy(project, {key: value for key, value in policy.items() if key in allowed})
        qualification = build_reference_qualification(core, raw_bars, qualification_policy)
        if config.get("combined_fleet_release"):
            from qpm_reference_performance_gate import apply_performance_gate
            qualification, _ = apply_performance_gate(qualification,project,config.get("reference_low_performance_exclusions"))
        _CACHE[signature] = prepare_history_table(core, bars, qualification)
    table = _CACHE[signature]
    result = annotate_history_table(classified, table, int(config.get("minimum_outcome_reference_physical_runs", 8)))
    result[2]["code_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    return result
