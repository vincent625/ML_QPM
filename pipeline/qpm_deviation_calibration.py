"""Shared component scales fitted only to compatible prior good physical runs."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from qpm_weighted_deviation import COMPONENTS, DEFAULT_WEIGHTS, SCALE_FLOORS, VERSION as SCORE_VERSION, raw_components
from qpm_elapsed_comparison import physical_run_elapsed, valid_elapsed_rows, BASIS as ELAPSED_BASIS

VERSION = "qpm-component-calibration-1.1.0-prior-good-command-elapsed-loo"
FAMILY_COLUMNS = ["family_id", "target_operations", "calibration_physical_runs", "calibration_instruments",
    "calibration_timing_physical_runs", "target_operations_with_verified_elapsed",
    "target_operations_with_elapsed_comparison", "status", "scales_json", "calibration_json"]
MEMBER_COLUMNS = ["family_id", "reference_physical_run_id", "reference_instrument_id",
    "reference_run_start_time", "reference_operation_count", "weight_per_physical_run",
    "reference_command_elapsed_s", "reference_command_elapsed_operations",
    "reference_command_elapsed_included", "reference_command_elapsed_resolution_s"]


def leave_one_out_medians(matrix):
    """Exact coordinate-wise leave-one-run-out medians in O(n log n)."""
    matrix = np.asarray(matrix, dtype=float)
    n = len(matrix)
    if n < 2:
        raise ValueError("At least two physical runs are needed for leave-one-out medians")
    ordered = np.sort(matrix, axis=0)
    m = n // 2
    if n % 2 == 0:
        return np.where(matrix <= ordered[m-1], ordered[m], ordered[m-1])
    return np.where(matrix < ordered[m], (ordered[m] + ordered[m+1]) / 2,
        np.where(matrix > ordered[m], (ordered[m-1] + ordered[m]) / 2,
                 (ordered[m-1] + ordered[m+1]) / 2))


def fit_family_calibration(matrix, *, family_id, runs=None, instruments=None,
                           elapsed_s=None, elapsed_runs=None, elapsed_instruments=None, elapsed_resolution_s=None):
    matrix = np.asarray(matrix, dtype=float)
    n = len(matrix)
    scales, empirical, counts = dict(SCALE_FLOORS), [], {k: 0 for k in COMPONENTS}
    if n >= 3:
        raw = [raw_components(t, r)[0] for t, r in zip(matrix, leave_one_out_medians(matrix))]
        for key in COMPONENTS:
            values = [row[key] for row in raw if row[key] is not None and np.isfinite(row[key])]
            counts[key] = len(values)
            if len(values) >= 3:
                scales[key] = max(SCALE_FLOORS[key], float(np.quantile(values, .90)))
                empirical.append(key)
    elapsed = np.asarray([] if elapsed_s is None else elapsed_s, dtype=float)
    if elapsed.ndim != 1 or not (np.isfinite(elapsed) & (elapsed > 0)).all() or len(elapsed) > n:
        raise ValueError("Calibration elapsed values must be verified positive per-run intervals from the waveform family")
    if elapsed_runs is not None and len(elapsed_runs) != len(elapsed):
        raise ValueError("Calibration elapsed run IDs and values differ")
    if runs is not None and elapsed_runs is not None and not set(elapsed_runs).issubset(set(runs)):
        raise ValueError("Elapsed calibration runs must belong to the compatible waveform family")
    counts["timing"] = len(elapsed)
    resolutions = np.asarray([] if elapsed_resolution_s is None else elapsed_resolution_s, dtype=float)
    if resolutions.ndim != 1 or (len(resolutions) and len(resolutions) != len(elapsed)):
        raise ValueError("Calibration timestamp resolutions must align with per-run elapsed intervals")
    known_resolutions = resolutions[np.isfinite(resolutions) & (resolutions > 0)]
    worst_resolution = float(known_resolutions.max()) if len(known_resolutions) else None
    reference_elapsed_median = float(np.median(elapsed)) if len(elapsed) else None
    timing_resolution_floor = (max(SCALE_FLOORS["timing"], float(np.log2(1 + worst_resolution/reference_elapsed_median)))
        if worst_resolution is not None and reference_elapsed_median is not None else SCALE_FLOORS["timing"])
    scales["timing"] = timing_resolution_floor
    if len(elapsed) >= 3:
        reference_elapsed = leave_one_out_medians(elapsed[:, None])[:, 0]
        differences = np.abs(np.log2(elapsed / reference_elapsed))
        scales["timing"] = max(timing_resolution_floor, float(np.quantile(differences, .90)))
        empirical.append("timing")
    return dict(version=VERSION, score_version=SCORE_VERSION, family_id=family_id,
        status="prior_good_run_component_scaling" if empirical else "engineering_scales_sparse_history",
        weights=DEFAULT_WEIGHTS, weights_validated=False, scales=scales,
        empirical_components=empirical, component_training_run_counts=counts,
        calibration_physical_runs=n, calibration_instruments=len(set(instruments or [])),
        calibration_physical_run_ids=sorted(set(runs or [])),
        scale_estimator="p90_leave_one_physical_run_out_component_difference_with_fixed_engineering_and_reference_quantization_floors",
        timing_scale_status=("prior_good_run_elapsed_loo_p90" if "timing" in empirical else
            "reference_precision_floor_sparse_verified_elapsed" if len(elapsed) and worst_resolution is not None else
            "engineering_floor_sparse_verified_elapsed" if len(elapsed) else "engineering_only_no_verified_command_elapsed"),
        calibration_timing_physical_runs=len(elapsed), calibration_timing_physical_run_ids=sorted(set(elapsed_runs or [])),
        calibration_timing_instruments=len(set(elapsed_instruments or [])), timing_basis=ELAPSED_BASIS,
        timing_reference_timestamp_resolution_s=worst_resolution,
        timing_reference_median_elapsed_s=reference_elapsed_median,
        timing_resolution_scale_floor=timing_resolution_floor,
        timing_scale_floor_definition="max(0.10,log2(1+worst_valid_reference_resolution/median_reference_elapsed)); reference_only",
        calibration_is_failure_probability=False, shared_across_all_three_views=True,
        instrument_specific_correction=False)


def attach_component_calibration(profiles, target_id, policy, weights=None):
    from qpm_waveform_reference import PHYSICAL_KEYS, PROFILE_COLUMNS, prepare_reference_pool
    from qpm_weighted_deviation import calibration_settings
    weights = calibration_settings({"weights": weights or DEFAULT_WEIGHTS})["weights"]
    frame, metadata = profiles
    frame = frame.copy()
    if "chip_fluidic_context" not in frame:
        frame["chip_fluidic_context"] = "not_chip_contact"
        model = frame.get("container_model", pd.Series("", index=frame.index)).fillna("")
        location = frame.get("location", pd.Series("", index=frame.index)).fillna("")
        coupler = model.str.contains("chipCoupler", case=False) | location.str.contains("chip_coupler", case=False)
        if policy.get("chip_context_for_coupler", True):
            chips = frame.get("chip_type", pd.Series(None, index=frame.index, dtype=object)).fillna("missing_chip_context")
            frame.loc[coupler, "chip_fluidic_context"] = chips.loc[coupler].astype(str)
    target = frame.loc[frame.observation_id.eq(target_id)]
    keys = [key for key in PHYSICAL_KEYS if key != "instrument_id"]
    rows, memberships = [], []
    manifest = dict(version=VERSION, score_version=SCORE_VERSION, target_observation_id=target_id,
        time_policy="prior_only", target_outcomes_used_for_scale_fitting=False,
        target_waveforms_used_for_scale_fitting=False, same_scales_and_weights_all_views=True,
        target_elapsed_used_for_scale_fitting=False,
        timing_available=False, timing_used=False, weights=weights, engineering_floors=SCALE_FLOORS,
        source_availability_verified=False,
        warning="Recorded prior dates are an availability proxy. Scales and weights are exploratory, not validated failure thresholds. Relative command elapsed time is matching reply minus command sent; it is not exclusively liquid movement.")
    if target.empty:
        manifest.update(status="no_target_waveforms", reason="no_compatible_target_operations", families=0,
            target_operations=0, target_operations_with_verified_elapsed=0, target_operations_with_elapsed_comparison=0)
        return (frame, {**metadata, "deviation_calibration": manifest}), pd.DataFrame(columns=FAMILY_COLUMNS + keys), pd.DataFrame(columns=MEMBER_COLUMNS), manifest
    prior_policy = {**policy, "time_policy": "prior_only"}
    pool = prepare_reference_pool(frame, target.iloc[0], prior_policy)
    lookup = pool.groupby(keys, dropna=False, sort=False).indices
    frame["waveform_component_calibration_json"] = pd.Series(None, index=frame.index, dtype=object)
    for key, indices in target.groupby(keys, dropna=False, sort=False).groups.items():
        family = hashlib.sha256(json.dumps(list(key), default=str, sort_keys=True).encode()).hexdigest()[:20]
        candidates = pool.iloc[lookup.get(key, np.array([], dtype=int))]
        sample = target.loc[indices].iloc[0]
        if sample.get("command_context_status") != "command_verified" or sample.get("chip_fluidic_context") == "missing_chip_context":
            candidates = pool.iloc[:0]
        grouped = candidates.groupby(["physical_run_id", "observation_id"], sort=False)[PROFILE_COLUMNS].median()
        per_run = grouped.groupby(level="physical_run_id", sort=False).median()
        per_run_elapsed, timed_candidates = physical_run_elapsed(candidates)
        if len(timed_candidates) and "command_elapsed_timestamp_resolution_s" in timed_candidates:
            resolution = pd.to_numeric(timed_candidates.command_elapsed_timestamp_resolution_s, errors="coerce")
            timed_resolution = resolution.groupby(timed_candidates.physical_run_id.to_numpy(), sort=False).max()
        else:
            timed_resolution = pd.Series(dtype=float)
        instrument_ids = candidates.instrument_id.dropna().unique().tolist()
        settings = fit_family_calibration(per_run.to_numpy(float), family_id=family,
            runs=per_run.index.tolist(), instruments=instrument_ids,
            elapsed_s=per_run_elapsed.to_numpy(float), elapsed_runs=per_run_elapsed.index.tolist(),
            elapsed_instruments=timed_candidates.instrument_id.dropna().unique().tolist(),
            elapsed_resolution_s=timed_resolution.reindex(per_run_elapsed.index).to_numpy(float))
        settings.update(weights=weights, target_recorded_run_start=str(target.iloc[0].run_start_time),
            reference_time_basis=prior_policy.get("prior_time_basis"),
            latest_calibration_run_start=str(candidates.run_start_time.max()) if len(candidates) else None)
        encoded = json.dumps(settings, sort_keys=True, allow_nan=False)
        frame.loc[indices, "waveform_component_calibration_json"] = encoded
        rows.append(dict(family_id=family, target_operations=len(indices), **dict(zip(keys,key)),
            calibration_physical_runs=len(per_run), calibration_instruments=len(instrument_ids),
            calibration_timing_physical_runs=len(per_run_elapsed),
            target_operations_with_verified_elapsed=len(valid_elapsed_rows(target.loc[indices])),
            target_operations_with_elapsed_comparison=len(valid_elapsed_rows(target.loc[indices])) if len(per_run_elapsed) else 0,
            status=settings["status"], scales_json=json.dumps(settings["scales"], sort_keys=True), calibration_json=encoded))
        timed_counts = timed_candidates.groupby("physical_run_id", sort=False).size() if len(timed_candidates) else pd.Series(dtype=int)
        for run, entries in candidates.groupby("physical_run_id", sort=False):
            memberships.append(dict(family_id=family, reference_physical_run_id=run,
                reference_instrument_id=str(entries.instrument_id.iloc[0]),
                reference_run_start_time=str(entries.run_start_time.iloc[0]),
                reference_operation_count=len(entries), weight_per_physical_run=1,
                reference_command_elapsed_s=float(per_run_elapsed[run]) if run in per_run_elapsed else None,
                reference_command_elapsed_operations=int(timed_counts.get(run, 0)),
                reference_command_elapsed_included=run in per_run_elapsed,
                reference_command_elapsed_resolution_s=(float(timed_resolution[run])
                    if run in timed_resolution and np.isfinite(timed_resolution[run]) else None)))
    manifest.update(status="completed", families=len(rows), target_operations=len(target),
        empirically_scaled_families=sum(row["status"]=="prior_good_run_component_scaling" for row in rows),
        engineering_fallback_families=sum(row["status"]!="prior_good_run_component_scaling" for row in rows),
        calibration_reference_physical_runs=len({r["reference_physical_run_id"] for r in memberships}),
        calibration_timing_reference_physical_runs=len({r["reference_physical_run_id"] for r in memberships if r["reference_command_elapsed_included"]}),
        families_with_timing_references=sum(row["calibration_timing_physical_runs"] > 0 for row in rows),
        families_with_empirical_timing_scale=sum(row["calibration_timing_physical_runs"] >= 3 for row in rows),
        target_operations_with_verified_elapsed=sum(row["target_operations_with_verified_elapsed"] for row in rows),
        target_operations_with_elapsed_comparison=sum(row["target_operations_with_elapsed_comparison"] for row in rows),
        timing_available=any(row["target_operations_with_elapsed_comparison"] > 0 for row in rows),
        timing_used=any(row["target_operations_with_elapsed_comparison"] > 0 for row in rows),
        timing_basis=ELAPSED_BASIS)
    return (frame, {**metadata, "deviation_calibration": manifest}), pd.DataFrame(rows), pd.DataFrame(memberships), manifest


def write_calibration_audit(output, families, members, manifest):
    output = Path(output)
    if families.empty:
        families = families.reindex(columns=list(dict.fromkeys([*FAMILY_COLUMNS, *families.columns])))
    if members.empty:
        members = members.reindex(columns=list(dict.fromkeys([*MEMBER_COLUMNS, *members.columns])))
    families.to_csv(output / "qpm_component_calibration.csv", index=False)
    members.to_csv(output / "qpm_component_calibration_members.csv", index=False)
    (output / "qpm_component_calibration_manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False))
