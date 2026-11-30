"""Pooled all-instrument prior-good-run references with amplitude retained.

Full physical settings remain matched, target/sibling runs are excluded, and
repeated operations have one physical-run vote. Pooling raw sensor counts uses
an explicitly unverified sensor-comparability assumption; it is not calibration
or delivered-volume measurement. An explicit legacy shape-only mode remains
available for reproducibility of archived analyses.
"""
from __future__ import annotations

import json
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from qpm_trace_quality import eligible_waveforms
from qpm_waveform_deviation import DEVIATION_FIELDS, DEFINITION as DEVIATION_DEFINITION, waveform_deviation
from qpm_elapsed_comparison import elapsed_comparison, MEMBER_ELAPSED_FIELDS, SOURCE_ELAPSED_FIELDS
from qpm_background_calibration import (BACKGROUND_FIELDS, fit_background, score_background,
    VERSION as BACKGROUND_VERSION, check_pooled_sensor_policy, POOLED_ASSUMPTION)

from qpm_waveform_reference import PHYSICAL_KEYS, PROFILE_COLUMNS, load_policy, prepare_reference_pool, reference_template, reference_support

VERSION = "qpm-all-instrument-reference-1.8.0-explicit-pooled-amplitude-policy"
REFERENCE_FIELDS = list(dict.fromkeys([
    "matched_reference_level", "reference_physical_runs", "reference_time_policy",
    "reference_scope", "reference_profile_unit", "reference_normalization",
    "reference_instruments", "reference_instrument_ids", "reference_shape_only",
    "reference_observed_profile", "reference_median_profile", "reference_q05_profile",
    "reference_q95_profile", "reference_precision", "qpm_shape_score", "qpm_anomaly_percentile",
    "outside_90pct_envelope_fraction", "amplitude_ratio_to_reference", "waveform_morphology",
    "reference_percentile_available", "reference_uncertainty", "reference_band_status",
    "reference_single_instrument",
    "reference_includes_same_instrument", "reference_sensor_comparability_verified",
    "reference_time_basis", "reference_archive_availability_verified",
    "waveform_component_calibration_json",
] + DEVIATION_FIELDS + SOURCE_ELAPSED_FIELDS + BACKGROUND_FIELDS))
COVERAGE_FIELDS = [
    "operation_id", "reference_status", "reason", "matched_reference_level", "reference_physical_runs",
    "same_instrument_available_runs", "cross_instrument_available_runs", "cross_instrument_available_instruments",
    "cross_instrument_attempted", "cross_instrument_status", "reference_scope",
]
MEMBER_FIELDS = [
    "target_operation_id", "target_operation_index", "reference_physical_run_id", "reference_observation_ids",
    "reference_archive_ids", "reference_instrument_id", "reference_run_start_time", "reference_operation_count",
    "reference_includes_future", "matched_reference_level", "weight_per_physical_run", "reference_profile_unit",
    "reference_time_basis", "reference_archive_availability_verified",
    *MEMBER_ELAPSED_FIELDS,
]


def normalize_shape(curve: np.ndarray) -> np.ndarray:
    """Remove baseline and gain; do not manufacture a shape for flat traces."""
    curve = np.asarray(curve, dtype=float)
    if curve.shape != (32,) or not np.isfinite(curve).all():
        raise ValueError("Shape comparison requires 32 finite waveform samples")
    amplitude = float(np.ptp(curve))
    if amplitude <= 1e-8:
        raise ValueError("Flat waveforms cannot supply a cross-instrument shape reference")
    return (curve - np.median(curve[:3])) / amplitude


def overlay_by_operation(frame: pd.DataFrame, updates: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Update historical annotations without replacing raw/internal waveforms."""
    if updates.empty or frame.empty:
        return frame.copy()
    if updates.operation_id.duplicated().any():
        raise ValueError("Ambiguous operation-level reference update")
    result = frame.copy()
    lookup = updates.set_index("operation_id")
    selected = result.operation_id.isin(lookup.index)
    for column in columns:
        if column not in lookup:
            continue
        if column not in result:
            result[column] = pd.Series([None] * len(result), index=result.index, dtype=object)
        elif result[column].dtype != object:
            result[column] = result[column].astype(object)
        result.loc[selected, column] = result.loc[selected, "operation_id"].map(lookup[column]).to_numpy()
    return result


def scan_cross_instrument_fallback(project: Path, target_id: str, operation_ids: set[str], config: dict,
                                   profiles: tuple[pd.DataFrame, dict], same_coverage: pd.DataFrame,
                                   *, independent: bool = False,
                                   ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """Scan requested operations against the configured instrument population.

    Legacy fallback skips operations with sufficient same-instrument history.
    Independent mode evaluates every requested operation regardless of internal
    replication or same-instrument coverage, keeping the populations separate.

    Active policy pools all instruments INCLUDING the target instrument's prior
    good runs. The separate same-instrument view is therefore not independent
    corroboration. Legacy mode uses other-instrument normalized shapes only.
    Even one compatible good run supplies a descriptive comparison; sparse
    populations do not receive percentile-based anomaly claims. Missing
    configuration is never bypassed.
    """
    policy = load_policy(project, {"minimum_physical_runs": config.get("minimum_reference_physical_runs", 1),
                                   **config.get("waveform_reference_policy_overrides", {})})
    minimum = int(policy["minimum_physical_runs"])
    sensor_policy = check_pooled_sensor_policy(config.get("pooled_sensor_comparability_policy", "verified_only"))
    pooled = policy["instrument_policy"] == "same_instrument_and_pooled_all_instruments"
    enabled = pooled or policy["instrument_policy"] == "same_instrument_then_cross_instrument_shape"
    reference_scope = "all_instruments_pooled" if pooled else "cross_instrument_shape"
    metadata = {"version": VERSION, "enabled": enabled,
                "reference_qualification": profiles[1].get("reference_qualification", {}),
                "scope": "all_target_operations_independent" if independent else "insufficient_replication_groups_only",
                "matching": ("all_instruments_including_target_full_physical_keys_except_instrument_id" if pooled else
                             "other_instruments_only_full_physical_keys_except_instrument_id"),
                "normalization": policy["cross_instrument_normalization"], "shape_only": not pooled,
                "policy": policy, "reference_scope": reference_scope,
                "reference_time_basis": policy["prior_time_basis"],
                "reference_archive_availability_verified": False,
                "includes_target_instrument_history": pooled,
                "reference_pools_are_independent": False if pooled else True,
                "minimum_physical_runs": minimum, "minimum_reference_instruments": policy["minimum_cross_instrument_instruments"],
                "minimum_percentile_physical_runs": policy["minimum_percentile_physical_runs"],
                "deviation_metric_definition": DEVIATION_DEFINITION,
                "legacy_shape_percentile_definition": "pointwise_MAD_scaled_RMS; not_the_weighted_composite; exploratory_not_failure_probability",
                "target_and_sibling_runs_excluded": True, "absolute_amplitude_comparable": False,
                "pooled_sensor_comparability_policy": sensor_policy, "sensor_comparability_verified": False,
                "pooled_inference_assumption": POOLED_ASSUMPTION if pooled and sensor_policy == "assume_comparable" else None,
                "amplitude_retained": pooled, "instrument_response_correction": "none",
                "calibration_validated": False, "requested_operations": len(operation_ids),
                "attempted_operations": 0, "scored_operations": 0, "warnings": []}
    if not enabled or not operation_ids:
        return (pd.DataFrame(columns=["operation_id"] + REFERENCE_FIELDS), pd.DataFrame(columns=COVERAGE_FIELDS),
                pd.DataFrame(columns=MEMBER_FIELDS), metadata)
    qpm = eligible_waveforms(profiles[0])
    # This scan must not depend on scan_references mutating a shared frame.
    # The Er72 gate intentionally copies frames before filtering.
    if "chip_fluidic_context" not in qpm:
        models = qpm.get("container_model", pd.Series("", index=qpm.index)).fillna("")
        coupler = models.str.contains("chipCoupler", case=False) | qpm.location.str.contains("chip_coupler", case=False)
        qpm["chip_fluidic_context"] = "not_chip_contact"
        if policy["chip_context_for_coupler"]:
            chips = qpm.get("chip_type", pd.Series(None, index=qpm.index, dtype=object)).fillna("missing_chip_context")
            qpm.loc[coupler, "chip_fluidic_context"] = chips.loc[coupler].astype(str)
    target = qpm[qpm.observation_id.eq(target_id) & qpm.operation_id.isin(operation_ids)]
    if target.empty:
        return (pd.DataFrame(columns=["operation_id"] + REFERENCE_FIELDS), pd.DataFrame(columns=COVERAGE_FIELDS),
                pd.DataFrame(columns=MEMBER_FIELDS), metadata)
    pool = prepare_reference_pool(qpm, target.iloc[0], policy)
    if not pooled:
        pool = pool[pool.instrument_id.ne(target.iloc[0].instrument_id)].copy()
        amplitudes = np.ptp(pool[PROFILE_COLUMNS].to_numpy(float), axis=1)
        pool = pool[np.isfinite(amplitudes) & (amplitudes > 1e-8)].copy()
    if not pooled and not pool.empty:
        matrix = pool[PROFILE_COLUMNS].to_numpy(float)
        pool[PROFILE_COLUMNS] = (matrix-np.median(matrix[:, :3], axis=1, keepdims=True))/np.ptp(matrix, axis=1, keepdims=True)
    keys = [key for key in PHYSICAL_KEYS if key != "instrument_id"]
    prefix = "physical_all_instruments" if pooled else "physical_cross_instrument"
    suffix = "" if pooled else "_shape"
    levels = [(prefix + "_step_location" + suffix, keys + ["workflow_stage", "process_step", "location"])]
    if policy["allow_cross_step_fallback"]:
        levels.append((prefix + "_cross_step" + suffix, keys))
    if policy["reference_match_policy"] == "all_compatible_physical_settings":
        levels = [(prefix + "_all_compatible_settings" + suffix, keys)]
    lookups = [(name, fields, pool.groupby(fields, dropna=False, sort=False).indices) for name, fields in levels]
    target_block = qpm.loc[qpm.physical_run_id.eq(target.iloc[0].physical_run_id)
                           & qpm.command_context_status.eq("command_verified")]
    target_counts = {name: target_block.groupby(fields, dropna=False, sort=False).size().to_dict()
                     for name, fields in levels}
    prior = same_coverage.set_index("operation_id") if not same_coverage.empty else pd.DataFrame()
    scores, coverage, members = [], [], []
    template_cache = {}
    background_cache = {}
    for _, row in target.sort_values("operation_index").iterrows():
        old = prior.loc[row.operation_id] if row.operation_id in prior.index else pd.Series(dtype=object)
        if not independent and (old.get("reference_status") == "scored" or int(old.get("reference_physical_runs", 0)) >= minimum):
            continue  # Same-instrument history always takes precedence.
        cover = {"operation_id": row.operation_id, "same_instrument_available_runs": int(old.get("maximum_available_reference_runs", 0)),
                 "cross_instrument_available_runs": 0, "cross_instrument_available_instruments": 0,
                 "cross_instrument_attempted": False, "cross_instrument_status": "unresolved_configuration",
                 "reference_scope": "unresolved", "reference_status": "unresolved", "reference_physical_runs": 0,
                 "matched_reference_level": "none", "reason": str(old.get("reason", "physical_configuration_unverified"))}
        if row.command_context_status != "command_verified" or row.chip_fluidic_context == "missing_chip_context":
            coverage.append(cover)
            continue
        cover.update(cross_instrument_attempted=True, cross_instrument_status=("insufficient_pooled_prior_history" if pooled else "insufficient_other_instrument_history"),
                     reason="insufficient_cross_instrument_physical_runs")
        metadata["attempted_operations"] += 1
        try:
            observed = row[PROFILE_COLUMNS].to_numpy(float)
            if pooled:
                if observed.shape != (32,) or not np.isfinite(observed).all():
                    raise ValueError("Pooled reference requires finite 32-point target")
                observed = observed - np.median(observed[:3])
            else:
                observed = normalize_shape(observed)
        except ValueError:
            cover.update(cross_instrument_status="unresolved_target_waveform" if pooled else "unresolved_flat_target_waveform",
                         reason=("invalid_target_waveform" if pooled else "flat_target_no_cross_instrument_shape"))
            coverage.append(cover)
            continue
        selected = None
        for level, fields, lookup in lookups:
            indices = lookup.get(tuple(row[field] for field in fields))
            if indices is None:
                continue
            candidates = pool.iloc[indices]
            n = candidates.physical_run_id.nunique()
            instruments = candidates.instrument_id.nunique()
            cover["cross_instrument_available_runs"] = max(cover["cross_instrument_available_runs"], n)
            cover["cross_instrument_available_instruments"] = max(cover["cross_instrument_available_instruments"], instruments)
            if n >= minimum and instruments >= policy["minimum_cross_instrument_instruments"]:
                selected = level, candidates
                break
        if selected is None:
            if cover["cross_instrument_available_runs"] >= minimum:
                cover.update(cross_instrument_status="insufficient_reference_instruments", reason="insufficient_cross_instrument_diversity")
            coverage.append(cover)
            continue
        level, reference = selected
        # One raw-count median per physical run in active pooled mode. Legacy
        # normalized mode is explicit; repeats never increase effective n.
        cache_key = (level, tuple(row[k] for k in dict(levels)[level]))
        if cache_key not in template_cache:
            template_cache[cache_key] = reference_template(reference, row.run_start_time, shape_only=not pooled)
        template = template_cache[cache_key]
        if cache_key not in background_cache:
            family_id = hashlib.sha256(json.dumps(cache_key, default=str).encode()).hexdigest()[:20]
            background_cache[cache_key] = fit_background(reference, family_id=family_id, template=template,
                calibration_json=row.get("waveform_component_calibration_json"),
                target_block_operations=target_counts[level].get(cache_key[1], 0),
                reference_scope=reference_scope, shape_only=not pooled)
        matrix = template["matrix"]
        median, q05, q95, scale = template["median"], template["q05"], template["q95"], template["scale"]
        shape = float(np.sqrt(np.mean(np.clip((observed - median) / scale, -10, 10) ** 2)))
        ref_scores = template["ref_scores"]
        support = reference_support(len(matrix), len(template["instrument_ids"]), policy)
        percentile = (float(((ref_scores <= shape).sum() + 1) / (len(matrix) + 1))
                      if support["reference_percentile_available"] else np.nan)
        outside = float(np.mean((observed < q05) | (observed > q95)))
        instrument_ids = template["instrument_ids"]
        record = {"operation_id": row.operation_id, "matched_reference_level": level,
                  "reference_physical_runs": len(matrix), "reference_time_policy": policy["time_policy"],
                  "reference_scope": reference_scope, "reference_profile_unit": "raw_sensor_counts" if pooled else "dimensionless_shape",
                  "reference_normalization": policy["cross_instrument_normalization"], "reference_instruments": len(instrument_ids),
                  "reference_instrument_ids": "|".join(instrument_ids), "reference_shape_only": not pooled,
                  "reference_includes_same_instrument": str(row.instrument_id) in set(map(str, instrument_ids)),
                  "reference_sensor_comparability_verified": False,
                  "reference_time_basis": policy["prior_time_basis"],
                  "reference_archive_availability_verified": False,
                  "reference_observed_profile": json.dumps(observed.tolist()),
                  "reference_median_profile": json.dumps(median.tolist()), "reference_q05_profile": json.dumps(q05.tolist()),
                  "reference_q95_profile": json.dumps(q95.tolist()),
                  "qpm_shape_score": shape, "qpm_anomaly_percentile": percentile,
                  "outside_90pct_envelope_fraction": outside,
                  "amplitude_ratio_to_reference": (float(np.ptp(observed) / template["amplitude"])
                                                    if pooled and template["amplitude"] > 0 else np.nan),
                  "waveform_morphology": ("pooled_raw_response_sensor_comparability_unverified" if pooled else
                                           "normalized_shape_only_absolute_amplitude_unassessed")}
        record.update(support)
        record.update({key: row.get(key) for key in SOURCE_ELAPSED_FIELDS})
        record["waveform_component_calibration_json"] = row.get("waveform_component_calibration_json")
        elapsed_fields, elapsed_kwargs = elapsed_comparison(row, template["elapsed_summary"])
        try:
            record.update(waveform_deviation(observed, median, shape_only=not pooled,
                                            calibration=row.get("waveform_component_calibration_json"), **elapsed_kwargs))
            record.update(elapsed_fields)
            record.update(score_background(row, observed, record, background_cache[cache_key],
                                           sensor_comparability_verified=False,
                                           pooled_sensor_comparability_policy=sensor_policy))
        except ValueError:
            cover.update(cross_instrument_status="unresolved_flat_reference_template",
                         reason="flat_median_template_no_cross_instrument_shape")
            coverage.append(cover)
            continue
        scores.append(record)
        cover.update(reference_status="scored", reference_physical_runs=len(matrix), reference_scope=reference_scope,
                     matched_reference_level=level, cross_instrument_status="scored_pooled_raw" if pooled else "scored_shape_only",
                     reason=("matched_all_instruments_raw_response_comparability_assumed" if pooled else
                             "matched_other_instruments_normalized_shape_not_amplitude_calibration"))
        coverage.append(cover)
        for member in template["audit_members"]:
            members.append({"target_operation_id": row.operation_id, "target_operation_index": row.operation_index,
                            **member, "matched_reference_level": level})
    metadata["scored_operations"] = len(scores)
    metadata["historical_background_calibration"] = {"version": BACKGROUND_VERSION,
        "pooled_sensor_comparability_policy": sensor_policy,
        "families": [value["audit"] for value in background_cache.values()]}
    metadata["command_elapsed_extraction"] = profiles[1].get("command_elapsed", {})
    metadata["timing_metric"] = "relative command elapsed time; matching reply minus command sent, not liquid-movement duration"
    metadata["operations_with_elapsed_comparison"] = sum(row.get("command_elapsed_comparison_status") == "available_relative_command_elapsed" for row in scores)
    metadata["warnings"] = ([
        f"Pooled all-instrument scan: {len(scores)}/{len(target)} target operations received compatible prior-good-run references, including target-instrument history where available.",
        "Amplitude, shape and other available components use the same scoring method as same-instrument comparisons. No instrument-specific amplitude removal or correction is applied.",
        ((POOLED_ASSUMPTION + " Pooled p-values, if available, are conditional on that assumption.") if sensor_policy == "assume_comparable" else
         "Sensor units/settings are matched, but gain comparability is not verified; pooled p-values are withheld."),
        "A large pooled deviation can reflect instrument response; it is not a measured pressure/volume error or a confirmed pipetting fault.",
        "Same-instrument and pooled-all-instrument reference sets overlap; agreement between views is not independent corroboration.",
        "All eligible compatible physical runs contribute one vote. A single reference supplies a descriptive curve, not an estimated population distribution; fewer than eight references have no empirical percentile assertion.",
        "qpm_shape_score and qpm_anomaly_percentile retain the legacy pointwise-MAD metric for audit compatibility; they are not calibrated percentiles of the weighted composite.",
        "Prior ordering uses strictly earlier recorded dates; same-day, future and unknown dates are excluded. Instrument timezones and archive/outcome availability are unverified; this is not certified prospective validation.",
    ] if pooled else [
        (f"Independent cross-instrument scan: {len(scores)}/{len(target)} target operations received qualified other-instrument shape references; same-instrument availability does not suppress this comparison."
         if independent else f"Under-replicated path fallback: {len(scores)}/{metadata['attempted_operations']} operations without qualified same-instrument history received normalized other-instrument shape references."),
        "Cross-instrument references compare normalized morphology only. Baseline/gain normalization is not sensor calibration; absolute-amplitude failures may be invisible. No amplitude ratio or delivered-volume estimate is inferred.",
        "Peak-to-peak normalization can magnify noise in low-dynamic-range traces; there is no validated instrument-specific noise floor for this shape screen.",
        "References may contain only one good run or one other instrument; their counts are displayed. A single-reference curve is not a population range, and fewer than eight runs do not receive a shape-score percentile.",
        "Cross-instrument shape percentiles are exploratory, not validated failure probabilities. Hardware/firmware shape differences and unequal instrument representation may remain confounded.",
    ])
    return (pd.DataFrame(scores, columns=["operation_id"] + REFERENCE_FIELDS),
            pd.DataFrame(coverage, columns=COVERAGE_FIELDS), pd.DataFrame(members, columns=MEMBER_FIELDS), metadata)
