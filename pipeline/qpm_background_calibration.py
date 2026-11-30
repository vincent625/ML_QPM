"""Background-relative effects and guarded split-run tail calibration.

Displayed D/E use the full prior-good reference and are NOT p-values. A second
score fits its template/scales only on a disjoint reference partition. Individual
calibration operations are scored identically to a target; their maximum gives
one conservative calibration unit per physical run. Assumptions remain explicit.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from qpm_deviation_calibration import fit_family_calibration
from qpm_elapsed_comparison import (elapsed_comparison, historical_elapsed_summary,
                                    physical_run_elapsed, valid_elapsed_rows)
from qpm_weighted_deviation import COMPONENTS, calibration_settings, weighted_deviation

VERSION = "qpm-historical-background-1.1.0-explicit-pooled-amplitude-policy"
PROFILE_COLUMNS = [f"profile_{i:02d}" for i in range(32)]
MINIMUM_BACKGROUND_RUNS = 3
MINIMUM_TRAINING_RUNS = 3
MINIMUM_CALIBRATION_RUNS = 3
SPLIT_SEED = "qpm-background-split-v1-20261118"
RANK_TIE_RELATIVE_TOLERANCE = 1e-12
METHOD = "split_physical_run_reference_individual_operation_scores_one_max_per_calibration_run"
ASSUMPTION = ("Conditional on compatible configuration, equal observed compatible-operation block size, "
              "component availability and exchangeable screen-qualified good-run blocks; not a verified "
              "failure probability or causal test. Target single-operation score is bounded by its run-block maximum.")
POOLED_POLICIES = ("verified_only", "assume_comparable")
POOLED_ASSUMPTION = ("Raw QPM sensor amplitudes are assumed comparable across instruments for this analysis; "
                     "this assumption has not been independently verified. No instrument gain correction is applied.")
BACKGROUND_FIELDS = [
    "historical_excess_e", "historical_background_median", "historical_background_q95",
    "historical_background_width", "historical_background_physical_runs", "historical_background_operations",
    "historical_background_status", "historical_background_reason", "historical_background_summary",
    "historical_calibration_target_d", "historical_calibration_p", "historical_calibration_q_by",
    "historical_calibration_status", "historical_calibration_reason", "historical_calibration_reference_runs",
    "historical_calibration_runs", "historical_calibration_min_p", "historical_calibration_exceedances",
    "historical_calibration_comparison_threshold",
    "historical_calibration_method", "historical_calibration_family_id", "historical_calibration_assumption",
    "historical_calibration_component_mask", "historical_target_block_operations",
    "historical_calibration_target_timing_resolution_s", "historical_calibration_training_timing_resolution_s",
    "historical_evidence_category", "historical_test_family_size", "historical_test_family_id",
    "historical_shortlist_eligible", "historical_background_version",
    "historical_pooled_sensor_comparability_policy", "historical_sensor_comparability_status",
]


def check_pooled_sensor_policy(value):
    if not isinstance(value, str) or value not in POOLED_POLICIES:
        raise ValueError("pooled_sensor_comparability_policy must be verified_only or assume_comparable")
    return value


def calibration_rank_tail(target_d, matching_run_maxima, *, assumed_pooled_comparability=False):
    """Rank against already-matched, disjoint calibration blocks (one vote per run).

    Shared by fresh scoring and frozen-block replay. The caller, not this arithmetic
    helper, must establish run membership, block size, component and timing matches.
    """
    target_d = _finite(target_d)
    values = np.asarray(matching_run_maxima, dtype=float)
    if (target_d is None or values.ndim != 1 or len(values) < MINIMUM_CALIBRATION_RUNS
            or not np.isfinite(values).all()):
        raise ValueError("Rank calibration requires a finite target and eligible finite physical-run maxima")
    threshold = target_d - RANK_TIE_RELATIVE_TOLERANCE * max(1., abs(target_d))
    count = int(np.count_nonzero(values >= threshold))
    return dict(historical_calibration_p=(1 + count)/(len(values)+1),
        historical_calibration_comparison_threshold=threshold, historical_calibration_exceedances=count,
        historical_calibration_status=("conditionally_calibrated_assumed_comparability" if assumed_pooled_comparability
                                       else "conditionally_calibrated"),
        historical_calibration_reason=("disjoint_reference_fit_equal_size_good_run_block_maxima_pooled_amplitudes_assumed_comparable"
            if assumed_pooled_comparability else "disjoint_reference_fit_equal_size_good_run_block_maxima_exchangeability_assumed"))


def _finite(value):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if np.isfinite(value) else None


def historical_category(row):
    value = row.get("historical_evidence_category", "unresolved")
    return value if value in {"calibrated_significant_abnormality", "exploratory_above_background",
                              "within_background", "unresolved"} else "unresolved"


def historical_positive(row):
    excess = _finite(row.get("historical_excess_e"))
    return bool(excess is not None and excess > 1 and historical_category(row) in {
        "calibrated_significant_abnormality", "exploratory_above_background"})


def excess_score(target_d, background, *, minimum_runs=MINIMUM_BACKGROUND_RUNS):
    """Every input background value represents a distinct physical run."""
    values = np.asarray(background, dtype=float)
    values = values[np.isfinite(values)]
    result = dict(historical_excess_e=None, historical_background_median=None,
                  historical_background_q95=None, historical_background_width=None,
                  historical_background_physical_runs=len(values), historical_background_status="unresolved",
                  historical_background_reason="insufficient_independent_background_runs")
    if len(values):
        median, q95 = np.quantile(values, [.5, .95])
        width = float(q95 - median)
        result.update(historical_background_median=float(median), historical_background_q95=float(q95),
                      historical_background_width=width)
    if len(values) < minimum_runs:
        return result
    floor = max(1e-8, 1e-6 * max(abs(float(median)), abs(float(q95)), 1.))
    if width <= floor:
        result["historical_background_reason"] = "zero_or_effectively_zero_background_spread"
        return result
    target = _finite(target_d)
    if target is None:
        result["historical_background_reason"] = "invalid_target_deviation"
        return result
    result.update(historical_excess_e=float((target - median) / width),
                  historical_background_status="resolved_descriptive",
                  historical_background_reason="matched_run_block_maximum_background_not_probability")
    return result


def _batch_scores(frame, reference, settings, elapsed_summary, *, use_timing=True):
    """Vectorized scalar-engine equivalent, retaining individual operations."""
    if frame.empty:
        return pd.DataFrame(columns=["physical_run_id", "instrument_id", "operation_id", "mask", "d"])
    matrix = frame[PROFILE_COLUMNS].to_numpy(float)
    if not np.isfinite(matrix).all():
        raise ValueError("Historical calibration requires finite individual-operation waveforms")
    matrix = matrix - np.median(matrix[:, :3], axis=1, keepdims=True)
    baseline = np.asarray(reference, dtype=float)
    if baseline.shape != (32,) or not np.isfinite(baseline).all():
        raise ValueError("Historical calibration requires a finite 32-point frozen template")
    baseline = baseline - np.median(baseline[:3])
    quantiles = np.quantile(matrix, [.05, .95], axis=1)
    amplitudes = quantiles[1] - quantiles[0]
    base_amp = float(np.quantile(baseline, .95) - np.quantile(baseline, .05))
    shape_available = (amplitudes > 1.) & (base_amp > 1.)
    raw = np.full((len(frame), 4), np.nan)
    raw[:, 0] = np.abs(np.log2((amplitudes + 1.) / (base_amp + 1.)))
    residual = (matrix - baseline) / max(base_amp, 1.)
    if np.any(shape_available):
        residual[shape_available] = matrix[shape_available] / amplitudes[shape_available, None] - baseline / base_amp
        padded = np.pad(residual[shape_available], ((0, 0), (1, 1)), mode="edge")
        smooth = .25*padded[:, :-2] + .5*padded[:, 1:-1] + .25*padded[:, 2:]
        raw[shape_available, 1] = np.sqrt(np.mean(smooth**2, axis=1))
    changes = np.abs(np.diff(residual, axis=1))
    raw[:, 3] = np.sqrt(np.mean(np.sort(changes, axis=1)[:, -4:]**2, axis=1))
    duration = _finite(elapsed_summary.get("command_elapsed_reference_median_s"))
    if use_timing and duration is not None and duration > 0:
        work = frame.reset_index(drop=True)
        valid = valid_elapsed_rows(work)
        raw[valid.index.to_numpy(), 2] = np.abs(np.log2(valid.command_elapsed_s.to_numpy(float) / duration))
    settings = calibration_settings(settings)
    scales = np.asarray([settings["scales"][key] for key in COMPONENTS])
    weights = np.asarray([settings["weights"][key] for key in COMPONENTS])
    available = np.isfinite(raw)
    z = np.nan_to_num(raw / scales)
    scores = np.sqrt(np.sum(weights*z*z, axis=1) / np.sum(weights*available, axis=1))
    masks = ["|".join(k for k, present in zip(COMPONENTS, row) if present) for row in available]
    resolutions = pd.to_numeric(frame.get("command_elapsed_timestamp_resolution_s",
        pd.Series(np.nan, index=frame.index)), errors="coerce").to_numpy(float, copy=True)
    resolutions[~np.isfinite(resolutions) | (resolutions <= 0)] = np.nan
    return pd.DataFrame(dict(physical_run_id=frame.physical_run_id.astype(str).to_numpy(),
        instrument_id=frame.instrument_id.astype(str).to_numpy(),
        operation_id=frame.operation_id.astype(str).to_numpy(), mask=masks, d=scores,
        timing_resolution_s=resolutions))


def _blocks(scores):
    if scores.empty:
        return pd.DataFrame(columns=["physical_run_id", "instrument_id", "mask", "d", "operations"])
    # A corrupt/inconsistent instrument annotation must never turn one physical
    # run into two independent votes. Keep the IDs auditable in a single cell.
    return scores.groupby(["physical_run_id", "mask"], sort=False).agg(
        instrument_id=("instrument_id", lambda values: "|".join(sorted(set(values)))),
        timing_resolution_min_s=("timing_resolution_s", lambda values: float(np.min(values.to_numpy()))),
        timing_resolution_max_s=("timing_resolution_s", lambda values: float(np.max(values.to_numpy()))),
        d=("d", "max"), operations=("operation_id", "size")).reset_index()


def _audit_block(row, **extra):
    return {**{key: None if isinstance(value, float) and not np.isfinite(value) else value
               for key, value in row.items()}, **extra}


def split_physical_runs(run_ids):
    """Assignment is independent of target outcomes, waveforms and scores."""
    ordered = sorted(set(map(str, run_ids)), key=lambda run: hashlib.sha256(
        (SPLIT_SEED + ":" + run).encode()).hexdigest())
    size = (len(ordered) + 1) // 2
    return ordered[:size], ordered[size:]


def fit_background(reference, *, family_id, template, calibration_json=None, target_block_operations=1,
                   reference_scope="same_instrument", shape_only=False):
    """Cache once per target-compatible physical family, never per operation."""
    runs = reference.physical_run_id.astype(str)
    train_ids, calibration_ids = split_physical_runs(runs.unique())
    model = dict(family_id=family_id, reference_scope=reference_scope, shape_only=shape_only,
        target_block_operations=int(target_block_operations), background={}, split_background={},
        train_ids=train_ids, calibration_ids=calibration_ids, settings=None,
        training_median=None, training_elapsed={}, status="insufficient_disjoint_training_and_calibration_runs")
    audit = dict(family_id=family_id, reference_scope=reference_scope,
        physical_runs=int(runs.nunique()), operations=len(reference), target_block_operations=int(target_block_operations),
        training_physical_run_ids=train_ids, calibration_physical_run_ids=calibration_ids,
        score_method=METHOD, assumption=ASSUMPTION, blocks=[],
        reference_and_calibration_disjoint=not bool(set(train_ids) & set(calibration_ids)),
        split_seed=SPLIT_SEED, target_outcomes_used=False, component_scale_training_ids=train_ids)
    model["audit"] = audit
    if shape_only:
        model["status"] = "legacy_shape_only_calibration_not_supported"
        return model
    for timing in (False, True):
        table = _batch_scores(reference, template["median"], calibration_json,
                              template["elapsed_summary"], use_timing=timing)
        model["background"][timing] = _blocks(table)
        for row in model["background"][timing].to_dict("records"):
            audit["blocks"].append(_audit_block(row, role="descriptive_all_history", timing_enabled=timing))
    if len(train_ids) < MINIMUM_TRAINING_RUNS or len(calibration_ids) < MINIMUM_CALIBRATION_RUNS:
        return model
    training = reference.loc[runs.isin(train_ids)]
    calibration = reference.loc[runs.isin(calibration_ids)]
    per_scope = training.groupby(["physical_run_id", "observation_id"], sort=False)[PROFILE_COLUMNS].median()
    per_run = per_scope.groupby(level="physical_run_id", sort=False).median()
    elapsed, timed = physical_run_elapsed(training)
    resolution = (pd.to_numeric(timed.command_elapsed_timestamp_resolution_s, errors="coerce")
                  .groupby(timed.physical_run_id.to_numpy(), sort=False).max()
                  if len(timed) and "command_elapsed_timestamp_resolution_s" in timed else pd.Series(dtype=float))
    settings = fit_family_calibration(per_run.to_numpy(float), family_id=family_id + "_splitfit",
        runs=per_run.index.astype(str).tolist(), instruments=training.instrument_id.astype(str).unique().tolist(),
        elapsed_s=elapsed.to_numpy(float), elapsed_runs=elapsed.index.astype(str).tolist(),
        elapsed_instruments=timed.instrument_id.astype(str).unique().tolist(),
        elapsed_resolution_s=resolution.reindex(elapsed.index).to_numpy(float))
    settings["weights"] = calibration_settings(calibration_json)["weights"]
    settings["status"] = "frozen_reference_partition_only"
    model.update(settings=settings, training_median=np.median(per_run.to_numpy(float), axis=0),
                 training_elapsed=historical_elapsed_summary(training), status="split_fitted")
    resolution_values = pd.to_numeric(timed.get("command_elapsed_timestamp_resolution_s",
        pd.Series(np.nan, index=timed.index)), errors="coerce").to_numpy(float)
    uniform_resolution = (len(resolution_values) > 0 and np.isfinite(resolution_values).all()
        and (resolution_values > 0).all() and len(np.unique(resolution_values)) == 1)
    model["training_timing_resolution_s"] = float(resolution_values[0]) if uniform_resolution else None
    audit.update(component_scale_training_ids=settings["calibration_physical_run_ids"],
                 component_scales=settings["scales"], component_weights=settings["weights"],
                 training_median_profile=model["training_median"].tolist(),
                 training_timing_resolution_s=model["training_timing_resolution_s"],
                 training_elapsed_summary=model["training_elapsed"])
    for timing in (False, True):
        table = _batch_scores(calibration, model["training_median"], settings,
                              model["training_elapsed"], use_timing=timing)
        model["split_background"][timing] = _blocks(table)
        for row in model["split_background"][timing].to_dict("records"):
            audit["blocks"].append(_audit_block(row, role="independent_calibration", timing_enabled=timing))
    return model


def score_background(target, observed, target_deviation, fitted, *, sensor_comparability_verified=False,
                     pooled_sensor_comparability_policy="verified_only"):
    """Attach exploratory effects and an optional independently fitted tail p."""
    policy = check_pooled_sensor_policy(pooled_sensor_comparability_policy)
    pooled = fitted["reference_scope"] == "all_instruments_pooled" and not fitted.get("shape_only", False)
    assumed = pooled and not sensor_comparability_verified and policy == "assume_comparable"
    result = {key: None for key in BACKGROUND_FIELDS}
    result.update(historical_background_version=VERSION, historical_background_status="unresolved",
        historical_background_reason="unavailable_background", historical_background_physical_runs=0,
        historical_background_operations=0,
        historical_background_summary="maximum individual compatible-operation D per physical run; one run one vote; all-history in-sample descriptive background, not independent calibration",
        historical_calibration_status="unavailable", historical_calibration_reason=fitted["status"],
        historical_calibration_reference_runs=len(fitted["train_ids"]), historical_calibration_runs=0,
        historical_calibration_method=METHOD, historical_calibration_family_id=fitted["family_id"],
        historical_calibration_assumption=ASSUMPTION + (" " + POOLED_ASSUMPTION if assumed else ""),
        historical_pooled_sensor_comparability_policy=policy if pooled else "not_applicable",
        historical_sensor_comparability_status=("not_applicable" if not pooled else "assumed_not_verified" if assumed
                                                else "verified" if sensor_comparability_verified else "unverified"),
        historical_evidence_category="unresolved",
        historical_calibration_target_timing_resolution_s=_finite(target.get("command_elapsed_timestamp_resolution_s")),
        historical_calibration_training_timing_resolution_s=fitted.get("training_timing_resolution_s"),
        historical_shortlist_eligible=False, historical_target_block_operations=fitted["target_block_operations"])
    mask = target_deviation.get("waveform_component_mask", "")
    timing = "timing" in mask.split("|")
    backgrounds = fitted["background"].get(timing, pd.DataFrame())
    background = backgrounds.loc[backgrounds["mask"].eq(mask)] if len(backgrounds) else backgrounds
    result.update(excess_score(target_deviation.get("waveform_deviation_score"),
                              background.d.to_numpy(float) if len(background) else []))
    result["historical_background_operations"] = int(background.operations.sum()) if len(background) else 0
    excess = result["historical_excess_e"]
    if excess is not None:
        result["historical_evidence_category"] = "exploratory_above_background" if excess > 1 else "within_background"
        result["historical_shortlist_eligible"] = excess > 1
    if fitted["status"] != "split_fitted":
        return result
    _, elapsed_args = elapsed_comparison(target, fitted["training_elapsed"])
    calibrated = weighted_deviation(observed, fitted["training_median"], calibration=fitted["settings"], **elapsed_args)
    mask = calibrated["waveform_component_mask"]
    result.update(historical_calibration_target_d=calibrated["waveform_deviation_score"],
                  historical_calibration_component_mask=mask)
    blocks = fitted["split_background"]["timing" in mask.split("|")]
    blocks = blocks.loc[blocks["mask"].eq(mask) & blocks.operations.eq(fitted["target_block_operations"])]
    if "timing" in mask.split("|"):
        target_resolution = _finite(target.get("command_elapsed_timestamp_resolution_s"))
        training_resolution = fitted.get("training_timing_resolution_s")
        if (target_resolution is None or training_resolution is None or target_resolution <= 0
                or not np.isclose(target_resolution, training_resolution, rtol=1e-8, atol=1e-12)):
            result["historical_calibration_reason"] = "target_or_training_timing_precision_unknown_or_mismatched"
            return result
        blocks = blocks.loc[np.isclose(blocks.timing_resolution_min_s, target_resolution, rtol=1e-8, atol=1e-12)
                            & np.isclose(blocks.timing_resolution_max_s, target_resolution, rtol=1e-8, atol=1e-12)]
    result.update(historical_calibration_runs=len(blocks), historical_calibration_min_p=1/(len(blocks)+1))
    if len(blocks) < MINIMUM_CALIBRATION_RUNS:
        result["historical_calibration_reason"] = "insufficient_independent_equal_size_matching_component_precision_calibration_blocks"
        return result
    if fitted["reference_scope"] != "same_instrument" and not (sensor_comparability_verified or assumed):
        result["historical_calibration_reason"] = "pooled_raw_sensor_comparability_unverified"
        return result
    # Vectorized/scalar arithmetic can differ at machine precision. Counting
    # near ties as exceedances is conservative, unlike silently breaking ties.
    result.update(calibration_rank_tail(calibrated["waveform_deviation_score"], blocks.d,
                                       assumed_pooled_comparability=assumed))
    return result


def by_adjust(p_values):
    """Benjamini–Yekutieli adjustment under arbitrary test dependence."""
    p = np.asarray(p_values, dtype=float)
    if p.ndim != 1 or not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("BY requires a one-dimensional finite probability vector")
    if not len(p):
        return p.copy()
    order = np.argsort(p, kind="stable")
    harmonic = np.sum(1/np.arange(1, len(p)+1))
    adjusted = p[order] * len(p) * harmonic / np.arange(1, len(p)+1)
    adjusted = np.minimum(1., np.minimum.accumulate(adjusted[::-1])[::-1])
    result = np.empty_like(adjusted)
    result[order] = adjusted
    return result


def finalize_historical_tests(same, cross, *, alpha=.05, family_id=None,
                              pooled_sensor_comparability_policy="verified_only"):
    """Joint full-scan BY before E, affected-path or shortlist filtering."""
    if not 0 < alpha < 1:
        raise ValueError("Historical alpha must be between zero and one")
    policy = check_pooled_sensor_policy(pooled_sensor_comparability_policy)
    frames = [same.copy(), cross.copy()]
    identities = []
    p_values = []
    for view, frame in zip(("same_instrument", "all_instruments"), frames):
        if len(frame) and frame.operation_id.duplicated().any():
            raise ValueError("Historical test family contains duplicate operation IDs within a view")
        for _, row in frame.iterrows():
            identities.append(view + ":" + str(row.operation_id))
            p = _finite(row.get("historical_calibration_p"))
            p_values.append(p if p is not None else 1.)
    family_id = family_id or hashlib.sha256("|".join(sorted(identities)).encode()).hexdigest()[:20]
    adjusted = by_adjust(p_values)
    offset = 0
    for frame in frames:
        for key in BACKGROUND_FIELDS:
            if key not in frame:
                frame[key] = pd.Series(None, index=frame.index, dtype=object)
        for position, (index, row) in enumerate(frame.iterrows()):
            p = _finite(row.get("historical_calibration_p"))
            q = float(adjusted[offset + position]) if p is not None else None
            excess = _finite(row.get("historical_excess_e"))
            category = "unresolved" if excess is None else "within_background"
            if excess is not None and excess > 1:
                category = ("calibrated_significant_abnormality" if q is not None and q <= alpha
                            else "exploratory_above_background")
            frame.at[index, "historical_calibration_q_by"] = q
            frame.at[index, "historical_evidence_category"] = category
            frame.at[index, "historical_shortlist_eligible"] = category in {
                "calibrated_significant_abnormality", "exploratory_above_background"}
        frame["historical_test_family_size"] = len(p_values)
        frame["historical_test_family_id"] = family_id
        offset += len(frame)
    manifest = dict(version=VERSION, family_id=family_id, family_size=len(p_values), alpha=alpha,
        correction="Benjamini-Yekutieli arbitrary-dependence", correction_before_effect_filter=True,
        correction_before_affected_path_filter=True, correction_before_shortlist=True,
        adjustment_before_evidence_filter=True,
        family="all scored historical target operations across same-instrument and pooled views",
        unavailable_p_handling="one in correction vector; raw and adjusted p remain unavailable in audit",
        calibrated_tests=sum(_finite(v) is not None for f in frames for v in f.historical_calibration_p),
        outcome_grouping_used_for_test_selection=False, reference_pools_may_overlap=True,
        background_minimum_runs=MINIMUM_BACKGROUND_RUNS,
        background_summary="one maximum individual-operation D per physical run; same component mask",
        background_uses_reference_training_runs=True, background_is_independent_calibration=False,
        background_warning="Displayed E uses in-sample all-history reference scores and may be optimistic, especially with sparse history; only the separate split-fit tail calculation uses independent calibration runs.",
        excess_definition="(displayed_D-median(good_run_max_D))/(q95(good_run_max_D)-median(good_run_max_D)); exploratory, not probability",
        calibration_score_is_distinct_from_displayed_D=True, calibration_method=METHOD,
        calibration_assumption=ASSUMPTION, split_seed=SPLIT_SEED,
        minimum_training_runs=MINIMUM_TRAINING_RUNS, minimum_calibration_runs=MINIMUM_CALIBRATION_RUNS,
        split_fit_reference_and_component_scales=True,
        timing_requires_known_matching_target_training_calibration_precision=True,
        rank_tie_relative_tolerance=RANK_TIE_RELATIVE_TOLERANCE,
        rank_comparison_threshold="calibrated_D - 1e-12 * max(1, abs(calibrated_D)); near ties count as exceedances conservatively",
        pooled_sensor_comparability_policy=policy,
        pooled_sensor_comparability_must_be_verified_for_p=policy == "verified_only",
        pooled_amplitude_assumption=(POOLED_ASSUMPTION if policy == "assume_comparable" else None))
    return frames[0], frames[1], manifest


def write_background_audit(output, same, cross, manifest, same_metadata=None, cross_metadata=None):
    output = Path(output)
    frames = []
    families = []
    blocks = []
    for view, frame, metadata in (("same_instrument", same, same_metadata),
                                  ("all_instruments", cross, cross_metadata)):
        frame = frame.copy()
        frame["historical_test_view"] = view
        fields = ["historical_test_view", "operation_id", "operation_index", "waveform_deviation_score", "waveform_component_mask", *BACKGROUND_FIELDS]
        frames.append(frame.reindex(columns=fields))
        for family in (metadata or {}).get("historical_background_calibration", {}).get("families", []):
            families.append({"view": view, **{k: v for k, v in family.items() if k != "blocks"}})
            for block in family.get("blocks", []):
                blocks.append(dict(view=view, family_id=family["family_id"], **block))
    pd.concat(frames, ignore_index=True).to_csv(output / "qpm_historical_background_audit.csv", index=False)
    pd.DataFrame(blocks, columns=["view", "family_id", "physical_run_id", "instrument_id", "role",
        "timing_enabled", "mask", "d", "operations", "timing_resolution_min_s", "timing_resolution_max_s"
        ]).to_csv(output / "qpm_historical_calibration_blocks.csv", index=False)
    (output / "qpm_historical_background_manifest.json").write_text(json.dumps(
        {**manifest, "families": families}, indent=2, default=str, allow_nan=False))
