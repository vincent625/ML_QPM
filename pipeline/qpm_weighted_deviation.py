"""Weighted, nonnegative QPM components; descriptive, not a fault probability."""
from __future__ import annotations
import json
import math
import hashlib
import numpy as np
from qpm_elapsed_comparison import ELAPSED_FIELDS, BASIS as ELAPSED_BASIS

VERSION = "qpm-waveform-deviation-2.1.0-relative-command-elapsed"
COMPONENTS = ("amplitude", "shape", "timing", "local")
DEFAULT_WEIGHTS = {key: .25 for key in COMPONENTS}
# Frozen dimensionless engineering floors, not empirically validated thresholds.
SCALE_FLOORS = {"amplitude": .10, "shape": .05, "timing": .10, "local": .05}
RAW_COUNT_FLOOR = 1.0
DEFINITION = (
    "center_first3; A=abs(log2((robust_excursion_target+1count)/(robust_excursion_reference+1count))); "
    "S=RMS(smoothed_normalized_contour_difference); T=abs(log2(verified_matching_command_reply_elapsed_ratio)); "
    "L=RMS(top10pct_adjacent_residual_changes); L_uses_normalized_contours_or_low_dynamic_raw_residual/reference_floor; robust_excursion=q95-q05; "
    "z=component/frozen_scale; weighted_RMS=sqrt(sum(w*z**2)/sum(available_w)); "
    "base_weights=A:S:T:L=1:1:1:1; missing_not_zero; no_inferred_sample_clock; "
    "elapsed_includes_controller_wait_communication_not_only_liquid_movement; not_probability"
)
DEVIATION_FIELDS = [
    "waveform_shape_distance", "waveform_reference_distance", "waveform_deviation_score",
    "waveform_difference_rms", "waveform_distance_scale", "waveform_shape_available",
    "waveform_deviation_status", "waveform_deviation_definition", "waveform_score_version",
    *[f"waveform_{key}_component" for key in COMPONENTS],
    "waveform_component_mask", "waveform_component_coverage", "waveform_effective_weights_json",
    "waveform_component_contributions_json", "waveform_component_raw_json", "waveform_component_scales_json",
    "waveform_component_calibration_json", "waveform_deviation_calibration_status",
    "waveform_timing_status", "waveform_dominant_component", "waveform_local_peak_progress_pct",
    "waveform_comparability_key",
    "waveform_local_basis", "waveform_local_dynamic_range_limited",
    *ELAPSED_FIELDS,
]


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _curve(value):
    value = np.asarray(value, dtype=float)
    if value.shape != (32,) or not np.isfinite(value).all():
        raise ValueError("Waveform comparison requires two finite 32-point curves")
    return value - np.median(value[:3])


def raw_components(target, reference, *, target_duration_s=None,
                   reference_duration_s=None, timing_verified=False):
    observed, baseline = _curve(target), _curve(reference)
    a, b = [float(np.quantile(v, .95) - np.quantile(v, .05)) for v in (observed, baseline)]
    raw = dict(amplitude=abs(math.log2((a + 1.) / (b + 1.))), shape=None, timing=None, local=None)
    available = a > RAW_COUNT_FLOOR and b > RAW_COUNT_FLOOR
    if available:
        residual = observed / a - baseline / b
        smooth = np.convolve(np.pad(residual, (1, 1), mode="edge"), [.25, .5, .25], mode="valid")
        raw["shape"] = float(np.sqrt(np.mean(smooth ** 2)))
        local_basis = "excursion_normalized_contour_residual_changes"
    else:
        # A sparse spike can have q95-q05 == 0. Keep local raw changes instead
        # of assigning a false zero because normalized shape is undefined.
        residual = (observed - baseline) / max(b, RAW_COUNT_FLOOR)
        local_basis = "low_dynamic_raw_residual_changes_over_reference_floor"
    changes = np.abs(np.diff(residual))
    count = max(1, math.ceil(.10 * len(changes)))
    raw["local"] = float(np.sqrt(np.mean(np.sort(changes)[-count:] ** 2)))
    peak = float((np.argmax(changes) + .5) / 31 * 100) if changes.max() > 0 else None
    timing_status = "unavailable_no_verified_relative_command_elapsed"
    if timing_verified:
        try:
            t, r = float(target_duration_s), float(reference_duration_s)
        except (TypeError, ValueError):
            t = r = float("nan")
        if np.isfinite(t) and np.isfinite(r) and t > 0 and r > 0:
            raw["timing"] = abs(math.log2(t / r))
            timing_status = "verified_relative_command_elapsed_not_liquid_movement"
        else:
            timing_status = "unavailable_invalid_relative_command_elapsed"
    return raw, dict(shape_available=available, timing_status=timing_status, local_peak_progress_pct=peak,
                    local_basis=local_basis, local_dynamic_range_limited=not available)


def calibration_settings(calibration=None):
    if isinstance(calibration, str):
        calibration = json.loads(calibration)
    if calibration is None or (isinstance(calibration, float) and np.isnan(calibration)):
        calibration = {}
    if not isinstance(calibration, dict):
        raise ValueError("Waveform calibration must be an object or JSON object")
    weights, scales = dict(DEFAULT_WEIGHTS), dict(SCALE_FLOORS)
    weights.update(calibration.get("weights", {}))
    scales.update(calibration.get("scales", {}))
    if set(weights) != set(COMPONENTS) or set(scales) != set(COMPONENTS):
        raise ValueError("Unknown waveform component")
    if any(not isinstance(v, (int, float)) or isinstance(v, bool) or not np.isfinite(v) or v <= 0
           for v in [*weights.values(), *scales.values()]):
        raise ValueError("All four component weights and scales must be finite and positive")
    scales = {key: max(float(value), SCALE_FLOORS[key]) for key, value in scales.items()}
    return {**calibration, "weights": weights, "scales": scales,
            "status": calibration.get("status", "engineering_scales_uncalibrated"),
            "score_version": VERSION, "weights_validated": False}


def weighted_deviation(target, reference, *, calibration=None, target_duration_s=None,
                       reference_duration_s=None, timing_verified=False):
    observed, baseline = _curve(target), _curve(reference)
    a, b = float(np.ptp(observed)), float(np.ptp(baseline))
    old_shape = float(np.sqrt(np.mean((observed/a-baseline/b)**2))) if a > 1e-8 and b > 1e-8 else np.nan
    difference = float(np.sqrt(np.mean((observed-baseline)**2)))
    raw, detail = raw_components(observed, baseline, target_duration_s=target_duration_s,
        reference_duration_s=reference_duration_s, timing_verified=timing_verified)
    settings = calibration_settings(calibration)
    available = [k for k in COMPONENTS if raw[k] is not None]
    denominator = sum(settings["weights"][k] for k in available)
    effective = {k: settings["weights"][k]/denominator if k in available else 0. for k in COMPONENTS}
    z = {k: raw[k]/settings["scales"][k] if k in available else None for k in COMPONENTS}
    contribution = {k: effective[k]*z[k]**2 if k in available else None for k in COMPONENTS}
    total = sum(v for v in contribution.values() if v is not None)
    dominant = max(available, key=lambda k: contribution[k]) if total > 1e-20 else "none"
    mask = "|".join(available)
    calibration_hash = hashlib.sha256(_json({"scales":settings["scales"],"weights":settings["weights"]}).encode()).hexdigest()[:16]
    elapsed = {key: None for key in ELAPSED_FIELDS}
    elapsed.update(command_elapsed_basis=ELAPSED_BASIS,
                   command_elapsed_comparison_status="unavailable_verified_command_elapsed_pair")
    if raw["timing"] is not None:
        ratio = float(target_duration_s) / float(reference_duration_s)
        elapsed.update(command_elapsed_target_s=float(target_duration_s),
            command_elapsed_reference_median_s=float(reference_duration_s),
            command_elapsed_duration_ratio=ratio, command_elapsed_pct_difference=(ratio - 1) * 100,
            command_elapsed_comparison_status="available_relative_command_elapsed")
    return dict(waveform_shape_distance=old_shape, waveform_reference_distance=difference/max(b,1.),
        waveform_difference_rms=difference, waveform_distance_scale=max(b,1.), waveform_deviation_score=math.sqrt(total),
        waveform_shape_available=detail["shape_available"], waveform_score_version=VERSION,
        waveform_deviation_definition=DEFINITION,
        waveform_deviation_status="weighted_components" if detail["shape_available"] else "amplitude_and_local_low_dynamic_range",
        **{f"waveform_{k}_component": z[k] for k in COMPONENTS},
        waveform_component_mask=mask, waveform_component_coverage=f"{len(available)}/4",
        waveform_effective_weights_json=_json(effective), waveform_component_contributions_json=_json(contribution),
        waveform_component_raw_json=_json(raw), waveform_component_scales_json=_json(settings["scales"]),
        waveform_component_calibration_json=_json(settings), waveform_deviation_calibration_status=settings["status"],
        waveform_timing_status=detail["timing_status"], waveform_dominant_component=dominant,
        waveform_local_peak_progress_pct=detail["local_peak_progress_pct"],
        waveform_local_basis=detail["local_basis"], waveform_local_dynamic_range_limited=detail["local_dynamic_range_limited"],
        waveform_comparability_key=f"{VERSION}:{mask}:{settings.get('family_id','engineering')}:{calibration_hash}",
        **elapsed)
