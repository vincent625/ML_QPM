"""Transparent waveform differences for descriptive evidence ranking.

These distances are not probabilities, significance tests, calibrated pressure
differences or delivered-volume errors. They can be computed against one
compatible reference curve without pretending that curve defines a population.
"""
from __future__ import annotations

import numpy as np

VERSION = "qpm-waveform-deviation-2.1.0-relative-command-elapsed"
DEVIATION_FIELDS = [
    "waveform_shape_distance", "waveform_reference_distance", "waveform_deviation_score",
    "waveform_difference_rms", "waveform_distance_scale", "waveform_shape_available",
    "waveform_deviation_status", "waveform_deviation_definition",
]
DEFINITION = (
    "baseline_center_first3; shape=RMS(own_ptp_normalized_target-own_ptp_normalized_reference); "
    "distance=RMS(centered_target-centered_reference)/max(reference_ptp,numerical_floor); "
    "raw_rank_score=hypot(shape,distance); normalized_shape_only_rank_score=distance; "
    "flat_raw_shape=distance_only; descriptive_not_probability"
)
LEGACY_DEFINITION = DEFINITION


def legacy_waveform_deviation(target, reference, *, shape_only=False) -> dict:
    """Return separate morphology and reference-relative distance components.

    Both inputs must be 32 finite samples on the same normalized progress grid.
    Raw same-instrument comparisons retain amplitude in the distance component.
    ``shape_only`` first unit-normalizes *both* inputs, so cross-instrument gain
    differences cannot become apparent pressure/volume evidence. Numerical
    floors (one raw sensor count, .02 normalized units) are not noise calibration.
    Flat raw profiles permit distance-only ranking; flat cross-instrument curves
    must abstain because normalization would manufacture a shape.
    """
    observed = np.asarray(target, dtype=float)
    baseline = np.asarray(reference, dtype=float)
    if observed.shape != (32,) or baseline.shape != (32,) or not (
            np.isfinite(observed).all() and np.isfinite(baseline).all()):
        raise ValueError("Waveform comparison requires two finite 32-point curves")
    observed = observed - np.median(observed[:3])
    baseline = baseline - np.median(baseline[:3])
    target_amplitude, reference_amplitude = float(np.ptp(observed)), float(np.ptp(baseline))
    shape_available = target_amplitude > 1e-8 and reference_amplitude > 1e-8
    if shape_only and not shape_available:
        raise ValueError("Flat waveforms cannot define cross-instrument shape distance")
    shape_distance = (float(np.sqrt(np.mean((observed / target_amplitude -
                                            baseline / reference_amplitude) ** 2)))
                      if shape_available else np.nan)
    if shape_only:
        observed, baseline = observed / target_amplitude, baseline / reference_amplitude
        reference_amplitude = float(np.ptp(baseline))
    difference = float(np.sqrt(np.mean((observed - baseline) ** 2)))
    scale = max(reference_amplitude, .02 if shape_only else 1.)
    distance = difference / scale
    # In normalized-only comparisons distance and morphology coincide. Count
    # that information once rather than presenting two independent signals.
    score = (distance if shape_only or not shape_available else
             float(np.hypot(shape_distance, distance)))
    return dict(waveform_shape_distance=shape_distance,
                waveform_reference_distance=distance, waveform_deviation_score=score,
                waveform_difference_rms=difference, waveform_distance_scale=scale,
                waveform_shape_available=bool(shape_available),
                waveform_deviation_status=("normalized_shape_only" if shape_only else
                    "shape_and_distance" if shape_available else "distance_only_flat_profile"),
                waveform_deviation_definition=LEGACY_DEFINITION +
                    ("; cross_normalized_shape_counted_once" if shape_only else ""))


# The legacy calculation stays available for explicit archived normalized-only
# references. New raw references in all three views use the weighted engine.
from qpm_weighted_deviation import (COMPONENTS, DEFAULT_WEIGHTS, SCALE_FLOORS,
    DEVIATION_FIELDS as WEIGHTED_FIELDS, DEFINITION as WEIGHTED_DEFINITION,
    raw_components, calibration_settings, weighted_deviation)
DEVIATION_FIELDS = list(dict.fromkeys(DEVIATION_FIELDS + WEIGHTED_FIELDS))
DEFINITION = WEIGHTED_DEFINITION


def waveform_deviation(target, reference, *, shape_only=False, calibration=None,
                       target_duration_s=None, reference_duration_s=None, timing_verified=False):
    if shape_only:
        result = legacy_waveform_deviation(target, reference, shape_only=True)
        result.update(waveform_score_version="legacy-normalized-shape-1.0",
            waveform_component_mask="legacy_shape_only", waveform_component_coverage="1/4_legacy",
            waveform_deviation_calibration_status="legacy_not_weighted")
        return result
    return weighted_deviation(target, reference, calibration=calibration,
        target_duration_s=target_duration_s, reference_duration_s=reference_duration_s,
        timing_verified=timing_verified)
