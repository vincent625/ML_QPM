#!/usr/bin/env python3
"""Auditable, fail-closed outcome qualification for historical QPM references.

The threshold applies to the lanes represented by one retained CSA's canonical
BaseCaller total, not to every physically active lane.  No totals are added
across archives: a combined-lane export and its sibling/reanalysis exports are
never independent evidence or extra reads.  Qualification is a user-defined
screen, not a declaration that an instrument or sample is fault-free.

This module is deliberately read-only unless ``write_qualification`` is called
explicitly.  In particular, loading a frozen reference bank does not alter it.
"""
from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
from typing import Any

import numpy as np
import pandas as pd

VERSION = "qpm-outcome-qualified-reference-1.3.0-moderate-separation"
POLICY_FILENAME = "reference_qualification_policy.json"
TABLE_FILENAME = "csa_reference_qualification.csv"
MANIFEST_FILENAME = "csa_reference_qualification_manifest.json"
CHIP_COLUMN = "ion_params_00.chip_info_chip_type"
DEFAULT_POLICY = {
    "policy_version": "allocation-gap-moderate-development-screen-20261113-1.3",
    "barcode_grouping_method": "allocation_gap",
    "minimum_reads_per_lane": {"GX5": 12_500_000, "GX7": 25_000_000, "GX8": 25_000_000, "GX9": 50_000_000},
    "dropout_ratio_to_material_median": 0.15,
    "partial_imbalance_ratio_to_material_median": 0.40,
    "absolute_dropout_read_floor": 100.0,
    "overrepresentation_ratio_to_survivor_median": 2.5,
    "minimum_barcodes_per_present_material": 2,
    "minimum_boundary_fold_gap": 5.0,
    "minimum_upper_group_barcodes": 2,
    "maximum_upper_group_fold_spread": 3.0,
    "gap_threshold_sensitivity_factors": [0.8, 1.0, 1.2],
    "minimum_log_gap_dominance": 1.5,
    "relative_low_yield_ratio": 0.40,
    "severe_relative_low_yield_ratio": 0.15,
    "expected_overrepresentation_ratio": 2.0,
    "enable_moderate_separation": True,
    "moderate_minimum_boundary_fold_gap": 2.0,
    "moderate_minimum_upper_group_barcodes": 2,
    "moderate_maximum_upper_group_fold_spread": 2.0,
    "moderate_maximum_lower_to_upper_median_ratio": 0.40,
    "moderate_ratio_sensitivity_cutoffs": [0.35, 0.40, 0.45],
    "require_all_known_sibling_observations_to_qualify": True,
}
CLASSIFIER_KEYS = (
    "dropout_ratio_to_material_median", "partial_imbalance_ratio_to_material_median",
    "absolute_dropout_read_floor", "overrepresentation_ratio_to_survivor_median",
    "barcode_grouping_method", "minimum_boundary_fold_gap", "minimum_upper_group_barcodes",
    "maximum_upper_group_fold_spread", "gap_threshold_sensitivity_factors",
    "minimum_log_gap_dominance", "relative_low_yield_ratio", "severe_relative_low_yield_ratio",
    "expected_overrepresentation_ratio",
    "enable_moderate_separation", "moderate_minimum_boundary_fold_gap",
    "moderate_minimum_upper_group_barcodes", "moderate_maximum_upper_group_fold_spread",
    "moderate_maximum_lower_to_upper_median_ratio", "moderate_ratio_sensitivity_cutoffs",
)
_READONLY_CACHE: dict[tuple, tuple[pd.DataFrame, dict]] = {}


def _json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_policy(project: Path | None = None, overrides: dict | None = None) -> dict:
    policy = copy.deepcopy(DEFAULT_POLICY)
    if project is not None:
        path = Path(project) / POLICY_FILENAME
        if path.is_file():
            # An explicit frozen threshold map is authoritative in its
            # entirety. Do not inject newly approved chips into an old bank's
            # policy when interpreting its historical qualification results.
            recorded = json.loads(path.read_text())
            policy.update(copy.deepcopy(recorded))
            # Frozen qualification policies predate allocation-aware grouping.
            # Their meaning must not silently change under a new installation.
            if "barcode_grouping_method" not in recorded:
                policy["barcode_grouping_method"] = "legacy_material_median"
            # Preserve the meaning of an existing allocation-gap reference
            # policy as well. A new analysis enables the additional branch via
            # explicit runtime overrides; reading a frozen bank does not.
            if "enable_moderate_separation" not in recorded:
                policy["enable_moderate_separation"] = False
    if overrides:
        policy.update(copy.deepcopy(overrides))
    if set(policy) - set(DEFAULT_POLICY):
        raise ValueError("Unknown reference qualification policy fields")
    for chip, minimum in policy["minimum_reads_per_lane"].items():
        if chip not in {"GX5", "GX7", "GX8", "GX9"} or not np.isfinite(minimum) or minimum <= 0:
            raise ValueError("Invalid chip read criterion")
    minimum = policy["minimum_barcodes_per_present_material"]
    if isinstance(minimum, bool) or not isinstance(minimum, int) or minimum < 2:
        raise ValueError("At least two barcodes per present material are required to assess imbalance")
    if not (0 < policy["dropout_ratio_to_material_median"] <
            policy["partial_imbalance_ratio_to_material_median"] < 1):
        raise ValueError("Invalid material-aware barcode ratios")
    if policy["absolute_dropout_read_floor"] < 0 or policy["overrepresentation_ratio_to_survivor_median"] <= 1:
        raise ValueError("Invalid absolute or high-imbalance threshold")
    _validate_grouping_policy(policy)
    return policy


def normalize_chip_type(value: Any) -> str | None:
    if value is None or pd.isna(value):
        return None
    token = re.sub(r"[\s_-]+", "", str(value).upper())
    match = re.fullmatch(r"(?:GENEXUS)?GX([0-9]+)(?:V\d+(?:\.\d+)*)?", token)
    return f"GX{match[1]}" if match else None


def lane_tokens(value: Any) -> tuple[int, ...] | None:
    """Interpret an explicit analyzed-lane token; never infer from active lanes."""
    if value is None or pd.isna(value) or isinstance(value, (bool, np.bool_)):
        return None
    text = str(value).strip()
    # Pandas can serialize a numeric single-lane field as 1.0.
    if re.fullmatch(r"[1-4]\.0", text):
        text = text[:-2]
    match = re.fullmatch(r"(?:ChipLane|lane)?([1-4](?:_[1-4])*)", text, re.I)
    if not match:
        return None
    values = tuple(int(part) for part in match[1].split("_"))
    return tuple(sorted(values)) if len(values) == len(set(values)) else None


def _known_bool(values: pd.Series) -> pd.Series:
    tokens = values.astype(str).str.strip().str.lower()
    return tokens.map({"true": True, "1": True, "yes": True,
                       "false": False, "0": False, "no": False}).astype("boolean")


def _validate_grouping_policy(policy: dict) -> None:
    if policy["barcode_grouping_method"] not in {"allocation_gap", "legacy_median", "legacy_material_median"}:
        raise ValueError("Unknown barcode grouping method")
    numeric = ("minimum_boundary_fold_gap", "maximum_upper_group_fold_spread", "minimum_log_gap_dominance",
               "relative_low_yield_ratio", "severe_relative_low_yield_ratio", "expected_overrepresentation_ratio",
               "absolute_dropout_read_floor", "dropout_ratio_to_material_median",
               "partial_imbalance_ratio_to_material_median", "overrepresentation_ratio_to_survivor_median",
               "moderate_minimum_boundary_fold_gap", "moderate_maximum_upper_group_fold_spread",
               "moderate_maximum_lower_to_upper_median_ratio")
    if any(isinstance(policy[name], (bool, np.bool_)) or not isinstance(policy[name], (int, float, np.number))
           or not np.isfinite(policy[name]) for name in numeric):
        raise ValueError("Barcode grouping thresholds must be finite numeric values")
    if (policy["minimum_boundary_fold_gap"] <= 1
            or isinstance(policy["minimum_upper_group_barcodes"], bool)
            or not isinstance(policy["minimum_upper_group_barcodes"], int)
            or policy["minimum_upper_group_barcodes"] < 2
            or policy["maximum_upper_group_fold_spread"] <= 1
            or policy["minimum_log_gap_dominance"] <= 1
            or not 0 < policy["severe_relative_low_yield_ratio"] < policy["relative_low_yield_ratio"] < 1
            or policy["expected_overrepresentation_ratio"] <= 1
            or policy["absolute_dropout_read_floor"] < 0):
        raise ValueError("Invalid allocation-gap screening thresholds")
    sensitivity = policy["gap_threshold_sensitivity_factors"]
    if (not isinstance(sensitivity, (list, tuple)) or len(sensitivity) < 3
            or any(not np.isfinite(x) or x <= 0 for x in sensitivity)
            or min(sensitivity) >= 1 or max(sensitivity) <= 1 or 1.0 not in sensitivity):
        raise ValueError("Gap sensitivity must bracket the prespecified primary threshold")
    if (not isinstance(policy["enable_moderate_separation"], (bool, np.bool_))
            or policy["moderate_minimum_boundary_fold_gap"] <= 1
            or isinstance(policy["moderate_minimum_upper_group_barcodes"], (bool, np.bool_))
            or not isinstance(policy["moderate_minimum_upper_group_barcodes"], (int, np.integer))
            or policy["moderate_minimum_upper_group_barcodes"] < 2
            or policy["moderate_maximum_upper_group_fold_spread"] <= 1
            or not 0 < policy["moderate_maximum_lower_to_upper_median_ratio"] < 1):
        raise ValueError("Invalid moderate-separation screening thresholds")
    cutoffs = policy["moderate_ratio_sensitivity_cutoffs"]
    if (not isinstance(cutoffs, (list, tuple)) or len(cutoffs) < 3
            or any(isinstance(x, (bool, np.bool_)) or not isinstance(x, (int, float, np.number))
                   or not np.isfinite(x) or not 0 < x < 1 for x in cutoffs)
            or len(set(cutoffs)) != len(cutoffs)
            or policy["moderate_maximum_lower_to_upper_median_ratio"] not in cutoffs
            or min(cutoffs) >= policy["moderate_maximum_lower_to_upper_median_ratio"]
            or max(cutoffs) <= policy["moderate_maximum_lower_to_upper_median_ratio"]):
        raise ValueError("Moderate sensitivity must uniquely include and bracket the primary ratio cutoff")


def _allocation_weights(group: pd.DataFrame) -> tuple[np.ndarray | None, str, str]:
    """Only an explicitly validated, sourced allocation may alter comparisons.

    All fields are pre-QPM planning inputs. Presence of an unverified or partial
    allocation is an unresolved configuration, not permission to assume equal.
    Weights may be fractions or proportional positive allocations; the
    normalized expectation is always a within-comparison-group read share.
    """
    aliases = ("expected_read_share", "expected_allocation", "expected_pooling_fraction", "planned_read_fraction")
    provided = [name for name in aliases if name in group and group[name].notna().any()]
    if not provided:
        return np.ones(len(group)), "equal_assumed", "No validated allocation recorded; equal share is a screening assumption."
    valid_flag = _known_bool(group.get("expected_allocation_validated", pd.Series(pd.NA, index=group.index)))
    source = group.get("expected_allocation_source", group.get("expected_read_share_source", pd.Series("", index=group.index)))
    source = source.fillna("").astype(str).str.strip()
    if not valid_flag.eq(True).fillna(False).all() or source.eq("").any():
        return None, "unverified_allocation", "Explicit allocation lacks row-complete validation and source provenance."
    arrays = [pd.to_numeric(group[name], errors="coerce").to_numpy(dtype=float) for name in provided]
    if any(not np.isfinite(x).all() or (x <= 0).any() or not np.isfinite(x.sum()) or x.sum() <= 0 for x in arrays):
        return None, "invalid_allocation", "Explicit allocation is incomplete, nonfinite, nonpositive or nonnumeric."
    shares = [x / x.sum() for x in arrays]
    if any(not np.isfinite(x).all() or (x <= 0).any() for x in shares):
        return None, "invalid_allocation", "Allocation dynamic range cannot be safely normalized."
    if any(not np.allclose(x, shares[0], rtol=1e-6, atol=1e-9) for x in shares[1:]):
        return None, "conflicting_allocation", "Recorded allocation fields disagree after normalization."
    return arrays[0], "validated_expected_allocation", "; ".join(sorted(set(source)))


def _gap_split(values: np.ndarray, threshold: float, policy: dict) -> tuple[int | None, float, str]:
    """Find one dominant, coherent upper-tail boundary; never force two groups.

    Values are sorted allocation-adjusted reads. A one-read pseudocount is used
    only for finite gap arithmetic at zero, not as invented observed reads.
    """
    if len(values) < policy["minimum_upper_group_barcodes"] + 1:
        return None, np.nan, "too_few_comparison_barcodes"
    positive = np.maximum(values, 1.0)
    log_gaps = np.log10(positive[1:]) - np.log10(positive[:-1])
    if not len(log_gaps) or not np.isfinite(log_gaps).all():
        return None, np.nan, "invalid_gap_values"
    boundary = int(np.argmax(log_gaps)) + 1
    gap = float(10 ** min(log_gaps[boundary - 1], 300))
    if gap < threshold:
        return None, gap, "no_strong_gap"
    upper = values[boundary:]
    if len(upper) < policy["minimum_upper_group_barcodes"]:
        return None, gap, "upper_group_lacks_two_comparators"
    if upper[0] <= 0 or upper[-1] / upper[0] > policy["maximum_upper_group_fold_spread"]:
        return None, gap, "upper_group_not_coherent"
    others = np.delete(log_gaps, boundary - 1)
    next_gap = float(np.max(others)) if len(others) else 0.0
    if next_gap > 0 and log_gaps[boundary - 1] / next_gap < policy["minimum_log_gap_dominance"]:
        return None, gap, "competing_gap_boundaries"
    return boundary, gap, "dominant_allocation_normalized_gap"


def _moderate_candidates(values: np.ndarray, ratio_cutoff: float, policy: dict) -> list[dict]:
    """Enumerate outcome-only splits; an upper comparator is not healthy truth.

    The boundary is a lower-group size in ascending allocation-adjusted yield
    order. All lower values must be deficient relative to the upper median;
    a low group need not be a minority. One-read flooring is limited to gap
    arithmetic, exactly as in the existing strong-gap branch.
    """
    if (not np.isfinite(values).all() or (values < 0).any()
            or len(values) < policy["moderate_minimum_upper_group_barcodes"] + 1):
        return []
    candidates = []
    for boundary in range(1, len(values) - policy["moderate_minimum_upper_group_barcodes"] + 1):
        upper = values[boundary:]
        if upper[0] <= 0:
            continue
        spread = float(upper[-1] / upper[0])
        if spread > policy["moderate_maximum_upper_group_fold_spread"]:
            continue
        gap = float(upper[0] / max(float(values[boundary - 1]), 1.0))
        if not np.isfinite(gap) or gap < policy["moderate_minimum_boundary_fold_gap"]:
            continue
        reference = float(np.median(upper))
        low_fraction = float(values[boundary - 1] / reference)
        if not np.isfinite(low_fraction) or low_fraction > ratio_cutoff:
            continue
        candidates.append(dict(boundary=boundary, boundary_fold_gap=gap,
                               upper_group_fold_spread=spread, upper_group_median_reads=reference,
                               lower_max_to_upper_median=low_fraction))
    return candidates


def _moderate_split(values: np.ndarray, policy: dict) -> tuple[int | None, dict]:
    """Accept only a unique, unchanged split across prespecified cutoffs.

    A split seen only at a sensitivity cutoff also makes the decision
    unresolved. It cannot silently fall through to a different asserted split
    or certify provisional comparators through the share-based fallback.
    """
    cutoffs = sorted(float(x) for x in policy["moderate_ratio_sensitivity_cutoffs"])
    candidates = {cutoff: _moderate_candidates(values, cutoff, policy) for cutoff in cutoffs}
    primary = candidates[float(policy["moderate_maximum_lower_to_upper_median_ratio"])]
    boundaries = {cutoff: [item["boundary"] for item in items] for cutoff, items in candidates.items()}
    stable = len(primary) == 1 and all(indices == [primary[0]["boundary"]] for indices in boundaries.values())
    audit = dict(moderate_candidate_splits=_json(boundaries[float(policy["moderate_maximum_lower_to_upper_median_ratio"])]),
                 moderate_sensitivity_splits=_json({f"{key:.12g}": value for key, value in boundaries.items()}),
                 moderate_split_stable=bool(stable),
                 moderate_split_status=("accepted" if stable else "unstable_or_ambiguous" if any(boundaries.values()) else "no_supported_split"))
    if not stable:
        return None, audit
    chosen = primary[0]
    audit.update(moderate_selected_split_size=int(chosen["boundary"]),
                 moderate_boundary_fold_gap=chosen["boundary_fold_gap"],
                 moderate_upper_group_fold_spread=chosen["upper_group_fold_spread"],
                 moderate_upper_group_median_reads=chosen["upper_group_median_reads"],
                 moderate_lower_max_to_upper_median=chosen["lower_max_to_upper_median"])
    return int(chosen["boundary"]), audit


def classify_barcode_outcomes(barcodes: pd.DataFrame, config: dict | None = None) -> pd.DataFrame:
    """Freeze outcome groups before QPM using an auditable development screen.

    ``grouping_label`` is the scientific interpretation. ``outcome_class``
    retains transport-compatible names used by old report counts: ``dropout``
    now means an *apparent near-zero screen*, ``partial_imbalance`` a relative
    low-yield candidate, and ``surviving`` a provisional comparator, not healthy.
    No candidate is a confirmed dropout or measured pipetting fault. Historical
    confirmation is a separate, strictly prior/outcome-only analysis.

    The strong-gap branch retains its original rules. The default moderate
    branch adds a coherent-upper-group comparison only when a unique split
    survives the prespecified ratio sensitivity cutoffs. Ambiguous candidates
    remain unresolved rather than being rescued by the expected-share screen.
    Set ``enable_moderate_separation=False`` to replay pre-moderate grouping.

    Set ``barcode_grouping_method=legacy_material_median`` to replay the old
    algorithm exactly, including its old high/low combined affected labels.
    """
    policy = copy.deepcopy(DEFAULT_POLICY)
    policy.update(copy.deepcopy({k: v for k, v in (config or {}).items() if k in CLASSIFIER_KEYS}))
    _validate_grouping_policy(policy)
    if policy["barcode_grouping_method"] in {"legacy_median", "legacy_material_median"}:
        return _legacy_classify_barcode_outcomes(barcodes, policy)
    target = barcodes.reset_index(drop=True).copy()
    for name, default in {"observation_id": "", "is_control": pd.NA,
                          "material_type": "UNKNOWN", "read_count": np.nan}.items():
        if name not in target:
            target[name] = default
    target["is_control"] = _known_bool(target["is_control"])
    target["material_type"] = target["material_type"].fillna("UNKNOWN").astype(str).str.strip().str.upper()
    target["read_count"] = pd.to_numeric(target["read_count"], errors="coerce")
    target.loc[~np.isfinite(target["read_count"]) | target["read_count"].lt(0), "read_count"] = np.nan
    # Preserve the original supplied share separately from derived normalized
    # output. Re-reading our own exported rows must not reinterpret assumed
    # equal shares as newly recorded, unverified planning input. A caller that
    # intentionally edits an allocation should edit the recorded input field
    # (and its validation/source), not the derived display column.
    recorded = target.get("expected_read_share", pd.Series(np.nan, index=target.index)).astype(object).copy()
    if "expected_read_share_is_derived" in target:
        derived = _known_bool(target["expected_read_share_is_derived"]).eq(True).fillna(False)
        if "recorded_expected_read_share" not in target and derived.any():
            raise ValueError("Derived expected shares lack their recorded-input provenance column")
        recorded.loc[derived] = target.loc[derived, "recorded_expected_read_share"]
    target["_input_expected_read_share"] = recorded
    target["recorded_expected_read_share"] = recorded
    target["expected_read_share_is_derived"] = True
    defaults = {
        "outcome_class": "unresolved", "grouping_label": "unresolved", "path_status": "unresolved",
        "grouping_method": "allocation_gap", "grouping_policy_version": DEFAULT_POLICY["policy_version"],
        "grouping_reason": "unknown_material_control_planning_or_read_count", "allocation_basis": "unresolved",
        "allocation_provenance": "", "expected_read_share": np.nan, "representation_ratio": np.nan,
        "allocation_normalized_reads": np.nan, "relative_to_material_median": np.nan,
        "relative_to_comparison_median": np.nan, "dropout_threshold_reads": np.nan,
        "apparent_dropout": False, "near_zero_candidate": False, "confirmed_dropout": False,
        "severe_relative_low_yield": False, "gap_fold": np.nan, "gap_stable": False,
        "grouping_branch": "not_evaluated", "moderate_split_status": "not_evaluated",
        "moderate_candidate_splits": "[]", "moderate_sensitivity_splits": "{}",
        "moderate_split_stable": False, "moderate_selected_split_size": np.nan,
        "moderate_boundary_fold_gap": np.nan, "moderate_upper_group_fold_spread": np.nan,
        "moderate_upper_group_median_reads": np.nan, "moderate_lower_max_to_upper_median": np.nan,
        "historical_confirmation_status": "not_evaluated",
        "grouping_validation_status": "development_thresholds_not_cohort_validated",
    }
    for name, default in defaults.items():
        target[name] = default
    controls = target["is_control"].eq(True).fillna(False)
    target.loc[controls, ["outcome_class", "grouping_label", "grouping_reason"]] = ["control", "control", "control_excluded"]
    planning_status = pd.Series("planned", index=target.index)
    for column in ("is_planned", "planned"):
        if column in target:
            flag = _known_bool(target[column])
            planning_status.loc[flag.isna() & planning_status.ne("unplanned")] = "unresolved"
            planning_status.loc[flag.eq(False).fillna(False)] = "unplanned"
    planned = planning_status.eq("planned")
    if "planned_status_source" not in target:
        target["planned_status_source"] = "explicit_planning_flag" if any(name in barcodes for name in ("is_planned", "planned")) else "planned_barcode_input_table"
    target["planning_status"] = planning_status
    target["is_planned"] = planning_status.map({"planned": True, "unplanned": False, "unresolved": pd.NA}).astype("boolean")
    target.loc[~planned & ~controls, "grouping_reason"] = "unplanned_or_unknown_planning_status_excluded"
    usable = (target["is_control"].eq(False).fillna(False) & planned
              & target["material_type"].isin(["DNA", "RNA"]) & target["read_count"].notna())
    target["grouping_eligible"] = usable
    keys = ["observation_id", "material_type"]
    # Only explicit biological/protocol comparison strata, never identifiers,
    # locations, wells, merged pools or QPM-derived fields.
    for column in ("barcode_comparison_group", "assay_type", "assay_name", "panel_name", "protocol_id"):
        if column in target and target[column].notna().any():
            keys.append(column)
    for _, group in target[usable].groupby(keys, sort=False, dropna=False):
        indices = group.index
        counts = group["read_count"].to_numpy(dtype=float)
        median = float(np.median(counts))
        target.loc[indices, "relative_to_material_median"] = counts / median if median > 0 else np.nan
        inputs = group.copy()
        inputs["expected_read_share"] = inputs["_input_expected_read_share"]
        weights, basis, provenance = _allocation_weights(inputs)
        target.loc[indices, "allocation_basis"] = basis
        target.loc[indices, "allocation_provenance"] = provenance
        if weights is None:
            target.loc[indices, "grouping_reason"] = basis
            continue
        shares = weights / weights.sum()
        adjusted = counts / (shares * len(group))
        if not np.isfinite(adjusted).all():
            target.loc[indices, "grouping_reason"] = "nonfinite_allocation_normalized_reads"
            continue
        total = float(counts.sum())
        if not np.isfinite(total):
            target.loc[indices, "grouping_reason"] = "nonfinite_group_total"
            continue
        ratios = (counts / total) / shares if total > 0 else np.full(len(group), np.nan)
        target.loc[indices, "expected_read_share"] = shares
        target.loc[indices, "representation_ratio"] = ratios
        target.loc[indices, "allocation_normalized_reads"] = adjusted
        floor = float(policy["absolute_dropout_read_floor"])
        target.loc[indices, "dropout_threshold_reads"] = floor
        near_zero = (counts < floor) | (counts == 0)
        target.loc[indices, "near_zero_candidate"] = near_zero
        target.loc[indices, "severe_relative_low_yield"] = ratios < policy["severe_relative_low_yield_ratio"]
        if len(group) < 2:
            target.loc[indices, "grouping_reason"] = "fewer_than_two_comparable_barcodes"
            continue
        if not total > 0:
            target.loc[indices, ["outcome_class", "grouping_label", "path_status", "grouping_reason"]] = [
                "dropout", "low_yield_candidate", "failed", "all_comparable_barcodes_near_zero_no_internal_comparator"]
            target.loc[indices, "apparent_dropout"] = True
            target.loc[indices, "grouping_branch"] = "near_zero_only"
            continue
        order = np.argsort(adjusted, kind="stable")
        sorted_values = adjusted[order]
        split, gap, reason = _gap_split(sorted_values, float(policy["minimum_boundary_fold_gap"]), policy)
        target.loc[indices, "gap_fold"] = gap
        stable = split is not None and all(
            _gap_split(sorted_values, policy["minimum_boundary_fold_gap"] * factor, policy)[0] == split
            for factor in policy["gap_threshold_sensitivity_factors"])
        target.loc[indices, "gap_stable"] = stable
        low = np.zeros(len(group), dtype=bool)
        high = np.zeros(len(group), dtype=bool)
        if stable:
            low[order[:split]] = True
            reference = float(np.median(adjusted[~low]))
            target.loc[indices, "relative_to_comparison_median"] = adjusted / reference
            reason = "stable_strong_allocation_normalized_gap"
            target.loc[indices, "grouping_branch"] = "strong_gap"
            target.loc[indices, "moderate_split_status"] = "not_needed_strong_gap"
        elif split is not None or reason in {"upper_group_not_coherent", "competing_gap_boundaries"}:
            # Do not turn a rejected two-group split into a different asserted
            # split via a median fallback. Near-zero values remain explicit.
            target.loc[indices, "grouping_reason"] = "unstable_or_ambiguous_strong_gap"
            target.loc[indices, "grouping_branch"] = "unresolved_strong_gap"
            target.loc[indices, "moderate_split_status"] = "not_attempted_strong_gap_ambiguous"
            nz_indices = indices[near_zero]
            target.loc[nz_indices, ["outcome_class", "grouping_label", "path_status"]] = ["dropout", "low_yield_candidate", "failed"]
            target.loc[nz_indices, "apparent_dropout"] = True
            continue
        else:
            moderate_boundary = None
            target.loc[indices, "moderate_split_status"] = "disabled"
            if policy["enable_moderate_separation"]:
                moderate_boundary, moderate_audit = _moderate_split(sorted_values, policy)
                for name, value in moderate_audit.items():
                    target.loc[indices, name] = value
                if moderate_audit["moderate_split_status"] == "unstable_or_ambiguous":
                    target.loc[indices, "grouping_branch"] = "unresolved_moderate_separation"
                    target.loc[indices, "grouping_reason"] = "unstable_or_ambiguous_moderate_separation"
                    nz_indices = indices[near_zero]
                    target.loc[nz_indices, ["outcome_class", "grouping_label", "path_status"]] = ["dropout", "low_yield_candidate", "failed"]
                    target.loc[nz_indices, "apparent_dropout"] = True
                    continue
            if moderate_boundary is not None:
                low[order[:moderate_boundary]] = True
                reference = float(np.median(adjusted[~low]))
                target.loc[indices, "relative_to_comparison_median"] = adjusted / reference
                target.loc[indices, "grouping_branch"] = "moderate_separation"
                reason = "stable_moderate_allocation_normalized_separation"
            else:
                # Share-based screening does not assume the material median is
                # healthy. It is used only if neither branch has a plausible
                # but unstable/ambiguous split; near-zero remains separate.
                low = ratios < float(policy["relative_low_yield_ratio"])
                high = (ratios >= float(policy["expected_overrepresentation_ratio"])) & ~low
                if reason == "upper_group_lacks_two_comparators" and not near_zero.any():
                    # A lone upper outlier cannot establish that all lower
                    # samples failed. Keep high and low directions separate.
                    low[:] = False
                target.loc[indices, "grouping_branch"] = "expected_share"
                reason = "expected_allocation_relative_share_screen_no_stable_gap"
        low |= near_zero
        high &= ~low
        target.loc[indices, ["outcome_class", "grouping_label", "path_status", "grouping_reason"]] = [
            "surviving", "comparison_candidate", "survivor", reason]
        target.loc[indices[high], ["outcome_class", "grouping_label", "path_status"]] = [
            "overrepresented", "overrepresented_candidate", "overrepresented"]
        target.loc[indices[low], ["outcome_class", "grouping_label", "path_status"]] = [
            "partial_imbalance", "low_yield_candidate", "failed"]
        target.loc[indices[near_zero], "outcome_class"] = "dropout"
        target.loc[indices[near_zero], "apparent_dropout"] = True
    if "_input_expected_read_share" in target:
        target = target.drop(columns="_input_expected_read_share")
    return target


def _legacy_classify_barcode_outcomes(barcodes: pd.DataFrame, config: dict | None = None) -> pd.DataFrame:
    """The plugin's exact DNA/RNA outcome algorithm, without positional mapping.

    This helper is also suitable for the plugin so screening and displayed
    barcode labels cannot acquire different definitions.  Supplied legacy
    ``apparent_dropout`` labels are never trusted as the full imbalance screen.
    """
    policy = {**DEFAULT_POLICY, **{k: v for k, v in (config or {}).items() if k in CLASSIFIER_KEYS}}
    # Callers often concatenate material/observation tables while retaining
    # overlapping pandas indices. Classification writes must remain row-local.
    target = barcodes.reset_index(drop=True).copy()
    for name, default in {"observation_id": "", "is_control": pd.NA,
                          "material_type": "UNKNOWN", "read_count": np.nan}.items():
        if name not in target:
            target[name] = default
    target["is_control"] = _known_bool(target["is_control"])
    target["read_count"] = pd.to_numeric(target["read_count"], errors="coerce")
    target.loc[~np.isfinite(target["read_count"]) | target["read_count"].lt(0), "read_count"] = np.nan
    target["material_type"] = target["material_type"].fillna("UNKNOWN").astype(str).str.upper().str.strip()
    target["outcome_class"] = "unresolved"
    target.loc[target["is_control"].fillna(False), "outcome_class"] = "control"
    target["relative_to_material_median"] = np.nan
    target["dropout_threshold_reads"] = np.nan
    target["apparent_dropout"] = False
    usable = (target["is_control"].eq(False).fillna(False) &
              target["material_type"].isin(["DNA", "RNA"]) & target["read_count"].notna())
    for _, group in target[usable].groupby(["observation_id", "material_type"], sort=False):
        median = float(group["read_count"].median())
        threshold = max(float(policy["absolute_dropout_read_floor"]),
                        float(policy["dropout_ratio_to_material_median"]) * median)
        partial = float(policy["partial_imbalance_ratio_to_material_median"]) * median
        target.loc[group.index, "relative_to_material_median"] = group["read_count"] / median if median > 0 else np.nan
        target.loc[group.index, "dropout_threshold_reads"] = threshold
        target.loc[group.index, "outcome_class"] = "surviving"
        nonlow = group.loc[group["read_count"].ge(max(threshold, partial)), "read_count"]
        high_reference = float(nonlow.median()) if len(nonlow) else np.nan
        if np.isfinite(high_reference) and high_reference > 0:
            high = group["read_count"] > float(policy["overrepresentation_ratio_to_survivor_median"]) * high_reference
            target.loc[group.index[high], "outcome_class"] = "overrepresented"
        target.loc[group.index[group["read_count"] < partial], "outcome_class"] = "partial_imbalance"
        dropout = group.index[group["read_count"] < threshold]
        target.loc[dropout, "outcome_class"] = "dropout"
        target.loc[dropout, "apparent_dropout"] = True
    target["path_status"] = np.where(
        target["outcome_class"].isin(["dropout", "partial_imbalance", "overrepresented"]), "failed",
        np.where(target["outcome_class"].eq("surviving"), "survivor", "unresolved"))
    return target


def _barcode_screen(group: pd.DataFrame, policy: dict) -> dict:
    if group.empty:
        return dict(noncontrol_barcode_count=0, dropout_barcode_count=0, partial_imbalance_barcode_count=0,
                    overrepresented_barcode_count=0, unresolved_barcode_count=0,
                    barcode_screen_status="unresolved", barcode_screen_reasons="no_planned_barcode_rows")
    known_control = group["is_control"].fillna(False)
    samples = group[~known_control]
    if policy.get("barcode_grouping_method") == "allocation_gap" and "planning_status" in samples:
        # Excluded unplanned samples cannot fail a run's balance screen, while
        # unknown planning status must not silently certify a passing bank.
        samples = samples[samples.planning_status.ne("unplanned")]
    reasons = []
    if not len(samples):
        reasons.append("no_noncontrol_samples")
    if samples["is_control"].isna().any():
        reasons.append("unknown_control_status")
    if "planning_status" in samples and samples.planning_status.eq("unresolved").any():
        reasons.append("unknown_planning_status")
    unknown_material = ~samples["material_type"].isin(["DNA", "RNA"])
    if unknown_material.any():
        reasons.append("unknown_sample_material")
    if samples["read_count"].isna().any():
        reasons.append("missing_or_invalid_sample_read_counts")
    key = "planned_order" if "planned_order" in samples else "barcode_id" if "barcode_id" in samples else None
    if key and samples[key].duplicated().any():
        reasons.append("duplicate_planned_barcode_rows")
    for material, rows in samples[samples["material_type"].isin(["DNA", "RNA"])].groupby("material_type"):
        if len(rows) < policy["minimum_barcodes_per_present_material"]:
            reasons.append(f"{material.lower()}_imbalance_not_assessable_fewer_than_two_samples")
    counts = {kind: int(samples["outcome_class"].eq(kind).sum())
              for kind in ["dropout", "partial_imbalance", "overrepresented", "unresolved"]}
    if counts["unresolved"] and policy.get("barcode_grouping_method") == "allocation_gap":
        reasons.append("unresolved_barcode_grouping")
    failed = bool(sum(counts[k] for k in ["dropout", "partial_imbalance", "overrepresented"]))
    if failed:
        reasons.append("sample_dropout_or_imbalance")
    return dict(noncontrol_barcode_count=len(samples), dropout_barcode_count=counts["dropout"],
                partial_imbalance_barcode_count=counts["partial_imbalance"],
                overrepresented_barcode_count=counts["overrepresented"],
                unresolved_barcode_count=counts["unresolved"],
                barcode_screen_status="failed" if failed else "unresolved" if reasons else "passed",
                barcode_screen_reasons=";".join(dict.fromkeys(reasons)))


def build_reference_qualification(core: pd.DataFrame, barcodes: pd.DataFrame,
                                  policy: dict | None = None) -> pd.DataFrame:
    """Return one auditable qualification row per retained CSA observation.

    Bad/missing sibling observations veto the *historical physical run*, but do
    not change the target's own absolute low-read flag.  Cross-instrument and
    same-instrument references must both use ``reference_eligible``; target
    profiles must not be filtered by this field.
    """
    policy = load_policy(overrides=policy)
    required = {"observation_id", "physical_run_id", "chip_lane", "total_reads"}
    if not required <= set(core):
        raise ValueError("Core dataset lacks required qualification identifiers or outcomes")
    if core["observation_id"].duplicated().any() or core["observation_id"].isna().any():
        raise ValueError("Qualification requires unique nonmissing observation IDs")
    classified = classify_barcode_outcomes(barcodes, policy)
    groups = {key: rows for key, rows in classified.groupby("observation_id", sort=False)}
    rows = []
    for _, record in core.iterrows():
        chip = normalize_chip_type(record.get(CHIP_COLUMN, record.get("chip_type")))
        lanes = lane_tokens(record.get("chip_lane"))
        scope = record.get("analysis_lane_scope")
        scope = str(scope).strip().lower() if pd.notna(scope) else None
        expected_scope = "combined_multilane" if lanes and len(lanes) > 1 else "single_lane"
        scope_conflict = bool(scope not in {None, "", expected_scope})
        valid_scope = bool(lanes and not scope_conflict)
        reads = pd.to_numeric(pd.Series([record.get("total_reads")]), errors="coerce").iloc[0]
        valid_reads = bool(pd.notna(reads) and np.isfinite(reads) and reads >= 0)
        minimum = policy["minimum_reads_per_lane"].get(chip)
        threshold = minimum * len(lanes) if minimum is not None and valid_scope else np.nan
        criterion_known = bool(np.isfinite(threshold) and valid_reads)
        low = bool(reads < threshold) if criterion_known else pd.NA
        screen = _barcode_screen(groups.get(record["observation_id"], classified.iloc[:0]), policy)
        reasons = []
        if chip is None:
            reasons.append("unresolved_chip_type")
        elif minimum is None:
            reasons.append("chip_type_without_user_approved_read_criterion")
        if not lanes:
            reasons.append("unresolved_analyzed_lane_scope")
        if scope_conflict:
            reasons.append("conflicting_analysis_lane_scope")
        if not valid_reads:
            reasons.append("missing_or_invalid_total_reads")
        if criterion_known and low:
            reasons.append("below_chip_lane_total_read_criterion")
        if screen["barcode_screen_reasons"]:
            reasons.extend(screen["barcode_screen_reasons"].split(";"))
        local_pass = criterion_known and not low and screen["barcode_screen_status"] == "passed"
        failed = (criterion_known and low) or screen["barcode_screen_status"] == "failed"
        physical = record.get("physical_run_id")
        if pd.isna(physical) or str(physical).strip() == "":
            reasons.append("unresolved_physical_run_id")
            local_pass = False
        rows.append(dict(
            observation_id=record["observation_id"], physical_run_id=physical,
            archive_id=record.get("archive_id"), instrument_id=record.get("instrument_id"),
            chip_lane=record.get("chip_lane"), chip_type=chip,
            evaluated_lane_tokens="_".join(map(str, lanes)) if lanes else "",
            evaluated_lane_count=len(lanes) if valid_scope else np.nan,
            analysis_lane_scope=scope or (expected_scope if lanes else "unresolved"),
            analyzed_lane_scope_source="retained_CSA_analyzed_lane_token",
            scope_validation="analysis_token_only_not_full_run_active_lanes" if valid_scope else "unresolved",
            numerator_scope_note="One retained CSA canonical total over its analyzed lanes; active physical-run lanes may differ; no cross-archive sums.",
            total_reads_value=float(reads) if valid_reads else np.nan,
            total_reads_source_file=record.get("total_reads__source_file", "canonical_retained_dataset"),
            total_reads_source_field=record.get("total_reads__source_field", "total_reads"),
            total_reads_threshold=threshold,
            reads_fraction_of_threshold=float(reads / threshold) if criterion_known else np.nan,
            total_read_criterion_status="below_threshold" if criterion_known and low else "passed" if criterion_known else "unresolved",
            low_performance_trigger=low, **screen,
            observation_reference_eligible=bool(local_pass),
            observation_qualification_status="passed" if local_pass else "failed" if failed else "unresolved",
            observation_qualification_reasons=";".join(dict.fromkeys(reasons)),
            qualification_policy_version=policy["policy_version"], qualification_code_version=VERSION,
        ))
    result = pd.DataFrame(rows)
    if result.empty:
        return result
    result["low_performance_trigger"] = result["low_performance_trigger"].astype("boolean")
    result["reference_eligible"] = result["observation_reference_eligible"]
    result["qualification_status"] = result["observation_qualification_status"]
    result["qualification_reasons"] = result["observation_qualification_reasons"]
    result["known_physical_run_observations"] = 1
    result["physical_run_scope_notes"] = "Only retained, available observation scopes are known; missing uncollected lanes are not certified."
    for _, group in result.groupby("physical_run_id", dropna=False, sort=False):
        result.loc[group.index, "known_physical_run_observations"] = len(group)
        veto = []
        if group["chip_type"].dropna().nunique() > 1:
            veto.append("conflicting_chip_types_within_physical_run")
        # Identical positive totals on disjoint lane exports may be duplicated
        # whole-run values. Never silently count them as independent numerators.
        for _, identical in group[group.total_reads_value.gt(0)].groupby("total_reads_value"):
            sets = [set(lane_tokens(v) or ()) for v in identical.chip_lane]
            if any(a and b and a.isdisjoint(b) for i, a in enumerate(sets) for b in sets[i + 1:]):
                reason = "identical_total_reads_on_disjoint_lane_scopes_unresolved"
                veto.append(reason)
                # A suspected whole-run numerator repeated in separate lane
                # exports is not a passing per-lane outcome either.  Retain
                # the original value for audit, but withhold its absolute call.
                indices = identical.index
                result.loc[indices, "total_read_criterion_status"] = "unresolved"
                result.loc[indices, "low_performance_trigger"] = pd.NA
                result.loc[indices, "reads_fraction_of_threshold"] = np.nan
                result.loc[indices, "scope_validation"] = "unresolved_duplicated_total_read_numerator_on_disjoint_scopes"
                result.loc[indices, "observation_reference_eligible"] = False
                status = np.where(result.loc[indices, "barcode_screen_status"].eq("failed"), "failed", "unresolved")
                result.loc[indices, "observation_qualification_status"] = status
                result.loc[indices, "qualification_status"] = status
                for idx in indices:
                    result.loc[idx, "observation_qualification_reasons"] = ";".join(filter(None, [result.loc[idx, "observation_qualification_reasons"], reason]))
        group = result.loc[group.index]
        if (policy["require_all_known_sibling_observations_to_qualify"] and len(group) > 1
                and not group.observation_reference_eligible.all()):
            if group.observation_qualification_status.eq("failed").any():
                veto.append("physical_run_has_failed_sibling_observation")
            if group.observation_qualification_status.eq("unresolved").any():
                veto.append("physical_run_has_unresolved_sibling_observation")
        if veto:
            result.loc[group.index, "reference_eligible"] = False
            for idx in group.index:
                result.loc[idx, "qualification_reasons"] = ";".join(dict.fromkeys(filter(None, [*result.loc[idx, "observation_qualification_reasons"].split(";"), *veto])))
                if result.loc[idx, "qualification_status"] == "passed":
                    result.loc[idx, "qualification_status"] = "excluded_by_physical_run_guard"
    return result


def qualification_summary(table: pd.DataFrame) -> dict:
    if table.empty:
        return {"observations": 0, "reference_eligible_observations": 0, "reference_eligible_physical_runs": 0}
    eligible = table[table.reference_eligible]
    return {
        "observations": len(table),
        "physical_runs": int(table.physical_run_id.nunique()),
        "reference_eligible_observations": len(eligible),
        "reference_eligible_physical_runs": int(eligible.physical_run_id.nunique()),
        "reference_eligible_instruments": int(eligible.instrument_id.nunique()),
        "below_chip_lane_read_criterion": int(table.low_performance_trigger.fillna(False).sum()),
        "unresolved_chip_lane_read_criterion": int(table.low_performance_trigger.isna().sum()),
        "sample_dropout_or_imbalance_observations": int(table.barcode_screen_status.eq("failed").sum()),
        "unresolved_barcode_screen_observations": int(table.barcode_screen_status.eq("unresolved").sum()),
        "qualification_status_counts": {str(k): int(v) for k, v in table.qualification_status.value_counts().items()},
        "chip_type_counts": {str(k): int(v) for k, v in table.chip_type.value_counts(dropna=False).items()},
    }


def load_reference_qualification(project: Path, overrides: dict | None = None) -> tuple[pd.DataFrame, dict]:
    """Read inputs and build qualification; never modify a bank or a target view."""
    project = Path(project)
    policy = load_policy(project, overrides)
    core_path = project / "csa_ml_dataset.parquet"
    bars_path = project / "qpm_failure_examples" / "dna_rna_barcode_counts.csv"
    policy_hash = hashlib.sha256(_json(policy).encode()).hexdigest()
    def signature(path: Path) -> tuple:
        if not path.is_file():
            return (str(path.absolute()), None, None)
        status = path.stat()
        return (str(path.absolute()), status.st_size, status.st_mtime_ns)
    cache_key = (VERSION, signature(core_path), signature(bars_path), policy_hash)
    if cache_key in _READONLY_CACHE:
        table, metadata = _READONLY_CACHE[cache_key]
        # Callers may annotate their target view. Never let that annotation
        # mutate the cached historical qualification of another diagnostic.
        return table.copy(deep=True), json.loads(json.dumps(metadata))
    core = pd.read_parquet(core_path)
    barcodes = pd.read_csv(bars_path) if bars_path.is_file() else pd.DataFrame()
    frame = build_reference_qualification(core, barcodes, policy)
    metadata = {
        "version": VERSION, "policy": policy,
        "policy_sha256": policy_hash,
        "input_sha256": {"csa_ml_dataset.parquet": file_sha256(core_path),
                         "dna_rna_barcode_counts.csv": file_sha256(bars_path) if bars_path.is_file() else None},
        "code_sha256": file_sha256(Path(__file__)),
        "summary": qualification_summary(frame),
        "scope_warning": "Thresholds are evaluated on each retained CSA's analyzed lanes. Physical-run active lanes are not substituted and archived totals are never summed.",
        "interpretation": "User-defined outcome-qualified historical reference, not confirmed fault-free controls. Applies only to historical references, never to whether a target can be diagnosed or to predictive-model training inclusion.",
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    if len(_READONLY_CACHE) >= 4:
        _READONLY_CACHE.pop(next(iter(_READONLY_CACHE)))
    _READONLY_CACHE[cache_key] = (frame.copy(deep=True), json.loads(json.dumps(metadata)))
    return frame, metadata


def write_qualification(output: Path, table: pd.DataFrame, metadata: dict) -> None:
    """Explicit writer for a new versioned bank/report directory only."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    temporary = output / (TABLE_FILENAME + ".partial")
    table.to_csv(temporary, index=False)
    temporary.replace(output / TABLE_FILENAME)
    metadata = {**metadata, "table_sha256": file_sha256(output / TABLE_FILENAME)}
    temporary = output / (MANIFEST_FILENAME + ".partial")
    temporary.write_text(json.dumps(metadata, indent=2, allow_nan=False))
    temporary.replace(output / MANIFEST_FILENAME)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    table, metadata = load_reference_qualification(args.project)
    write_qualification(args.output, table, metadata)
    print(json.dumps(metadata["summary"], indent=2))


if __name__ == "__main__":
    main()
