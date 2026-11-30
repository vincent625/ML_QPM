"""Descriptive waveform ranking, independent of replication/significance gates.

Ranks outcome-defined affected paths only. These distances prioritize review;
they are not calibrated anomaly probabilities or causal failure onsets.
"""
from __future__ import annotations

import json
import numpy as np
import pandas as pd

from qpm_internal_comparison import profile
from qpm_waveform_deviation import DEVIATION_FIELDS, waveform_deviation
from qpm_elapsed_comparison import elapsed_comparison, same_run_elapsed_summary
from qpm_background_calibration import BACKGROUND_FIELDS, historical_category, historical_positive

VERSION = "qpm-ranked-discovery-2.3.0-background-first-history"
RANK_POLICY = "most_complete_component_mask_primary; other_mask_winners_separate; earliest_chronological_context; no_cross_mask_score_order"
RANK_FIELDS = (
    "waveform_rank_policy", "waveform_rank_component_mask", "waveform_rank_primary_component_mask",
    "waveform_rank_scope", "waveform_mask_winners_json", "waveform_rank_population_masks_json",
    "affected_path_median_deviation_component_mask", "descriptive_primary_mask_affected_paths",
)
METRICS = tuple(dict.fromkeys([*DEVIATION_FIELDS, *RANK_FIELDS, *BACKGROUND_FIELDS]))
COMPONENT_ORDER = ("amplitude", "shape", "timing", "local")


def component_mask(row):
    """Use observed-component coverage, never score size, for ranking strata."""
    value = row.get("waveform_component_mask")
    if isinstance(value, str) and value.strip() and value not in {"nan", "None"}:
        return value
    return "legacy_unrecorded"


def mask_priority(mask):
    present = tuple(key for key in COMPONENT_ORDER if key in str(mask).split("|"))
    return (-len(present), tuple(COMPONENT_ORDER.index(key) for key in present), str(mask))


def _clean_json(value):
    if isinstance(value, dict):
        return {str(k): _clean_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [_clean_json(v) for v in value]
    if isinstance(value, np.generic):
        return _clean_json(value.item())
    if value is pd.NA or value is None:
        return None
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def _encoded(value):
    return json.dumps(_clean_json(value), sort_keys=True, separators=(",", ":"), allow_nan=False)


def expanded_mask_rows(frame, identity_column):
    """Expose per-mask affected paths while retaining stable plotting groups."""
    records = []
    for _, row in frame.iterrows():
        encoded = row.get("waveform_mask_winners_json")
        try:
            winners = json.loads(encoded) if isinstance(encoded, str) else []
        except (TypeError, ValueError):
            winners = []
        if not isinstance(winners, list) or not winners:
            winners = [{}]
        for winner in winners:
            if not isinstance(winner, dict):
                continue
            record = row.to_dict()
            record.update(winner)
            record[identity_column] = row[identity_column]
            record["_component_mask"] = component_mask(record)
            record["_rank_identity"] = str(record[identity_column]) + "::" + record["_component_mask"]
            records.append(record)
    return pd.DataFrame(records)


def select_historical_rows(frame, *, index_column="operation_index", identity_column="operation_id", maximum=5):
    """Filter by matched background before ranking; never pad with normal rows.

    The calibration module must have adjusted the complete scanned family
    before this function is called. E is a descriptive excess index, not a
    probability. Same-run contrasts deliberately do not use this selector.
    """
    if frame.empty or maximum < 1:
        return []
    required = {index_column, identity_column, "historical_excess_e"}
    if not required.issubset(frame):
        return []
    selected = frame.loc[frame.apply(historical_positive, axis=1)].copy()
    if selected.empty:
        return []
    selected[index_column] = pd.to_numeric(selected[index_column], errors="coerce")
    selected["_excess"] = pd.to_numeric(selected.historical_excess_e, errors="coerce")
    selected = selected.loc[np.isfinite(selected[index_column]) & np.isfinite(selected._excess) & selected._excess.gt(1)]
    if selected.empty:
        return []
    # Duplicate identities are ambiguous, not multiple supporting discoveries.
    selected = selected.loc[~selected[identity_column].astype(str).duplicated(keep=False)].copy()
    selected["_category"] = selected.apply(historical_category, axis=1)
    selected["_category_order"] = selected._category.ne("calibrated_significant_abnormality").astype(int)
    adjusted = pd.to_numeric(selected.get("historical_calibration_q_by", pd.Series(index=selected.index, dtype=float)), errors="coerce")
    selected["_adjusted_order"] = np.where(selected._category_order.eq(0), adjusted.fillna(np.inf), 1.)
    selected["_stable_identity"] = selected[identity_column].astype(str)
    selected["_component_mask"] = selected.apply(component_mask, axis=1)
    selected = selected.sort_values(["_category_order", "_adjusted_order", "_excess", index_column, "_stable_identity"],
                                    ascending=[True, True, False, True, True], kind="stable")
    # Background distributions already match the component mask. Nevertheless
    # E values from unlike measurements are not a global severity scale: keep
    # per-mask winners rather than silently ranking partial/full scores together.
    nominees = []
    for category in ["calibrated_significant_abnormality", "exploratory_above_background"]:
        pool = selected.loc[selected._category.eq(category)]
        masks = sorted(pool._component_mask.unique(), key=mask_priority)
        if not masks:
            continue
        strata = {mask: pool.loc[pool._component_mask.eq(mask)] for mask in masks}
        for mask in masks:
            nominee = strata[mask].iloc[0].copy()
            nominee["waveform_rank_primary_component_mask"] = masks[0]
            nominees.append(nominee)
        for mask in masks:
            for _, nominee in strata[mask].iloc[1:].iterrows():
                nominee = nominee.copy()
                nominee["waveform_rank_primary_component_mask"] = masks[0]
                nominees.append(nominee)
    rows = []
    for row in nominees[:maximum]:
        row = row.copy()
        row["descriptive_selection_role"] = row._category
        row["waveform_rank_policy"] = "background_E_gt_1; calibrated_then_exploratory; primary_and_partial_mask_winners; within_mask_BY_q_then_E; no_padding"
        row["waveform_rank_component_mask"] = component_mask(row)
        row["waveform_rank_scope"] = ("primary_component_mask" if row._component_mask == row.waveform_rank_primary_component_mask
                                       else "other_component_mask_not_comparable")
        rows.append(row.drop(labels=[name for name in row.index if name.startswith("_")], errors="ignore"))
    return rows


def affected_path_label(row):
    """Name barcode-resolved and block/location-resolved mappings honestly."""
    material = row.get("discovery_material_type", row.get("material_type", ""))
    material = str(material) if pd.notna(material) else ""
    order = row.get("discovery_planned_order", row.get("planned_order"))
    if pd.notna(order):
        try:
            order = f"{float(order):g}"
        except (TypeError, ValueError):
            order = str(order)
        return f"{material} barcode {order}".strip()
    location = row.get("discovery_location", row.get("location", "unresolved"))
    scope = row.get("discovery_mapping_scope", row.get("mapping_scope", ""))
    kind = "block-mapped location" if "block" in str(scope) else "mapped location"
    return f"{material} {kind}: {location} (not an individual barcode)".strip()


def same_run_distances(paths):
    """Strongest within the most-complete coverage stratum; retain every mask.

    Each path has already been retry-collapsed. Partial-coverage paths retain
    their own winners and component audit; unlike scores are not compared.
    """
    failed = paths.loc[paths.path_status.eq("failed")]
    survivors = paths.loc[paths.path_status.eq("survivor")]
    if failed.empty or survivors.empty:
        return {key: np.nan for key in METRICS}
    template = np.median(np.vstack([profile(v) for v in survivors.observed_profile]), axis=0)
    elapsed_reference = same_run_elapsed_summary(survivors)
    values = []
    for _, row in failed.iterrows():
        elapsed_fields, elapsed_kwargs = elapsed_comparison(row, elapsed_reference)
        value = waveform_deviation(profile(row.observed_profile), template, shape_only=False,
                                   calibration=row.get("waveform_component_calibration_json"), **elapsed_kwargs)
        value.update(elapsed_fields)
        value["strongest_affected_path"] = str(row.get("independent_path", row.get("planned_order", "unknown")))
        value["strongest_affected_planned_order"] = row.get("planned_order")
        values.append(value)
    values = [v for v in values if np.isfinite(v.get("waveform_deviation_score", np.nan))]
    if not values:
        return {key: np.nan for key in METRICS}
    masks = sorted({component_mask(value) for value in values}, key=mask_priority)
    winners = []
    for mask in masks:
        comparable = [value for value in values if component_mask(value) == mask]
        winner = dict(sorted(comparable, key=lambda v: (-v["waveform_deviation_score"], v["strongest_affected_path"]))[0])
        winner.update(waveform_rank_policy=RANK_POLICY, waveform_rank_component_mask=mask,
            waveform_rank_primary_component_mask=masks[0],
            waveform_rank_scope="primary_component_mask" if mask == masks[0] else "other_component_mask_not_comparable",
            affected_path_median_deviation_score=float(np.median([v["waveform_deviation_score"] for v in comparable])),
            affected_path_median_deviation_component_mask=mask,
            descriptive_primary_mask_affected_paths=len(comparable))
        winners.append(winner)
    return {**winners[0], "waveform_mask_winners_json": _encoded(winners),
            "descriptive_ranking_basis": "maximum_affected_path_within_most_complete_component_mask; other_mask_winners_retained_separately",
            "descriptive_scored_affected_paths": len(values)}


def add_history_distances(frame, mode):
    result = frame.copy()
    for key in METRICS:
        if key not in result:
            result[key] = pd.Series(None, index=result.index, dtype=object)
    for index, row in result.iterrows():
        if pd.notna(row.get("waveform_deviation_score")):
            continue
        try:
            target_elapsed = dict(command_elapsed_s=row.get("command_elapsed_target_s"),
                command_elapsed_verified=row.get("command_elapsed_comparison_status") == "available_relative_command_elapsed",
                command_elapsed_status="matched_command_reply",
                command_elapsed_timestamp_resolution_s=row.get("command_elapsed_target_resolution_s"),
                command_elapsed_lower_s=row.get("command_elapsed_target_lower_s"),
                command_elapsed_upper_s=row.get("command_elapsed_target_upper_s"))
            reference_elapsed = {key: row.get(key) for key in METRICS if key.startswith("command_elapsed_reference_")}
            elapsed_fields, elapsed_kwargs = elapsed_comparison(target_elapsed, reference_elapsed)
            values = waveform_deviation(profile(row.reference_observed_profile),
                                        profile(row.reference_median_profile),
                                        shape_only=str(row.get("reference_profile_unit", "")) == "dimensionless_shape",
                                        calibration=row.get("waveform_component_calibration_json"), **elapsed_kwargs)
            values.update(elapsed_fields)
        except (ValueError, TypeError, AttributeError, SyntaxError):
            continue
        for key in values:
            if key not in METRICS:
                continue
            if result[key].dtype != object:
                result[key] = result[key].astype(object)
            result.at[index, key] = values.get(key)
    return result


def annotate_history_scope(frame, mapped, *, affected_present=None):
    """Never substitute an unmapped/shared anomaly for an affected-path result."""
    result = frame.copy()
    if affected_present is None:
        affected_present = bool(("independent_discovery_scope" in result and result.independent_discovery_scope.eq("affected_paths_only").any()) or
            (not mapped.empty and "path_status" in mapped and mapped.path_status.eq("failed").any()))
    verified = mapped.copy()
    for flag in ["qpm_waveform_eligible", "internal_context_verified"]:
        if flag in verified:
            verified = verified.loc[verified[flag].astype(str).str.lower().isin(["true", "1", "1.0"])]
    if "qpm_has_er72" in verified:
        verified = verified.loc[~verified.qpm_has_er72.astype(str).str.lower().isin(["true", "1", "1.0"])]
    if "qpm_trace_quality_status" in verified:
        verified = verified.loc[verified.qpm_trace_quality_status.eq("checked_no_er72")]
    mapped = verified
    if mapped.empty or "operation_id" not in mapped or "path_status" not in mapped:
        lookup = {}
    else:
        lookup = {str(key): rows.iloc[0].get("path_status", "unresolved")
                  for key, rows in mapped.groupby(mapped.operation_id.astype(str), sort=False)
                  if rows.path_status.nunique(dropna=False) == 1}
    labels = result.get("operation_id", pd.Series(dtype=str)).astype(str).map(lookup).fillna("shared_or_unmapped")
    result["discovery_path_status"] = labels
    for source, destination in [("planned_order", "discovery_planned_order"), ("material_type", "discovery_material_type"),
                                ("location", "discovery_location"), ("mapping_scope", "discovery_mapping_scope")]:
        lookup_values = (mapped.drop_duplicates("operation_id").set_index("operation_id")[source].to_dict()
                         if not mapped.empty and source in mapped and "operation_id" in mapped else {})
        result[destination] = result.get("operation_id", pd.Series(dtype=str)).map(lookup_values)
    result["independent_discovery_eligible"] = labels.eq("failed") if affected_present else True
    result["independent_discovery_scope"] = "affected_paths_only" if affected_present else "shared_path_no_affected_contrast"
    return result


def select_ranked_rows(frame, *, index_column, identity_column, maximum=5):
    """Select per-coverage winners without comparing unlike partial scores.

    Primary = strongest within the most-complete component mask. Reserve slots
    for strongest other-mask events, then chronological earliest context and
    remaining same-primary-mask events. Missing components are not scored zero.
    """
    if maximum < 1 or frame.empty or "waveform_deviation_score" not in frame:
        return []
    rows = expanded_mask_rows(frame, identity_column)
    if rows.empty:
        return []
    rows["waveform_deviation_score"] = pd.to_numeric(rows.waveform_deviation_score, errors="coerce")
    rows[index_column] = pd.to_numeric(rows[index_column], errors="coerce")
    rows = rows[np.isfinite(rows.waveform_deviation_score) & np.isfinite(rows[index_column])
                & rows.waveform_deviation_score.gt(1e-12)]
    rows = rows.drop_duplicates("_rank_identity").copy()
    if rows.empty:
        return []
    rows["_stable_identity"] = rows["_rank_identity"]
    masks = sorted(rows._component_mask.unique(), key=mask_priority)
    primary_mask = masks[0]
    strata = {mask: rows.loc[rows._component_mask.eq(mask)].sort_values(
        ["waveform_deviation_score", index_column, "_stable_identity"],
        ascending=[False, True, True], kind="stable") for mask in masks}
    population = _encoded([dict(component_mask=mask, candidate_count=len(strata[mask]),
        winner_identity=str(strata[mask].iloc[0][identity_column]),
        winner_score=float(strata[mask].iloc[0].waveform_deviation_score)) for mask in masks])

    def annotated(row, role):
        row = row.copy()
        mask = row["_component_mask"]
        row["descriptive_selection_role"] = role
        row["waveform_rank_policy"] = RANK_POLICY
        row["waveform_rank_component_mask"] = mask
        row["waveform_rank_primary_component_mask"] = primary_mask
        row["waveform_rank_scope"] = "primary_component_mask" if mask == primary_mask else "other_component_mask_not_comparable"
        row["waveform_rank_population_masks_json"] = population
        return row

    ranked = strata[primary_mask]
    first = ranked.iloc[0].copy()
    if first.waveform_deviation_score > 1e-12:
        role = "strongest_within_primary_component_mask" if len(masks) > 1 else "strongest_descriptive_difference"
    else:
        role = "reference_like_in_primary_assessed_components_only" if len(masks) > 1 else "reference_like_no_measurable_difference"
    first = annotated(first, role)
    selected = [first]
    if maximum == 1:
        return selected
    seen = {first["_rank_identity"]}
    for mask in masks[1:]:
        if len(selected) >= maximum:
            return selected
        other = strata[mask].iloc[0]
        selected.append(annotated(other, "strongest_within_other_component_mask_not_comparable"))
        seen.add(other["_rank_identity"])
    if len(selected) >= maximum:
        return selected
    nonzero = rows.loc[rows.waveform_deviation_score.gt(1e-12)].sort_values([index_column, "_stable_identity"], kind="stable")
    if not nonzero.empty and nonzero.iloc[0]["_rank_identity"] not in seen and len(selected) < maximum:
        earliest = nonzero.iloc[0].copy()
        selected.append(annotated(earliest, "earliest_measurable_covered_difference_not_onset"))
        seen.add(earliest["_rank_identity"])
    if len(selected) >= maximum:
        return selected
    for later_only in (True, False):
        for _, row in ranked.iterrows():
            identity = row["_rank_identity"]
            if identity in seen or (later_only and row[index_column] <= first[index_column]):
                continue
            role = ("later_descriptive_difference_not_proven_support"
                if row[index_column] > first[index_column] else "earlier_descriptive_context_not_onset")
            chosen = annotated(row, role)
            selected.append(chosen); seen.add(identity)
            if len(selected) >= maximum:
                return selected
    return selected
