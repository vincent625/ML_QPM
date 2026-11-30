"""Anchor matched-event displays to the existing same-run curve selection.

This selector has deliberately no historical-reference input. It neither
discovers a new historical first nor substitutes a different group to improve
coverage in a historical column. Original scores and evidence roles are read,
not recomputed or modified.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from qpm_deviation_display import metric_payload
from qpm_ranked_discovery import METRICS, expanded_mask_rows, select_ranked_rows

VERSION = "qpm-same-run-matched-selection-1.4.0-no-zero-padding"
MAX_GROUPS = 5


def _truth(value):
    return str(value).strip().lower() in {"true", "1", "1.0"}


def _clean(value):
    if isinstance(value, dict):
        return {str(key): _clean(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_clean(item) for item in value]
    if isinstance(value, np.generic):
        return _clean(value.item())
    if value is None or value is pd.NA:
        return None
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _empty(explanation):
    return dict(version=VERSION, group_ids=[], anchor_group_id=None,
        anchor_group_start_operation_index=None,
        selection_status="unavailable_no_paired_same_run_curves",
        group_roles={}, source_evidence_roles={}, selected_groups=[],
        explanation=explanation, no_history_used_for_selection=True,
        historical_scores_used_for_selection=False,
        both_history_columns_use_same_group=True,
        statistical_scores_recomputed=False, significance_thresholds_changed=False,
        barcode_labels_changed=False, selected_groups_are_causal=False,
        display_limit=MAX_GROUPS, available_paired_groups=0,
        qualified_initial_groups=0, excluded_group_reasons=[])


def select_same_run_matched_groups(tests, mapped):
    """Return <=5 earliest-anchored descriptive groups, selected without history.

    The same group identity is held fixed across all three display columns.
    Existing replicated AUC/p/q results remain separate from descriptive ranking.
    The earliest nonzero measured contrast is not a statistical failure onset.
    Later rows prioritize large weighted differences without changing the anchor.
    """
    from qpm_baseline_comparison import display_internal_tests
    from qpm_trace_quality import eligible_waveforms

    result = _empty("No verified same-run affected/comparison curve pair is available; historical discovery cannot supply the matched anchor.")
    display = display_internal_tests(tests, mapped)
    display = eligible_waveforms(display)
    required = {"group_id", "first_operation_index", "curve_available",
                "eligible_internal_comparison", "evidence_role", "screen_label", "step_label"}
    if display.empty or not required.issubset(display):
        result["explanation"] = "Same-run test/group identity or verified paired curves are unavailable; no historical step is substituted."
        return result
    display = display.copy(deep=True)
    available = display.loc[display.curve_available.map(_truth)].copy()
    available["first_operation_index"] = pd.to_numeric(available.first_operation_index, errors="coerce")
    finite = np.isfinite(available.first_operation_index.to_numpy(float))
    for _, row in available.loc[~finite].iterrows():
        result["excluded_group_reasons"].append(dict(group_id=_clean(row.group_id), reason="group_start_index_unavailable"))
    available = available.loc[finite].copy()
    duplicate = available.group_id.astype(str).duplicated(keep=False)
    for group_id in available.loc[duplicate, "group_id"].astype(str).unique():
        result["excluded_group_reasons"].append(dict(group_id=group_id, reason="duplicate_test_group_identity"))
    available = available.loc[~duplicate].copy()
    if available.empty:
        return _clean(result)
    available["eligible_internal_comparison"] = available.eligible_internal_comparison.map(_truth)
    available["_stable_group_id"] = available.group_id.astype(str)
    available = available.sort_values(["first_operation_index", "_stable_group_id"], kind="stable")
    result["available_paired_groups"] = len(available)
    qualified = available.loc[available.eligible_internal_comparison & available.evidence_role.eq("initial_candidate")]
    result["qualified_initial_groups"] = len(qualified)
    available["waveform_deviation_score"] = pd.to_numeric(available.waveform_deviation_score, errors="coerce")
    available = available.loc[np.isfinite(available.waveform_deviation_score)].copy()
    if available.empty:
        return _clean(result)
    # A partial-coverage affected path may differ even when the same group's
    # more complete primary path does not. Time ordering includes both.
    expanded = expanded_mask_rows(available, "group_id").sort_values(
        ["first_operation_index", "_stable_group_id"], kind="stable")
    nonzero = expanded.loc[expanded.waveform_deviation_score.gt(1e-12)]
    if nonzero.empty:
        result["selection_status"] = "no_measurable_same_run_contrast"
        result["explanation"] = "All available paired curves have zero measured deviation; no reference-like rows are promoted to evidence. All groups remain in the scan audit."
        return _clean(result)
    anchor = nonzero.iloc[0].copy()
    anchor["descriptive_selection_role"] = ("earliest_measurable_same_run_difference_not_onset"
        if not nonzero.empty else "reference_like_context_no_measurable_difference")
    later = available.loc[available.first_operation_index.gt(anchor.first_operation_index)]
    later_ranked = select_ranked_rows(later, index_column="first_operation_index",
                                     identity_column="group_id", maximum=MAX_GROUPS * 2)
    selected_later, selected_ids = [], {str(anchor.group_id)}
    # Reserve other-mask winners before primary-mask fillers. Plot a group
    # once: all its affected paths, including other-mask paths, remain visible.
    for row in later_ranked:
        if str(row.group_id) in selected_ids:
            continue
        row = row.copy()
        row["descriptive_selection_role"] = (
            "later_partial_coverage_winner_not_comparable" if row.get("waveform_rank_scope") == "other_component_mask_not_comparable"
            else "later_weighted_difference_not_proven_support")
        selected_later.append(row)
        selected_ids.add(str(row.group_id))
        if len(selected_later) >= MAX_GROUPS - 1:
            break
    selected = [anchor] + sorted(selected_later, key=lambda row: (row.first_operation_index, str(row.group_id)))
    # Same-index groups can be context, but must never be called later support.
    tied = available.loc[available.first_operation_index.eq(anchor.first_operation_index)
                         & available.waveform_deviation_score.gt(1e-12)
                         & available.group_id.astype(str).ne(str(anchor.group_id))]
    for _, row in tied.iterrows():
        if len(selected) >= MAX_GROUPS:
            break
        row = row.copy(); row["descriptive_selection_role"] = "same_index_context_not_later_support"
        selected.append(row)
    qualified_anchor = bool(_truth(anchor.get("eligible_internal_comparison"))
                            and str(anchor.get("evidence_role")) in
                            {"initial_candidate", "same_transaction_confirmation", "downstream_support"})
    seen, rows = set(), []
    for row in selected:
        identity = str(row.group_id)
        if identity in seen:
            continue
        rows.append(row)
        seen.add(identity)
    if not rows:
        return _clean(result)
    roles, source_roles, records = {}, {}, []
    source_lookup = available.set_index(available.group_id.astype(str), drop=False)
    for position, row in enumerate(rows):
        identity = str(row.group_id)
        source_role = str(source_lookup.loc[identity, "evidence_role"])
        source_roles[identity] = source_role
        role = str(row.get("descriptive_selection_role", "descriptive"))
        roles[identity] = role
        records.append(dict(group_id=_clean(row.group_id), group_start_operation_index=float(row.first_operation_index),
            step=str(row.step_label), material_type=_clean(row.get("material_type")),
            role=role, source_evidence_role=source_role,
            n_failed=int(row.get("curve_n_failed", row.get("n_failed", 0))),
            n_survivor=int(row.get("curve_n_survivor", row.get("n_survivor", 0))),
            strongest_affected_path=_clean(row.get("strongest_affected_path")),
            strongest_affected_planned_order=_clean(row.get("strongest_affected_planned_order")),
            **metric_payload(row, METRICS),
            causal=False))
    result.update(group_ids=[_clean(row.group_id) for row in rows], anchor_group_id=_clean(rows[0].group_id),
        anchor_group_start_operation_index=float(rows[0].first_operation_index), group_roles=roles,
        source_evidence_roles=source_roles, selected_groups=records,
        selection_status="earliest_measurable_same_run_anchor" if not nonzero.empty else "reference_like_same_run_context",
        anchor_has_qualified_selective_evidence=qualified_anchor,
        earliest_qualified_same_run_group_id=_clean(qualified.iloc[0].group_id) if not qualified.empty else None,
        explanation="The earliest covered nonzero affected/comparison contrast is first, including partial-coverage paths and single affected barcodes. Historical scores never select or reorder this anchor. Later per-coverage winners are reserved before primary-coverage fillers and displayed chronologically. Different component masks are not globally score-ranked. Every group's paths remain visible. A measurable difference is not qualified failure onset; original replicated AUC/p/q results remain separate.")
    return _clean(result)
