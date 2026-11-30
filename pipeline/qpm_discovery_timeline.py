"""Locate existing QPM results on independent and barcode-matched timelines.

The timelines reuse saved eligibility flags, selective-group nominations and
individual-operation historical anomaly flags. They neither fit templates nor
recompute scores. A historical operation anomaly is not a group-median test.
"""
from __future__ import annotations

from collections import Counter

import numpy as np
import pandas as pd
from qpm_deviation_display import metric_payload
from qpm_ranked_discovery import METRICS
from qpm_background_calibration import historical_category, historical_positive

VERSION = "qpm-discovery-timeline-1.3.0-background-gated-history"
MODES = ("within_run", "same_instrument", "cross_instrument")
POLICY = (
    "independent_same_run_weighted_contrast_historical_background_E_gt_1; "
    "matched_scan_all_verified_affected_path_groups_not_only_displayed_rows; "
    "historical_matched_discovery_affected_operations_only; "
    "matched_display_anchored_to_earliest_measurable_same_run_group; "
    "earliest_nonzero_covered_context_and_original_qualified_earliest_separate; "
    "no_joint_history_requirement; calibrated_BY_q_then_E_exploratory_E; no_padding"
)
SELECTIVE_ROLES = {"initial_candidate", "same_transaction_confirmation", "downstream_support"}


def _clean(value):
    if isinstance(value, dict): return {str(key): _clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)): return [_clean(item) for item in value]
    if isinstance(value, np.ndarray): return _clean(value.tolist())
    if isinstance(value, np.generic): return _clean(value.item())
    if value is None or value is pd.NA: return None
    if isinstance(value, float) and not np.isfinite(value): return None
    return value


def _truth(value):
    return str(value).strip().lower() in {"true", "1", "1.0"}


def _number(value):
    try:
        result = float(value)
        return result if np.isfinite(result) else None
    except (TypeError, ValueError):
        return None


def _sort(row):
    index = _number(row.get("operation_index", row.get("group_start_operation_index")))
    return (index if index is not None else float("inf"),
            str(row.get("operation_id", "")), str(row.get("group_id", "")))


def _base(discovery_mode, mode):
    return dict(discovery_mode=discovery_mode, baseline_id=mode, status="unavailable_no_compatible_history",
        operation_index=None, operation_id=None, group_id=None, group_start_operation_index=None,
        step=None, material_type=None, operation=None, pipette=None, programmed_volume_ul=None,
        evidence_scope=None, score_type=None, auc=None, bh_q=None, permutation_p=None,
        percentile=None, outside_90pct_envelope_fraction=None, ref_n=None,
        covered_count=0, positive_count=0, earlier_uncovered_count=0,
        uncovered_operations_without_index_count=0, earlier_uncovered_count_is_lower_bound=False,
        causal=False, historical_anomaly_is_group_median_test=False,
        earliest_means="earliest_qualifying_result_in_covered_recorded_operations_not_first_physical_fault")


def _within_record(row):
    return dict(operation_index=_number(row.get("first_operation_index")), operation_id=None,
        group_id=_clean(row.get("group_id")), group_start_operation_index=_number(row.get("first_operation_index")),
        step=str(row.get("step_label", row.get("family", "unresolved workflow step"))),
        material_type=_clean(row.get("material_type")), operation=_clean(row.get("operation")),
        pipette=_clean(row.get("pipette")), programmed_volume_ul=_number(row.get("programmed_volume_ul")),
        evidence_scope="within_run_selective_group", score_type="existing_selective_group_auc",
        auc=_number(row.get("failed_path_deviation_auc")), bh_q=_number(row.get("bh_fdr_q")),
        permutation_p=_number(row.get("permutation_p")),
        evidence_role=str(row.get("evidence_role", "unresolved")),
        strongest_affected_path=_clean(row.get("strongest_affected_path")),
        strongest_affected_planned_order=_clean(row.get("strongest_affected_planned_order")),
        n_failed=int(_number(row.get("n_failed")) or 0), n_survivor=int(_number(row.get("n_survivor")) or 0),
        **metric_payload(row, METRICS))


def _history_record(row, mapped_row=None, test_row=None):
    label = str(mapped_row.get("path_status")) if mapped_row is not None else "unresolved"
    scope = {"failed": "affected_path_reference_only", "survivor": "surviving_path_reference_only"}.get(
        label, "shared_or_unmapped_reference_only")
    source = mapped_row if mapped_row is not None else row
    step = (str(test_row.get("step_label")) if test_row is not None else
            " · ".join(str(source.get(key, "")) for key in ["workflow_stage", "process_step"]).strip(" ·"))
    return dict(operation_index=_number(row.get("operation_index")), operation_id=str(row.get("operation_id")),
        group_id=_clean(mapped_row.get("group_id")) if mapped_row is not None else None,
        group_start_operation_index=_number(test_row.get("first_operation_index")) if test_row is not None else None,
        step=step or "unresolved workflow step", material_type=_clean(source.get("material_type")),
        operation=_clean(row.get("operation")), pipette=_clean(row.get("pipette")),
        programmed_volume_ul=_number(row.get("programmed_volume_ul")), evidence_scope=scope,
        score_type="historical_background_excess_and_separate_calibration",
        percentile=_number(row.get("qpm_anomaly_percentile")),
        outside_90pct_envelope_fraction=_number(row.get("outside_90pct_envelope_fraction")),
        ref_n=int(_number(row.get("reference_physical_runs")) or 0),
        reference_instruments=int(_number(row.get("reference_instruments")) or 0),
        reference_uncertainty=str(row.get("reference_uncertainty", "unrecorded")),
        **metric_payload(row, METRICS),
        profile_unit=str(row.get("reference_profile_unit", "unresolved")),
        reference_positive=historical_positive(row))


def _valid_histories(histories):
    """Validate each saved row, rejecting duplicates instead of choosing one."""
    from qpm_matched_evidence import _qualified_history
    from qpm_group_path_display import RAW_COUNT_UNITS
    from qpm_internal_comparison import profile

    valid, rejected = {}, {}
    for mode in MODES[1:]:
        frame = histories.get(mode, pd.DataFrame())
        entries, failures = {}, {}
        if not frame.empty and "operation_id" in frame:
            for ident, rows in frame.groupby(frame.operation_id.astype(str), sort=False):
                if len(rows) != 1:
                    failures[ident] = "duplicate_target_reference_identity"
                    continue
                row = rows.iloc[0]
                reason = _qualified_history(row, mode, row)
                if not reason and row.get("reference_profile_unit") == "raw_sensor_counts" and "pressure_unit" in row:
                    if str(row.pressure_unit) not in RAW_COUNT_UNITS:
                        reason = "raw_sensor_unit_not_compatible_with_saved_history"
                if not reason:
                    lower, median, upper = [profile(row.get(field)) for field in
                        ["reference_q05_profile", "reference_median_profile", "reference_q95_profile"]]
                    if np.any(lower > median) or np.any(median > upper):
                        reason = "historical_quantile_order_invalid"
                if reason:
                    failures[ident] = reason
                else:
                    entries[ident] = row
        valid[mode], rejected[mode] = entries, failures
    return valid, rejected


def _mapped_lookup(mapped):
    if mapped.empty or "operation_id" not in mapped:
        return {}
    # Ambiguous repeated operation identities are not resolved by arbitrary row order.
    return {ident: rows.iloc[0] for ident, rows in mapped.groupby(mapped.operation_id.astype(str), sort=False)
            if len(rows) == 1}


def _history_universe(histories, mapped, mode):
    indices = {}
    for frame in [mapped, histories.get(mode, pd.DataFrame()), histories.get(mode + "_coverage", pd.DataFrame())]:
        if frame.empty or "operation_id" not in frame: continue
        for _, row in frame.iterrows():
            ident = str(row.operation_id)
            index = _number(row.get("operation_index"))
            if ident not in indices or indices[ident] is None:
                indices[ident] = index
    return indices


def _earlier_missing(indices, covered, selected_index):
    missing = {ident: value for ident, value in indices.items() if ident not in covered}
    known = sum(index is not None and selected_index is not None and index < selected_index
                for index in missing.values())
    unknown = sum(index is None for index in missing.values())
    return dict(earlier_uncovered_count=known, uncovered_operations_without_index_count=unknown,
                earlier_uncovered_count_is_lower_bound=bool(unknown))


def build_discovery_timeline(tests, mapped, histories):
    """Return six earliest-result records, all matched groups and <=5 row IDs.

    ``summary`` has exactly independent/matched × within/same/cross rows.
    Score fields are ``auc``, ``bh_q``, ``permutation_p``, ``percentile``,
    ``outside_90pct_envelope_fraction`` and ``ref_n``. Missing values are None.
    ``matched_group_reasons[str(group_id)]`` identifies ``earliest_for`` modes,
    ``discovery_role``, and all original per-view earliest-operation results.
    """
    from qpm_baseline_comparison import display_internal_tests, _display_rows
    from qpm_group_path_display import build_group_path_context
    from qpm_internal_comparison import independent_path_ids
    from qpm_matched_evidence import _qualified_history

    tests, mapped = tests.copy(deep=True), mapped.copy(deep=True)
    display = display_internal_tests(tests, mapped)
    valid_histories, rejected_histories = _valid_histories(histories)
    op_lookup = _mapped_lookup(mapped)
    test_lookup = ({str(ident): rows.iloc[0] for ident, rows in display.groupby("group_id", sort=False)
                    if len(rows) == 1} if not tests.empty and "group_id" in tests else {})
    raw_contexts, excluded_groups, group_scan = {}, [], []
    # Include all mapped groups, not just the five rows displayed by a prior release.
    group_ids = list(mapped.group_id.dropna().unique()) if not mapped.empty and "group_id" in mapped else []
    for group_id in sorted(group_ids, key=str):
        context = build_group_path_context(mapped, {}, group_id, "within_run")
        if not context["available"] or context["n_failed"] < 1:
            excluded_groups.append(dict(group_id=_clean(group_id),
                reason=context.get("unavailable_reason") or "no_affected_paths"))
            continue
        raw_contexts[str(group_id)] = context
        group_rows = mapped.loc[mapped.group_id.eq(group_id)]
        ids = {ident for path in context["paths"] for ident in path["displayed_operation_ids"]}
        group_rows = group_rows[group_rows.operation_id.astype(str).isin(ids)].drop_duplicates("operation_id").copy()
        group_rows["independent_path"] = independent_path_ids(group_rows)
        test_row = test_lookup.get(str(group_id))
        start = (_number(test_row.get("first_operation_index")) if test_row is not None else
                 _number(pd.to_numeric(group_rows.operation_index, errors="coerce").min()))
        internal_eligible = bool(test_row is not None and _truth(test_row.get("eligible_internal_comparison"))
                                 and context["n_failed"] > 0 and context["n_survivor"] > 0)
        selective = bool(internal_eligible and str(test_row.get("evidence_role")) in SELECTIVE_ROLES)
        initial = bool(selective and str(test_row.get("evidence_role")) == "initial_candidate")
        base_within = _within_record(test_row) if test_row is not None else dict(
            group_id=_clean(group_id), group_start_operation_index=start, operation_index=start,
            step=str(group_rows.iloc[0].get("family", "unresolved workflow step")))
        views = {"within_run": dict(covered_count=int(internal_eligible), positive_count=int(selective),
            covered=internal_eligible, positive=selective, earliest_eligible=initial,
            status="existing_selective_group" if selective else "tested_no_qualifying_divergence" if internal_eligible else
                   "descriptive_only_insufficient_replication" if context["n_survivor"] else "unavailable_no_surviving_paths",
            earliest_positive=base_within if selective else None,
            earliest_result=base_within if initial else None)}
        for mode in MODES[1:]:
            covered, positives, exclusions = [], [], Counter()
            for _, operation in group_rows.sort_values(["operation_index", "operation_id"], kind="stable").iterrows():
                ident = str(operation.operation_id)
                saved = valid_histories[mode].get(ident)
                reason = (_qualified_history(saved, mode, operation) if saved is not None else
                          rejected_histories[mode].get(ident, "no_compatible_historical_reference"))
                if reason:
                    exclusions[reason] += 1
                    continue
                record = _history_record(saved, operation, test_row)
                record["independent_path"] = str(operation.independent_path)
                record["path_status"] = str(operation.path_status)
                covered.append(record)
                if record["reference_positive"]: positives.append(record)
            affected = [record for record in covered if record["path_status"] == "failed"]
            affected_positive = sorted([record for record in positives if record["path_status"] == "failed"], key=_sort)
            surviving = [record for record in covered if record["path_status"] == "survivor"]
            surviving_positive = [record for record in positives if record["path_status"] == "survivor"]
            earlier_indices = {str(row.operation_id): _number(row.operation_index)
                               for _, row in group_rows.loc[group_rows.path_status.eq("failed")].iterrows()}
            earliest = affected_positive[0] if affected_positive else None
            views[mode] = dict(covered=bool(affected), positive=bool(affected_positive),
                covered_count=len(affected), positive_count=len(affected_positive),
                status="affected_path_reference_anomaly" if earliest else "no_qualifying_anomaly_in_covered_affected_operations" if affected else "unavailable_no_compatible_history",
                earliest_positive=earliest, earliest_result=earliest,
                covered_affected_operation_ids=[record["operation_id"] for record in affected],
                covered_surviving_operation_ids=[record["operation_id"] for record in surviving],
                covered_affected_path_count=len({record["independent_path"] for record in affected}),
                covered_surviving_path_count=len({record["independent_path"] for record in surviving}),
                positive_affected_operation_count=len(affected_positive),
                positive_surviving_operation_count=len(surviving_positive),
                positive_affected_path_count=len({record["independent_path"] for record in affected_positive}),
                positive_surviving_path_count=len({record["independent_path"] for record in surviving_positive}),
                positive_affected_operation_ids=[record["operation_id"] for record in affected_positive],
                positive_surviving_operation_ids=[record["operation_id"] for record in surviving_positive],
                exclusion_reasons=dict(exclusions), historical_anomaly_is_group_median_test=False,
                **_earlier_missing(earlier_indices, {record["operation_id"] for record in affected},
                                   earliest["operation_index"] if earliest else None))
        for view in views.values():
            first_positive = view.get("earliest_positive") or {}
            view.update(first_positive_operation_id=first_positive.get("operation_id"),
                first_positive_operation_index=first_positive.get("operation_index"),
                first_positive_percentile=first_positive.get("percentile"),
                first_positive_reference_n=first_positive.get("ref_n"),
                comparison_positive_count=view.get("positive_surviving_operation_count", 0),
                affected_positive_paths=view.get("positive_affected_path_count", 0),
                comparison_positive_paths=view.get("positive_surviving_path_count", 0))
        group_scan.append(dict(group_id=_clean(group_id), group_start_operation_index=start,
            first_operation_index=start,
            step=base_within.get("step"), n_failed=context["n_failed"], n_survivor=context["n_survivor"],
            views=views, causal=False))
    group_scan.sort(key=lambda row: (row["group_start_operation_index"] if row["group_start_operation_index"] is not None else float("inf"), str(row["group_id"])))
    summary = []
    internal_rows = display.to_dict("records") if not display.empty else []
    eligible_internal = [row for row in internal_rows if _truth(row.get("eligible_internal_comparison")) and _truth(row.get("curve_available"))]
    internal_initial = sorted([_within_record(row) for row in eligible_internal if str(row.get("evidence_role")) == "initial_candidate"], key=_sort)
    entry = _base("independent", "within_run")
    entry.update(covered_count=len(eligible_internal), positive_count=sum(str(row.get("evidence_role")) in SELECTIVE_ROLES for row in eligible_internal))
    if internal_initial:
        entry.update(internal_initial[0], status="earliest_covered_divergence")
        entry["earlier_uncovered_count"] = sum(not (_truth(row.get("eligible_internal_comparison")) and _truth(row.get("curve_available")))
            and _number(row.get("first_operation_index")) is not None
            and _number(row.get("first_operation_index")) < entry["operation_index"] for row in internal_rows)
    else:
        entry["status"] = ("no_qualifying_divergence_in_covered_data" if eligible_internal else
                           "descriptive_only_insufficient_replication" if any(_truth(row.get("curve_available")) for row in internal_rows) else
                           "unavailable_no_paired_verified_paths")
    summary.append(entry)
    for mode in MODES[1:]:
        records = []
        for ident, row in valid_histories[mode].items():
            source = op_lookup.get(ident)
            records.append(_history_record(row, source, test_lookup.get(str(source.get("group_id"))) if source is not None else None))
        positive = sorted([row for row in records if row["reference_positive"]], key=_sort)
        entry = _base("independent", mode)
        entry.update(covered_count=len(records), positive_count=len(positive))
        entry["status"] = "no_qualifying_divergence_in_covered_data" if records else "unavailable_no_compatible_history"
        if positive: entry.update(positive[0], status="earliest_covered_divergence")
        universe = _history_universe(histories, mapped, mode)
        entry.update(_earlier_missing(universe, set(valid_histories[mode]), entry["operation_index"]))
        summary.append(entry)
    for mode in MODES:
        entry = _base("matched", mode)
        candidates = sorted([group["views"][mode]["earliest_result"] for group in group_scan
                             if group["views"][mode]["earliest_result"] is not None], key=_sort)
        entry.update(covered_count=sum(group["views"][mode]["covered_count"] for group in group_scan),
                     positive_count=sum(group["views"][mode]["positive_count"] for group in group_scan))
        if candidates:
            entry.update(candidates[0], status="earliest_covered_divergence")
        elif not group_scan:
            entry["status"] = "unavailable_no_verified_affected_groups"
        elif entry["covered_count"]:
            entry["status"] = "no_qualifying_divergence_in_covered_data"
        elif mode == "within_run":
            entry["status"] = ("descriptive_only_insufficient_replication" if any(group["n_survivor"] for group in group_scan)
                               else "unavailable_no_surviving_paths")
        if mode == "within_run":
            entry["earlier_uncovered_count"] = sum(not group["views"][mode]["covered"] and entry["operation_index"] is not None
                and group["group_start_operation_index"] is not None and group["group_start_operation_index"] < entry["operation_index"] for group in group_scan)
        else:
            indices, covered_ids = {}, set()
            for group in group_scan:
                context = raw_contexts[str(group["group_id"])]
                for path in context["paths"]:
                    if path["path_status"] != "failed": continue
                    for ident in path["displayed_operation_ids"]:
                        indices[ident] = _number(op_lookup[ident].operation_index) if ident in op_lookup else None
                covered_ids.update(group["views"][mode]["covered_affected_operation_ids"])
            entry.update(_earlier_missing(indices, covered_ids, entry["operation_index"]))
        summary.append(entry)
    by_id = {str(group["group_id"]): group for group in group_scan}
    reasons = {}
    for result in summary:
        if result["discovery_mode"] != "matched" or result["status"] != "earliest_covered_divergence": continue
        key = str(result["group_id"])
        reason = reasons.setdefault(key, dict(earliest_for=[], discovery_role="earliest_covered_divergence", mandatory=True))
        reason["earliest_for"].append(result["baseline_id"])
    selected = list(reasons)
    # Fill after reserving all mandatory earliest groups. Prefer distinct step
    # labels, never let a later-support limit discard one view's earliest group.
    positives = [group for group in group_scan if any(view["positive"] for view in group["views"].values())]
    if selected:
        used_steps = {by_id[key]["step"] for key in selected}
        remaining = [group for group in positives if str(group["group_id"]) not in selected]
        for distinct in [True, False]:
            for group in remaining:
                key = str(group["group_id"])
                if len(selected) >= 5: break
                if key in selected or (distinct and group["step"] in used_steps): continue
                selected.append(key); used_steps.add(group["step"])
                reasons[key] = dict(earliest_for=[], discovery_role="later_support_candidate_not_causal", mandatory=False)
    else:
        descriptive = _display_rows(display, pd.DataFrame(), "within_run")
        available = [str(row.get("group_id")) for row in descriptive if str(row.get("group_id")) in by_id]
        if not available: available = list(by_id)
        selected = list(dict.fromkeys(available))[:5]
        reasons.update({key: dict(earliest_for=[], discovery_role="descriptive_only_no_qualifying_divergence", mandatory=False)
                        for key in selected})
    selected.sort(key=lambda key: (by_id[key]["group_start_operation_index"] if by_id[key]["group_start_operation_index"] is not None else float("inf"), key))
    for key in selected:
        reasons[key]["view_results"] = by_id[key]["views"]
    qualified_summary = _clean(summary)
    summary = strongest_summary(summary, display, mapped, histories, valid_histories, test_lookup, group_scan)
    return _clean(dict(version=VERSION, policy=POLICY, summary=summary,
        qualified_discovery_summary=qualified_summary,
        matched_group_ids=[by_id[key]["group_id"] for key in selected], matched_group_reasons=reasons,
        group_scan=group_scan, excluded_groups=excluded_groups,
        matched_groups_scanned=len(group_scan), all_mapped_groups_considered=len(group_ids),
        independent_historical_scope="verified_affected_paths_when_present_otherwise_shared_path_scan",
        matched_historical_scope="affected_operations_in_all_verified_mapped_groups_surviving_paths_optional",
        independent_selections_changed=True, matched_selections_updated_to_retain_each_view_earliest=True,
        legacy_matched_group_ids_are_discovery_candidates_not_comparison_rows=True,
        matched_event_row_selection_module="qpm_same_run_matched_selection.py",
        statistical_scores_recomputed=False, significance_thresholds_changed=True,
        historical_shortlist_policy="resolved_E_gt_1; calibrated_significant_then_exploratory; no_padding",
        historical_background_audit_preserved=True, same_run_independent_of_history=True,
        group_median_historical_significance_inferred=False, joint_history_coverage_required=False,
        reference_rejection_counts={mode: dict(Counter(rejected_histories[mode].values())) for mode in MODES[1:]}))


def strongest_summary(summary, display, mapped, histories, valid_histories, test_lookup, group_scan):
    """Add descriptive strongest/earliest records without manufacturing inference."""
    from qpm_ranked_discovery import METRICS, add_history_distances, annotate_history_scope, select_ranked_rows, select_historical_rows, expanded_mask_rows
    lookup = _mapped_lookup(mapped)
    valid_group_ids = {str(group["group_id"]) for group in group_scan}
    output = []
    for original in summary:
        mode, discovery = original["baseline_id"], original["discovery_mode"]
        row = dict(original)
        row["earliest_qualified_result"] = dict(original) if original["status"] == "earliest_covered_divergence" else None
        if mode == "within_run":
            candidates = display.loc[display.curve_available.eq(True)].copy() if not display.empty else display.copy()
            if discovery == "matched" and not candidates.empty:
                candidates = candidates.loc[candidates.group_id.astype(str).isin(valid_group_ids)]
            index, identity = "first_operation_index", "group_id"
            record = _within_record
        else:
            candidates = pd.DataFrame(list(valid_histories[mode].values()))
            candidates = annotate_history_scope(add_history_distances(candidates, mode), mapped)
            if not candidates.empty:
                candidates = candidates.loc[candidates.independent_discovery_eligible.eq(True)]
                if discovery == "matched":
                    ids = {ident for ident, source in lookup.items()
                           if source.path_status == "failed" and str(source.get("group_id")) in valid_group_ids}
                    candidates = candidates.loc[candidates.operation_id.astype(str).isin(ids)]
            index, identity = "operation_index", "operation_id"
            def record(value):
                source = lookup.get(str(value.operation_id))
                return _history_record(value, source, test_lookup.get(str(source.get("group_id"))) if source is not None else None)
            qualified = candidates.loc[candidates.apply(historical_positive, axis=1)] if not candidates.empty else candidates
            row["positive_count"] = len(qualified)
            row["earliest_qualified_result"] = (record(qualified.sort_values([index, identity], kind="stable").iloc[0])
                                                   if not qualified.empty else None)
            categories = candidates.apply(historical_category, axis=1).value_counts().to_dict() if not candidates.empty else {}
            row["historical_category_counts"] = categories
            row["calibrated_significant_count"] = categories.get("calibrated_significant_abnormality", 0)
            row["exploratory_above_background_count"] = categories.get("exploratory_above_background", 0)
            row["within_background_count"] = categories.get("within_background", 0)
            row["unresolved_background_count"] = categories.get("unresolved", 0)
        ranked = (select_ranked_rows(candidates, index_column=index, identity_column=identity) if mode == "within_run" else
                  select_historical_rows(candidates, index_column=index, identity_column=identity))
        row["descriptive_covered_count"] = len(candidates)
        row["strongest_means"] = ("strongest_within_most_complete_component_coverage_not_global_maximum_not_failure_probability_or_onset"
                                  if mode == "within_run" else
                                  "background_filter_then_calibrated_BY_q_then_E; exploratory_E; not_causal")
        row["earliest_descriptive_result"] = None
        if ranked:
            strongest = ranked[0]
            row.update(record(strongest), status=str(strongest.descriptive_selection_role),
                       score_type="descriptive_weighted_qpm_deviation" if mode == "within_run" else "historical_background_excess_and_separate_calibration",
                       covered_count=len(candidates), descriptive_only=(mode == "within_run" or historical_category(strongest) != "calibrated_significant_abnormality"))
            if mode == "within_run":
                row["evidence_scope"] = "within_run_affected_comparison_descriptive"
            temporal = expanded_mask_rows(candidates, identity) if mode == "within_run" else qualified
            nonzero = (temporal.loc[pd.to_numeric(temporal.waveform_deviation_score, errors="coerce").gt(1e-12)]
                       if mode == "within_run" else temporal)
            if not nonzero.empty:
                nonzero = nonzero.assign(_stable_id=nonzero[identity].astype(str))
                first = nonzero.sort_values([index, "_stable_id"], kind="stable").iloc[0]
                row["earliest_descriptive_result"] = record(first)
            row["ranked_operation_indices"] = [float(value[index]) for value in ranked]
            if mode == "within_run":
                row["coverage_winner_results"] = [record(value) for value in ranked
                    if str(value.get("descriptive_selection_role", "")).startswith("strongest_")]
            else:
                seen_masks, winners = set(), []
                for value in ranked:
                    key = (historical_category(value), value.get("waveform_component_mask"))
                    if key not in seen_masks:
                        winners.append(record(value)); seen_masks.add(key)
                row["coverage_winner_results"] = winners
            if mode == "within_run":
                row["earlier_uncovered_count"] = int((~display.curve_available.eq(True)
                    & pd.to_numeric(display.first_operation_index, errors="coerce").lt(row["operation_index"])).sum())
            else:
                universe = _history_universe(histories, mapped, mode)
                row.update(_earlier_missing(universe, set(candidates.operation_id.astype(str)), row["operation_index"]))
        else:
            row.update(operation_index=None, operation_id=None, group_id=None, step=None,
                       status="unavailable_no_verified_affected_comparison" if mode == "within_run" else
                              ("unresolved_background_calibration" if row.get("unresolved_background_count", 0) else
                               "no_qualifying_background_excess" if len(candidates) else "unavailable_no_compatible_affected_path_reference"),
                       covered_count=len(candidates), descriptive_only=True, score_type=None, evidence_scope=None,
                       auc=None, bh_q=None, permutation_p=None, percentile=None,
                       ref_n=None, reference_instruments=None, outside_90pct_envelope_fraction=None)
            for metric in METRICS:
                row[metric] = None
        output.append(row)
    return output
