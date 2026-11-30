"""Display the same target QPM event against three already-computed views.

Independent evidence selection remains in ``qpm_baseline_comparison``. This
module only aligns saved observations; it does not score, test, label, or select
an instrument setting. A group-level within-run contrast and its highlighted
individual operation are deliberately distinguished in every matched row.
"""
from __future__ import annotations

import base64
import hashlib
import html
import json
from pathlib import Path
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from qpm_baseline_comparison import (
    MODES, EVIDENCE_WAVEFORM_SLOTS, LABELS, _display_curve_paths, _display_rows,
    _waveform, display_internal_tests, figure_run_header, plot_barcode_audit,
)
from qpm_cross_instrument_reference import normalize_shape
from qpm_internal_comparison import profile, independent_path_ids
from qpm_ranked_discovery import METRICS, same_run_distances, affected_path_label
from qpm_trace_quality import eligible_waveforms
from qpm_deviation_display import metric_payload, score_note, coverage_label, elapsed_html, background_note, background_html
from qpm_background_calibration import historical_positive, historical_category

VERSION = "qpm-matched-target-evidence-1.6.0-background-context-no-padding"
MATCHING_POLICY = (
    "earliest_measurable_same_run_group_first_not_failure_onset; later_weighted_differences; "
    "same_operation_group_and_target_path_ids_across_columns; historical_findings_never_reorder_rows; "
    "sparse_same_run_anchor_explicitly_descriptive; no_paired_group_means_no_matched_comparison"
)
PLOT_FIELDS = ["reference_observed_profile", "reference_median_profile", "reference_q05_profile", "reference_q95_profile"]


def _json(value):
    if isinstance(value, dict): return {str(k): _json(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)): return [_json(v) for v in value]
    if isinstance(value, np.ndarray): return [_json(v) for v in value.tolist()]
    if isinstance(value, np.generic): return _json(value.item())
    if value is None or value is pd.NA: return None
    if isinstance(value, float) and not np.isfinite(value): return None
    return value


def _truth(value):
    return str(value).strip().lower() in {"true", "1", "1.0"}


def _finite(value):
    try:
        value = float(value)
        return value if np.isfinite(value) else None
    except (TypeError, ValueError):
        return None


def _read_profile(value):
    try:
        values = profile(value)
        return values if values.shape == (32,) and np.isfinite(values).all() else None
    except (TypeError, ValueError, SyntaxError):
        return None


def _target_profile(representative):
    raw = _read_profile(representative.get("observed_profile"))
    if raw is not None: return raw, "raw_sensor_counts"
    stored = _read_profile(representative.get("reference_observed_profile"))
    unit = representative.get("reference_profile_unit")
    if stored is not None and unit in {"raw_sensor_counts", "dimensionless_shape"}:
        return stored, unit
    return None, "unavailable"


def _qualified_history(row, mode, representative=None):
    """Fail closed without relaxing the original trace/reference-unit gates."""
    if mode not in MODES[1:]: return "unknown_history_mode"
    if (_truth(row.get("qpm_has_er72", True))
            or not _truth(row.get("qpm_waveform_eligible", False))
            or row.get("qpm_trace_quality_status") != "checked_no_er72"):
        return "trace_quality_unresolved_or_excluded"
    if row.get("command_context_status") != "command_verified":
        return "physical_configuration_unverified"
    count = _finite(row.get("reference_physical_runs"))
    if count is None or count < 1 or not count.is_integer():
        return "no_compatible_independent_reference_run"
    legacy_shape = mode == "cross_instrument" and row.get("reference_scope") == "cross_instrument_shape"
    expected_scope, unit = (("same_instrument", "raw_sensor_counts") if mode == "same_instrument" else
                            ("cross_instrument_shape", "dimensionless_shape") if legacy_shape else
                            ("all_instruments_pooled", "raw_sensor_counts"))
    if row.get("reference_scope") != expected_scope or row.get("reference_profile_unit") != unit:
        return "reference_population_or_unit_mismatch"
    reference_ids = set(str(row.get("reference_instrument_ids", "")).split("|")) - {"", "nan", "None"}
    target_instrument = str(row.get("instrument_id", ""))
    if target_instrument.lower() in {"", "nan", "none", "unresolved", "unknown"} or not reference_ids:
        return "reference_instrument_identity_unresolved"
    if mode == "same_instrument" and reference_ids != {target_instrument}:
        return "same_instrument_population_mismatch"
    if legacy_shape and target_instrument in reference_ids:
        return "other_instrument_population_mismatch"
    if any(_read_profile(row.get(field)) is None for field in PLOT_FIELDS):
        return "reference_or_observed_profile_unavailable"
    if not str(row.get("operation_id", "")).strip() or _finite(row.get("operation_index")) is None:
        return "target_operation_identity_unresolved"
    if _finite(row.get("outside_90pct_envelope_fraction")) is None:
        return "reference_score_status_unresolved"
    if representative is not None:
        if str(row.get("operation_id")) != str(representative.get("operation_id")):
            return "target_operation_identity_mismatch"
        if _finite(row.get("operation_index")) != _finite(representative.get("operation_index")):
            return "target_operation_index_mismatch"
        for field in ["operation", "pipette"]:
            if str(row.get(field)) != str(representative.get(field)):
                return "target_command_context_mismatch"
        if _finite(row.get("programmed_volume_ul")) != _finite(representative.get("programmed_volume_ul")):
            return "target_command_context_mismatch"
        target_values, target_unit = _target_profile(representative)
        if target_values is None: return "anchored_target_profile_unavailable"
        try:
            if target_unit == "raw_sensor_counts":
                expected = normalize_shape(target_values) if legacy_shape else target_values
                actual = _read_profile(row.reference_observed_profile)
            else:
                # A shared cross-instrument anchor may only retain normalized
                # target shape. Validate identity in that representation; never
                # infer a missing raw-count amplitude from it.
                expected = target_values
                actual = (_read_profile(row.reference_observed_profile) if legacy_shape
                          else normalize_shape(_read_profile(row.reference_observed_profile)))
        except ValueError:
            return "anchored_target_shape_unavailable"
        if not np.allclose(actual, expected, rtol=1e-7, atol=1e-7):
            return "historical_panel_target_trace_mismatch"
    return ""


def _history_lookup(histories, mode, operation_id, representative=None):
    frame = histories.get(mode, pd.DataFrame())
    if not operation_id or frame.empty or "operation_id" not in frame:
        return None, "no_qualified_history_for_exact_target_operation"
    selected = frame.loc[frame.operation_id.astype(str).eq(str(operation_id))]
    if len(selected) != 1:
        return None, ("duplicate_target_reference_identity" if len(selected) else
                      "no_qualified_history_for_exact_target_operation")
    row = selected.iloc[0]
    reason = _qualified_history(row, mode, representative)
    return (None, reason) if reason else (row, "")


def _coverage_note(histories, mode, operation_id):
    """Retain stored insufficient-history counts; do not manufacture coverage."""
    frame = histories.get(mode, pd.DataFrame())
    coverage = histories.get(mode + "_coverage", pd.DataFrame())
    selected = frame.loc[frame.operation_id.astype(str).eq(str(operation_id))] if not frame.empty and "operation_id" in frame else frame.iloc[:0]
    if len(selected) == 1:
        return _finite(selected.iloc[0].get("reference_physical_runs")) or 0, ""
    selected = coverage.loc[coverage.operation_id.astype(str).eq(str(operation_id))] if not coverage.empty and "operation_id" in coverage else coverage.iloc[:0]
    if len(selected) != 1: return 0, ""
    row = selected.iloc[0]
    count_fields = (["same_instrument_available_runs", "maximum_available_reference_runs", "reference_physical_runs"]
                    if mode == "same_instrument" else
                    ["cross_instrument_available_runs", "maximum_available_reference_runs", "reference_physical_runs"])
    count = next((_finite(row.get(key)) for key in count_fields if _finite(row.get(key)) is not None), 0)
    reason = str(row.get("reason", row.get("cross_instrument_status", "")))
    return count, reason if reason.lower() not in {"", "none", "nan"} else ""


def _operation_candidates(mapped, group_id):
    if mapped.empty or "operation_id" not in mapped or "path_status" not in mapped:
        return mapped.iloc[:0]
    group = mapped.loc[mapped.group_id.eq(group_id)] if "group_id" in mapped and group_id is not None else mapped
    group = eligible_waveforms(group)
    group = group.loc[group.path_status.eq("failed")]
    if "qpm_trace_quality_status" not in group:
        return group.iloc[:0]
    group = group[group.qpm_trace_quality_status.eq("checked_no_er72")]
    return group.sort_values(["operation_index", "operation_id"], kind="stable").drop_duplicates("operation_id")


def _representative(mapped, group_id, histories, selected_path=None):
    candidates = _operation_candidates(mapped, group_id)
    paths, reason, _ = _display_curve_paths(mapped, group_id)
    if not reason and not paths.empty and paths.path_status.eq("survivor").any():
        scores = same_run_distances(paths)
        ident = selected_path or scores.get("strongest_affected_path")
        if ident and not candidates.empty:
            candidates = candidates.copy()
            candidates["independent_path"] = independent_path_ids(candidates)
            pool = candidates.loc[candidates.independent_path.astype(str).eq(ident)].copy()
            path = paths.loc[paths.independent_path.astype(str).eq(ident)]
            if not pool.empty and len(path) == 1:
                median = profile(path.iloc[0].observed_profile)
                pool["_distance_to_path_median"] = [float(np.mean((profile(v) - median) ** 2)) for v in pool.observed_profile]
                return pool.sort_values(["_distance_to_path_median", "operation_index", "operation_id"], kind="stable").iloc[0], "representative_nearest_strongest_affected_path_median_history_not_used"
    for _, candidate in candidates.iterrows():
        if any(_history_lookup(histories, mode, candidate.operation_id, candidate)[0] is not None for mode in MODES[1:]):
            return candidate, "earliest_affected_operation_with_any_compatible_history"
    if not candidates.empty:
        return candidates.iloc[0], "earliest_affected_operation_no_compatible_history"
    return None, "no_quality_cleared_affected_operation_in_group"


def _fallback_anchors(tests, mapped, histories):
    """Follow one existing historical source, never maximize cross-view agreement."""
    failed = _operation_candidates(mapped, None)
    failed_ids = set(failed.operation_id.astype(str)) if not failed.empty else set()
    for mode in MODES[1:]:
        frame = histories.get(mode, pd.DataFrame())
        if frame.empty: continue
        candidates = frame[frame.operation_id.astype(str).isin(failed_ids)] if failed_ids else frame
        # If affected mapping exists but has no compatible history, do not
        # substitute shared operations or a surviving barcode's anomaly.
        if not failed_ids and not mapped.empty and "path_status" in mapped and mapped.path_status.eq("failed").any():
            continue
        good = [not _qualified_history(row, mode) for _, row in candidates.iterrows()]
        candidates = candidates.loc[np.asarray(good, dtype=bool)]
        if candidates.empty: continue
        selected = _display_rows(pd.DataFrame(), candidates, mode)
        anchors = []
        for row in selected[:EVIDENCE_WAVEFORM_SLOTS]:
            matching = mapped.loc[mapped.operation_id.astype(str).eq(str(row.operation_id))] if not mapped.empty and "operation_id" in mapped else pd.DataFrame()
            representative = matching.iloc[0] if len(matching) == 1 else row
            group_id = representative.get("group_id")
            group_tests = tests.loc[tests.group_id.eq(group_id)] if not tests.empty and "group_id" in tests and group_id is not None else pd.DataFrame()
            within = group_tests.iloc[0] if len(group_tests) == 1 else None
            anchors.append((within, representative,
                ("affected_path_" if failed_ids else "shared_path_") + mode,
                "historical_source_selected_event", row))
        return anchors
    return []


def build_matched_events(tests, mapped, histories, lineage=None):
    """Return fixed event identities plus three coverage rows per actual event.

    No input table, barcode label, score, p-value, or independent display
    selection is modified. Historical panels must share one exact target ID.
    """
    display = display_internal_tests(tests, mapped)
    from qpm_discovery_timeline import build_discovery_timeline
    from qpm_same_run_matched_selection import select_same_run_matched_groups
    timeline = build_discovery_timeline(tests, mapped, histories)
    selection = select_same_run_matched_groups(tests, mapped)
    scan_lookup = {str(row["group_id"]): row for row in timeline["group_scan"]}
    matched_firsts = {row["baseline_id"]: row for row in timeline["summary"] if row["discovery_mode"] == "matched"}
    anchors = []
    if selection["group_ids"]:
        for chosen in selection["selected_groups"]:
            group_id = chosen["group_id"]
            choices = display.loc[display.group_id.astype(str).eq(str(group_id))] if not display.empty else display
            row = choices.iloc[0].copy() if len(choices) == 1 else None
            if row is not None:
                for key in [*METRICS, "strongest_affected_path", "strongest_affected_planned_order"]:
                    row[key] = chosen.get(key)
            representative, rule = _representative(mapped, group_id, histories, chosen.get("strongest_affected_path"))
            anchors.append((row, representative, "within_run_selected_group", rule, None))
    events, coverage = [], []
    for slot in range(1, min(len(anchors), EVIDENCE_WAVEFORM_SLOTS) + 1):
        within, representative, origin, rule, source_row = anchors[slot - 1]
        representative = representative if representative is not None else pd.Series(dtype=object)
        operation_id = str(representative.get("operation_id")) if pd.notna(representative.get("operation_id")) else None
        group_id = within.get("group_id") if within is not None else representative.get("group_id")
        step = str(within.get("step_label")) if within is not None else " · ".join(
            str(representative.get(key, "")) for key in ["workflow_stage", "process_step"])
        origin_role = (within.get("evidence_role") if within is not None else
                       source_row.get("evidence_role") if source_row is not None else "unresolved")
        group_scan = scan_lookup.get(str(group_id), {})
        is_anchor = str(group_id) == str(selection.get("anchor_group_id"))
        qualified_anchor = bool(selection.get("anchor_has_qualified_selective_evidence", False))
        group_rows = mapped.loc[mapped.group_id.eq(group_id)] if not mapped.empty and "group_id" in mapped and group_id is not None else mapped.iloc[:0]
        event = dict(slot=slot, anchor_origin=origin, anchor_step=step, anchor_evidence_role=str(origin_role),
            group_id=_json(group_id), first_operation_index=_finite(within.get("first_operation_index")) if within is not None else _finite(representative.get("operation_index")),
            target_operation_id=operation_id, target_operation_index=_finite(representative.get("operation_index")),
            target_planned_order=_finite(representative.get("planned_order")),
            target_path_label=affected_path_label(representative),
            strongest_affected_path=str(within.get("strongest_affected_path", "unresolved")) if within is not None else "unresolved",
            representative_selection_rule=rule, representative_is_affected=str(representative.get("path_status")) == "failed",
            representative_profile_basis=_target_profile(representative)[1],
            operation=str(representative.get("operation", "unresolved")), pipette=str(representative.get("pipette", "unresolved")),
            programmed_volume_ul=_finite(representative.get("programmed_volume_ul")),
            liquid_class_index=_finite(representative.get("liquid_class_index")),
            location=str(representative.get("location", "unresolved")),
            material_type=str(within.get("material_type", "unresolved")) if within is not None else str(representative.get("material_type", "unresolved")),
            earliest_for=["within_run"] if is_anchor and qualified_anchor else [],
            discovery_role=selection["selection_status"] if is_anchor else "same_run_selected_later_event",
            same_run_comparison_anchor=is_anchor, same_run_anchor_qualified=qualified_anchor,
            descriptive_selection_role=selection.get("group_roles", {}).get(str(group_id), "descriptive"),
            matched_selection=selection,
            global_discovery_earliest_for=timeline["matched_group_reasons"].get(str(group_id), {}).get("earliest_for", []),
            discovery_by_view=group_scan.get("views", {}), matched_firsts=matched_firsts,
            views={})
        if group_scan:
            event["first_operation_index"] = group_scan["group_start_operation_index"]
            event["anchor_step"] = group_scan.get("step") or event["anchor_step"]
        affected_candidates = _operation_candidates(mapped, group_id)
        event["first_affected_operation_index"] = (_finite(affected_candidates.iloc[0].operation_index)
            if not affected_candidates.empty else None)
        event["earlier_affected_operations_without_compatible_history"] = int(
            affected_candidates.operation_index.lt(event["target_operation_index"]).sum()) if (
                not affected_candidates.empty and event["target_operation_index"] is not None) else 0
        paths, unavailable, _ = _display_curve_paths(mapped, group_id) if within is not None else (pd.DataFrame(), "no_barcode_selective_group_for_target", 0)
        representative_in_group = bool(operation_id and not group_rows.empty and group_rows.operation_id.astype(str).eq(operation_id).any())
        paired = (not unavailable and not paths.empty and paths.path_status.eq("failed").any() and paths.path_status.eq("survivor").any())
        within_available = bool(within is not None and paired and representative_in_group and event["representative_is_affected"])
        if not within_available:
            reason = unavailable or ("anchored_target_not_in_affected_group" if not representative_in_group or not event["representative_is_affected"] else "affected_or_comparison_counterpart_unavailable")
        else: reason = ""
        event["views"]["within_run"] = dict(available=within_available, unavailable_reason=reason,
            reference_physical_runs=0, target_operation_id=operation_id, target_operation_index=event["target_operation_index"],
            profile_unit="raw_sensor_counts", group_id=_json(group_id),
            n_failed=int(paths.path_status.eq("failed").sum()) if "path_status" in paths else 0,
            n_comparison=int(paths.path_status.eq("survivor").sum()) if "path_status" in paths else 0,
            descriptive_only=bool(within.get("curve_descriptive_only", False)) if within is not None else True,
            failed_path_deviation_auc=_finite(within.get("failed_path_deviation_auc")) if within is not None else None,
            permutation_p=_finite(within.get("permutation_p")) if within is not None else None,
            bh_fdr_q=_finite(within.get("bh_fdr_q")) if within is not None else None)
        event["views"]["within_run"].update(metric_payload(within, METRICS))
        for mode in MODES[1:]:
            row, reason = _history_lookup(histories, mode, operation_id, representative) if operation_id else (None, "anchored_target_operation_unavailable")
            available_count, saved_reason = _coverage_note(histories, mode, operation_id)
            if row is None and saved_reason:
                reason += ": " + saved_reason
            other_count = 0
            if not group_rows.empty:
                ids = set(group_rows.operation_id.astype(str)) - {operation_id}
                other_count = sum(_history_lookup(histories, mode, ident)[0] is not None for ident in ids)
            event["views"][mode] = dict(available=row is not None, unavailable_reason=reason,
                target_operation_id=operation_id, target_operation_index=event["target_operation_index"],
                reference_physical_runs=int(row.reference_physical_runs) if row is not None else 0,
                reference_instruments=int(row.get("reference_instruments", 1)) if row is not None else 0,
                reference_uncertainty=str(row.get("reference_uncertainty", "unrecorded")) if row is not None else "unavailable",
                **metric_payload(row, METRICS),
                available_reference_physical_runs=int(available_count),
                profile_unit=str(row.get("reference_profile_unit", "raw_sensor_counts")) if row is not None else "raw_sensor_counts",
                reference_positive=historical_positive(row) if row is not None else None,
                qpm_anomaly_percentile=_finite(row.qpm_anomaly_percentile) if row is not None else None,
                matched_reference_level=str(row.matched_reference_level) if row is not None else None,
                other_group_operations_with_compatible_history=other_count,
                no_substitute_operation_used=True)
        for mode, view in event["views"].items():
            result = event["discovery_by_view"].get(mode, {}).get("earliest_result") or {}
            coverage.append({"slot": slot, "baseline_id": mode, "group_id": _json(group_id), "anchor_origin": origin,
                "anchor_step": event["anchor_step"], "anchor_evidence_role": str(origin_role),
                "earliest_for_view": mode in event["earliest_for"],
                "same_run_anchor_event": event["same_run_comparison_anchor"],
                "global_discovery_earliest_for_view": mode in event["global_discovery_earliest_for"],
                "discovery_operation_index": result.get("operation_index"),
                "discovery_operation_id": result.get("operation_id"), **view})
        events.append(event)
    return events, pd.DataFrame(coverage, columns=list(coverage[0]) if coverage else
        ["slot", "baseline_id", "available", "target_operation_id", "target_operation_index", "group_id", *METRICS])


def _role(event):
    role = event["anchor_evidence_role"]
    if role == "initial_candidate": return "Earliest selective anchor (existing result)"
    if role in {"same_transaction_confirmation", "downstream_support"}: return "Later selective anchor (existing result)"
    if role == "descriptive_insufficient_replication": return "Descriptive anchor — insufficient replication"
    if event["anchor_origin"].startswith("within_run"): return "Illustrative anchor — no qualifying initial result"
    return "Historical anchor — not barcode-selective proof"


def _unavailable(ax, event, mode, reason):
    target = event.get("target_operation_index")
    target_text = f"op {int(target)}" if target is not None else "target operation unavailable"
    ax.text(.5, .5, "Unavailable for this exact target\n" + target_text + "\n" + "\n".join(textwrap.wrap(reason.replace("_", " "), 43)),
            transform=ax.transAxes, ha="center", va="center", fontsize=9, color="#65716D")
    ax.set_axis_off()


def _view_discovery_role(event, mode):
    if "same_run_comparison_anchor" in event:
        start = event.get("first_operation_index")
        suffix = f" · group starts op {int(start)}" if start is not None else ""
        if event["same_run_comparison_anchor"]:
            reference_like = event.get("discovery_role") == "reference_like_same_run_context"
            if reference_like:
                return ("Reference-like same-run context" if mode == "within_run" else
                        "SAME EVENT: reference-like same-run context") + suffix
            return ("Earliest measurable contrast (not onset)" if mode == "within_run" else
                    "SAME EVENT as earliest same-run contrast") + suffix
        selected_role = str(event.get("descriptive_selection_role", "descriptive context")).replace("_", " ")
        return (selected_role if mode == "within_run" else "SAME EVENT: " + selected_role) + suffix
        result = event.get("discovery_by_view", {}).get(mode, {})
        if result.get("earliest_result"):
            return "SAME later event — affected-path reference anomaly"
        if result.get("covered_count", 0):
            return "SAME later event — covered; no affected-path anomaly"
        return "SAME later event — historical coverage unavailable"
    if event.get("discovery_role") == "unmapped_context_not_matched_discovery":
        return ("No verified matched path group — not testable" if mode == "within_run" else
                "Historical context only — not matched discovery")
    result = event.get("discovery_by_view", {}).get(mode, {})
    earliest = result.get("earliest_result") or {}
    if mode in event.get("earliest_for", []):
        index = earliest.get("operation_index")
        suffix = ((f" · group starts op {int(index)}" if mode == "within_run" else f" · op {int(index)}")
                  if index is not None else "")
        return ("EARLIEST covered selective divergence" if mode == "within_run" else
                "EARLIEST covered affected-path reference anomaly") + suffix
    if earliest:
        return "Later selective result (existing screen)" if mode == "within_run" else "Later affected-path anomaly — not proven support"
    if mode == "within_run":
        return "Descriptive context — no qualifying selective divergence here"
    if result.get("covered_count", 0):
        return "Covered affected paths — no qualifying anomaly here"
    return "Historical coverage unavailable — observed curves only"


def _distance_note(view):
    return score_note(view, compact=True)


def plot_matched_comparison(output_dir, lineage, tests, mapped, histories, events, palette):
    from qpm_group_path_display import build_group_path_context, plot_group_paths, group_path_note, context_metadata, highlight_affected_path
    """Draw group context and an explicit identical-operation historical pair."""
    plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none"})
    output_dir = Path(output_dir)
    display = display_internal_tests(tests, mapped)
    row_count = max(1, len(events))
    fig = plt.figure(figsize=(18, 5 + 5 * row_count), layout="constrained", facecolor=palette.get("paper", "white"))
    grid = fig.add_gridspec(1 + row_count, 3, height_ratios=[1.15] + [1.1] * row_count)
    fig.get_layout_engine().set(w_pad=.12, h_pad=.16, wspace=.06, hspace=.09)
    outcome_axis = fig.add_subplot(grid[0, :])
    plot_barcode_audit(outcome_axis, lineage, palette)
    if outcome_axis.axison and outcome_axis.get_yscale() != "linear":
        raise ValueError("Matched barcode outcome axis must be linear")
    fig.suptitle("Matched-event comparison — earliest measurable same-run contrast, then later evidence\n" + figure_run_header(output_dir)
                 + "\nSame selected operation group in every column · historical discoveries do not reorder these rows",
                 fontsize=14, fontweight="bold", color=palette["ink"])
    group_displays = []
    for slot in range(1, row_count + 1):
        event = events[slot - 1] if slot <= len(events) else None
        for column, mode in enumerate(MODES):
            ax = fig.add_subplot(grid[slot, column])
            if event is None:
                message = ("No paired same-run event is available\nHistorical discoveries remain in the separate discovery section"
                           if not events else "No additional same-run-selected event")
                ax.text(.5, .5, "No matched event selected\n" + message, ha="center", va="center", transform=ax.transAxes, fontsize=9)
                ax.set_axis_off()
                continue
            view = event["views"][mode]
            discovery = event.get("discovery_by_view", {}).get(mode, {})
            firing = discovery.get("earliest_result") or {}
            within_rows = display.loc[display.group_id.eq(event["group_id"])] if not display.empty and "group_id" in display else pd.DataFrame()
            context = build_group_path_context(mapped, histories, event["group_id"], mode)
            group_displays.append(dict(slot=slot, baseline_id=mode, **context_metadata(context)))
            if context["available"]:
                plot_group_paths(ax, context, palette)
                if mode == "within_run":
                    highlight_affected_path(ax, context, independent_path=event.get("strongest_affected_path"),
                                            ranked=True, coverage=coverage_label(view))
                else:
                    scored, _ = _history_lookup(histories, mode, event["target_operation_id"])
                    highlight_affected_path(ax, context, operation_id=event["target_operation_id"],
                        operation_index=event.get("target_operation_index"),
                        observed_profile=scored.reference_observed_profile if scored is not None else None)
                note = group_path_note(context)
                if mode == "within_run":
                    note += "\n" + _distance_note(view)
                    note += f"\nCoverage winner: {event.get('material_type', '')} {event.get('strongest_affected_path', 'unresolved')}"
                    if view.get("descriptive_only", True) or view.get("failed_path_deviation_auc") is None:
                        note += "\nDescriptive curves only; no additional AUC / p / q"
                    else:
                        q = view.get("bh_fdr_q")
                        q_text = f"{q:.3g}" if q is not None else "unavailable"
                        note += f"\nExisting group AUC {view['failed_path_deviation_auc']:.3f}; BH q {q_text}"
                elif firing:
                    note += f"\nFirst above-background affected op {int(firing['operation_index'])}"
                else:
                    note += ("\nCovered affected operations: no qualifying anomaly here" if discovery.get("covered_count", 0)
                             else "\nAffected-path history unavailable; no group score inferred")
                if mode != "within_run":
                    note += f"\nSelected affected op {event.get('target_operation_index')}: {event.get('target_path_label', 'mapped path unresolved')}"
                    note += f"\nSelected op baseline: {view.get('reference_physical_runs', 0)} runs / {view.get('reference_instruments', 0)} instruments"
                    if view.get("waveform_deviation_score") is not None:
                        note += "\n" + _distance_note(view)
                    note += "\n" + background_note(view, compact=True)
                    affected_positive = discovery.get("affected_positive_paths", 0)
                    comparison_positive = discovery.get("comparison_positive_paths", 0)
                    note += f"\nAbove-background paths: {affected_positive} affected / {comparison_positive} comparison"
                    if affected_positive and comparison_positive:
                        note += " · common-mode possible"
                    note += "\nIndividual-op evidence only; no group score inferred"
                annotation = ax.text(.02, .03, note, transform=ax.transAxes, fontsize=6.2, va="bottom", zorder=9,
                    bbox={"facecolor": "white", "alpha": .9, "edgecolor": "none"})
                annotation.set_in_layout(False)
                ax.set(xlim=(0, 100), xlabel="Normalized waveform position (%)",
                       ylabel="Normalized shape (dimensionless)" if context.get("profile_unit") == "dimensionless_shape" else "Baseline-centered raw sensor counts")
                ax.legend(fontsize=6.1, loc="upper right", framealpha=.9).set_zorder(10)
            elif view["available"] and mode != "within_run":
                # A shared, unmapped operation remains unassigned: no barcode
                # class or group median is invented merely to fill a panel.
                selected, _ = _history_lookup(histories, mode, event["target_operation_id"])
                _waveform(ax, selected, mode, mapped, palette, slot - 1, histories=histories)
            else:
                _unavailable(ax, event, mode, context.get("unavailable_reason") or view["unavailable_reason"])
            ax.grid(axis="y", alpha=.15)
            common = f"Matched event {slot}/{len(events)} · {event['anchor_step']}"
            title = "\n".join(textwrap.wrap(common, 56)[:2])
            title += "\n" + LABELS[mode] + "\n" + "\n".join(textwrap.wrap(_view_discovery_role(event, mode), 63))
            ax.set_title(title, loc="left", fontsize=8.5, fontweight="bold",
                         color=palette["coral"] if event.get("same_run_comparison_anchor") and event.get("same_run_anchor_qualified") else palette["ink"], pad=9)
            if event.get("same_run_comparison_anchor") and event.get("same_run_anchor_qualified"):
                for spine in ax.spines.values():
                    spine.set_edgecolor(palette["coral"]); spine.set_linewidth(1.6)
    fig.supxlabel("Thin coral/teal = individual affected/surviving-comparison paths; thick coral/teal = group medians (one vote per path). Gold = separate path-matched historical 5th–95th bands and medians, not pooled percentiles.\n"
                  "All observed paths remain visible when history is partial or missing. Pooled all-instrument panels retain raw amplitude; sensor comparability is assumed, not calibrated. These overlapping views do not establish causal onset or transfer error.",
                  fontsize=8, color=palette["ink"])
    for extension in ["png", "pdf", "svg"]:
        fig.savefig(output_dir / f"qpm_matched_evidence.{extension}", dpi=180)
    plt.close(fig)
    return dict(version=VERSION, historical_quantiles_pooled=False, all_observed_paths_retained=True,
                group_statistics_recomputed=False, displays=group_displays)


def write_matched_comparison(output_dir, lineage, tests, mapped, histories, config, palette, independent_payload=None):
    """Write a new display layer; all source scores and selections are retained."""
    output_dir = Path(output_dir)
    from qpm_same_run_matched_selection import select_same_run_matched_groups
    output_dir.mkdir(parents=True, exist_ok=True)
    histories = dict(histories)
    for mode in MODES[1:]:
        path = output_dir / f"qpm_baseline_{mode}_coverage.csv"
        if path.is_file() and mode + "_coverage" not in histories:
            try:
                histories[mode + "_coverage"] = pd.read_csv(path)
            except pd.errors.EmptyDataError:
                histories[mode + "_coverage"] = pd.DataFrame()
    events, coverage = build_matched_events(tests, mapped, histories, lineage)
    coverage.to_csv(output_dir / "qpm_matched_evidence.csv", index=False)
    group_display = plot_matched_comparison(output_dir, lineage, tests, mapped, histories, events, palette) or {}
    group_file = output_dir / "qpm_matched_group_paths.json"
    group_file.write_text(json.dumps(_json(group_display), indent=2, allow_nan=False))
    files = {extension: str(output_dir / f"qpm_matched_evidence.{extension}") for extension in ["png", "pdf", "svg", "csv"]}
    output_hashes = {path: hashlib.sha256(Path(path).read_bytes()).hexdigest() for path in files.values()}
    payload = dict(version=VERSION, status="available" if events else "no_available_anchor_event",
        barcode_y_scale="linear", anchor_selection_policy=MATCHING_POLICY, evidence_slots=len(events), maximum_evidence_slots=EVIDENCE_WAVEFORM_SLOTS,
        evidence_rows_forced=False,
        same_target_operation_required=True, unavailable_comparisons_not_substituted=True,
        group_statistics_recomputed=False, waveform_scores_recomputed=False, barcode_labels_changed=False,
        independent_selections_changed=False, combined_confidence_or_causal_score_created=False,
        target_views_are_not_independent_biological_replication=True,
        minimum_reference_physical_runs=1, configured_reference_minimum=config.get("minimum_reference_physical_runs", 1),
        historical_context_does_not_imply_anomaly=True,
        events=events, coverage=coverage.to_dict("records"), files=files, output_sha256=output_hashes,
        group_path_display=group_display, group_path_display_file=str(group_file),
        matched_selection_policy_changed=True, each_views_earliest_group_retained=False,
        same_run_anchored_matched_comparison=True,
        historical_discoveries_do_not_select_matched_rows=True,
        matched_selection=events[0]["matched_selection"] if events else select_same_run_matched_groups(tests, mapped),
        figure_png=files["png"], figure_pdf=files["pdf"], figure_svg=files["svg"],
        code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (output_dir / "qpm_matched_evidence_manifest.json").write_text(json.dumps(_json(payload), indent=2, allow_nan=False))
    return _json(payload)


def html_section(output_dir, payload):
    """A distinct aligned view, never a relabeling of independent nominations."""
    if not payload:
        return '<section id="matched-evidence"><h2>Matched workflow events</h2><p>Matched-event display unavailable; no aligned evidence is inferred.</p></section>'
    encoded = base64.b64encode(Path(payload["figure_png"]).read_bytes()).decode("ascii")
    events = payload.get("events", [])
    displays = {(entry["slot"], entry["baseline_id"]): entry
                for entry in payload.get("group_path_display", {}).get("displays", [])}
    rows = []
    for event in events:
        target = event.get("target_operation_index")
        target_text = f"op {int(target)}" if target is not None else "Unavailable"
        first = event.get("first_operation_index")
        if first is not None and target is not None and first != target:
            target_text = f"Group starts op {int(first)}; exact target op {int(target)}"
        row_role = ("EARLIEST MEASURABLE SAME-RUN ANCHOR (NOT ONSET)"
                    if event.get("same_run_comparison_anchor") and event.get("discovery_role") != "reference_like_same_run_context" else
                    str(event.get("descriptive_selection_role", "descriptive context")).replace("_", " "))
        values = [str(event["slot"]), event["anchor_step"], target_text, row_role]
        for mode in MODES:
            view = event["views"][mode]
            group = displays.get((event["slot"], mode), {})
            if group.get("available"):
                description = f"{group['n_failed']} affected / {group['n_survivor']} surviving-comparison curves + medians"
                if mode != "within_run":
                    description += (f"; baseline-covered paths: {group['covered_failed_paths']}/{group['n_failed']} affected, "
                                    f"{group['covered_survivor_paths']}/{group['n_survivor']} comparison")
                    description += "; " + background_note(view, compact=True).replace("\n", "; ")
                values.append(_view_discovery_role(event, mode) + "; " + description)
            else:
                values.append(("Recorded operation available, barcode paths unresolved" if view["available"] else
                               "Unavailable: " + view["unavailable_reason"].replace("_", " ")))
        rows.append("<tr>" + "".join("<td>" + html.escape(str(value)) + "</td>" for value in values) + "</tr>")
    timing_rows = [{**view, "baseline_id": mode, "slot": event["slot"],
                    "operation_index": event.get("first_operation_index") if mode == "within_run" else event.get("target_operation_index")}
                   for event in events for mode, view in event["views"].items()]
    return f'''<section id="matched-evidence"><h2>2. Matched-event comparison — earliest measurable same-run contrast first</h2>
<p><strong>The first row is selected from the same run only:</strong> the earliest covered nonzero weighted difference between affected and comparison paths. The exact same group and target path-operation IDs are then shown in both historical columns. Historical scores cannot change this anchor. Later large weighted differences are shown in chronological order, up to five events. A measurable contrast is not a statistically qualified deviation or the first physical failure.</p>
<p><strong>SAME EVENT does not mean three independent discoveries.</strong> Historical cells can show compatible evidence, sparse reference context or no coverage at that event. The separate discovery summary independently ranks each population; the strongest operation is not automatically the first failure or the root cause.</p>
<p class="guard"><strong>Historical baseline bands are operation-matched; different operation bands are not averaged.</strong> Every historical curve is checked against its own recorded operation and compatible settings. Distinct gold 5th–95th bands and historical medians are overlaid separately; they are never averaged into a fictitious group percentile band. All physically verified observed paths remain visible when history is partial or absent, with separate affected/comparison coverage counts. No history does not mean normal. The all-instrument baseline pools compatible prior physical runs, including target-instrument history, with one vote per run. Raw amplitudes are retained under an explicit uncalibrated instrument-comparability assumption.</p>
<p>One affected barcode is sufficient for a descriptive comparison with one or more surviving paths. AUC/p/q still require adequate replication. One compatible historical run is sufficient to display a reference curve, but its band collapses and variability is unestimated; sparse histories do not receive a percentile assertion. If no physically verified paired same-run group exists, no shared historical waveform is substituted for a missing anchor.</p>
<p>Group medians do not inherit an individual operation's percentile or significance. Original inferential statistics and barcode calls are preserved; descriptive rankings and display choices are updated. Retries do not increase independent path counts. Simultaneous affected and surviving reference deviations remain common-mode possibilities, not barcode-selective proof.</p>
<p>These views reuse target data and overlapping historical populations; they are not three independent biological replications, a combined confidence score or proof of cause. Historical membership uses strictly earlier recorded dates; clock/timezone and archive availability remain unverified. Empirical bands are not calibrated transfer-volume error limits.</p>
<div class="table-scroll"><table class="data-table"><thead><tr>{''.join('<th>'+name+'</th>' for name in ['Event','Workflow step','Individual score-provenance operation','Same-run-selected role','Same run','Same instrument','All instruments (pooled)'])}</tr></thead><tbody>{''.join(rows) if rows else '<tr><td colspan="7">No paired same-run operation group is available; no historical substitute is used.</td></tr>'}</tbody></table></div>
<img src="data:image/png;base64,{encoded}" alt="Affected and surviving path curves and medians at actual same-run-selected steps across all three comparison views; historical bands remain path-specific">
{background_html(timing_rows)}
{elapsed_html(timing_rows)}
<p class="files"><a href="qpm_matched_group_paths.json">All displayed paths, group medians and individual reference-band provenance</a><a href="qpm_matched_evidence.csv">Unchanged selected-operation coverage and scores</a><a href="qpm_matched_evidence_manifest.json">Matching policy and provenance</a><a href="qpm_matched_evidence.png">PNG</a><a href="qpm_matched_evidence.pdf">PDF</a><a href="qpm_matched_evidence.svg">SVG</a></p></section>'''
