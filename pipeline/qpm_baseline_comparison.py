"""Parallel QPM comparators: internal, same instrument, all instruments.

Never overlay the two historical populations or turn their agreement into
independent replication. This audit does not replace the primary plugin route.
"""
from __future__ import annotations

import base64
import html
import json
from pathlib import Path
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MaxNLocator
import numpy as np
import pandas as pd

from qpm_cross_instrument_reference import REFERENCE_FIELDS
from qpm_internal_comparison import collapse_paths, profile
from qpm_waveform_reference import PROFILE_COLUMNS
from qpm_trace_quality import QUALITY_FIELDS, eligible_waveforms
from qpm_ranked_discovery import METRICS, add_history_distances, annotate_history_scope, same_run_distances, select_ranked_rows, select_historical_rows, affected_path_label, expanded_mask_rows, mask_priority
from qpm_deviation_display import score_note, scoring_html, coverage_label, strongest_label, background_note
from qpm_background_calibration import BACKGROUND_FIELDS, historical_positive, historical_category

VERSION = "qpm-parallel-baselines-2.0.0-background-first"
EVIDENCE_WAVEFORM_SLOTS = 5
MODES = ["within_run", "same_instrument", "cross_instrument"]
LABELS = {
    "within_run": "1. Same run — no historical baseline",
    "same_instrument": "2. Same-instrument historical baseline",
    "cross_instrument": "3. All-instrument pooled baseline",
}
CONTEXT = ["observation_id", "physical_run_id", "instrument_id", "archive_id", "chip_lane",
           "operation_id", "operation_index", "operation", "pipette", "programmed_volume_ul",
           "event_time", "workflow_stage", "process_step", "location", "liquid_class_index",
           "liquid_class_name", "container_geometry_name", "command_context_status", "pressure_unit"] + QUALITY_FIELDS


def _json(value):
    if isinstance(value, dict):
        return {k: _json(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_json(v) for v in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def positive_history(frame: pd.DataFrame, config: dict) -> pd.Series:
    return frame.apply(historical_positive, axis=1).astype(bool) if not frame.empty else pd.Series(False, index=frame.index, dtype=bool)


def enrich_history(target: pd.DataFrame, scores: pd.DataFrame, config: dict) -> pd.DataFrame:
    # Reject malformed schemas before a duplicate label becomes an ambiguous
    # Series field later in discovery. Never arbitrarily keep one duplicate.
    for name, frame in [("target", target), ("reference scores", scores)]:
        duplicated = frame.columns[frame.columns.duplicated()].unique().tolist()
        if duplicated:
            raise ValueError(f"Duplicate columns in {name}: {duplicated}")
    target = eligible_waveforms(target)
    scores = eligible_waveforms(scores)
    context = target[[c for c in CONTEXT if c in target]].copy()
    context["observed_profile"] = [json.dumps(v.tolist()) for v in target[PROFILE_COLUMNS].to_numpy(float)] if not target.empty else []
    fields = list(dict.fromkeys([c for c in [*REFERENCE_FIELDS, *BACKGROUND_FIELDS] if c in scores] +
        [c for c in scores if c.startswith(("volume_proxy_", "waveform_equivalent_", "equivalent_volume_", "aggregate_validation_", "delivered_volume_"))]))
    result = context.merge(scores[["operation_id", *fields]], on="operation_id", how="inner", validate="one_to_one") if not scores.empty else context.iloc[:0].copy()
    if result.empty:
        # Stable schemas even when no instrument history exists.
        missing = {c: pd.Series(dtype=object) for c in [*REFERENCE_FIELDS, *BACKGROUND_FIELDS] if c not in result}
        result = pd.concat([result, pd.DataFrame(missing)], axis=1)
        result["reference_positive"] = pd.Series(dtype=bool)
        result["evidence_role"] = pd.Series(dtype=str)
        return result
    result = result.sort_values("operation_index").reset_index(drop=True)
    result["reference_positive"] = positive_history(result, config)
    result["evidence_role"] = result.apply(historical_category, axis=1)
    indices = result.index[result.reference_positive]
    result["earliest_background_excess"] = False
    if len(indices):
        result.loc[indices[0], "earliest_background_excess"] = True
    result["interpretation"] = "background_relative_reference_only_not_barcode_selective_not_causal"
    return result


def summarize_baselines(lineage, tests, mapped, target, histories, coverages, members, metadata):
    """Always return exactly three rows, including unavailable comparators."""
    rows = []
    eligible = tests[tests.eligible_internal_comparison.astype(bool)] if not tests.empty else tests
    positive = tests[tests.evidence_role.isin(["initial_candidate", "same_transaction_confirmation", "downstream_support"])] if not tests.empty else tests
    affected = lineage[lineage.path_status.eq("failed")]
    high_only = affected.empty and lineage.path_status.eq("overrepresented").any()
    within = dict(baseline_id="within_run", baseline=LABELS["within_run"],
                  status="selective_candidate_detected" if not positive.empty else
                         "tested_no_qualifying_selective_step" if not eligible.empty else
                         "not_applicable_high_representation_candidates_separate" if high_only else
                         "not_testable_no_affected_paths" if affected.empty else "unresolved_internal_comparison",
                  target_operations=len(target), mapped_operations=mapped.operation_id.nunique() if not mapped.empty else 0,
                  operation_groups=len(tests), testable_groups=len(eligible),
                  untestable_groups=len(tests) - len(eligible), positive_groups=len(positive),
                  fdr_supported_groups=int(eligible.bh_fdr_q.le(.05).sum()) if not eligible.empty else 0,
                  scored_operations=mapped.loc[mapped.group_id.isin(eligible.group_id), "operation_id"].nunique() if not mapped.empty and not eligible.empty else 0,
                  reference_physical_runs=0, reference_instruments=0, profile_unit="raw_sensor_counts",
                  earliest_operation_index=int(positive.first_operation_index.min()) if not positive.empty else None,
                  comparison_basis="leave_one_path_out_same_run_survivors; no_historical_baseline",
                  limitation="Surviving paths are not certified healthy; block/timing confounding and sparse replication remain possible.")
    rows.append(within)
    for mode in MODES[1:]:
        frame, coverage, cohort = histories[mode], coverages[mode], members[mode]
        positives = frame[frame.reference_positive] if not frame.empty else frame
        categories = frame.apply(historical_category, axis=1).value_counts().to_dict() if not frame.empty else {}
        refs = cohort.reference_physical_run_id.nunique() if not cohort.empty else 0
        instruments = cohort.reference_instrument_id.nunique() if not cohort.empty else 0
        available_max = coverage.get("maximum_available_reference_runs", coverage.get("cross_instrument_available_runs", pd.Series(dtype=float))).max()
        rows.append(dict(baseline_id=mode, baseline=LABELS[mode],
                         status="calibrated_historical_abnormalities" if categories.get("calibrated_significant_abnormality", 0) else
                                "exploratory_above_background" if not positives.empty else
                                "unresolved_background_calibration" if categories.get("unresolved", 0) else
                                "no_qualifying_background_excess" if not frame.empty else
                                "disabled_by_explicit_policy" if metadata[mode].get("enabled") is False else
                                "unavailable_no_usable_target_waveforms" if target.empty else "unavailable_insufficient_compatible_history",
                         target_operations=len(target), scored_operations=len(frame),
                         unresolved_operations=max(0, len(target) - len(frame)), positive_operations=len(positives),
                         calibrated_significant_operations=categories.get("calibrated_significant_abnormality", 0),
                         exploratory_above_background_operations=categories.get("exploratory_above_background", 0),
                         within_background_operations=categories.get("within_background", 0),
                         unresolved_background_operations=categories.get("unresolved", 0),
                         reference_physical_runs=refs, reference_instruments=instruments,
                         reference_runs_per_operation_min=int(frame.reference_physical_runs.min()) if not frame.empty else 0,
                         reference_runs_per_operation_max=int(frame.reference_physical_runs.max()) if not frame.empty else 0,
                         maximum_available_compatible_runs=int(available_max) if pd.notna(available_max) else 0,
                         cross_step_scored_operations=int(frame.matched_reference_level.str.contains("cross_step|all_compatible_settings", regex=True).sum()) if not frame.empty else 0,
                         future_reference_member_groups=int(cohort.reference_includes_future.astype(str).str.lower().eq("true").sum()) if not cohort.empty else 0,
                         profile_unit=(str(frame.reference_profile_unit.iloc[0]) if not frame.empty else "raw_sensor_counts"),
                         earliest_operation_index=int(positives.operation_index.min()) if not positives.empty else None,
                         comparison_basis=("same_instrument_and_pipette_only" if mode == "same_instrument" else
                                           str(frame.reference_scope.iloc[0]) if not frame.empty else "all_instruments_pooled"),
                         limitation="Empirical, not certified healthy; reference anomalies are not barcode-selective evidence, calibrated failure probabilities or delivered-volume errors."))
    return pd.DataFrame(rows)


def later_evidence(first, candidates, index_column, identity_column, step_column,
                   limit=EVIDENCE_WAVEFORM_SLOTS - 1):
    """Prefer distinct later steps, then fill repeats, without changing evidence.

    The caller supplies qualifying rows only (or explicitly illustrative rows).
    Display diversity is not a causal or statistical ranking. Returned rows are
    chronological, unique, and strictly after the first displayed operation.
    """
    candidates = eligible_waveforms(candidates)
    if candidates.empty or limit <= 0:
        return []
    later = candidates[candidates[index_column].gt(first[index_column])].sort_values(
        index_column, kind="stable").drop_duplicates(identity_column)
    selected, used_steps, used_ids = [], {str(first[step_column])}, {str(first[identity_column])}
    for diverse_only in (True, False):
        for _, row in later.iterrows():
            identity, step = str(row[identity_column]), str(row[step_column])
            if identity in used_ids or (diverse_only and step in used_steps):
                continue
            selected.append(row)
            used_ids.add(identity)
            used_steps.add(step)
            if len(selected) == limit:
                return sorted(selected, key=lambda r: r[index_column])
    return sorted(selected, key=lambda r: r[index_column])


def select_path_reference_display(evidence):
    """Never borrow another barcode's anomaly as support for the first path."""
    evidence = eligible_waveforms(evidence)
    if evidence.empty:
        return []
    positives = evidence[evidence.reference_positive.astype(bool)].sort_values("operation_index", kind="stable")
    if positives.empty:
        return []
    first = positives.iloc[0]
    same_path = positives[positives.planned_order.eq(first.planned_order)]
    return [first] + later_evidence(first, same_path, "operation_index", "operation_id", "process_step")


def _display_curve_paths(mapped: pd.DataFrame, group_id) -> tuple[pd.DataFrame, str, int]:
    """Return existing independent raw paths, not statistical eligibility.

    A sparse curve pair can be displayed with one affected and one surviving
    path. Quality and physical compatibility are not relaxed. The statistical
    summarizer retains its independent replication requirement unchanged.
    """
    if mapped.empty or "group_id" not in mapped:
        return mapped.iloc[:0].copy(), "no_mapped_raw_operations", 0
    selected = eligible_waveforms(mapped.loc[mapped.group_id.eq(group_id)]).copy()
    if selected.empty:
        return selected, "no_quality_cleared_mapped_operations", 0
    if "qpm_trace_quality_status" not in selected or not selected.qpm_trace_quality_status.eq("checked_no_er72").all():
        return selected.iloc[:0], "trace_quality_unresolved", 0
    if "path_status" not in selected:
        return selected.iloc[:0], "outcome_labels_unresolved", len(selected)
    ignored = int((~selected.path_status.isin(["failed", "survivor"])).sum())
    # Unknown outcomes are not surviving controls merely because they are not
    # explicitly failed. Controls and unresolved paths cannot provide a curve.
    if "operation_id" not in selected:
        return selected.iloc[:0], "raw_waveform_or_path_identity_unavailable", ignored
    selected = selected.loc[selected.path_status.isin(["failed", "survivor"])].drop_duplicates("operation_id")
    if selected.empty:
        return selected, "no_evaluable_affected_or_surviving_paths", ignored
    verified = selected.get("internal_context_verified", pd.Series(False, index=selected.index))
    verified = verified.astype(str).str.lower().isin(["true", "1", "1.0"])
    if not verified.all() or "internal_context_fingerprint" not in selected:
        return selected.iloc[:0], "physical_configuration_unverified", ignored
    matching = ["material_type", "internal_context_fingerprint", "operation", "pipette", "programmed_volume_ul",
                "pressure_unit", "liquid_class_fingerprint", "container_geometry_fingerprint",
                "deck_geometry_fingerprint", "command_settings_fingerprint"]
    for field in matching:
        if field not in selected:
            continue
        values = selected[field]
        if values.isna().any() or values.astype(str).str.strip().str.lower().isin(["", "unknown", "unresolved", "nan", "none"]).any():
            return selected.iloc[:0], "physical_configuration_unverified", ignored
        if values.nunique(dropna=False) != 1:
            return selected.iloc[:0], "mixed_material_or_physical_configuration", ignored
    if not {"planned_order", "location", "observed_profile", "operation_id"}.issubset(selected):
        return selected.iloc[:0], "raw_waveform_or_path_identity_unavailable", ignored
    try:
        paths = collapse_paths(selected)
        raw_valid = (not paths.empty and "observed_profile" in paths and
                     all(profile(value).shape == (32,) and np.isfinite(profile(value)).all()
                         for value in paths.observed_profile))
    except (ValueError, TypeError, SyntaxError, KeyError):
        return selected.iloc[:0], "inconsistent_path_labels_or_raw_waveform", ignored
    if not raw_valid:
        return paths.iloc[:0], "raw_waveform_unavailable_or_invalid", ignored
    return paths, "", ignored


def display_internal_tests(tests: pd.DataFrame, mapped: pd.DataFrame) -> pd.DataFrame:
    """Add descriptive curve availability without changing statistical fields.

    All input test statistics, screen labels and evidence roles are preserved.
    A display-only selector can use these extra fields when no replicated test
    is available. Counts are independent barcode/location paths, not retries.
    """
    result = tests.copy(deep=True)
    defaults = dict(curve_available=False, curve_unavailable_reason="no_mapped_raw_operations",
                    curve_n_failed=0, curve_n_survivor=0, curve_descriptive_only=False,
                    curve_ignored_unresolved_operations=0)
    for key, default in defaults.items():
        result[key] = default
    for key in METRICS:
        result[key] = pd.Series(None, index=result.index, dtype=object)
    result["affected_path_median_deviation_score"] = np.nan
    result["descriptive_ranking_basis"] = ""
    result["strongest_affected_path"] = ""
    result["strongest_affected_planned_order"] = pd.Series(None, index=result.index, dtype=object)
    if result.empty:
        return result
    if "group_id" not in result:
        result["curve_unavailable_reason"] = "test_group_identity_unavailable"
        return result
    for index, row in result.iterrows():
        paths, reason, ignored = _display_curve_paths(mapped, row.group_id)
        failed = int(paths.path_status.eq("failed").sum()) if "path_status" in paths else 0
        survivors = int(paths.path_status.eq("survivor").sum()) if "path_status" in paths else 0
        available = not reason and failed >= 1 and survivors >= 1
        if not reason and not available:
            reason = "no_affected_path" if not failed else "no_surviving_path"
        statistical = str(row.get("eligible_internal_comparison", False)).lower() in {"true", "1", "1.0"}
        result.loc[index, list(defaults)] = [bool(available), reason, failed, survivors,
                                            bool(available and not statistical), ignored]
        if available:
            for key, value in same_run_distances(paths).items():
                if key in {*METRICS, "affected_path_median_deviation_score", "descriptive_ranking_basis", "strongest_affected_path", "strongest_affected_planned_order"}:
                    result.loc[index, key] = value
    return result


def _display_rows(tests, history, mode):
    tests, history = eligible_waveforms(tests), eligible_waveforms(history)
    if mode == "within_run":
        available = tests[tests.curve_available.eq(True)] if "curve_available" in tests else tests
        if "waveform_deviation_score" in available:
            return select_ranked_rows(available, index_column="first_operation_index", identity_column="group_id")
        eligible = available[available.eligible_internal_comparison.astype(bool)].sort_values("first_operation_index") if not available.empty else available
        if eligible.empty:
            # Availability is not a significance test: show chronological raw
            # pairs with 1+ affected and 1+ surviving path without inventing an
            # AUC, p-value, q-value or qualifying initial/support role.
            if available.empty or "curve_available" not in tests:
                return []
            descriptive = available.sort_values("first_operation_index", kind="stable")
            if descriptive.empty:
                return []
            first = descriptive.iloc[0]
            rows = [first] + later_evidence(first, descriptive, "first_operation_index", "group_id", "step_label")
            output = []
            for row in rows:
                displayed = row.copy()
                displayed["evidence_role"] = "descriptive_insufficient_replication"
                output.append(displayed)
            return output
        qualified = eligible[eligible.evidence_role.eq("initial_candidate")]
        illustrative = eligible[eligible.screen_label.eq("borderline")]
        first = (qualified if not qualified.empty else illustrative if not illustrative.empty else eligible).iloc[0]
        # Do not pad a qualifying chain with borderline or unselected curves.
        support = (eligible[eligible.evidence_role.isin(["same_transaction_confirmation", "downstream_support"])]
                   if not qualified.empty else eligible[eligible.screen_label.eq("borderline")])
        return [first] + later_evidence(first, support, "first_operation_index", "group_id", "step_label")
    if history.empty:
        return []
    if "independent_discovery_eligible" in history:
        history = history.loc[history.independent_discovery_eligible.eq(True)]
    if "waveform_deviation_score" in history:
        return select_historical_rows(history, index_column="operation_index", identity_column="operation_id")
    return []


def display_slots(tests, histories):
    """Only selected events; the complete scan audit records unselected rows."""
    records = []
    for mode in MODES:
        selected = _display_rows(tests, histories.get(mode, pd.DataFrame()), mode)
        for position, row in enumerate(selected):
            role = row.evidence_role if row is not None else "unavailable"
            illustrative = row is not None and mode == "within_run" and role not in {
                "initial_candidate", "same_transaction_confirmation", "downstream_support"}
            records.append(dict(baseline_id=mode, slot=position + 1, available=row is not None,
                                group_id=row.get("group_id") if row is not None else None,
                                strongest_affected_path=row.get("strongest_affected_path") if row is not None else None,
                                strongest_affected_planned_order=row.get("strongest_affected_planned_order") if row is not None else None,
                                operation_index=int(row.first_operation_index if mode == "within_run" else row.operation_index) if row is not None else None,
                                evidence_role=role, interpretation=("illustrative_not_support" if illustrative else
                                "selective_candidate_not_causal" if mode == "within_run" and row is not None else
                                "reference_only_not_proven_support" if row is not None else "unresolved_no_additional_eligible_evidence"),
                                step=(str(row.step_label if mode == "within_run" else row.process_step) if row is not None else ""),
                                curve_descriptive_only=bool(row.get("curve_descriptive_only", False)) if row is not None and mode == "within_run" else False,
                                curve_n_failed=int(row.get("curve_n_failed", row.get("n_failed", 0))) if row is not None and mode == "within_run" else None,
                                curve_n_survivor=int(row.get("curve_n_survivor", row.get("n_survivor", 0))) if row is not None and mode == "within_run" else None,
                                descriptive_selection_role=row.get("descriptive_selection_role") if row is not None else None,
                                **{key: row.get(key) if row is not None else None for key in METRICS},
                                reference_physical_runs=row.get("reference_physical_runs") if row is not None else None,
                                reference_instruments=row.get("reference_instruments") if row is not None else None))
    return pd.DataFrame(records, columns=list(records[0]) if records else ["baseline_id", "slot", "available", "operation_index", "evidence_role", *METRICS])


def _scatter_weighted_scan(ax, frame, index_column, identity_column, palette, *, historical=False):
    """Keep partial-path points visible and distinguish their coverage masks."""
    if historical:
        values = pd.to_numeric(frame.get("historical_excess_e", pd.Series(index=frame.index, dtype=float)), errors="coerce")
        categories = frame.apply(historical_category, axis=1)
        styles = [("calibrated_significant_abnormality", palette["coral"], "D", "Calibrated / BY-adjusted"),
                  ("exploratory_above_background", "#B58B39", "o", "Exploratory E > 1"),
                  ("within_background", palette["gray"], "o", "Within background")]
        for category, color, marker, label in styles:
            mask = categories.eq(category) & np.isfinite(values)
            if mask.any():
                ax.scatter(frame.loc[mask, index_column], values.loc[mask], c=color, marker=marker,
                           s=18, alpha=.75, label=label)
        unresolved = categories.eq("unresolved") | ~np.isfinite(values)
        if unresolved.any():
            ax.scatter(frame.loc[unresolved, index_column], np.full(unresolved.sum(), .02),
                       transform=ax.get_xaxis_transform(), c=palette["gray"], marker="|", s=18,
                       label="Unresolved (bottom rug; not zero E)")
        ax.axhline(1, color="#B58B39", ls="--", lw=.9, label="Background 95th%: E = 1")
        ax.legend(fontsize=6.2, frameon=False, loc="best")
        return
    expanded = expanded_mask_rows(frame, identity_column)
    masks = sorted(expanded._component_mask.unique(), key=mask_priority)
    for index, mask in enumerate(masks):
        group = expanded.loc[expanded._component_mask.eq(mask)]
        colors = (np.where(group.reference_positive, palette["coral"], palette["gray"])
                  if historical else palette["teal"])
        ax.scatter(group[index_column], group.waveform_deviation_score, c=colors,
                   s=16, alpha=.7, marker=["o", "s", "^", "v"][index % 4],
                   label=coverage_label(group.iloc[0]) + " coverage")
    if len(masks) > 1:
        ax.legend(fontsize=6.5, frameon=False, loc="best", title="Separate coverage cohorts", title_fontsize=6.5)


def nominal_volume_note(selected):
    """Single-operation estimate only; validation MAE is not an individual CI."""
    value = selected.get("waveform_equivalent_volume_ul", np.nan)
    if pd.notna(value) and np.isfinite(float(value)):
        commanded = float(selected.programmed_volume_ul)
        delta = float(value) - commanded
        text = f"Command {commanded:g} µL → QPM-equivalent {float(value):.1f} µL\nNominal-signature Δ {delta:+.1f} µL ({100*delta/commanded:+.1f}%)"
        mae = selected.get("aggregate_validation_mae_ul", np.nan)
        if pd.notna(mae):
            text += f"; held-out MAE {float(mae):.1f} µL"
        return text + "\nNot a measured over/under-transfer amount"
    reason = str(selected.get("volume_proxy_status", "not_evaluated"))
    reason = reason.split(":", 1)[-1].replace("_", " ")
    return "Volume estimate unavailable: " + reason


def _waveform(ax, selected, mode, mapped, palette, position, histories=None):
    x = np.linspace(0, 100, 32)
    if mode == "within_run":
        group, unavailable, _ = _display_curve_paths(mapped, selected.group_id)
        if unavailable or group.empty or not group.path_status.eq("failed").any() or not group.path_status.eq("survivor").any():
            ax.text(.5, .5, "Same-run curve pair unavailable\n" + (unavailable or "Affected or surviving paths absent").replace("_", " "),
                    ha="center", va="center", transform=ax.transAxes, wrap=True, fontsize=9)
            ax.set_axis_off()
            return
        matrix = np.vstack(group.observed_profile.map(profile))
        failed = group.path_status.eq("failed").to_numpy()
        healthy = matrix[~failed]
        for offset, curve in enumerate(healthy):
            ax.plot(x, curve, color=palette["teal"], alpha=.3, lw=.7, label="Individual comparison path" if offset == 0 else None)
        for offset, curve in enumerate(matrix[failed]):
            ax.plot(x, curve, color=palette["coral"], alpha=.4, lw=.8, label="Individual affected path" if offset == 0 else None)
        if len(healthy) >= 3:
            q05, q95 = np.quantile(healthy, [.05, .95], axis=0)
            ax.fill_between(x, q05, q95, color=palette["teal"], alpha=.12, label="Empirical comparison 5th–95th%")
        ax.plot(x, np.median(healthy, axis=0), color=palette["teal"], ls="--", lw=1.4, label="Same-run comparison median")
        ax.plot(x, np.median(matrix[failed], axis=0), color=palette["coral"], lw=2, label="Affected-path median")
        ranked_path = group.loc[group.independent_path.eq(selected.get("strongest_affected_path"))]
        if len(ranked_path) == 1 and failed.sum() > 1:
            ax.plot(x, profile(ranked_path.iloc[0].observed_profile), color="#A84832", lw=1.8,
                    ls="-.", zorder=7, label=f"Coverage winner ({coverage_label(selected)})")
        index = int(selected.first_operation_index)
        qualified = selected.evidence_role in {"initial_candidate", "same_transaction_confirmation", "downstream_support"}
        descriptive = bool(selected.get("curve_descriptive_only", False))
        role = str(selected.get("descriptive_selection_role", "Descriptive waveform comparison")).replace("_", " ")
        name = selected.step_label
        note = ("AUC / p / BH q not evaluated; descriptive curves only" if descriptive else
                f"AUC {selected.failed_path_deviation_auc:.3f}; BH q {selected.bh_fdr_q:.3g}")
        note += f"\n{int(failed.sum())} affected / {len(healthy)} surviving independent paths (provisional comparators)"
        note += "\n" + score_note(selected, compact=True)
        note += "\nScore belongs to this coverage-specific affected path; not significance"
        note += f"\nCoverage winner: {selected.get('material_type', '')} {selected.get('strongest_affected_path', 'unresolved')}"
        note += "\nIndividual paths and group medians; retries are not replication"
        unit = "Baseline-centered raw sensor counts"
    else:
        from qpm_group_path_display import build_group_path_context, plot_group_paths, group_path_note, context_metadata, highlight_affected_path
        matching = (mapped.loc[mapped.operation_id.astype(str).eq(str(selected.operation_id))]
                    if not mapped.empty and "operation_id" in mapped else pd.DataFrame())
        group_id = matching.iloc[0].get("group_id") if len(matching) == 1 else None
        context = build_group_path_context(mapped, histories or {mode: pd.DataFrame([selected])}, group_id, mode)
        if context["available"]:
            plot_group_paths(ax, context, palette)
            highlight_affected_path(ax, context, operation_id=str(selected.operation_id),
                                   operation_index=selected.operation_index, observed_profile=selected.reference_observed_profile)
            ax._qpm_group_path_context = context_metadata(context)
        else:
            # Unmapped shared operations cannot be relabeled as barcode paths.
            curve = profile(selected.reference_observed_profile)
            band_label = "One reference curve (no variability estimate)" if selected.reference_physical_runs == 1 else "Historical 5th–95th% (one operation)"
            ax.fill_between(x, profile(selected.reference_q05_profile), profile(selected.reference_q95_profile), color=palette["gold"], alpha=.3, label=band_label)
            ax.plot(x, profile(selected.reference_median_profile), color=palette["ink"], ls="--", lw=1.4, label="Historical median")
            ax.plot(x, curve, color=palette["gray"], lw=1.4, label="Recorded operation; barcode path unresolved")
        index = int(selected.operation_index)
        role = str(selected.get("descriptive_selection_role", "Descriptive reference comparison")).replace("_", " ")
        stage = str(selected.get("workflow_stage", "")).replace("_", " ")
        name = f"{stage} · {selected.process_step.replace('_', ' ')} · {selected.operation} {selected.programmed_volume_ul:g} µL · LC{selected.get('liquid_class_index', '?')} {selected.get('pipette', '?')} · {selected.location}"
        note = (group_path_note(context) + "\n" if context["available"] else "Affected/comparison path mapping unavailable\n")
        note += f"Selected op {int(selected.operation_index)}: {int(selected.reference_physical_runs)} runs / {int(selected.get('reference_instruments', 1))} instruments\n"
        note += background_note(selected, compact=True) + "\n"
        if selected.get("discovery_path_status") == "failed":
            note += f"Scored affected path: {affected_path_label(selected)}\nIndividual-operation score, not group median\n"
        note += score_note(selected, compact=True) + "\n"
        level = str(selected.matched_reference_level)
        match_note = ("all compatible physical settings" if "all_compatible_settings" in level else
                      "cross-step match" if "cross_step" in level else "step/location match")
        note += f"Outside own band {selected.outside_90pct_envelope_fraction:.0%}; " + match_note
        if selected.reference_physical_runs == 1:
            note += "\nOne reference curve: variability not estimated"
        note += "\n" + nominal_volume_note(selected)
        unit = ("Normalized shape (dimensionless)" if selected.get("reference_profile_unit") == "dimensionless_shape"
                else "Baseline-centered raw sensor counts")
    index_label = f"group starts op {index}" if mode == "within_run" else f"op {index}"
    title = "\n".join(textwrap.wrap(f"Evidence {position + 1} · {role} · {index_label}", 53))
    title += "\n" + "\n".join(textwrap.wrap(name, 53)[:3])
    ax.set_title(title, loc="left", fontsize=8.5, fontweight="bold", pad=8)
    ax.set(xlim=(0, 100), xlabel="Normalized waveform position (%)", ylabel=unit)
    # Wrap the complete annotation, including its prefix. A long abstention
    # reason must not collapse the three-column constrained layout or overflow
    # into its neighbour; keep the full reason rather than truncating it.
    note = "\n".join("\n".join(textwrap.wrap(line, 52)) for line in note.splitlines())
    annotation = ax.text(.02, .03, note, transform=ax.transAxes, fontsize=6.3, va="bottom", zorder=9,
                         bbox={"facecolor": "white", "alpha": .9, "edgecolor": "none"})
    annotation.set_in_layout(False)
    ax.legend(fontsize=6.1, loc="upper right", framealpha=.9).set_zorder(10)


def figure_run_header(output: Path) -> str:
    """Use recorded report metadata without turning a display label into data."""
    path = output / "run_metadata.json"
    try:
        metadata = json.loads(path.read_text()) if path.is_file() else {}
    except (OSError, ValueError, TypeError):
        metadata = {}
    if not isinstance(metadata, dict):
        metadata = {}
    fields = [metadata.get("run_date"), metadata.get("instrument"),
              metadata.get("chip_type"),
              (f"lane {metadata['chip_lane']}" if metadata.get("chip_lane") else None),
              metadata.get("assay_type"), metadata.get("observation_id", output.name)]
    details = " · ".join(str(value).replace("\n", " ") for value in fields if value)
    return "\n".join(textwrap.wrap(details, width=160))


def _linear_read_axis(ax, maximum):
    """Use an honest zero-based read axis without changing plotted counts."""
    maximum = max(float(maximum), 0.)
    ax.set_yscale("linear")
    ax.set_ylim(0., max(maximum * 1.35, 1.))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=maximum < 1e6))
    if maximum >= 1e6:
        ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value / 1e6:g}"))
        ax.set_ylabel("Final assigned reads (million)")
    else:
        ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:,.0f}"))
        ax.set_ylabel("Final assigned reads")


def plot_barcode_audit(ax, lineage, palette):
    """Render existing barcode calls, including a sparse single-dropout case.

    This is a view of the recorded outcome audit, not a reclassification.
    Missing reads are never drawn as zero reads. The linear axis starts at
    zero, bars retain actual counts, and recorded zeros receive a marker.
    """
    ink = palette.get("ink", "#264653")
    ax.set_title("a  Barcode outcome audit · DNA and RNA evaluated separately",
                 loc="left", fontweight="bold", color=ink, fontsize=12, pad=12)
    required = {"planned_order", "material_type", "read_count", "is_control"}
    if lineage is None or lineage.empty or not required.issubset(lineage.columns):
        ax.text(.5, .5, "Barcode outcomes unavailable or unresolved\nNo sample dropout or survival pattern can be inferred",
                transform=ax.transAxes, ha="center", va="center", color=ink, fontsize=11)
        ax.set_axis_off()
        return
    controls = lineage.is_control.astype(str).str.lower().isin(["true", "1"])
    sample_mask = ~controls
    if "is_planned" in lineage:
        sample_mask &= lineage["is_planned"].eq(True).fillna(False)
    rows = lineage.loc[sample_mask].sort_values(["material_type", "planned_order"], kind="stable").copy()
    if rows.empty:
        ax.text(.5, .5, "No evaluable non-control sample barcodes\nControls are excluded from dropout and imbalance screening",
                transform=ax.transAxes, ha="center", va="center", color=ink, fontsize=11)
        ax.set_axis_off()
        return
    counts = pd.to_numeric(rows.read_count, errors="coerce")
    known = counts.notna() & np.isfinite(counts) & counts.ge(0)
    positions = np.arange(len(rows))
    material_colors = {"DNA": palette.get("blue", "#457B9D"), "RNA": palette.get("rna", "#8F5D8A")}
    colors = rows.material_type.map(material_colors).fillna(palette.get("gray", "#8A918B"))
    status = rows.get("path_status", pd.Series("unresolved", index=rows.index)).fillna("unresolved")
    affected = status.eq("failed")
    high = status.eq("overrepresented")
    candidate_policy = "grouping_label" in rows
    dropout = rows.get("apparent_dropout", pd.Series(False, index=rows.index)).astype(str).str.lower().isin(["true", "1"])
    edges = np.where(dropout, palette.get("coral", "#E76F51"),
                     np.where(affected, palette.get("orange", "#F4A261"), np.where(high, palette.get("rna", "#8F5D8A"), ink)))
    if known.any():
        heights = counts.loc[known].to_numpy(float)
        ax.bar(positions[known.to_numpy()], heights, color=colors.loc[known],
               edgecolor=edges[known.to_numpy()], linewidth=np.where((affected | high).loc[known], 2.2, .5), width=.72)
        for index in positions[known.to_numpy()]:
            if len(rows) <= 24 or affected.iloc[index]:
                value = float(counts.iloc[index])
                ax.annotate(f"{value:,.0f}", (index, value), xytext=(0, 4), textcoords="offset points",
                            ha="center", va="bottom", fontsize=7.3, rotation=90 if len(rows) > 40 else 0,
                            fontweight="bold" if affected.iloc[index] else "normal",
                            color=palette.get("coral", "#E76F51") if affected.iloc[index] else ink)
            if counts.iloc[index] == 0:
                ax.plot(index, 0., marker="_", markersize=9, markeredgewidth=2,
                        color=edges[index], clip_on=False, linestyle="none")
        maximum = float(counts.loc[known].max())
    else:
        maximum = 0.
    for index in positions[~known.to_numpy()]:
        ax.annotate("unresolved", (index, 0.), xytext=(0, 4), textcoords="offset points",
                    rotation=90, ha="center", va="bottom", fontsize=7,
                    color=palette.get("gray", "#8A918B"))
    labels = [f"{str(row.material_type)} {row.planned_order:g}" if isinstance(row.planned_order, (int, float, np.number))
              else f"{row.material_type} {row.planned_order}" for row in rows.itertuples(index=False)]
    ax.set_xticks(positions, labels, fontsize=8)
    if len(rows) > 24:
        ax.tick_params(axis="x", rotation=90)
    ax.set(xlabel="Planned barcode order · controls excluded", xlim=(-.65, len(rows) - .35))
    _linear_read_axis(ax, maximum)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=.15)
    ax.legend(handles=[Line2D([0], [0], color=material_colors["DNA"], lw=7, label="DNA"),
                       Line2D([0], [0], color=material_colors["RNA"], lw=7, label="RNA"),
                       Line2D([0], [0], color=palette.get("coral", "#E76F51"), lw=2, label="near-zero candidate" if candidate_policy else "dropout outline"),
                       Line2D([0], [0], color=palette.get("orange", "#F4A261"), lw=2, label="relative low-yield" if candidate_policy else "imbalance outline"),
                       *([Line2D([0], [0], color=palette.get("rna", "#8F5D8A"), lw=2, label="separate high-yield")] if candidate_policy else [])],
              fontsize=8, loc="upper right", framealpha=.9, ncol=4)
    n_failed = int(affected.sum())
    n_survivor = int(status.eq("survivor").sum())
    unresolved = int((~known | ~status.isin(["failed", "survivor", "overrepresented"])).sum())
    classification_note = (f"{int(high.sum())} separate high-yield; allocation assumption shown in report. Candidates are not confirmed sample loss."
                           if candidate_policy else "Recorded calls unchanged; apparent dropout is not confirmed sample loss.")
    comparator = "comparison" if candidate_policy else "surviving"
    ax.text(0, -.30, f"{len(rows)} non-control barcodes · {n_failed} affected / {n_survivor} {comparator} / {unresolved} unresolved · "
            f"{int(controls.sum())} controls excluded. {classification_note}",
            transform=ax.transAxes, fontsize=8, color=ink)


def plot_comparison(output, summary, tests, mapped, histories, palette, lineage=None):
    tests = display_internal_tests(tests, mapped)
    affected_present = (bool(lineage.path_status.eq("failed").any())
                        if lineage is not None and "path_status" in lineage else None)
    histories = {key: annotate_history_scope(add_history_distances(frame, key), mapped,
                    affected_present=affected_present) if key in MODES[1:] else frame
                 for key, frame in histories.items()}
    plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none"})
    selected_by_mode = {mode: _display_rows(tests, histories.get(mode, pd.DataFrame()), mode) for mode in MODES}
    evidence_rows = max((len(rows) for rows in selected_by_mode.values()), default=0)
    fig = plt.figure(figsize=(18, 9 + 4.7 * evidence_rows), layout="constrained", facecolor=palette.get("paper", "white"))
    grid = fig.add_gridspec(2 + evidence_rows, 3,
                            height_ratios=[1.15, 1, *([1.1] * evidence_rows)])
    outcome_axis = fig.add_subplot(grid[0, :])
    axes = np.array([[fig.add_subplot(grid[row + 1, column]) for column in range(3)]
                     for row in range(1 + evidence_rows)])
    fig.get_layout_engine().set(w_pad=.12, h_pad=.14, wspace=.06, hspace=.08)
    fig.suptitle("Independent evidence: barcode outcomes, full workflow scans and qualifying QPM events\n" + figure_run_header(output)
                 + "\nEr72 traces excluded · separately ranked comparison views · sparse curve pairs are descriptive",
                 fontsize=14, fontweight="bold", color=palette["ink"])
    plot_barcode_audit(outcome_axis, lineage, palette)
    discovery_path = output / "qpm_discovery_summary_manifest.json"
    discovered = json.loads(discovery_path.read_text()).get("summary", []) if discovery_path.is_file() else []
    firsts = {row["baseline_id"]: row for row in discovered if row["discovery_mode"] == "independent"}
    selections = {}
    group_displays = []
    for column, mode in enumerate(MODES):
        info = summary[summary.baseline_id.eq(mode)].iloc[0]
        ax = axes[0, column]
        ax.set_title(f"{'bcd'[column]}  " + LABELS[mode], loc="left", fontsize=11, fontweight="bold", color=palette["ink"])
        if mode == "within_run":
            eligible = tests[tests.eligible_internal_comparison.astype(bool)] if not tests.empty else tests
            available = tests.loc[tests.curve_available.eq(True)] if "curve_available" in tests else pd.DataFrame()
            if not available.empty and "waveform_deviation_score" in available:
                _scatter_weighted_scan(ax, available, "first_operation_index", "group_id", palette)
                ax.set(xlabel="Workflow operation group start", ylabel="Weighted QPM deviation", ylim=(0, None))
            elif not eligible.empty:
                colors = np.where(eligible.evidence_role.isin(["initial_candidate", "same_transaction_confirmation", "downstream_support"]), palette["coral"], palette["gray"])
                ax.scatter(eligible.first_operation_index, eligible.failed_path_deviation_auc, c=colors, s=18)
                ax.axhline(.875, color=palette["gold"], ls=":", lw=1)
                ax.axhline(.5, color=palette["ink"], ls="--", lw=.8)
                ax.set(xlabel="Workflow operation group start", ylabel="Affected-path deviation AUC", ylim=(-.03, 1.03))
            else:
                descriptive_count = int(tests.curve_available.sum()) if "curve_available" in tests else 0
                explanation = (f"Statistical comparison under-replicated\n{descriptive_count} descriptive raw curve pairs available below\nNo AUC, p-value or q-value is manufactured"
                               if descriptive_count else "No available affected-versus-surviving curve pair\n" + info.status.replace("_", " "))
                ax.text(.5, .5, explanation, ha="center", va="center", transform=ax.transAxes, fontsize=9, wrap=True)
                ax.set_axis_off()
            curve_count = int(tests.curve_available.sum()) if "curve_available" in tests else 0
            note = f"{int(info.testable_groups)}/{int(info.operation_groups)} groups statistically testable; {int(info.positive_groups)} qualifying\n{curve_count} descriptive pairs available; history not required"
        else:
            frame = histories[mode]
            if "independent_discovery_eligible" in frame:
                frame = frame.loc[frame.independent_discovery_eligible.eq(True)]
            if not frame.empty:
                _scatter_weighted_scan(ax, frame, "operation_index", "operation_id", palette, historical=True)
                ax.set(xlabel="Workflow operation index", ylabel="Background-relative excess E")
            else:
                ax.text(.5, .5, "No qualified reference population\n" + info.status.replace("_", " "), ha="center", va="center", transform=ax.transAxes, fontsize=9, wrap=True)
                ax.set_axis_off()
            scope = "Affected-path scan" if not frame.empty and frame.independent_discovery_scope.eq("affected_paths_only").any() else "Relevant-path scan"
            categories = frame.apply(historical_category, axis=1).value_counts().to_dict() if not frame.empty else {}
            positive_count = int(frame.reference_positive.sum()) if not frame.empty else 0
            note = (f"{scope}: {len(frame)} operations; {positive_count} above-background candidates\n"
                    f"{categories.get('calibrated_significant_abnormality', 0)} calibrated / {categories.get('exploratory_above_background', 0)} exploratory / {categories.get('unresolved', 0)} unresolved\n"
                    f"All-operation audit: {int(info.scored_operations)}/{int(info.target_operations)} covered\n"
                    f"All-operation history: {int(info.reference_physical_runs)} unique runs / {int(info.reference_instruments)} instruments")
        first = firsts.get(mode, {})
        if first.get("operation_index") is not None and ax.axison:
            index = first["operation_index"]
            ax.axvline(index, color=palette["coral"], ls="--", lw=1.2, alpha=.8)
            ax.set_title(ax.get_title(loc="left") + f"\n{strongest_label(first)}: op {int(index)}",
                         loc="left", fontsize=10, fontweight="bold", color=palette["ink"])
            score = first.get("waveform_deviation_score") if mode == "within_run" else first.get("historical_excess_e")
            if score is not None and np.isfinite(score):
                ax.scatter([index], [score], color=palette["coral"], marker="D", s=40,
                           edgecolors="white", linewidths=.7, zorder=8, label=strongest_label(first))
                ax.set_ylim(min(0, ax.get_ylim()[0]), max(ax.get_ylim()[1], score * 1.12, .01))
        ax.text(0, -.25, note, transform=ax.transAxes, fontsize=8, color=palette["ink"], va="top")
        selected = selected_by_mode[mode]
        selections[mode] = []
        for position in range(evidence_rows):
            panel = axes[position + 1, column]
            if position < len(selected):
                row = selected[position]
                _waveform(panel, row, mode, mapped, palette, position, histories=histories)
                if hasattr(panel, "_qpm_group_path_context"):
                    group_displays.append(dict(slot=position + 1, baseline_id=mode,
                                               **panel._qpm_group_path_context))
                selections[mode].append({"operation_index": int(row.first_operation_index if mode == "within_run" else row.operation_index),
                                         "evidence_role": row.evidence_role})
            else:
                if position == len(selected):
                    panel.text(.5, .5, "No additional qualifying evidence\nUnselected operations remain in the audit", ha="center", va="center", transform=panel.transAxes, fontsize=9)
                panel.set_axis_off()
            panel.grid(axis="y", alpha=.15)
    fig.supxlabel("Thin coral/teal = affected/comparison paths; thick = path medians. Gold = separate path-matched history. Same-run D is descriptive; historical shortlists require E > 1.\nCalibrated abnormalities and exploratory excess are separate. Sparse/flat backgrounds are unresolved. Overlapping all-instrument history is not independent replication; no causal or delivery-error claim.", fontsize=8, color=palette["ink"])
    for extension in ["png", "pdf", "svg"]:
        fig.savefig(output / f"qpm_baseline_comparison.{extension}", dpi=180)
    plt.close(fig)
    (output / "qpm_independent_group_paths.json").write_text(json.dumps(_json(dict(
        version=VERSION, statistical_scores_recomputed=False, independent_selections_changed=True,
        historical_quantiles_pooled=False, displays=group_displays)), indent=2, allow_nan=False))
    return selections


def comparison_histories(lineage, mapped, target, same_scores, cross_scores, config):
    """Shared numerical history frames, independent of figure or HTML generation."""
    histories = {"same_instrument": enrich_history(target, same_scores, config),
                 "cross_instrument": enrich_history(target, cross_scores, config)}
    affected_present = not lineage.empty and "path_status" in lineage and lineage.path_status.eq("failed").any()
    for mode in MODES[1:]:
        histories[mode] = annotate_history_scope(add_history_distances(histories[mode], mode), mapped,
                                                affected_present=affected_present)
    return histories


def write_comparison(output_dir, lineage, evidence_by_material, mapped_by_material, target,
                     same_scores, same_coverage, same_members, same_metadata,
                     cross_scores, cross_coverage, cross_members, cross_metadata, config, palette):
    tests = pd.concat(evidence_by_material.values(), ignore_index=True) if evidence_by_material else pd.DataFrame()
    mapped = pd.concat(mapped_by_material.values(), ignore_index=True) if mapped_by_material else pd.DataFrame()
    histories = comparison_histories(lineage, mapped, target, same_scores, cross_scores, config)
    coverages = {"same_instrument": same_coverage, "cross_instrument": cross_coverage}
    members = {"same_instrument": same_members, "cross_instrument": cross_members}
    metadata = {"same_instrument": same_metadata, "cross_instrument": cross_metadata}
    summary = summarize_baselines(lineage, tests, mapped, target, histories, coverages, members, metadata)
    display_tests = display_internal_tests(tests, mapped)
    from qpm_discovery_display import write_discovery_outputs
    discovery_summary = write_discovery_outputs(output_dir, tests, mapped, histories, palette, coverages=coverages)
    available_curves = display_tests.curve_available.eq(True)
    summary.loc[summary.baseline_id.eq("within_run"), "available_curve_groups"] = int(available_curves.sum())
    summary.loc[summary.baseline_id.eq("within_run"), "descriptive_only_curve_groups"] = int(display_tests.curve_descriptive_only.eq(True).sum())
    summary.to_csv(output_dir / "qpm_baseline_comparison_summary.csv", index=False)
    tests.to_csv(output_dir / "qpm_baseline_within_run_steps.csv", index=False)
    display_tests.to_csv(output_dir / "qpm_same_run_curve_coverage.csv", index=False)
    for mode in MODES[1:]:
        frame = histories[mode]
        frame.to_parquet(output_dir / f"qpm_baseline_{mode}_waveforms.parquet", index=False)
        compact = frame.drop(columns=[c for c in frame if "profile" in c and c != "reference_profile_unit"], errors="ignore")
        compact.to_csv(output_dir / f"qpm_baseline_{mode}_evidence.csv", index=False)
        coverages[mode].to_csv(output_dir / f"qpm_baseline_{mode}_coverage.csv", index=False)
        members[mode].to_csv(output_dir / f"qpm_baseline_{mode}_members.csv", index=False)
    selections = plot_comparison(output_dir, summary, display_tests, mapped, histories, palette, lineage=lineage)
    actual_evidence_rows = max((len(rows) for rows in selections.values()), default=0)
    display_slots(display_tests, histories).to_csv(output_dir / "qpm_displayed_evidence.csv", index=False)
    payload = {"version": VERSION, "always_evaluated_independently": True, "discovery_summary": discovery_summary,
               "same_and_cross_history_never_overlaid_in_this_audit": True,
               "cross_instrument_excludes_target_instrument": not cross_metadata.get("includes_target_instrument_history", False),
               "pooled_all_instruments_includes_target_instrument_history": cross_metadata.get("includes_target_instrument_history", False),
               "historical_populations_overlap_not_independent_replication": cross_metadata.get("includes_target_instrument_history", False),
               "primary_outcome_thresholds_and_internal_selection_unchanged": False,
               "internal_selection_unchanged": False,
               "same_run_curve_display": dict(version=VERSION, minimum_affected_paths_for_display=1,
                    minimum_surviving_paths_for_display=1, statistical_replication_thresholds_unchanged=True,
                    displayed_raw_curves_do_not_establish_significance=True,
                    available_groups=int(available_curves.sum()),
                    descriptive_only_groups=int(display_tests.curve_descriptive_only.eq(True).sum()),
                    coverage_file=str(output_dir / "qpm_same_run_curve_coverage.csv"),
                    display_policy="coverage_specific_affected_path_winners_then_earliest_measurable_context; inference_unchanged"),
               "reference_populations_outcome_qualified_not_certified_healthy": True,
               "outcome_first_layout": dict(barcode_outcomes_first=True, scan_columns=3, evidence_rows=actual_evidence_rows,
                    total_panels=4 + 3 * actual_evidence_rows, controls_excluded=True, barcode_source="barcode_lineage.csv",
                    barcode_y_scale="linear", barcode_axis_starts_at_zero=True,
                    zero_bar_height_is_recorded_zero=True, missing_counts_are_not_zero=True,
                    evidence_selection_unchanged=False),
               "evidence_waveform_slots_per_baseline": EVIDENCE_WAVEFORM_SLOTS,
               "evidence_rows_forced": False,
               "actual_selected_events_per_baseline": {mode: len(rows) for mode, rows in selections.items()},
               "display_selection_policy": "same_run_nonzero_coverage_strata_independent; historical_resolved_E_gt_1; calibrated_BY_q_then_E_exploratory_E; no_padding",
               "summary": summary.to_dict("records"), "displayed_operations": selections,
               "same_instrument": same_metadata, "cross_instrument": cross_metadata,
               "figure_png": str(output_dir / "qpm_baseline_comparison.png"),
               "figure_pdf": str(output_dir / "qpm_baseline_comparison.pdf"),
               "figure_svg": str(output_dir / "qpm_baseline_comparison.svg")}
    (output_dir / "qpm_baseline_comparison_manifest.json").write_text(json.dumps(_json(payload), indent=2, allow_nan=False))
    return payload


def html_section(output: Path, payload: dict) -> str:
    from qpm_discovery_display import html_section as earliest_html
    earliest = earliest_html(output)
    summary = pd.DataFrame(payload["summary"])
    columns = ["baseline", "status", "target_operations", "scored_operations", "testable_groups",
               "positive_groups", "positive_operations", "reference_physical_runs", "reference_instruments",
               "earliest_operation_index", "profile_unit"]
    table = summary.reindex(columns=columns).fillna("").to_html(index=False, border=0, classes="data-table", escape=True)
    encoded = base64.b64encode(Path(payload["figure_png"]).read_bytes()).decode("ascii")
    sections = []
    for mode in MODES[1:]:
        frame = pd.read_parquet(output / f"qpm_baseline_{mode}_waveforms.parquet")
        positives = frame.loc[frame.independent_discovery_eligible.eq(True)] if not frame.empty else frame
        if not positives.empty:
            positives = pd.DataFrame(select_historical_rows(positives, index_column="operation_index",
                                                       identity_column="operation_id", maximum=50))
        fields = ["operation_index", "workflow_stage", "process_step", "location", "operation", "programmed_volume_ul",
                  "liquid_class_name", "reference_physical_runs", "reference_instruments", "matched_reference_level",
                  "waveform_deviation_score", "waveform_amplitude_component", "waveform_shape_component",
                  "waveform_timing_component", "waveform_local_component", "waveform_component_mask",
                  "waveform_effective_weights_json", "waveform_deviation_calibration_status",
                  "historical_evidence_category", "historical_excess_e", "historical_background_median", "historical_background_q95",
                  "historical_background_physical_runs", "historical_calibration_target_d", "historical_calibration_p",
                  "historical_calibration_q_by", "historical_calibration_runs", "historical_calibration_reason", "evidence_role"]
        details = []
        for category, label in [("calibrated_significant_abnormality", "Calibrated significant abnormalities"),
                                ("exploratory_above_background", "Exploratory abnormalities — above background, not established significance")]:
            subset = positives.loc[positives.apply(historical_category, axis=1).eq(category)] if not positives.empty else positives
            table_detail = (subset.reindex(columns=fields).to_html(index=False, border=0, classes="data-table", escape=True)
                            if not subset.empty else "<p>None qualifying in this category.</p>")
            details.append(f"<h4>{label}</h4>{table_detail}")
        sections.append(f"<h3>{html.escape(LABELS[mode])}</h3><p>Only resolved E &gt; 1 events are shortlisted. Calibrated and exploratory categories retain primary/partial component-mask winners; within each mask, calibrated abnormalities rank by BY-adjusted q then E, and exploratory abnormalities by E. Unlike masks are not a global severity scale. Within-background and unresolved rows remain in the complete audit, not promoted as anomalies. At most 50 priorities are tabulated; no count is forced.</p>{''.join(details)}<p class='files'><a href='qpm_baseline_{mode}_evidence.csv'>All scored operations, including within-background and unresolved</a><a href='qpm_baseline_{mode}_coverage.csv'>Coverage and exclusions</a><a href='qpm_baseline_{mode}_members.csv'>Exact reference runs</a></p>")
    component_section = scoring_html(pd.read_csv(output / "qpm_displayed_evidence.csv")) if (output / "qpm_displayed_evidence.csv").is_file() else ""
    return f"""{earliest}<section id="parallel-baselines"><h2>1. Independent discovery — same-run contrasts and background-qualified historical events</h2>
<p><strong>Same-run contrasts and historical abnormalities have different selection rules.</strong> Same-run ranking compares each affected path with the surviving-path median within component-coverage strata. Historical columns first filter on matched-background excess E &gt; 1, then separate calibrated abnormalities from exploratory excess. Shared or surviving anomalies cannot substitute for missing affected-path evidence. All mapped affected/comparison curves and medians remain visible, including flat traces. Historical bands remain separately path-matched; compatibility with history never suppresses an independent same-run difference.</p>
<p>The same-run analysis uses only this run's surviving comparison paths. Same-instrument history and pooled all-instrument history are evaluated separately for every usable target operation; coverage in one view never suppresses another. The all-instrument pool includes compatible prior target-instrument runs, so the historical populations overlap. Unavailable populations remain explicit; historical anomalies do not establish a barcode-specific cause.</p>
<p class="guard">The weighted policy retains baseline-centered raw sensor counts in all three views; no instrument-specific amplitude removal is applied. This assumes comparable instrument response, not verified sensor calibration. Historical runs must pass the chip/lane read minimum, dropout, imbalance and recorded low-performance gates. Matching definitions, commands, geometry, pipette, operation, volume and units remain required. Cross-step matches are labeled. All eligible recorded-prior dates are used; same-day, later and unknown dates are excluded. Clock timezone and archive-availability verification remain limitations. Target/sibling runs are excluded; a physical run has one vote. Outcome-qualified does not mean certified fault-free.</p>
<img src="data:image/png;base64,{encoded}" alt="Barcode outcomes above complete workflow scans and only qualifying QPM evidence rows across three comparison views">
<h3>Comparison coverage and statistical availability</h3>{table}
{component_section}
<p>Waveform ranking uses the same weighted amplitude, shape, verified timing and local-deviation components in all three views. Any verified one affected versus one surviving path receives descriptive scores. AUC/p/q retain their original replication guards. Any available compatible prior good-run history is displayed with run and instrument counts; one-run references have no estimated variability. Missing paths, configuration, timing or history remain explicit rather than being labeled normal.</p>
<p><strong>Up to five qualifying events per comparison, never five by default.</strong> Same-run nonzero contrasts retain coverage-specific winners and earliest context. Historical events require resolved E &gt; 1; insufficient or flat-spread backgrounds remain unresolved. Strongest and earliest are not interchangeable; later differences are not proven propagation. All original group tests and every historical scored operation remain in the audit.</p>
<p class="files"><a href="qpm_displayed_evidence.csv">Actual selected events, categories and scores</a></p>
<p class="files"><a href="qpm_same_run_curve_coverage.csv">Every same-run group's curve availability, path counts and exclusion reason</a></p>
<p class="files"><a href="qpm_baseline_comparison_summary.csv">Three-comparison summary</a><a href="qpm_baseline_comparison_manifest.json">Policies and provenance</a><a href="qpm_baseline_comparison.pdf">PDF figure</a><a href="qpm_baseline_comparison.svg">Editable SVG figure</a><a href="qpm_baseline_comparison.png">PNG figure</a><a href="qpm_baseline_within_run_steps.csv">All within-run step tests</a></p>
{''.join(sections)}</section>"""
