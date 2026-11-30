"""Descriptive QPM path overlays with operation-specific historical bands.

This module never selects evidence, changes barcode labels, recomputes a score,
or pools historical quantiles. Observed paths remain visible when their own
compatible historical baseline is missing; that absence is explicitly counted.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import json

import numpy as np
import pandas as pd

from qpm_cross_instrument_reference import normalize_shape
from qpm_internal_comparison import collapse_paths, independent_path_ids, profile
from qpm_trace_quality import eligible_waveforms

VERSION = "qpm-group-path-display-1.3.0-command-elapsed-provenance"
MODES = {"within_run", "same_instrument", "cross_instrument"}
RAW_COUNT_UNITS = {"raw_sensor_counts", "raw_sensor_count", "raw_sensor_count_unresolved"}


def _clean(value):
    if isinstance(value, dict): return {str(key): _clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)): return [_clean(item) for item in value]
    if isinstance(value, np.ndarray): return value.tolist()
    if isinstance(value, np.generic): return _clean(value.item())
    if value is None or value is pd.NA: return None
    if isinstance(value, float) and not np.isfinite(value): return None
    return value


def _empty(group_id, mode, reason):
    return dict(version=VERSION, mode=mode, group_id=_clean(group_id), available=False,
        unavailable_reason=reason, profile_unit="raw_sensor_counts", legacy_shape_only=False,
        paths=[], medians={}, references=[], n_failed=0, n_survivor=0,
        covered_failed_paths=0, covered_survivor_paths=0, fully_covered_failed_paths=0,
        fully_covered_survivor_paths=0, reference_physical_runs_min=0,
        reference_physical_runs_max=0, reference_instruments_min=0, reference_instruments_max=0,
        reference_single_run_operations=0, reference_sparse_operations=0, reference_operation_count=0,
        reference_missing_reasons={}, flat_excluded_operation_ids=[],
        ignored_unresolved_operations=0, group_statistics_recomputed=False,
        reference_quantiles_pooled=False, retries_are_independent=False)


def build_group_path_context(mapped, histories, group_id, mode):
    """Return all verified observed paths plus each qualifying original band.

    Historical coverage is evaluated per original operation, not against its
    retry-collapsed path median. New all-instrument references retain amplitude.
    Explicit legacy shape-only rows are still displayable without relabeling
    their units or manufacturing a raw-count amplitude.
    """
    from qpm_baseline_comparison import _display_curve_paths
    from qpm_matched_evidence import _history_lookup

    if mode not in MODES:
        raise ValueError("Unknown QPM group display mode")
    result = _empty(group_id, mode, "")
    mapped = mapped.copy()
    # Mapping normally applies these gates upstream. Retain them explicitly
    # when the plotting helper is called on a broader saved table.
    for flag, required in [("is_control", False), ("is_planned", True), ("grouping_eligible", True)]:
        if flag in mapped:
            values = mapped[flag].astype(str).str.lower()
            expected = {"true", "1", "1.0"} if required else {"false", "0", "0.0"}
            mapped = mapped.loc[values.isin(expected)].copy()
    paths, reason, ignored = _display_curve_paths(mapped, group_id)
    result["ignored_unresolved_operations"] = ignored
    if reason or paths.empty:
        result["unavailable_reason"] = reason or "no_verified_observed_paths"
        return result
    # Recover the exact eligible operations that supplied those existing paths.
    operations = eligible_waveforms(mapped.loc[mapped.group_id.eq(group_id)]).copy()
    operations = operations.loc[operations.path_status.isin(["failed", "survivor"])].drop_duplicates("operation_id")
    operations = operations.loc[operations.qpm_trace_quality_status.eq("checked_no_er72")].copy()
    operations["independent_path"] = independent_path_ids(operations)
    source_units = set(operations.pressure_unit.astype(str))
    if len(source_units) != 1:
        result["unavailable_reason"] = "mixed_source_sensor_units"
        return result
    source_unit = next(iter(source_units))
    result["source_profile_unit"] = source_unit
    history_frame = histories.get(mode, pd.DataFrame())
    saved_units = set(history_frame.get("reference_profile_unit", pd.Series(dtype=str)).dropna().astype(str))
    legacy_shape = mode == "cross_instrument" and saved_units == {"dimensionless_shape"}
    if len(saved_units) > 1:
        result["unavailable_reason"] = "mixed_historical_profile_units"
        return result
    result["legacy_shape_only"] = legacy_shape
    result["profile_unit"] = ("dimensionless_shape" if legacy_shape else
                              "raw_sensor_counts" if source_unit in RAW_COUNT_UNITS else source_unit)
    # Historical raw references were explicitly validated in raw sensor counts.
    # Never relabel kPa/psi/counts as the same quantity just to draw an overlay.
    history_unit_mismatch = mode != "within_run" and not legacy_shape and source_unit not in RAW_COUNT_UNITS
    normalized = operations.copy()
    if legacy_shape:
        curves, keep = [], []
        for index, row in operations.iterrows():
            try:
                curve = normalize_shape(profile(row.observed_profile))
            except (ValueError, TypeError, SyntaxError):
                result["flat_excluded_operation_ids"].append(str(row.operation_id))
                continue
            curves.append(curve)
            keep.append(index)
        normalized = operations.loc[keep].copy()
        normalized["observed_profile"] = curves
        if normalized.empty:
            result["unavailable_reason"] = "no_nonflat_verified_paths_for_shape_comparison"
            return result
    collapsed = collapse_paths(normalized)
    # Build references only after the original individual observed trace has
    # passed the existing identity/physical/quality/reference-population gates.
    refs, missing, covered_ops = {}, Counter(), set()
    for _, row in operations.iterrows():
        if str(row.operation_id) in result["flat_excluded_operation_ids"]:
            missing["flat_target_no_cross_instrument_shape"] += 1
            continue
        if mode == "within_run":
            continue
        history, exclusion = (None, "raw_sensor_unit_not_compatible_with_saved_history") if history_unit_mismatch else \
            _history_lookup(histories, mode, str(row.operation_id), row)
        if history is None:
            missing[exclusion or "no_compatible_historical_reference"] += 1
            continue
        lower, median, upper = (profile(history[key]) for key in
            ["reference_q05_profile", "reference_median_profile", "reference_q95_profile"])
        if np.any(lower > median) or np.any(median > upper):
            missing["historical_quantile_order_invalid"] += 1
            continue
        # Signature deduplicates *identical* plotted envelopes only. The
        # operation/cohort provenance is still retained separately below.
        signature = hashlib.sha256(np.vstack([lower, median, upper]).astype("<f8").tobytes()).hexdigest()
        record = refs.setdefault(signature, dict(signature=signature, q05=lower, median=median, q95=upper,
            operation_ids=[], independent_paths=[], sources=[]))
        record["operation_ids"].append(str(row.operation_id))
        record["independent_paths"].append(str(row.independent_path))
        record["sources"].append(dict(operation_id=str(row.operation_id),
            operation_index=int(row.operation_index), independent_path=str(row.independent_path),
            path_status=str(row.path_status), reference_physical_runs=int(history.reference_physical_runs),
            reference_instruments=int(history.get("reference_instruments", len(str(history.reference_instrument_ids).split("|")))),
            reference_instrument_ids=str(history.reference_instrument_ids),
            matched_reference_level=str(history.get("matched_reference_level", "unresolved")),
            reference_scope=str(history.reference_scope), reference_profile_unit=str(history.reference_profile_unit),
            relative_command_elapsed={str(key): _clean(value) for key, value in history.items()
                                      if str(key).startswith("command_elapsed_")}))
        covered_ops.add(str(row.operation_id))
    # One independent barcode/location contributes one curve and one median
    # vote even if many attempts/retries supplied its observed waveform.
    for _, row in collapsed.iterrows():
        original = operations.loc[operations.independent_path.eq(row.independent_path)]
        displayed = normalized.loc[normalized.independent_path.eq(row.independent_path)]
        original_ids = original.operation_id.astype(str).tolist()
        displayed_ids = displayed.operation_id.astype(str).tolist()
        covered = [operation for operation in displayed_ids if operation in covered_ops]
        result["paths"].append(dict(independent_path=str(row.independent_path),
            path_status=str(row.path_status), planned_order=_clean(row.get("planned_order")),
            location=str(row.location), operation_ids=original_ids,
            displayed_operation_ids=displayed_ids, observed_profile=profile(row.observed_profile),
            reference_covered=bool(covered), reference_complete=bool(covered) and len(covered) == len(displayed_ids),
            reference_covered_operation_ids=covered, unscored_operation_ids=[item for item in displayed_ids if item not in covered_ops],
            relative_command_elapsed={str(key): _clean(value) for key, value in row.items()
                                      if str(key).startswith("command_elapsed_")}))
    result.update(available=bool(result["paths"]), references=list(refs.values()),
                  reference_missing_reasons=dict(missing), reference_operation_count=len(covered_ops))
    for status, count_key, covered_key, fully_key in [
        ("failed", "n_failed", "covered_failed_paths", "fully_covered_failed_paths"),
        ("survivor", "n_survivor", "covered_survivor_paths", "fully_covered_survivor_paths")]:
        selected = [row for row in result["paths"] if row["path_status"] == status]
        result[count_key] = len(selected)
        result[covered_key] = sum(row["reference_covered"] for row in selected)
        result[fully_key] = sum(row["reference_complete"] for row in selected)
        if selected:
            result["medians"][status] = np.median(np.vstack([row["observed_profile"] for row in selected]), axis=0)
    reference_counts = [source["reference_physical_runs"] for reference in result["references"] for source in reference["sources"]]
    if reference_counts:
        result["reference_physical_runs_min"] = min(reference_counts)
        result["reference_physical_runs_max"] = max(reference_counts)
        result["reference_single_run_operations"] = sum(n == 1 for n in reference_counts)
        result["reference_sparse_operations"] = sum(n < 8 for n in reference_counts)
        instruments = [s["reference_instruments"] for r in result["references"] for s in r["sources"]]
        result["reference_instruments_min"], result["reference_instruments_max"] = min(instruments), max(instruments)
    return result


def context_metadata(context):
    """JSON-safe record of every displayed curve and unpooled original band."""
    return _clean(context)


def group_path_note(context):
    """Compact coverage text; missing/partial history is never called normal."""
    if not context["available"]:
        return "Observed barcode-path curves unavailable: " + context["unavailable_reason"].replace("_", " ")
    failed, survivors = context["n_failed"], context["n_survivor"]
    text = f"Observed paths: {failed} affected / {survivors} surviving comparison"
    if not failed: text += "; affected paths absent"
    if not survivors: text += "; surviving paths absent"
    if context["mode"] == "within_run":
        return text + "\nSame-run only; no historical baseline"
    text += (f"\nHistory-covered paths: {context['covered_failed_paths']}/{failed} affected; "
             f"{context['covered_survivor_paths']}/{survivors} surviving")
    bands = len(context["references"])
    if bands:
        text += (f"\n{bands} distinct path-matched 5th–95th% band{'s' if bands != 1 else ''}; "
                 "not pooled" if bands != 1 else "\n1 shared path-matched historical 5th–95th% band")
        text += f"\n{context['reference_physical_runs_min']}–{context['reference_physical_runs_max']} runs / {context['reference_instruments_min']}–{context['reference_instruments_max']} instruments per operation"
        if context["reference_single_run_operations"]:
            text += "\nOne reference curve: variability not estimated; band collapses"
        elif context["reference_sparse_operations"]:
            text += "\nSparse history: descriptive distances, no percentile assertion"
    else:
        text += "\nHistorical baseline unavailable; observed curves remain unscored"
    if context["reference_missing_reasons"]:
        text += "\nUncovered operations are not evidence of normality"
    if context["flat_excluded_operation_ids"]:
        text += f"\n{len(context['flat_excluded_operation_ids'])} flat trace(s) omitted from shape view"
    return text


def plot_group_paths(ax, context, palette):
    """Draw observations and original path-specific bands; caller owns notes."""
    if not context["available"]:
        ax.text(.5, .5, "Barcode-path curves unavailable\n" + context["unavailable_reason"].replace("_", " "),
                ha="center", va="center", transform=ax.transAxes, fontsize=8, wrap=True)
        ax.set_axis_off()
        return
    x = np.linspace(0, 100, 32)
    refs = context["references"]
    gold, ink = palette.get("gold", "#E9C46A"), palette.get("ink", "#264653")
    shown_reference_labels = set()
    for index, reference in enumerate(refs):
        # Do not union, average or requantile path-specific historical bands.
        single = all(s["reference_physical_runs"] == 1 for s in reference["sources"])
        reference_label = "Single-run reference (collapsed band)" if single else "Path-matched historical 5th–95th%"
        ax.fill_between(x, reference["q05"], reference["q95"], color=gold,
                        alpha=.20 if len(refs) == 1 else .055, zorder=1,
                        label=reference_label if reference_label not in shown_reference_labels else None)
        shown_reference_labels.add(reference_label)
        ax.plot(x, reference["median"], color=gold, ls=":", lw=.8,
                alpha=.85 if len(refs) == 1 else .55, zorder=2,
                label="Path-matched historical median(s)" if index == 0 else None)
    styles = {"failed": (palette.get("coral", "#E76F51"), "Affected", "-"),
              "survivor": (palette.get("teal", "#2A9D8F"), "Surviving comparison", "--")}
    for status, (color, name, line_style) in styles.items():
        rows = [row for row in context["paths"] if row["path_status"] == status]
        for index, row in enumerate(rows):
            ax.plot(x, row["observed_profile"], color=color, lw=.8, alpha=.38, zorder=3,
                    label=name + " paths" if index == 0 else None)
        if status in context["medians"]:
            ax.plot(x, context["medians"][status], color=color, lw=2.2, ls=line_style, zorder=5,
                    label=name + " median")
    if context["mode"] == "within_run" and context["n_survivor"] >= 3:
        matrix = np.vstack([row["observed_profile"] for row in context["paths"] if row["path_status"] == "survivor"])
        lower, upper = np.quantile(matrix, [.05, .95], axis=0)
        ax.fill_between(x, lower, upper, color=palette.get("teal", "#2A9D8F"), alpha=.10, zorder=0,
                        label="Same-run comparison 5th–95th%")
    unit = ("Normalized shape (dimensionless)" if context["profile_unit"] == "dimensionless_shape"
            else "Baseline-centered raw sensor counts" if context["profile_unit"] == "raw_sensor_counts"
            else "QPM source unit: " + context["profile_unit"])
    ax.set(xlim=(0, 100), xlabel="Normalized waveform position (%)", ylabel=unit)
    ax.grid(axis="y", alpha=.15)


def highlight_affected_path(ax, context, *, independent_path=None, operation_id=None,
                            operation_index=None, observed_profile=None, ranked=False, coverage=None):
    """Highlight the actually ranked path/op without replacing group medians."""
    paths = [row for row in context.get("paths", []) if row["path_status"] == "failed" and
             ((independent_path is not None and row["independent_path"] == independent_path) or
              (operation_id is not None and operation_id in row["displayed_operation_ids"]))]
    if not paths:
        return
    values = profile(observed_profile if observed_profile is not None else paths[0]["observed_profile"])
    label = ((f"Coverage winner ({coverage})" if coverage else "Coverage-specific affected-path winner") if ranked else
             f"Scored affected op {int(operation_index)}" if observed_profile is not None and operation_index is not None else
             "Selected affected path (unscored history)")
    ax.plot(np.linspace(0, 100, 32), values, color="#A84832", lw=1.8, ls="-.", zorder=7, label=label)

