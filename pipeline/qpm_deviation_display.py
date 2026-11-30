"""Readable four-component QPM scores without changing stored calculations.

Mixed-type audit fields (component masks, weights and calibration provenance)
must survive display serialization; missing components are never shown as zero.
"""
from __future__ import annotations

import html
import json
import math

import numpy as np
import pandas as pd
from qpm_background_calibration import historical_category

VERSION = "qpm-weighted-deviation-display-1.3.0-background-relative-history"
COMPONENTS = (("amplitude", "A", "waveform_amplitude_component"),
              ("shape", "S", "waveform_shape_component"),
              ("timing", "T", "waveform_timing_component"),
              ("local", "L", "waveform_local_component"))


def finite(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def clean(value):
    if isinstance(value, dict):
        return {str(key): clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [clean(item) for item in value]
    if isinstance(value, np.generic):
        return clean(value.item())
    if value is None or value is pd.NA:
        return None
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def metric_payload(row, fields):
    """Retain numbers *and* strings/JSON audit fields from a stored row."""
    return {field: clean(row.get(field)) if row is not None else None for field in fields}


def mapping(value):
    if isinstance(value, dict):
        return value
    try:
        decoded = json.loads(value) if isinstance(value, str) else None
    except (TypeError, ValueError):
        decoded = None
    return decoded if isinstance(decoded, dict) else {}


def is_weighted(row):
    return any(finite(row.get(field)) is not None for _, _, field in COMPONENTS)


def component_text(row):
    parts = []
    for _, letter, field in COMPONENTS:
        value = finite(row.get(field))
        parts.append(f"{letter} {value:.3g}" if value is not None else f"{letter} n/a")
    return " · ".join(parts)


def coverage_label(row):
    """Name available components without equating missingness with zero."""
    mask = str(row.get("waveform_rank_component_mask") or row.get("waveform_component_mask") or "")
    tokens = set(mask.split("|"))
    known = {value[0] for value in COMPONENTS}
    letters = [letter for name, letter, field in COMPONENTS
               if name in tokens or (not tokens.intersection(known) and finite(row.get(field)) is not None)]
    return "/".join(letters) if letters else "legacy/unrecorded"


def strongest_label(row):
    category = historical_category(row)
    if category == "calibrated_significant_abnormality":
        return "Calibrated abnormality (BY-adjusted)"
    if category == "exploratory_above_background":
        return "Exploratory above-background event"
    return (f"Strongest within {coverage_label(row)} coverage" if is_weighted(row)
            else "Strongest observed difference")


def background_note(row, *, compact=False):
    """Report excess and calibration separately; descriptive E is not a p-value."""
    category = historical_category(row)
    labels = {"calibrated_significant_abnormality": "Calibrated abnormality",
              "exploratory_above_background": "Exploratory above background",
              "within_background": "Within observed background; not shortlisted",
              "unresolved": "Historical abnormality unresolved"}
    text = labels.get(category, "Historical abnormality unresolved")
    excess = finite(row.get("historical_excess_e"))
    median = finite(row.get("historical_background_median"))
    upper = finite(row.get("historical_background_q95"))
    number = lambda value: f"{value:.3g}" if value is not None else "unavailable"
    text += f"\nExcess E {number(excess)} (E > 1 = above background 95th%)"
    if not compact:
        count = finite(row.get("historical_background_physical_runs"))
        text += f"\nBackground D median / 95th%: {number(median)} / {number(upper)}; {int(count or 0)} runs"
    p, q = finite(row.get("historical_calibration_p")), finite(row.get("historical_calibration_q_by"))
    if p is not None and q is not None:
        text += f"\nIndependent calibration p {p:.3g}; BY q {q:.3g}"
    else:
        reason = str(row.get("historical_calibration_reason") or row.get("historical_background_reason") or "calibration unavailable")
        text += "\nSignificance unresolved" + ("; " + reason.replace("_", " ") if not compact else "")
    if not compact:
        text += "\nE is an excess index, not probability or causal evidence"
    return text


def background_html(rows):
    records = rows.to_dict("records") if isinstance(rows, pd.DataFrame) else list(rows)
    records = [row for row in records if row.get("baseline_id") in {"same_instrument", "cross_instrument"}]
    if not records:
        return ""
    names = {"same_instrument": "Same instrument", "cross_instrument": "All instruments (pooled)"}
    fields = ["historical_background_median", "historical_background_q95", "historical_excess_e",
              "historical_background_physical_runs", "historical_calibration_target_d",
              "historical_calibration_reference_runs", "historical_calibration_runs",
              "historical_calibration_p", "historical_calibration_q_by"]
    cells = []
    for row in records:
        values = [names[row["baseline_id"]], row.get("slot", ""), row.get("operation_index", ""), historical_category(row)]
        values += [f"{finite(row.get(field)):.5g}" if finite(row.get(field)) is not None else "Unavailable" for field in fields]
        values += [row.get("historical_background_reason", ""), row.get("historical_calibration_reason", ""),
                   row.get("historical_test_family_id", row.get("historical_calibration_family_id", ""))]
        cells.append("<tr>" + "".join("<td>" + html.escape(str(value)) + "</td>" for value in values) + "</tr>")
    headings = ["View", "Event", "Operation", "Category", "Background D median", "Background D 95th%", "Excess E",
                "Background runs", "Independent-calibration target D", "Reference-training runs", "Calibration runs",
                "Calibrated p", "BY-adjusted q", "Background limitation", "Calibration limitation", "Test family"]
    return ("<h3>Historical magnitude and statistical evidence are separate</h3>"
            "<p><strong>E = (D − background median) / (background 95th percentile − median).</strong> "
            "Only resolved E &gt; 1 enters the historical anomaly shortlist. E is an excess index—not a probability, "
            "times-more-significant measure or proof of cause. Sparse history and flat background spread remain unresolved. "
            "Within-background rows remain in the complete audit and may remain visible as matched same-run context.</p>"
            "<p>Backgrounds match the available component mask. Calibrated and exploratory categories are separate; "
            "within each category the most-complete mask and separate partial-mask winners are retained. "
            "Within a mask, calibrated results rank by adjusted q then E, and exploratory results by E. "
            "Unlike masks are not interpreted as a single global severity scale.</p>"
            "<p>Independent calibration uses a frozen reference/scaling fit and separate physical-run blocks, with operation-level "
            "scores and one run-block maximum per calibration run. Its target D is separate from the all-history display D. "
            "BY correction is applied to the complete tested family across both overlapping historical views before filtering. "
            "Validity remains conditional on comparable good/target operations and the stated exchangeability assumptions; "
            "a small calibration set cannot manufacture extreme significance. Historical compatibility does not veto an independent same-run contrast.</p>"
            "<div class='table-scroll'><table class='data-table'><thead><tr>" +
            "".join("<th>" + value + "</th>" for value in headings) + "</tr></thead><tbody>" +
            "".join(cells) + "</tbody></table></div>")


def effective_weight_text(row):
    weights = mapping(row.get("waveform_effective_weights_json"))
    parts = []
    for name, letter, _ in COMPONENTS:
        value = finite(weights.get(name, weights.get(letter)))
        if value is not None and value > 0:
            parts.append(f"{letter} {100 * value:.0f}%")
    return "; ".join(parts) if parts else "not recorded"


def contribution_text(row):
    contributions = mapping(row.get("waveform_component_contributions_json"))
    positive = {name: finite(contributions.get(name)) for name, _, _ in COMPONENTS}
    total = sum(value for value in positive.values() if value is not None)
    if not contributions:
        return "not recorded"
    if total <= 0:
        return "Zero measurable deviation"
    return "; ".join(f"{letter} {100 * positive[name] / total:.0f}%"
                     for name, letter, _ in COMPONENTS if positive[name] is not None)


def elapsed_seconds(value, resolution=None):
    """Display recorded precision, never manufacture millisecond timestamps."""
    number = finite(value)
    if number is None:
        return "unavailable"
    precision = finite(resolution)
    decimals = max(0, min(3, int(math.ceil(-math.log10(precision))))) if precision and precision > 0 else 3
    # Medians/quantiles of whole-second observations can be fractional. Keep
    # those arithmetic summaries, while the separate precision field records
    # the coarser input clocks; do not round a 5.5 s median into a 6 s command.
    if precision and precision >= 1 and not number.is_integer():
        decimals = min(3, len(f"{number:.3f}".rstrip("0").split(".")[-1]))
    return f"{number:.{decimals}f} s"


def elapsed_note(row):
    """Short annotation for the scored path/operation, not every drawn curve."""
    target = finite(row.get("command_elapsed_target_s"))
    reference = finite(row.get("command_elapsed_reference_median_s"))
    ratio = finite(row.get("command_elapsed_duration_ratio"))
    target_text = elapsed_seconds(target, row.get("command_elapsed_target_resolution_s"))
    ref_text = elapsed_seconds(reference, row.get("command_elapsed_reference_resolution_s"))
    if target is None:
        return "Relative command elapsed: unavailable"
    if reference is None:
        return f"Relative command elapsed: {target_text}; reference unavailable"
    if ratio is None:
        return f"Relative command elapsed: {target_text} vs {ref_text}\nTiming comparison unavailable; see precision/pairing audit"
    difference = finite(row.get("command_elapsed_pct_difference"))
    change = (f"{abs(difference):.0f}% {'longer' if difference > 0 else 'shorter'}" if difference
              else "equal recorded duration" if difference == 0 else "change unavailable")
    return f"Relative command elapsed: {target_text} vs {ref_text}\n{ratio:.2f}× reference ({change})"


def elapsed_html(slots):
    """Expose target, reference and score provenance independently of plots."""
    rows = slots.to_dict("records") if isinstance(slots, pd.DataFrame) else list(slots)
    if not rows:
        return ""
    names = {"within_run": "Same run", "same_instrument": "Same instrument",
             "cross_instrument": "All instruments (pooled)"}
    cells = []
    for row in rows:
        target_resolution = row.get("command_elapsed_target_resolution_s")
        reference_resolution = row.get("command_elapsed_reference_resolution_s")
        pair = lambda lo, hi: (elapsed_seconds(row.get(lo), reference_resolution) + " – " +
                              elapsed_seconds(row.get(hi), reference_resolution))
        ratio = finite(row.get("command_elapsed_duration_ratio"))
        difference = finite(row.get("command_elapsed_pct_difference"))
        timing = finite(row.get("waveform_timing_component"))
        count = lambda key: str(int(finite(row.get(key)) or 0))
        basis = ("Retry-collapsed path median" if row.get("command_elapsed_target_status") ==
                 "median_of_verified_command_replies" else "Recorded command/reply interval")
        values = [names.get(row.get("baseline_id"), row.get("baseline_id", "")), row.get("slot", ""),
                  row.get("operation_index", ""), basis,
                  elapsed_seconds(row.get("command_elapsed_target_s"), target_resolution),
                  elapsed_seconds(row.get("command_elapsed_target_lower_s"), target_resolution) + " – " +
                  elapsed_seconds(row.get("command_elapsed_target_upper_s"), target_resolution),
                  elapsed_seconds(row.get("command_elapsed_reference_median_s"), reference_resolution),
                  pair("command_elapsed_reference_q05_s", "command_elapsed_reference_q95_s"),
                  pair("command_elapsed_reference_min_s", "command_elapsed_reference_max_s"),
                  f"{ratio:.3g}×" if ratio is not None else "Unavailable",
                  f"{difference:+.1f}%" if difference is not None else "Unavailable",
                  " / ".join(count(key) for key in ["command_elapsed_reference_paths",
                       "command_elapsed_reference_physical_runs", "command_elapsed_reference_instruments"]),
                  f"{timing:.4g}" if timing is not None else "Unavailable",
                  row.get("command_elapsed_comparison_status") or "unavailable_no_matched_command_reply",
                  row.get("command_elapsed_precision_note") or "Precision unavailable",
                  row.get("command_elapsed_reference_range_status") or "Unavailable"]
        cells.append("<tr>" + "".join("<td>" + html.escape(str(value)) + "</td>" for value in values) + "</tr>")
    headers = ["View", "Event", "Operation/group start", "Target basis", "Target elapsed", "Target quantization bounds", "Reference median",
               "Reference 5th–95th%", "Reference min–max", "Duration ratio", "Longer/shorter",
               "Valid reference paths / runs / instruments", "Standardized T", "Status", "Timestamp precision", "Range status"]
    return ("<h3>Relative command elapsed time</h3>"
            "<p>Elapsed = matching aspiration/dispense reply minus command sent. Subsequent waveform-retrieval delay is excluded. "
            "Duration ratio = target elapsed / compatible reference median. T uses the absolute log₂ ratio, "
            "standardized by compatible prior-good reference variation (or an explicitly marked sparse-history scale). "
            "Same-run comparison uses one retry-collapsed median per comparison path; history uses one vote per physical run. "
            "Counts here include only valid paired durations and may be smaller than waveform-reference counts.</p>"
            "<p class='guard'>This is command completion time, including possible controller processing, programmed waits and "
            "communication overhead—not exclusively liquid movement or a delivered-volume measurement. No absolute clock "
            "synchronization is needed for within-command subtraction. Whole-second logs remain quantized; short or ambiguous "
            "intervals can be unavailable. The 0–100% waveform-position axis does not encode duration. Empirical reference "
            "ranges are not confidence intervals; one reference cannot estimate population variability.</p>"
            "<div class='table-scroll'><table class='data-table'><thead><tr>" +
            "".join("<th>" + title + "</th>" for title in headers) + "</tr></thead><tbody>" +
            "".join(cells) + "</tbody></table></div>")


def score_note(row, *, compact=False):
    """A compact panel annotation, with honest legacy and missing-data labels."""
    value = finite(row.get("waveform_deviation_score"))
    if not is_weighted(row):
        shape = finite(row.get("waveform_shape_distance"))
        distance = finite(row.get("waveform_reference_distance"))
        number = lambda item: f"{item:.3g}" if item is not None else "n/a"
        return f"Legacy score {number(value)}; shape {number(shape)}; distance {number(distance)}"
    overall = f"{value:.3g}" if value is not None else "unavailable"
    count = sum(finite(row.get(field)) is not None for _, _, field in COMPONENTS)
    text = f"Weighted deviation {overall} · {count}/4 components ({coverage_label(row)})\n{component_text(row)}"
    if not compact:
        text += "\nEffective weights: " + effective_weight_text(row)
        if finite(row.get("waveform_timing_component")) is None:
            text += "\nTiming unavailable; not assigned zero"
    if "command_elapsed_comparison_status" in row:
        text += "\n" + elapsed_note(row)
    return text


def scoring_html(slots):
    """Show the score definition and each displayed event's component audit."""
    rows = slots.to_dict("records") if isinstance(slots, pd.DataFrame) else slots
    weighted = [row for row in rows if is_weighted(row)]
    if not weighted:
        return ""
    names = {"within_run": "Same run", "same_instrument": "Same instrument",
             "cross_instrument": "All instruments (pooled)"}
    cells = []
    for row in weighted:
        overall = finite(row.get("waveform_deviation_score"))
        values = [names.get(row.get("baseline_id"), row.get("baseline_id", "")),
                  row.get("slot", ""), row.get("operation_index", ""),
                  f"{overall:.4g}" if overall is not None else "Unavailable"]
        values += [f"{finite(row.get(field)):.4g}" if finite(row.get(field)) is not None else "Unavailable"
                   for _, _, field in COMPONENTS]
        values += [effective_weight_text(row), contribution_text(row),
                   row.get("waveform_deviation_calibration_status", "unrecorded")]
        cells.append("<tr>" + "".join("<td>" + html.escape(str(value)) + "</td>" for value in values) + "</tr>")
    headings = ["View", "Event", "Operation/group start", "Overall D", "Amplitude A", "Shape S",
                "Timing T", "Local L", "Effective weights", "Share of D²", "Calibration status"]
    return ("<h3>One overall deviation, with four visible components</h3>"
            "<p><strong>D = √(Σ wⱼ zⱼ² / Σ wⱼ)</strong> over available components. "
            "The same definitions, fixed scaling and configured weights apply in every view. "
            "A = amplitude difference; S = contour difference; T = relative command elapsed-time difference; "
            "L = localized waveform departures. Missing timing is unavailable, not zero. "
            "Effective weights are renormalized over available components; scores with different "
            "component coverage are not directly comparable. Same-run ranking is within component-coverage cohorts; "
            "the most complete cohort is shown first, with separate partial-coverage winners retained. Historical "
            "ranking instead uses background-relative E, with a matching component mask and separate calibration. "
            "This display priority is not a global maximum across missingness patterns. Weight choices remain provisional.</p>"
            "<p class='guard'>Component contributions (shares of D²) describe the score, not probabilities, "
            "independent causes or measured transfer-volume errors. Correlated components may overlap. "
            "The all-instrument pool includes eligible target-instrument history; these views are not "
            "independent replication. Raw sensor amplitudes are retained under an uncalibrated "
            "instrument-comparability assumption.</p>"
            "<p>Legacy pointwise-MAD percentiles remain audit descriptors, not the historical shortlist rule. "
            "Historical selection first requires background-relative E &gt; 1; independently calibrated evidence and "
            "exploratory excess are kept separate. No weighted-composite failure probability is claimed.</p>"
            "<div class='table-scroll'><table class='data-table'><thead><tr>" +
            "".join("<th>" + name + "</th>" for name in headings) +
            "</tr></thead><tbody>" + "".join(cells) + "</tbody></table></div>" + background_html(weighted) + elapsed_html(weighted))
