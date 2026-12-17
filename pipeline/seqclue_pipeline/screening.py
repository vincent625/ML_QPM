"""Expose recorded screening decisions without parsing a prior report."""
from __future__ import annotations

import csv
from html import escape
import math
from pathlib import Path

_LABELS = {
    "total_reads": "Total reads",
    "mean_read_length_bp": "Mean read length",
    "dna_median_reads": "Median DNA barcode reads",
    "rna_median_reads": "Median RNA barcode reads",
    "raw_read_accuracy_pct": "Raw read accuracy",
}
_MATCH = {
    "same_instrument_same_lane": "Same instrument and lane",
    "same_instrument_all_lanes": "Same instrument, any lane",
    "cross_instrument_all_lanes": "Pooled instruments",
}
_MISSING = {
    "insufficient_peers": "Insufficient prior runs",
    "missing_required_metadata": "Missing matching information",
    "target_outcome_missing": "Measurement unavailable",
    "unresolved": "Comparison unavailable",
}


def _number(value):
    if isinstance(value, bool):
        return None
    try:
        n = float(value)
    except (ValueError, TypeError, OverflowError):
        return None
    return n if math.isfinite(n) else None


def _count(value):
    n = _number(value)
    return int(n) if n is not None and n.is_integer() and n >= 0 else 0


def classify(trigger: dict) -> dict:
    """Keep the fleet classification separate from the individual reasons."""
    criterion = trigger.get("chip_lane_read_criterion") or {}
    fixed = criterion.get("total_read_criterion_status")
    if fixed not in ("passed", "below_threshold"):
        fixed = "unresolved"
    barcode = criterion.get("barcode_screen_status")
    barcode = ("flagged" if barcode in ("failed", "flagged") else
               "passed" if barcode == "passed" else "unresolved")
    low = list(trigger.get("low_outcomes") or [])
    if not all(key in _LABELS for key in low):
        raise ValueError("Unknown peer outcome in screening decisions")
    absolute = bool(trigger.get("below_chip_lane_read_criterion"))
    flags = []
    if trigger.get("has_dropout"):
        flags.append("Near-zero yield candidate")
    if trigger.get("has_imbalance") and (not trigger.get("has_overrepresented_candidates")
                                         or trigger.get("has_low_yield_candidates")):
        flags.append("Relative yield imbalance")
    if trigger.get("has_overrepresented_candidates"):
        flags.append("Overrepresentation")
    enabled = bool(trigger.get("barcode_qpm_enabled"))
    drop = enabled and bool(flags)
    performance = absolute or bool(low)
    state = ("low_and_dropout" if performance and drop else "dropout" if drop
             else "low" if performance else "other_barcode_flag" if flags
             else "no_flag" if fixed == barcode == "passed" else "unresolved")
    return dict(classification=state, barcode_screen=barcode, read_screen=fixed,
                reads=_number(criterion.get("total_reads_value")),
                threshold=_number(criterion.get("total_reads_threshold")),
                branches=[name for name, run in (("dropout", drop), ("low", performance)) if run],
                read_trigger=absolute or "total_reads" in low, length_trigger="mean_read_length_bp" in low,
                low_outcomes=low, barcode_flags=flags, barcode_qpm_enabled=enabled)


def outcomes(raw: Path, trigger: dict) -> list[dict]:
    """Select only known numeric outcomes and controlled labels for publication."""
    boundary = trigger.get("performance_boundary", "q05")
    if boundary not in ("q05", "median"):
        raise ValueError("Unsupported outcome cutoff")
    rows = {}
    low = set(trigger.get("low_outcomes") or [])
    with (Path(raw) / "outcome_reference_summary.csv").open(encoding="utf-8", newline="") as stream:
        for r in csv.DictReader(stream):
            key = r["outcome"]
            if key not in _LABELS or key in rows:
                raise ValueError("Unexpected or duplicate outcome")
            row = {field: _number(r[field]) for field in
                   ("target_value", "reference_median", "reference_q05", "reference_q95")}
            level = r.get("match_level")
            state = r["status"]
            if state not in _MISSING and state != "available":
                state = "unresolved"
            cutoff = row["reference_" + boundary] if state == "available" else None
            if state == "available" and (cutoff is None or row["target_value"] is None
                                         or not _count(r["reference_physical_runs"])):
                raise ValueError("Available outcome lacks a target, cutoff or reference count")
            if (key in low) != (cutoff is not None and row["target_value"] < cutoff):
                raise ValueError("Peer outcome and screening decision disagree")
            rows[key] = dict(row, outcome=key, status=state, cutoff=cutoff, cutoff_kind=boundary,
                             low=key in low, match_level=level if level in _MATCH else "none",
                             reference_physical_runs=_count(r["reference_physical_runs"]),
                             reference_instruments=_count(r["reference_instruments"]))
    if not low.issubset(rows):
        raise ValueError("A triggered peer outcome is missing")
    return [rows[key] for key in _LABELS if key in rows]


def headline(status: dict) -> str:
    reasons = []
    if status["barcode_flags"]:
        reasons.append("Barcode " + ("dropout candidate" if "Near-zero yield candidate" in status["barcode_flags"]
                                     else "imbalance"))
    if status["read_trigger"]:
        reasons.append("Low total reads")
    if status["length_trigger"]:
        reasons.append("Short mean read length")
    reasons.extend("Low " + _LABELS[key].lower() for key in status["low_outcomes"]
                   if key not in ("total_reads", "mean_read_length_bp"))
    if reasons:
        return " · ".join(reasons)
    return "No screening flags" if status["classification"] == "no_flag" else "Screening incomplete"


_CSS = """<style>
.sq-screens{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,220px),1fr));gap:.7rem}
.sq-tile{padding:.68rem .85rem;border-radius:8px;background:#f1f6f3;border-left:3px solid #277464;
 color:#153d36;line-height:1.36;overflow-wrap:anywhere;font-variant-numeric:tabular-nums}
.sq-tile.sq-low{border-color:#b35029;background:#fff4e9;color:#83391c}
.sq-tile.sq-na{color:#475855;background:#f2f4f4;border-color:#abb9b4}
.sq-tile strong,.sq-tile small{display:block}.sq-tile strong{margin:.24rem 0;font-size:1.06rem}
.sq-tile small{font-size:.83rem}.sq-tile small:first-child{font-weight:650}
</style>"""


def _value(n, key="total_reads"):
    if n is None:
        return "Unavailable"
    if key == "mean_read_length_bp":
        return f"{n:,.2f} bp"
    if key == "raw_read_accuracy_pct":
        return f"{n:.2f}%"
    return f"{n:,.2f}".rstrip("0").rstrip(".")


def _tile(label, value, note, state):
    return (f'<div class="sq-tile sq-{state}"><small>{escape(label)}</small>'
            f'<strong>{escape(value)}</strong><small>{escape(note)}</small></div>')


def screen_html(status: dict, outcomes: list[dict]) -> str:
    """Compact trigger tiles; the caller owns the section title and anchor."""
    fixed = status["read_screen"]
    name, tone = {"passed": ("Passed", "ok"), "below_threshold": ("Below threshold", "low")
                  }.get(fixed, ("Not assessed", "na"))
    tiles = [_tile("Total reads · chip/lane", _value(status["reads"]),
                   f'{name} · threshold: {_value(status["threshold"])}', tone)]
    if status["barcode_flags"] or status["barcode_screen"] == "flagged":
        note = ("Barcode-path QPM eligible" if status["barcode_qpm_enabled"]
                else "Barcode-path QPM requires sampleToReport")
        tiles.append(_tile("Barcode yield", " · ".join(status["barcode_flags"]) or "Flagged", note, "low"))
    else:
        passed = status["barcode_screen"] == "passed"
        tiles.append(_tile("Barcode yield", "Passed" if passed else "Not assessed",
                           "No yield flag" if passed else "Incomplete barcode screen", "ok" if passed else "na"))
    for r in outcomes:
        key = r["outcome"]
        label = _LABELS[key] + " · peers"
        value = _value(r["target_value"], key)
        if r["status"] != "available":
            if key in ("total_reads", "mean_read_length_bp"):
                tiles.append(_tile(label, value, _MISSING[r["status"]], "na"))
            continue
        result = "Low vs. peers" if r["low"] else "At or above cutoff"
        kind = "5th percentile" if r["cutoff_kind"] == "q05" else "median"
        cutoff = f'{kind}: {_value(r["cutoff"], key)}'
        if kind != "median":
            cutoff += f' · median: {_value(r["reference_median"], key)}'
        group = _MATCH.get(r["match_level"], "Matched peers")
        note = f'{result} · {cutoff} · {group} · {r["reference_physical_runs"]} prior runs'
        tiles.append(_tile(label, value, note, "low" if r["low"] else "ok"))
    return _CSS + '<div class="sq-screens">' + "".join(tiles) + '</div>'
