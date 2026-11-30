"""Present six distinct earliest-covered discoveries without new scoring."""
from __future__ import annotations

import base64
import html
import json
from pathlib import Path
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from qpm_deviation_display import score_note, strongest_label, background_note

VERSION = "qpm-discovery-display-1.5.0-background-first-history"
MODE_NAMES = {"within_run": "Same run", "same_instrument": "Same instrument",
              "cross_instrument": "All instruments (pooled)"}


def is_earliest(row):
    return str(row.get("status", "")).startswith("earliest_")


def score_text(row):
    if row.get("waveform_deviation_score") is not None:
        text = score_note(row, compact=True)
        if row["baseline_id"] != "within_run":
            text = background_note(row, compact=True) + "\n" + text
            text += f"\n{int(row.get('ref_n') or 0)} runs / {int(row.get('reference_instruments') or 0)} instruments"
        return text
    if row.get("auc") is not None:
        q = row.get("bh_q")
        return f"Group AUC {row['auc']:.3f}; BH q {q:.3g}" if q is not None else f"Group AUC {row['auc']:.3f}; q unavailable"
    percentile = row.get("percentile")
    if percentile is not None:
        return f"Individual-op percentile {percentile:.1%}; {int(row.get('ref_n') or 0)} reference runs"
    return "No qualifying divergence score"


def status_text(row):
    if is_earliest(row):
        return ("Earliest covered selective divergence" if row["baseline_id"] == "within_run" else
                "Earliest covered reference anomaly")
    if str(row.get("status", "")).startswith("strongest_"):
        return strongest_label(row)
    if row.get("status") in {"calibrated_significant_abnormality", "exploratory_above_background"}:
        return strongest_label(row)
    return str(row.get("status", "unavailable")).replace("_", " ")


def write_discovery_outputs(output, tests, mapped, histories, palette, coverages=None):
    from qpm_discovery_timeline import build_discovery_timeline
    from qpm_baseline_comparison import figure_run_header
    output = Path(output)
    histories = dict(histories)
    for mode in ["same_instrument", "cross_instrument"]:
        key = mode + "_coverage"
        if key in histories:
            continue
        if coverages is not None and mode in coverages:
            histories[key] = coverages[mode]
        else:
            path = output / f"qpm_baseline_{mode}_coverage.csv"
            if path.is_file():
                try:
                    histories[key] = pd.read_csv(path)
                except pd.errors.EmptyDataError:
                    histories[key] = pd.DataFrame()
    timeline = build_discovery_timeline(tests, mapped, histories)
    (output / "qpm_discovery_timeline.json").write_text(json.dumps(timeline, indent=2, allow_nan=False))
    summary_frame = pd.DataFrame(timeline["summary"])
    for column in ["earliest_descriptive_result", "earliest_qualified_result", "ranked_operation_indices", "coverage_winner_results", "historical_category_counts"]:
        if column in summary_frame:
            summary_frame[column] = summary_frame[column].map(lambda v: json.dumps(v, allow_nan=False) if isinstance(v, (dict, list)) else "")
    summary_frame.to_csv(output / "qpm_discovery_summary.csv", index=False)
    plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none"})
    # Extra command-elapsed lines need room without shrinking evidence text.
    fig, axes = plt.subplots(2, 3, figsize=(17, 15), layout="constrained", facecolor=palette.get("paper", "white"))
    fig.suptitle("Discovery scans: independent and mapped affected-path results\n" + figure_run_header(output),
                 color=palette["ink"], fontweight="bold", fontsize=14)
    rows = {(row["discovery_mode"], row["baseline_id"]): row for row in timeline["summary"]}
    colors = {"within_run": palette["teal"], "same_instrument": "#8A6B28", "cross_instrument": palette["ink"]}
    for row_index, discovery in enumerate(["independent", "matched"]):
        for column, mode in enumerate(MODE_NAMES):
            ax = axes[row_index, column]
            row = rows[(discovery, mode)]
            ax.set_facecolor("white")
            ax.set_xticks([]); ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_color("#D9DED9")
            discovery_label = "Independent" if discovery == "independent" else "Mapped affected-path"
            ax.set_title(f"{discovery_label} discovery · {MODE_NAMES[mode]}", loc="left", fontsize=11,
                         fontweight="bold", color=colors[mode], pad=12)
            text = textwrap.fill(status_text(row), 51)
            index = row.get("operation_index")
            if index is not None:
                text += (f"\nGroup starts op {int(index)}" if mode == "within_run" else f"\nOperation {int(index)}")
                start = row.get("group_start_operation_index")
                if start is not None and start != index:
                    text += f" · group starts {int(start)}"
            step = str(row.get("step") or "No qualifying covered step")
            text += "\n\n" + textwrap.fill(step.replace("_", " "), 51)
            text += "\n\n" + score_text(row)
            scope = str(row.get("evidence_scope") or "unresolved").replace("_", " ")
            text += "\n" + textwrap.fill("Scope: " + scope, 55)
            text += f"\nCovered: {row.get('covered_count', 0)}; qualified screens: {row.get('positive_count', 0)}"
            if mode != "within_run":
                text += (f"\n{row.get('calibrated_significant_count', 0)} calibrated / {row.get('exploratory_above_background_count', 0)} exploratory"
                         f"\n{row.get('within_background_count', 0)} within background / {row.get('unresolved_background_count', 0)} unresolved")
            earliest = row.get("earliest_descriptive_result") or {}
            if earliest.get("operation_index") is not None:
                text += f"\n{'Earliest measurable contrast' if mode == 'within_run' else 'Earliest above-background event'}: op {int(earliest['operation_index'])} (not onset)"
            qualified = row.get("earliest_qualified_result") or {}
            if qualified.get("operation_index") is not None:
                text += f"\nEarliest qualifying result: op {int(qualified['operation_index'])}"
            earlier = row.get("earlier_uncovered_count")
            if index is None:
                text += "\nNo earliest result; earlier-count not applicable"
                if row.get("uncovered_operations_without_index_count"):
                    text += f"\nUncovered with unknown index: {row['uncovered_operations_without_index_count']}"
            elif earlier is not None:
                if row.get("earlier_uncovered_count_is_lower_bound"):
                    text += f"\nKnown-index earlier uncovered: at least {earlier}"
                    text += f"\nUncovered with unknown index: {row.get('uncovered_operations_without_index_count', 0)}"
                else:
                    text += f"\nEarlier uncovered entries: {earlier}"
            ax.text(.04, .95, text, transform=ax.transAxes, va="top", fontsize=10, color=palette["ink"],
                    linespacing=1.4)
    fig.supxlabel("Same-run contrasts are independent of history. Historical candidates require E > 1; within component-coverage strata, calibrated abnormalities rank by BY q then E and exploratory candidates by E.\n"
                  "Within-background and unresolved rows remain in the audit. No five-event count is forced; matched events remain anchored to the earliest measurable same-run contrast, not causal onset.",
                  fontsize=9, color=palette["ink"])
    for extension in ["png", "pdf", "svg"]:
        fig.savefig(output / f"qpm_discovery_overview.{extension}", dpi=180)
    plt.close(fig)
    payload = dict(version=VERSION, figure_png=str(output / "qpm_discovery_overview.png"),
        figure_pdf=str(output / "qpm_discovery_overview.pdf"), figure_svg=str(output / "qpm_discovery_overview.svg"),
        timeline_file=str(output / "qpm_discovery_timeline.json"), summary_csv=str(output / "qpm_discovery_summary.csv"),
        summary=timeline["summary"], matched_row_selection_changed=True, statistical_scores_recomputed=False,
        independent_row_selection_changed=True, no_new_causal_verdict=True,
        mapped_discovery_is_not_matched_event_row_selection=True,
        legacy_discovery_mode_alias={"matched": "mapped affected-path discovery"})
    (output / "qpm_discovery_summary_manifest.json").write_text(json.dumps(payload, indent=2, allow_nan=False))
    return payload


def html_section(output, payload=None, discovery_mode=None):
    output = Path(output)
    path = output / "qpm_discovery_summary_manifest.json"
    if payload is None:
        if not path.is_file():
            return ""
        payload = json.loads(path.read_text())
    summaries = [row for row in payload["summary"] if discovery_mode is None or row["discovery_mode"] == discovery_mode]
    cells = []
    for row in summaries:
        index = row.get("operation_index")
        operation = f"op {int(index)}" if index is not None else "—"
        if index is not None and row["baseline_id"] == "within_run":
            operation = f"Group starts op {int(index)}"
        start = row.get("group_start_operation_index")
        if index is not None and start is not None and start != index:
            operation += f" (group starts {int(start)})"
        coverage = f"{row.get('covered_count', 0)} covered / {row.get('positive_count', 0)} positive"
        if index is None:
            coverage += "; no earliest result: earlier-count not applicable"
            if row.get("uncovered_operations_without_index_count"):
                coverage += f"; uncovered with unknown index: {row['uncovered_operations_without_index_count']}"
        elif row.get("earlier_uncovered_count_is_lower_bound"):
            coverage += (f"; known-index earlier uncovered: at least {row.get('earlier_uncovered_count', 0)}"
                         f"; uncovered with unknown index: {row.get('uncovered_operations_without_index_count', 0)}")
        else:
            coverage += f"; earlier uncovered entries: {row.get('earlier_uncovered_count', 0)}"
        discovery_label = "Independent" if row["discovery_mode"] == "independent" else "Mapped affected-path"
        earliest = row.get("earliest_descriptive_result") or {}
        if earliest.get("operation_index") is not None:
            operation += f"; earliest measurable context op {int(earliest['operation_index'])} (not onset)"
        values = [discovery_label, MODE_NAMES[row["baseline_id"]], status_text(row),
                  operation, row.get("step") or "—", score_text(row), row.get("evidence_scope", "unresolved"),
                  coverage]
        cells.append("<tr>" + "".join("<td>" + html.escape(str(value)) + "</td>" for value in values) + "</tr>")
    heading = ("Discovery scans — same-run contrasts and background-qualified history" if discovery_mode is None else
               f"{'Independent' if discovery_mode == 'independent' else 'Mapped affected-path'} discovery — background-qualified history")
    encoded = base64.b64encode(Path(payload["figure_png"]).read_bytes()).decode("ascii") if discovery_mode is None else ""
    return f'''<section id="earliest-discovery{'-' + discovery_mode if discovery_mode else ''}"><h2>{heading}</h2>
<p><strong>Discovery is separate from matched-event alignment.</strong> Historical views first require resolved background-relative excess E &gt; 1. Calibrated significant abnormalities and exploratory abnormalities remain separate, with primary/partial component-mask winners retained. Within each mask, calibrated abnormalities rank by BY-adjusted q then E, and exploratory abnormalities by E. Unlike masks are not a global severity scale. Within-background operations are audit context, not shortlisted anomalies; sparse history or unstable spread is unresolved. Surviving or unmapped shared operations cannot replace missing affected-path evidence. Matched-event rows start with the earliest measurable same-run group and compare that same group across all three columns; this is not a claim of failure onset.</p>
<p class="guard">Any verified 1+ affected versus 1+ surviving pair receives descriptive distances; AUC/p/q still require their original replication guards. The largest distance is not necessarily the earliest event or the cause. Historical compatibility never suppresses a separately supported same-run contrast. Independent calibration and all-history descriptive D/E use different fits, explicitly reported. BY adjustment covers all eligible tests across both historical views before selection, not only displayed events. The pooled all-instrument view overlaps same-instrument history and retains raw amplitude under an uncalibrated sensor-comparability assumption. In downloadable tables, discovery_mode="matched" denotes the mapped affected-path scan, not matched-event row selection.</p>
<div class="table-scroll"><table class="data-table"><thead><tr>{''.join('<th>' + name + '</th>' for name in ['Discovery','View','Result','Selected operation / earliest context','Workflow step','Magnitude and calibration','Evidence scope','Coverage'])}</tr></thead><tbody>{''.join(cells)}</tbody></table></div>
{('<img src="data:image/png;base64,' + encoded + '" alt="Six strongest descriptive results with separate earliest covered context">') if encoded else ''}
<p class="files"><a href="qpm_discovery_summary.csv">Strongest results and earliest context</a><a href="qpm_discovery_timeline.json">Complete matched-group scan and selection audit</a><a href="qpm_discovery_overview.png">Overview PNG</a><a href="qpm_discovery_overview.pdf">Overview PDF</a></p></section>'''
