"""Outcome-first report for runs ineligible for barcode-selective QPM.

No legacy selective plot or initial-failure nomination is read. A low-
performance trigger may independently retain shared-operation historical
QPM and CSA diagnostic evidence; it does not restore barcode-path analysis.
"""
from __future__ import annotations

import base64
import html
import json
from pathlib import Path
from typing import Any

import matplotlib as mpl
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import pandas as pd

from qpm_baseline_comparison import html_section as baseline_html_section, plot_barcode_audit
from csa_low_performance_diagnostics import html_section as csa_low_performance_html
from qpm_run_metadata import run_metadata_html
from qpm_run_mode_policy import apply_run_mode_policy, barcode_qpm_policy
from qpm_background_reporting import html_section as background_html_section


VERSION = "qpm-run-mode-excluded-report-1.0.0"
PALETTE = {
    "ink": "#264653", "teal": "#2A9D8F", "gold": "#E9C46A",
    "orange": "#F4A261", "coral": "#E76F51", "blue": "#457B9D",
    "rna": "#8F5D8A", "gray": "#8A918B", "grid": "#D9DED9",
    "paper": "#FCFCF8",
}


def _screening_figure(lineage: pd.DataFrame) -> Figure:
    """Fresh recorded-outcome plot, not an existing QPM diagnostic figure."""
    width = 16 if len(lineage) > 24 else 12
    figure = Figure(figsize=(width, 5.4), layout="constrained", facecolor=PALETTE["paper"])
    FigureCanvasAgg(figure)
    axis = figure.subplots()
    plot_barcode_audit(axis, lineage, PALETTE)
    axis.set_title("Barcode outcome screening · QPM path analysis not performed",
                   loc="left", fontsize=12, fontweight="bold", color=PALETTE["ink"], pad=14)
    if axis.get_yscale() != "linear" or axis.get_ylim()[0] != 0:
        raise ValueError("Barcode screening must use a linear read axis starting at zero")
    return figure


def render_run_mode_excluded_report(
    output_dir: Path,
    observation_id: str,
    lineage: pd.DataFrame,
    conclusions: dict[str, Any],
    warnings: list[str],
    outcome_summary: pd.DataFrame,
    outcome_context: pd.DataFrame,
    *,
    detailed_measurements: bool = False,
) -> Path:
    """Render only screening and separately triggered low-performance review.

    The mode is checked again at the display boundary. Existing material
    nominations, same-run curves, matched-event figures and barcode-path
    fallback artifacts are intentionally ignored, even if present on disk.
    """
    # Local imports avoid a module cycle: the main plugin delegates here only
    # after it has been imported and after the execution policy is applied.
    from qpm_dropout_plugin import build_diagnostic_workflow, dataframe_for_html, diagnostic_workflow_html

    output_dir = Path(output_dir)
    metadata = dict(conclusions.get("run_metadata", {}))
    original_trigger = conclusions.get("qpm_trigger", {})
    recorded_mode = metadata.get("run_mode", original_trigger.get("barcode_qpm_applicability", {}).get("run_mode"))
    policy = barcode_qpm_policy(recorded_mode)
    if policy["enabled"]:
        raise ValueError("The run-mode-excluded renderer must not replace a sampleToReport report")
    trigger = apply_run_mode_policy(original_trigger, recorded_mode)
    metadata.setdefault("run_mode", policy["run_mode"] or "Not recorded")
    csa = conclusions.get("csa_low_performance_diagnostics", {})
    workflow = build_diagnostic_workflow(lineage, trigger, csa)
    low = workflow["low_performance"]["triggered"]
    output_dir.mkdir(parents=True, exist_ok=True)

    png = output_dir / "qpm_barcode_screening.png"
    pdf = output_dir / "qpm_barcode_screening.pdf"
    with mpl.rc_context({"pdf.fonttype": 42, "ps.fonttype": 42,
                         "font.family": "sans-serif", "font.size": 10,
                         "axes.edgecolor": PALETTE["ink"], "text.color": PALETTE["ink"]}):
        figure = _screening_figure(lineage)
        try:
            figure.savefig(png, dpi=180, bbox_inches="tight", pad_inches=.12)
            figure.savefig(pdf, dpi=300, bbox_inches="tight", pad_inches=.12)
        finally:
            figure.clear()
    encoded = base64.b64encode(png.read_bytes()).decode("ascii")
    esc = lambda value: html.escape(str(value), quote=True)
    heading = ("Barcode QPM investigation: not applicable — libraryToReport"
               if policy["status"] == "not_applicable_library_to_report" else
               "Barcode QPM investigation withheld — run mode unresolved")
    criterion = trigger.get("chip_lane_read_criterion", {})
    criterion_table = dataframe_for_html(pd.DataFrame([criterion]), [
        "chip_type", "evaluated_lane_count", "total_reads_value", "total_reads_threshold",
        "total_read_criterion_status", "low_performance_trigger"], 1)
    screen_table = dataframe_for_html(lineage, [
        "material_type", "planned_order", "read_count", "is_control", "is_planned",
        "grouping_label", "allocation_basis", "near_zero_candidate", "confirmed_dropout",
        "history_confirmation_status"], max(len(lineage), 1))
    low_part = ""
    display_warnings = list(warnings)
    if low:
        baseline = conclusions.get("baseline_comparison", {})
        baseline_policy = baseline.get("barcode_qpm_applicability", {}) if isinstance(baseline, dict) else {}
        compatible_baseline = (
            isinstance(baseline, dict)
            and baseline.get("within_run_analysis_applicable") is False
            and isinstance(baseline_policy, dict)
            and baseline_policy.get("status") == policy["status"]
        )
        if not compatible_baseline:
            # A pre-policy figure may contain within-run selective results.
            # Do not read that image merely because the low-read branch is on.
            historical = ("<p>Historical QPM display withheld: the saved baseline audit is stale or incompatible "
                          "with the current run-mode policy. A current, barcode-path-disabled audit is required. "
                          "No legacy selective waveform plot is substituted.</p>")
            display_warnings.append("Historical QPM display withheld: stale or incompatible run-mode baseline audit.")
        else:
            try:
                historical = baseline_html_section(output_dir, baseline)
            except (OSError, KeyError, ValueError, TypeError) as exc:
                historical = ("<p>Historical QPM evidence is unavailable or unresolved. "
                              "Missing history is not evidence of normal operation.</p>")
                display_warnings.append(f"Low-performance historical QPM display unresolved ({type(exc).__name__}).")
        low_part = f'''<section id="qpm-investigation" data-report-part="1">
<h2>Part 1 — Low-performance shared-path QPM investigation</h2>
<p class="guard">This section was activated by a separate low-performance check, not by barcode dropout or imbalance.
Historical anomalies describe shared or unassigned operations. They cannot establish which individual barcode failed,
a barcode-specific root cause, or an actual delivered-volume error. No barcode-selective or matched-event investigation is performed.</p>
{historical}
{background_html_section(conclusions.get('historical_background'))}</section>
{csa_low_performance_html(csa)}'''
    else:
        low_part = '''<section id="qpm-investigation"><h2>QPM analysis skipped for this run mode</h2>
<p>No separate low-performance investigation was triggered by the available checks. Barcode outcome flags are retained,
but they do not activate same-run comparisons, historical QPM scans, matched-event plots or volume-signature inference for this run mode.
Insufficient outcome peers or other missing evidence must not be interpreted as normal performance.</p></section>'''

    links = [("barcode_dropout_calls.csv", "Recorded barcode screening calls"),
             ("barcode_grouping_summary.json", "Grouping assumptions and policy"),
             ("run_metadata.json", "Run metadata and source provenance"),
             ("barcode_qpm_applicability.json", "Barcode QPM run-mode applicability"),
             ("diagnostic_workflow.json", "Decision and routing audit"),
             ("outcome_reference_summary.csv", "Outcome peer coverage"),
             ("plugin_run_log.json", "Execution provenance"),
             (png.name, "Barcode screening PNG"), (pdf.name, "Barcode screening PDF")]
    file_links = " · ".join(f'<a href="{esc(name)}">{esc(label)}</a>'
                            for name, label in links if (output_dir / name).is_file())
    warning_html = "".join(f"<li>{esc(value)}</li>" for value in display_warnings) or "<li>None recorded.</li>"
    outcome_table = dataframe_for_html(outcome_summary, [
        "outcome", "target_value", "reference_median", "reference_q05", "reference_q95",
        "reference_physical_runs", "reference_instruments", "match_level", "status"], 10)
    context_table = dataframe_for_html(outcome_context, ["field", "target_value", "status"], 40)
    report = f'''<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>CSA outcome screening — {esc(observation_id)}</title><style>
body{{font-family:Arial,sans-serif;background:#FCFCF8;color:#264653;margin:0;line-height:1.5}}
main{{max-width:1320px;margin:auto;padding:28px}} h2{{margin-top:30px;border-bottom:1px solid #D9DED9;padding-bottom:6px}}
.guard{{background:#FBF2D8;border-left:5px solid #E9C46A;padding:14px 18px}}
.hero{{background:#E8F3EF;border-left:5px solid #2A9D8F;padding:14px 18px}}
.muted{{color:#65716D}} img{{max-width:100%;height:auto;background:white}}
a{{color:#1A6F65}} table{{border-collapse:collapse;width:100%;display:block;overflow-x:auto;font-size:13px}}
th,td{{border-bottom:1px solid #D9DED9;padding:7px 10px;text-align:left}} th{{background:#E8F3EF}}
.run-info-grid{{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:14px}}
.run-info-grid dd{{margin:3px 0;font-weight:bold;overflow-wrap:anywhere}} dt{{color:#65716D;font-size:12px}}
.run-detail{{overflow-wrap:anywhere}} details{{margin:14px 0;padding:12px;background:white;border:1px solid #D9DED9}}
summary{{cursor:pointer;font-weight:bold}} @media(max-width:700px){{main{{padding:16px}}.run-info-grid{{grid-template-columns:1fr}}}}
</style></head><body><main><h1>CSA outcome screening and run-mode eligibility</h1>
<p class="muted">{esc(observation_id)} · recorded outcomes retained; barcode-selective QPM not performed</p>
{run_metadata_html(metadata)}
<section class="hero" id="barcode-qpm-applicability" data-status="{esc(policy['status'])}">
<h2>{esc(heading)}</h2><p>{esc(policy['reason'])}</p>
<p>These are outcome screening candidates, not confirmed unintended sample losses.
For imported libraries, verify which barcodes and allocation were intended in the library/pool.</p></section>
{diagnostic_workflow_html(workflow)}
<section id="read-criterion"><h2>Chip/lane read criterion</h2>{criterion_table}
<p>Minimum reads are evaluated over the recorded analyzed lane scope: GX5 12.5M per lane;
GX7/GX8 25M per lane; GX9 50M per lane. Unknown chip, scope or outcome is unresolved, not a pass.
Passing this read screen does not certify that every barcode or fluidic operation performed normally.</p></section>
<section id="barcode-outcome-screen"><h2>Barcode outcome screening — retained independently of QPM eligibility</h2>
<img src="data:image/png;base64,{encoded}" alt="Recorded DNA and RNA barcode reads on a linear zero-based axis; screening only">
<p>DNA and RNA are screened separately. Controls and explicitly unplanned samples are excluded from the plotted comparison.
Read counts, grouping labels and near-zero flags are not changed by this run-mode gate. Expected-allocation assumptions and
missing outcomes remain explicit; low-yield and high-representation candidates are not combined into a QPM affected group.</p>
<details><summary>Recorded barcode outcomes and grouping assumptions</summary>{screen_table}</details></section>
{low_part}
<details><summary>Outcome benchmark and matching metadata</summary>
<p>Outcome-peer matching is separate from waveform references. Missing compatible peers do not establish normal performance.</p>
{outcome_table}{context_table}</details>
<details><summary>Warnings and interpretation limits</summary><ul>{warning_html}</ul></details>
<h2>Audit files</h2><p>{file_links}</p>
<p class="guard">No instrument settings are changed. Missing evidence is not normality, and observational anomalies are not confirmed causes.</p>
</main></body></html>'''
    destination = output_dir / ("qpm_detailed_measurement_report.html" if detailed_measurements else "qpm_dropout_report.html")
    destination.write_text(report, encoding="utf-8")
    (output_dir / "qpm_run_mode_report_manifest.json").write_text(json.dumps(dict(
        version=VERSION, observation_id=observation_id, barcode_qpm_applicability=policy,
        barcode_screening_retained=True, barcode_axis_scale="linear", barcode_axis_starts_at_zero=True,
        low_performance_triggered=low, selective_qpm_displayed=False, matched_event_displayed=False,
        stale_selective_artifacts_read=False,
        outputs=dict(report=str(destination), screening_png=str(png), screening_pdf=str(pdf))), indent=2,
        allow_nan=False), encoding="utf-8")
    return destination
