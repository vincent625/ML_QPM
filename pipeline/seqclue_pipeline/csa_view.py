"""SeqClue numeric CSA report. No files, fitted studies or previous reports are read here."""
from __future__ import annotations

from html import escape
import math

from qpm_extra_panel import chart
from qpm_flow_trace import comparison as trace_comparison
from qpm_mechanisms import LABEL, RULES
from qpm_preparation_temperature import CHANNELS, FLANK, MAX_WIDTH, MIN_STEPS
from qpm_sequencing_flow import REASONS, _display, classify_flow
from .csa_priority import ordered_findings


_CSS = """<style>
.sc-bank{margin:18px 0;background:white;border:1px solid #c9ded8;border-top:4px solid #067767;
border-radius:12px;padding:clamp(13px,2vw,24px);color:#163c3b;font-variant-numeric:tabular-nums;
min-width:0;overflow-wrap:anywhere}
.sc-bank h2{margin:0 0 6px}.sc-bank h3{margin:16px 0 5px}.sc-bank p{margin:5px 0 9px}
.sc-bank .sc-note,.sc-bank small{font-size:13px;color:#436461;line-height:1.45}
.sc-bank small{display:block;margin:2px 0}.sc-bank .sc-stage{border-top:1px solid #ccdfda;margin:15px 0 0}
.sc-bank .sc-link{display:flex;gap:8px 16px;flex-wrap:wrap;justify-content:flex-start;margin:10px 0}
.sc-bank .sc-link a{font-size:14px}
.sc-bank .sc-warn{color:#9c3d14}
.sc-bank .sc-plot svg{width:100%;max-width:245px;height:auto;display:block}
.sc-bank .sc-combo{padding:10px 14px;border-left:3px solid #077366;background:#eff7f4;margin:10px 0}
.sc-bank .sc-scroll{overflow:auto;max-width:100%}
.sc-bank table{font:14px/1.4 system-ui,sans-serif;width:100%;min-width:820px;border-collapse:collapse;
font-variant-numeric:tabular-nums}
.sc-bank table .sc-plot{min-width:140px;width:19%}
.sc-bank th,.sc-bank td{padding:7px 9px 7px 1px;vertical-align:middle;text-align:left;
border-bottom:1px solid #dce8e3;overflow-wrap:normal}
.sc-bank th{color:#395954}.sc-bank tbody th{width:26%;color:#173c3a;font-weight:650}
.sc-bank tr[data-signal="supports"]{background:#fff6ef}
.sc-bank tr:target,.sc-bank section:target{outline:2px solid #359484;outline-offset:-2px}
.sc-bank .sc-caution{color:#73510c}.sc-bank .sc-oppose{color:#644b88}
.sc-bank .sc-good{color:#006759}.sc-bank .sc-muted{color:#4e6565}
</style>"""

_BRIEF_CSS = """<style>
.sc-bank .sc-flag,.sc-bank .sc-heading{display:grid;align-items:center;
grid-template-columns:82px minmax(0,1.35fr) minmax(0,1.05fr) minmax(0,1fr);gap:6px 16px;
font-size:14px;border-bottom:1px solid #d7e4e0;padding:10px 0}
.sc-bank .sc-heading{font-size:13px;color:#436461;font-weight:650;margin-top:5px}
.sc-bank .sc-flag a{text-decoration:none;font-weight:650}
.sc-bank .sc-flag a:hover{text-decoration:underline}
.sc-bank .sc-flag strong{color:#883915}
.sc-bank .sc-badge{font:600 13px/1.4 system-ui;text-align:center;padding:4px;
color:#40585b;background:#eef2f1;border-radius:5px}
.sc-bank [data-level="High"] .sc-badge{color:#942f18;background:#ffebe4}
.sc-bank [data-level="Medium"] .sc-badge{color:#845114;background:#fff2d8}
.sc-bank [data-level="Mild"] .sc-badge{color:#546123;background:#f0f3dc}
.sc-bank .sc-why{margin-top:12px;color:#436461;font-size:13px}
.sc-bank .sc-why summary{cursor:pointer;font-weight:600}
@media(max-width:740px){.sc-bank .sc-heading{display:none}
.sc-bank .sc-flag{grid-template-columns:76px minmax(0,1fr);gap:5px 10px;padding:12px 0}
.sc-bank .sc-flag .sc-value,.sc-bank .sc-flag .sc-plot{grid-column:2}
.sc-bank .sc-flag .sc-plot svg{max-width:220px}}
</style>"""

_PCT = {"loading", "ref_lib", "ref_dimer"}
_DIRECTION = {"supports": "supports", "agrees with grouped-model sign": "supports",
              "opposes": "opposite", "opposes grouped-model sign": "opposite"}
_EXTENT = {"standard": "Standard", "limited": "Limited", "exploratory": "Exploratory",
           "single": "Single reference", "unavailable": "Unavailable"}
_TONE = {"supports": "warn", "opposite": "oppose", "within": "good", "context": "caution"}
_INK = {"supports": "#b44319", "opposite": "#65458b", "within": "#067466", "context": "#856118"}
_FLOW = {"high": "High", "medium": "Medium", "low": "Mild", "no_flag": "No low-flow flag"}
_PANEL = ("target", "q05", "q25", "median", "q75", "q95", "peer_runs", "peer_instruments",
          "reference_mode", "strength", "status", "flag", "direction_for_lower_reads")


def _fmt(n, suffix=""):
    if n is None or not math.isfinite(n):
        return "—"
    if abs(n) >= 1_000_000:
        return f"{n/1e6:,.5g}M{suffix}"
    return f"{n:,.6g}{suffix}"


def _summary(row):
    """Only publish a directional interpretation for a coherent, sufficiently supported comparison."""
    r = {k: row.get(k) for k in _PANEL}
    r["state"] = "unresolved"
    if r["status"] != "compared":
        return r
    quantiles = [r[k] for k in ("q05", "q25", "median", "q75", "q95")]
    x, n = r["target"], r["peer_runs"]
    if (not n or n < 8 or r["strength"] not in {"limited", "standard"}
            or not all(v is not None and math.isfinite(v) for v in [x, *quantiles])
            or quantiles != sorted(quantiles)):
        raise ValueError("Unverified CSA comparison")
    if r["flag"] == "within range":
        r["state"] = "within"
    elif (r["flag"] == "below range" and x < r["q05"]) or (r["flag"] == "above range" and x > r["q95"]):
        r["state"] = _DIRECTION.get(r["direction_for_lower_reads"], "context")
    else:
        raise ValueError("Inconsistent CSA comparison direction")
    return r


def _plot(r, state):
    if (r["peer_runs"] or 0) < 2 or any(r.get(k) is None for k in ("target","q05","q25","median","q75","q95")):
        return ""
    return chart(r, _INK.get(state, "#647474"))


def _range(r, suffix=""):
    return (f'{_fmt(r["q05"], suffix)}–{_fmt(r["q95"], suffix)}'
            if (r["peer_runs"] or 0) >= 2 and r["q05"] is not None else "—")


def _verdict(r, state):
    if state == "unresolved":
        if r["target"] is not None and 0 < (r["peer_runs"] or 0) < 8:
            return "Descriptive only"
        reason = r.get("status") or "Not assessed"
        return escape(reason[:1].upper() + reason[1:])
    direction = {"supports":"Supports low reads", "opposite":"Opposes low reads",
                 "context":"Context only", "within":""}[state]
    return r["flag"].capitalize() + (f"<small>{direction}</small>" if direction else "")


def _table(entries, *, low_reads):
    """One shared column layout for ranked, extended and descriptive process metrics."""
    rows = []
    for key, name, unit, row in entries:
        state = row["state"]
        if not low_reads and state in ("supports", "opposite"):
            state = "context"
        n, count = row["peer_runs"] or 0, row["peer_instruments"] or 0
        suffix = "%" if key in _PCT else ""
        tone = _TONE.get(state, "muted")
        rows.append(f'<tr id="sc-{key}" data-signal="{state}">'
                    f'<th scope="row">{escape(name)}<small>{escape(unit)}</small></th>'
                    f'<td><b>{_fmt(row["target"], suffix)}</b></td>'
                    f'<td class="sc-plot">{_plot(row,state)}</td>'
                    f'<td>{_fmt(row["median"],suffix)}<small>{_range(row,suffix)}</small></td>'
                    f'<td>{n} / {count}<small>{_EXTENT.get(row["strength"],"Unavailable")}</small></td>'
                    f'<td class="sc-{tone}">{_verdict(row,state)}</td></tr>')
    if not rows:
        return '<p class="sc-note">No measurements available.</p>'
    return ('<div class="sc-scroll"><table><thead><tr><th>Metric</th><th>Target</th>'
            '<th>Target ◆ vs. peers</th><th>Median<br>5th–95th</th>'
            '<th>Runs / instruments</th><th>Comparison</th></tr></thead><tbody>'
            + "".join(rows) + '</tbody></table></div>')


def _flag(item):
    row = item.row
    name, note = item.name, item.note
    if item.key.startswith("ml-"):
        rank, name = name.split(" ", 1)
        note += " · ML " + rank
    suffix = "%" if item.key in _PCT else ""
    value, reference, visual = item.value, item.reference, ""
    if row and row["target"] is not None:
        n = row["peer_runs"] or 0
        value = (_display(row["target"]) if item.key == "flow_per_lane"
                 else _fmt(row["target"], suffix))
        if row["status"] == "compared":
            value += " · " + row["flag"]
        if n >= 2:
            reference = f'{_range(row,suffix)} · {n} prior runs' + (" · descriptive" if n < 8 else "")
            visual = _plot(row, "supports" if n >= 8 else "unresolved")
        elif n == 1:
            reference = f'{_fmt(row["median"],suffix)} · 1 prior run'
        else:
            reference = "No compatible prior runs"
    if not visual:
        visual = '<small>' + ("Within-run check" if not row and item.key not in
                              {"flow_per_lane", "vacuum_per_lane"} else "Peer range unavailable") + '</small>'
    return (f'<div class="sc-flag" data-level="{item.level}" data-finding="{escape(item.key)}">'
            f'<span class="sc-badge" aria-label="{item.level} severity">{item.level}</span>'
            f'<div><a href="detail.html#{item.link}">{escape(name)}&nbsp;→</a>'
            f'<small>{escape(note)}</small></div>'
            f'<div class="sc-value"><strong>{escape(value)}</strong>'
            f'<small>{escape(reference)}</small></div><div class="sc-plot">{visual}</div></div>')


def _patterns(extended, flow):
    """Conjunctions are unchanged from the earlier evidence rules; the reference pool is new."""
    review = {
        "flow_response":"Compare flow and spatial C response. They do not distinguish pump, sensor and consumable issues.",
        "loading":"Check the evaluated lane scope. Masking or signal loss can also change counts.",
        "signal":"Compare background variability with the spatial C signal. Neither establishes a reagent defect.",
        "readout":"Drift is signed; a higher value may be less negative.",
        "composition":"Review the reference composition alongside the control records. Dimer percentage is context only.",
        "morphology":"Compare image contrast with the first G signal. Image contrast is not signal amplitude.",
    }
    supported = {k for k, r in extended.items() if r["state"] == "supports"}
    known = {k for k, r in extended.items() if r["state"] != "unresolved"}
    if (flow.get("normalized_mean") or 0) > 0:
        known.add("flow")
        if flow["severity"] in {"high", "medium"}:
            supported.add("flow")
    assessed, hits = [], []
    for k, (core, more, title, _) in RULES.items():
        if set(core) <= known:
            assessed.append(k)
        if set(core) <= supported:
            hits.append(dict(id=k, title=title, core=list(core), review=review[k],
                             concordant=[key for key in more if key in supported]))
    return assessed, hits


def _flow_detail(flow, trace, comparison):
    """Flow is a fixed per-active-lane screen. The matched peer curve is run-wide."""
    severity = flow["severity"]
    text = REASONS.get(flow["status"], "Not assessed.")
    if severity != "unresolved":
        active = flow["active_lanes"]
        label = _FLOW[severity] + (" severity" if severity != "no_flag" else "")
        lane_label = "active lane" if active == 1 else "active lanes"
        text = (f'<b>{label}</b> · {_display(flow["mean"],active)} ÷ {active} {lane_label} = '
                f'<b>{_display(flow["normalized_mean"])} per active lane</b>.')
        if (flow["normalized_mean"] or 0) <= 0:
            text += " Nonpositive recording; verify the data before interpreting."
        if flow.get("analyzed_lanes") and flow["analyzed_lanes"] < active:
            text += " Analyzed lanes are a subset of active lanes."
    curve, audit = "", {"status":"not requested"}
    if severity in ("high","medium","low"):
        ctx = trace.get("ctx") or {}
        source = trace.get("source") or "flowRate/flowRate.csv"
        # The bank has already restricted donors to the target chip, assay and strictly prior good runs.
        # The trace helper further matches the exact lane set, flow plan and resequencing mode.
        safe = dict(ctx, lanes=escape(str(ctx.get("lanes") or "")), chip=escape(str(ctx.get("chip") or "")))
        curve, audit = trace_comparison(safe, trace.get("values"), trace.get("donors") or [],
                                        trace.get("reason"), escape(source))
    return ('<section id="csa-flow-rate" class="sc-stage"><h3>Recorded flow per active lane</h3>'
            f'<p>{text}</p><p class="sc-note">ValkyrieWorkflow · flow_rate.mean ÷ true_active. '
            'High severity below 25, medium 25–&lt;35, mild 35–&lt;45. The peer range below does not change '
            'this fixed screen. Only high and medium flags enter combined patterns.</p>'
            + comparison + curve + '</section>'), audit


def _vacuum(vac):
    rows = []
    for lane in vac.get("lanes", []):
        rec = vac["lane_records"].get(lane)
        if not rec:
            rows.append(f'Lane {escape(lane)}: counts unavailable')
        else:
            phase = ", ".join(rec["stages"])
            rows.append(f'Lane {escape(lane)}: {rec["count"]} flagged · {rec["leaks"]} suspected leaks · '
                        f'{rec["clogs"]} suspected clogs' + (" · " + escape(phase) if phase else ""))
    integrity = ("Zero-pressure pattern: " + _fmt(vac["zero_events"]) + " of " + _fmt(vac["events"]) +
                 " matched events" if vac["integrity"] != "unavailable" else "Log check unavailable")
    return (f'<p><b>ValkyrieWorkflow:</b> {"<br>".join(rows) or "Lane counts unavailable"}</p>'
            f'<p><b>vacuum_log.csv:</b> {integrity}.</p><p class="sc-note">A positive process count '
            'or a zero mean with 100% pump duty and a negative time code triggers review. The two checks may overlap. '
            'Neither confirms a leak or clog.</p>')


def _temperature(prep):
    if prep["state"] == "not_applicable":
        return '<p>Not applicable · library-to-report workflow.</p>'
    script, temp = prep.get("script",{}), prep.get("temperature",{})
    quality = (f'{prep["excluded"]} of {prep["operations"]} operations excluded for Er72 · '
               f'{prep["unresolved"]} unresolved' if prep.get("operations") else "QPM coverage unavailable")
    notes = [quality, f'{script["error_events"]} script errors' if script else "Script log unavailable"]
    details = []
    for sensor in CHANNELS:
        channel = temp.get("channels",{}).get(sensor)
        if not channel:
            continue
        largest = channel.get("largest")
        alert = ("No brief excursion" if channel["state"] == "no_flag" else "Insufficient coverage")
        if largest:
            alert = (f'<b class="sc-warn">{channel["events"]} flagged</b> · largest: '
                     f'{_fmt(largest["value"])} vs. {_fmt(largest["local_median"])} locally, '
                     f'+{largest["elapsed_s"]:,} s from start')
        values = " / ".join(_fmt(channel[k]) for k in ("minimum","median","maximum"))
        details.append(f'<tr><th scope="row">{sensor}</th><td>{values}</td>'
                       f'<td>{channel["valid"]} / {channel["zeros"]} / {channel["invalid"]}</td>'
                       f'<td>{channel["tested"]}</td><td>{alert}</td></tr>')
    body = ('<p>' + ' · '.join(notes) + '</p><p class="sc-note">ScriptStatus.csv · An error or Er72 exclusion '
            'is a review flag, not a measured failed transfer. Excluded traces do not enter QPM scoring.</p>')
    if not details:
        return body + '<p>Preparation temperatures unavailable.</p>'
    return (body + f'<h4>Temperature log · libPrep_log.csv</h4><p>{temp["assessed"]}/{len(CHANNELS)} channels '
            f'assessed · {temp["samples"]:,} records' + ('' if temp.get("full_window") else ' · incomplete window') +
            '</p><div class="sc-scroll"><table><thead><tr><th>Channel</th><th>Min / median / max</th>'
            '<th>Valid / zero / invalid</th><th>Windows</th><th>Brief changes</th></tr></thead><tbody>'
            + ''.join(details) + '</tbody></table></div><p class="sc-note">Recorded units. '
            f'This within-run screen looks for 1–{MAX_WIDTH} readings ≥{MIN_STEPS} increments from the local median '
            f'with {FLANK} stable readings on each side. A recording gap or stage change breaks the comparison. '
            'It does not establish a thermal fault. Between-run channel medians below are descriptive only.</p>')


def _brief(ranked, extended, process, flow, checks, patterns, low_reads):
    compared = [sum(r["state"] != "unresolved" for *_, r in rows) for rows in (ranked, extended)]
    findings = ordered_findings(ranked, extended, process, flow, checks, low_reads)
    if not low_reads and not findings:
        return ""
    body = [_CSS, _BRIEF_CSS, '<section class="sc-bank" id="csa-diagnostic-evidence">'
            '<h2>CSA Diagnostic Evidence</h2>']
    if findings:
        body.append('<small>Most severe first · ◆ This run · Box: middle 50% · Whiskers: 5th–95th percentiles. '
                    'Each row has its own scale.</small>'
                    '<div class="sc-heading"><span>Severity</span><span>Finding</span>'
                    '<span>This run / reference</span><span>Comparison</span></div>')
        body.extend(_flag(f) for f in findings)
        body.append('<details class="sc-why"><summary>How severity is ranked</summary>'
                    '<p>These are review priorities, not estimates of cause or statistical significance. '
                    'For metrics supporting low reads, divide the distance beyond the nearest peer limit by '
                    'the full 5th–95th percentile width. High: ≥1 width beyond; medium: ¼ to &lt;1; mild: '
                    '&lt;¼. Larger deviations come first within each level. A flat interval has no score. '
                    'Fewer than eight comparable runs cannot trigger a peer flag.</p>'
                    '<p>Flow uses its existing per-lane limits: high below 25, medium below 35, mild below 45. '
                    'Verify nonpositive readings, all-zero vacuum patterns and preparation script errors first. '
                    'Vacuum events are medium unless the peer excess is high. Partial zero patterns and brief '
                    'temperature changes are medium. Review means an unscaled metric or trace exclusion. '
                    'ML numbers refer to overall model importance, not this order.</p></details>')
        if patterns:
            body.append('<p><a href="detail.html#csa-comparison-audit">Review combined patterns →</a></p>')
    else:
        complete = compared == [10,10] and flow["status"] == "ok" and all(
            checks[k]["state"] in {"clear","not_applicable"} for k in ("vacuum","preparation"))
        body.append('<p>No supporting CSA flags in the available checks.' +
                    ('' if complete else ' Coverage was incomplete.') + '</p>')
    note = (f'{compared[0]}/10 ML metrics and {compared[1]}/10 additional metrics assessed. '
            if low_reads else "Process checks only. ")
    return ''.join(body) + '<small>' + note + 'Flags guide review; they do not establish a cause.</small></section>'


def _details(ranked, extended, process, checks, patterns, flow, trace, low_reads, pool):
    def process_table(keys):
        entries = [process[k] for k in keys if k in process]
        return _table(entries, low_reads=False) if entries else ""

    flow_html, trace_audit = _flow_detail(flow, trace, process_table(["flow_per_lane"]))
    pieces = [_CSS, '<section class="sc-bank" id="csa-diagnostics"><h2>CSA diagnostic evidence</h2>',
              f'<p><b>Reference pool for this case: {pool["eligible_runs"]:,} earlier qualified physical '
              f'runs across {pool["eligible_instruments"]:,} instruments.</b> Same chip type and assay type. '
              'Each row counts only runs with compatible measurements, once per physical run.</p>',
              '<nav class="sc-link"><a href="#metrics">Top 10 metrics</a>'
              '<a href="#csa-comparison-audit">Diagnostic comparisons</a>'
              '<a href="#csa-flow-rate">Flow per active lane</a><a href="#vacuum-integrity">Vacuum</a>'
              '<a href="#library-preparation">Library preparation</a></nav>',
              '<p class="sc-note">◆ Target · box: middle 50% · bar: median · whiskers: 5th–95th percentiles. '
              'Each row has its own scale. Ranges describe the observed references, not statistical significance. '
              'Standard: ≥20 runs · limited: 8–19 · exploratory: 2–7 · single: 1. Below eight, no peer flag is assigned. '
              'A missing comparison is not a pass.</p>']
    if not low_reads:
        pieces.append('<p class="sc-combo">No low-read trigger. Total-read metrics are context only; '
                      'they do not explain barcode imbalance or short reads.</p>')
    pieces.extend(['<section class="sc-stage" id="metrics"><h3>Top 10 plugin metrics for total reads</h3>',
                   '<p class="sc-note">Rank reflects the increase in held-out Elastic Net error after shuffling '
                   'one metric, not the number of reads lost here. Image statistics require compatible compositions '
                   'and describe rendered appearance, not signal amplitude. Geometry proxies do not establish chip damage.</p>',
                   _table(ranked, low_reads=low_reads), '</section>',
                   '<section class="sc-stage" id="csa-comparison-audit"><h3>Diagnostic comparisons</h3>',
                   _table(extended, low_reads=low_reads),
                   '<p class="sc-note">RawTrace contrast is the spread of center-minus-edge image contrasts. '
                   'NucStep middle is the first available G signal across blocks; Int75 uses numerical C responses. '
                   'Signed drift may be less negative at higher values. ReferenceCheck dimer is context only.</p>'])
    if patterns:
        pieces.append('<h4>Combined patterns · both required signals present</h4>')
        for item in patterns:
            required = " + ".join(LABEL[k] for k in item["core"])
            pieces.append(f'<div class="sc-combo"><b>{escape(item["title"])}</b>'
                          f'<small>{escape(required)}</small>{escape(item["review"])}</div>')
        pieces.append('<p class="sc-note">Patterns can overlap. These are related measurements, not independent tests.</p>')
    prep = checks["preparation"]
    pieces.extend(['</section>', flow_html,
                   '<section id="vacuum-integrity" class="sc-stage"><h3>Vacuum</h3>',
                   _vacuum(checks["vacuum"]), process_table(["vacuum_per_lane"]), '</section>',
                   '<section id="library-preparation" class="sc-stage"><h3>Library preparation</h3>',
                   _temperature(prep)])
    if prep.get("temperature", {}).get("channels"):
        pieces.append(process_table(CHANNELS))
    pieces.append('</section></section>')
    return "".join(pieces), trace_audit


def render(bundle, *, low_reads):
    """Return two self-contained fragments and their common numerical audit."""
    rows = (bundle.get("metrics") or {}).get("rows", [])
    ranked, extended, process = [], [], {}
    for row in sorted(rows, key=lambda r:r["rank"]):
        unit = row["unit"]
        if row.get("importance_reads") is not None:
            unit += f' · ΔMAE {row["importance_reads"]/1e6:.3g}M'
        ranked.append((f'ml-{int(row["rank"])}', f'#{row["rank"]} {row["plugin"]} · {row["label"]}',
                       unit, _summary(row)))
    for key, row in bundle["comparisons"].items():
        extended.append((key, LABEL[key], row.get("unit",""), _summary(row)))
    for key, row in bundle["process_comparisons"].items():
        process[key] = (key, row["label"], row["unit"], _summary(row))
    checks = bundle["process_checks"]
    measured = bundle["sequencing_flow"]
    flow = classify_flow(measured.get("mean"), measured.get("active_lanes"),
                         measured.get("analyzed_lanes"), status=measured["status"])
    signals = {k:r for k,_,_,r in extended}
    assessed, patterns = _patterns(signals, flow) if low_reads else ([], [])
    short = _brief(ranked, extended, process, flow, checks, patterns, low_reads)
    pool = {k: bundle["provenance"][k] for k in ("eligible_runs","eligible_instruments","match_fields")}
    detail, trace = _details(ranked, extended, process, checks, patterns, flow,
                             bundle.get("flow_trace") or {}, low_reads, pool)
    audit = dict(status="checked", low_reads=low_reads, attribution="unresolved", reference_pool=pool,
                 metrics=signals, compared=sum(r["state"] != "unresolved" for r in signals.values()),
                 evaluated=assessed, leads=[r["id"] for r in patterns], hypotheses=patterns,
                 process_checks=checks, process_comparisons={k:r for k,_,_,r in process.values()},
                 flow_trace=trace, history_status="qualified reference distributions only",
                 ranked_coverage=dict(applicable=bool(low_reads), total=10,
                                      compared=sum(r["state"] != "unresolved" for *_,r in ranked),
                                      supports=sum(r["state"] == "supports" for *_,r in ranked) if low_reads else 0))
    return short, detail, audit
