"""One offline CSA interpretation for compact live and verified replay reports.

No feature extraction, thresholding, model selection or new scoring occurs here.
The markup fragments supplied by the two publishers are trusted, internally
generated report elements, never free text or HTML from a CSA.
"""
from collections import defaultdict
from html import escape
import re

import qpm_mechanisms as mech
import qpm_preparation_temperature as thermal
from qpm_extra_panel import METHODS as SIGNAL_METHODS

VERSION = "csa-evidence-v10"
CATEGORIES = {
    "fluidics": ("Sequencing fluidics", ("flow",)),
    "nucleotide": ("Nucleotide response", ("int75", "middle_g")),
    "signal": ("Signal quality", ("contrast", "nikf")),
    "loading": ("Bead loading", ("loading", "beads", "edge_center")),
    "composition": ("Reference composition", ("ref_lib", "ref_dimer")),
    "sensor": ("Chip & sensor", ("drift",)),
}
BY_FAMILY = {
    "flowrate":"fluidics", "bubbleplots":"fluidics", "valkyrieworkflow":"fluidics",
    "nucstepspatialv2":"nucleotide", "nucstep":"nucleotide", "nucsteprendered":"nucleotide",
    "rawtrace":"signal", "nikfsignalhistograms":"signal", "signalhistograms":"signal",
    "trueloading":"loading", "lanediagnostics":"loading", "edgeeffects":"loading",
    "referencecheck":"composition", "pixeldriftv2":"sensor", "chipdiagnostics":"sensor", "autocal":"sensor",
}
SHORT = {
    "int75":"C Int75", "middle_g":"First G", "contrast":"RawTrace contrast SD",
    "nikf":"NIKF variability", "beads":"Beads", "edge_center":"Center beads",
    "loading":"Lane loading", "ref_lib":"Library", "ref_dimer":"Dimer", "drift":"Signed drift",
}
PERCENT = {"loading", "ref_lib", "ref_dimer"}
TAG = {"supports":"Outside range", "opposite":"Opposite direction", "context":"Context only",
       "within":"Within range", "unresolved":"Unavailable", "mild":"Mild flag"}
FLOW = {"high":"Very low flow", "medium":"Low flow", "low":"Mild flag", "no_flag":"Not flagged"}
ORDER = {
    "flow_response":("fluidics","nucleotide"), "loading":("loading",),
    "signal":("signal","nucleotide"), "readout":("sensor","signal"),
    "composition":("composition","signal"), "morphology":("signal","nucleotide"),
}


def _parts(source):
    """Move the original three plotted cards, maps and log without changing any values."""
    if not source:
        return {}, "", "", ""
    body = source.partition('<div class="csig-grid">')[2]
    grid, sep, vacuum = body.partition('<div id="vacuum-integrity"')
    cards = {}
    for item in grid.split('<div class="csig-metric" data-csa-metric="')[1:]:
        name, _, rest = item.partition('">')
        # Each card is followed by another card or the grid's closing tag.
        if name in cards or name not in {"int75","contrast","middle_g"}:
            raise ValueError("Unexpected read-yield card")
        if '</div></div></div>' in rest:
            rest = rest.partition('</div></div></div>')[0] + '</div></div>'
        cards[name] = f'<div class="csig-metric" data-csa-metric="{name}">'+rest
    if not sep or len(cards) != 3 or '<details><summary>How the comparisons work' not in vacuum:
        raise ValueError("Unknown read-yield panel layout")
    vacuum = sep + vacuum.split('<details><summary>How the comparisons work',1)[0]
    maps = ""
    if '<details class="csig-maps">' in grid:
        maps = grid.partition('<details class="csig-maps">')[2].partition('</summary>')[2].partition('</details>')[0]
        if maps.count("<img ") != 2:
            raise ValueError("Incomplete pair of spatial images")
    elif "No verified pair of spatial images" in grid:
        maps = '<p class="cx-note">No verified pair of spatial images for this lane selection.</p>'
    return cards, maps, vacuum, "csig-warn" in vacuum


def _flow(panel):
    if not panel:
        return '<p class="cx-note">Sequencing flow unavailable.</p>'
    if not panel.startswith('<section id="csa-flow-rate"') or not panel.endswith("</section>"):
        raise ValueError("Unknown flow panel layout")
    # Preserve IDs and the entire trace, including its actual peer count, units and thresholds.
    panel = panel.replace("CSA diagnostic metrics · Sequencing flow rate","Recorded flow per active lane",1)
    return (panel.replace('<h2 id="csa-flow-title"', '<h3 id="csa-flow-title"',1)
            .replace("Recorded flow per active lane</h2>","Recorded flow per active lane</h3>",1)
            .replace('<h3 id="flow-trace-heading"', '<h4 id="flow-trace-heading"',1)
            .replace("Sequencing flow trace</h3>","Sequencing flow trace</h4>",1))


def _short(k, v):
    if mech.number(v) is None:
        return "—"
    if k in ("beads","edge_center") and abs(v) >= 1_000_000:
        return f"{v/1e6:.3g}M"
    return mech.fmt(v)+("%" if k in PERCENT else "")


def _metric_card(k, row, low):
    value = _short(k,row.get("target"))
    label = escape(mech.LABEL[k])
    if row["state"] == "unresolved":
        note = escape(row.get("status") or "No comparison")
        n = row.get("peer_runs") or 0
        return (f'<div class="cx-metric"><strong>{label}</strong><div class="cx-num">{value}</div>'
                f'<p class="cx-note">{note.capitalize()}' + (f" · {int(n)} prior runs" if n else "") + '</p></div>')
    mode = row["reference_mode"].replace("same instrument, all lanes","same instrument, any lane position")
    if mode == "other instruments":
        mode = f'{int(row["peer_instruments"])} other instruments'
    role = TAG[row["state"]] if low else row["flag"].capitalize()
    if low and row["state"] == "supports":
        role = row["flag"].capitalize() + " · low-read direction"
    lo, hi, med = (_short(k,row[f]) for f in ("q05","q95","median"))
    return (f'<div class="cx-metric"><strong>{label}</strong><div class="cx-num">{value}</div>'
            f'<span>{escape(role)}</span>{mech._plot(row)}'
            f'<p>Median {med} · 5th–95th: {lo}–{hi}</p>'
            f'<p class="cx-note">{int(row["peer_runs"])} prior runs · {escape(mode)}</p></div>')


def _flagged_keys(key, a):
    # The total-read direction is not an explanation of a barcode or length flag.
    if key != "fluidics" and not a["low_reads"]:
        return []
    return [k for k in CATEGORIES[key][1] if a["metrics"][k]["state"] in ("supports","mild")]


def _summary(key, metrics, hits, ranked):
    if key == "fluidics" and hits:
        row = metrics["flow"]
        return ("watch" if row["state"]=="mild" else "hit",
                FLOW[row["flag"]],[f'{mech.fmt(row["target"])} per active lane'])
    flags = [f'{SHORT[k]} {_short(k,metrics[k]["target"])} vs. {_short(k,metrics[k]["median"])}'
             for k in hits]
    if ranked:
        # A model flag must not appear to describe e.g. an unrelated flow-rate reading.
        flags = [r["label"] for r in ranked] + flags
    review = key=="sensor"
    return ("watch" if review else "hit","Review" if review else "Outside range",flags)


def _primary(a):
    if not a["low_reads"] or not a["hypotheses"]:
        return ""
    lead = a["hypotheses"][0]
    return (f'<div class="cx-lead"><span class="cx-kicker">Combined pattern</span>'
            f'<h3>{escape(lead["title"])}</h3><p>{escape(lead["review"])}</p>'
            f'{mech._history(lead.get("recurrence"))}</div>')


def _body(key, a, hits, ranked, cards, maps, flow, detail):
    sections = []
    if ranked:
        sections.append('<div class="cx-grid">'+"".join(r["html"] for r in ranked)+'</div>')
        if hits:
            sections.append('<p class="cx-model">Related flags · not part of this ranking</p>')
    if hits and key == "fluidics":
        label = "View flow measurement and trace" if 'id="flow-trace"' in flow else "View flow measurement"
        sections.append(f'<a href="{detail}#csa-flow-rate">{label} →</a>')
    elif hits:
        tiles = [cards[k] if k in cards else _metric_card(k, a["metrics"][k], True) for k in hits]
        sections.append('<div class="cx-grid">'+"".join(tiles)+'</div>')
        if "int75" in hits and "<img " in maps:
            sections.append(f'<a href="{detail}#spatial-images">Compare original C spatial images →</a>')
        if key=="sensor":
            sections.append('<p class="cx-note">Drift is signed. A higher value can be less negative.</p>')
    return ''.join(sections)


def _ranked_groups(ranked):
    """First occurrence after sorting is the best supporting model rank for each row."""
    groups = defaultdict(list)
    seen = set()
    for card in sorted(ranked,key=lambda r:r["rank"]):
        rank = card["rank"]
        if type(rank) is not int or not 1 <= rank <= 10 or rank in seen:
            raise ValueError("Invalid or duplicate CSA model rank")
        seen.add(rank)
        family = re.sub("[^a-z0-9]","",card["family"].lower())
        groups[BY_FAMILY.get(family,"other")].append(card)
    return dict(groups)


def _empty_state(a):
    # A blank scan is different from one that assessed all applicable checks.
    checks = a.get("process_checks",{})
    covered = a["metrics"]["flow"]["state"] != "unresolved" and all(
        checks.get(k,{}).get("state") in ("clear","not_applicable") for k in ("vacuum","preparation"))
    if a["low_reads"]:
        covered = covered and a["compared"]==10 and a.get("ranked_coverage",{}).get("compared")==10
    text = ("No CSA flags in the checks performed." if covered else
            "No qualifying CSA findings. Coverage was incomplete.")
    return f'<p class="cx-plain">{text}</p>'


def render(a, *, ranked, flow_html, signals_html, detail_href):
    cards, maps, vacuum, warn = _parts(signals_html)
    detail = escape(detail_href,quote=True)
    coverage = a.get("ranked_coverage",{})
    groups = _ranked_groups(ranked) if a["low_reads"] else {}
    rows, ml_rows = [], []
    lead = a["hypotheses"][0]["id"] if a["hypotheses"] else ""
    order = dict.fromkeys((*groups, *ORDER.get(lead,()), *CATEGORIES))
    for key in order:
        matches = groups.get(key,[])
        hits = _flagged_keys(key,a) if key in CATEGORIES else []
        if not (hits or matches):
            continue
        name = CATEGORIES[key][0] if key in CATEGORIES else "Other plugin signals"
        state, status, reasons = _summary(key,a["metrics"],hits,matches)
        body = _body(key,a,hits,matches,cards,maps,flow_html,detail)
        dest = ml_rows if matches else rows
        dest.append(_row(key,name,state,status,reasons,body,ranked=matches))

    coverage_notes = []
    if a["low_reads"]:
        coverage_notes.append(f'{a["compared"]}/10 diagnostic metrics compared')
        if coverage.get("applicable"):
            coverage_notes.append(f'{int(coverage["compared"])}/10 ML metrics compared')
    header = '<div class="cx-top" id="csa"><h2>CSA Diagnostic Evidence</h2></div>'
    grid = ""
    if ml_rows:
        grid = ('<div class="cx-top cx-ml"><strong>ML-ranked findings · total reads</strong></div>'
                '<div class="cx-hint">Ordered by the highest-ranked metric outside its peer range in the low-read direction.</div>'
                +''.join(ml_rows))
    log_link = f'<a href="{detail}#vacuum-integrity">View vacuum log checks →</a>' if vacuum else ""
    process = _process_rows(a.get("process_checks",{}),log_link,warn)
    if grid and (rows or process):
        grid += '<div class="cx-hint">Other flags · not ML-ranked</div>'
    grid += ''.join(rows) + process
    if grid:
        grid += _primary(a)
        coverage_notes.append("Flags guide review; they do not establish a cause.")
    else:
        grid = _empty_state(a)
    foot = '<div class="cx-foot">'+" · ".join(coverage_notes)+'</div>' if coverage_notes else ""
    return (f'<style>{CSS}</style><section id="csa-diagnostic-evidence" data-edition="{VERSION}">'
            +header+grid+foot+'</section>')


def _row(key,name,state,status,reasons,body,process_state=None,*,ranked=()):
    anchor = ' id="csa-signals"' if key=="nucleotide" else ""
    rank_labels = ""
    if ranked:
        anchor += f' data-best-ml-rank="{ranked[0]["rank"]}"'
        labels = " · ".join(f'#{r["rank"]} {escape(r["family"])}' for r in ranked)
        rank_labels = f'<span class="cx-rank">{labels}</span>'
    if process_state:
        anchor += f' data-process-state="{escape(process_state)}"'
    return (f'<details class="cx-row" data-category="{key}"{anchor}>'
            f'<summary><span class="cx-name">{escape(name)}{rank_labels}</span>'
            f'<span class="cx-status cx-{state}">{escape(status)}</span>'
            f'<span class="cx-summary">{escape(" · ".join(reasons))}</span></summary>'
            f'<div class="cx-body">{body}</div></details>')


def audit(a, *, signals_html="", flow_html="", ranked_html="", ranked_notes=""):
    """One CSA section shared by both publishers. Keep the distinct screens and their sources together."""
    _, maps, vacuum, warn = _parts(signals_html)
    css = mech.STYLE.replace("#combined-diagnosis",":is(#csa-comparison-audit,#csa-checks)")
    css += """
#csa-diagnostics{min-width:0;background:white;border:1px solid #c5dcd6;border-top:4px solid #21665a;
border-radius:12px;margin:18px 0;padding:clamp(14px,2vw,25px);color:#163f40;overflow-wrap:anywhere}
#csa-diagnostics>h2{font:700 clamp(1.35rem,2.5vw,2rem)/1.19 Georgia,serif;margin:4px 0}
#csa-diagnostics .csa-links{display:flex;flex-wrap:wrap;justify-content:flex-start;gap:6px 18px;
margin:10px 0 14px;font-size:.88rem}
#csa-diagnostics>section[id]:not(#csa-flow-rate),#csa-diagnostics .plugin-metrics{
border:0;box-shadow:none;margin:0;padding:0;min-width:0}
#csa-diagnostics>section[id]:not(#csa-flow-rate){border-top:1px solid #ccded9;padding:12px 0}
#csa-diagnostics>section>h3,#stat-priority>#coverage>h3{
font:700 clamp(1.1rem,2vw,1.35rem)/1.2 Georgia,serif;margin:5px 0 10px}
#csa-diagnostics .csa-method{color:#476561;font-size:14px;line-height:1.45;margin:5px 0 12px}
#stat-priority>#coverage{min-width:0;margin-top:16px;border-top:1px solid #ccded9;padding:12px 0 0}
#csa-comparison-audit .csig-pair{display:grid;gap:12px;grid-template-columns:repeat(auto-fit,minmax(min(100%,300px),1fr))}
#csa-comparison-audit figure{margin:8px 0;text-align:center}
#csa-comparison-audit img{width:100%;max-width:600px;height:auto}
#csa-comparison-audit .csig-little,#csa-comparison-audit .csig-notes{font-size:13px;overflow-wrap:anywhere;color:#486563}
#csa-checks #vacuum-integrity{background:#edf7f3;margin-top:8px;padding:10px}
#csa-checks #vacuum-integrity.csig-warn{background:#fff3e5;border-left:3px solid #a94314}
"""
    links = ['<a href="#csa-comparison-audit">Diagnostic comparisons</a>']
    if flow_html:
        links.append('<a href="#csa-flow-rate">Flow per active lane</a>')
    if ranked_html:
        links.append('<a href="#metrics">Top 10 plugin metrics</a>')
    if a.get("process_checks"):
        links.append('<a href="#process-checks">Process checks</a>')
    out = [f'<style>{css}</style><section id="csa-diagnostics" aria-labelledby="csa-title">'
           '<h2 id="csa-title">CSA diagnostic evidence</h2>'
           '<nav class="csa-links" aria-label="CSA diagnostic sections">' + "".join(links) + '</nav>'
           '<section id="csa-comparison-audit"><h3>Diagnostic comparisons</h3>']
    if not a["low_reads"]:
        out.append('<p>Reference only. No total-read trigger. The rules below are not used to explain barcode or length flags.</p>')
    # The separate flow measurement is a fixed screen, not a peer comparison.
    out.append(mech.metric_table(a, [key for key in mech.LABEL if key != "flow"]))
    out.append('<p class="me-dim">◆ This run · band: peer 5th–95th percentiles · line: median. '
               'Each row uses its own scale.</p>')
    if maps:
        out.append('<details class="csig-maps"><summary>Compare original C spatial images</summary>'
                   +'<div id="spatial-images">'+maps+'</div></details>')
    if signals_html:
        out.append(SIGNAL_METHODS)
    out.append('</section>')
    if flow_html:
        out.append(_flow(flow_html))
    if ranked_html:
        out.append('<section id="metrics"><h3>Top 10 plugin metrics for total reads</h3>'
                   '<p class="csa-method">The Elastic Net ranking uses the increase in mean absolute error after '
                   'shuffling each metric on held-out physical runs. RawTrace contrast in the comparison table '
                   'differs from the image statistics ranked here. Related signals are not independent evidence.</p>'
                   + ranked_notes + ranked_html + '</section>')
    elif ranked_notes:
        out.append(ranked_notes)
    out.append('<section id="csa-checks">')
    if a.get("process_checks"):
        checks = a["process_checks"]
        out.append('<h3 id="process-checks">Process checks · all results</h3>' +
                   _vacuum_row(checks.get("vacuum",{}),vacuum,warn,full=True) +
                   _preparation_row(checks.get("preparation",{}),full=True))
        out.append(_temperature_audit(checks.get("preparation",{})))
        out.append('<h3>Process warning criteria</h3><p>Vacuum: a positive abnormal process count on any analyzed '
                   'lane in a complete ValkyrieWorkflow result, or the zero-pressure log pattern. The two sources can overlap. '
                   'Post-library counts are not added. A suspected leak or clog is not a confirmed diagnosis.</p>'
                   '<p>Library preparation: sampleToReport only. Count recorded errors in the library preparation module '
                   'of ScriptStatus.csv and operations with Er72 on a command or retry in the library preparation stage. '
                   'The denominator counts recorded preparation operations, not samples, physical lanes or usable curves. '
                   'Unresolved status is not a pass. The telemetry row count is descriptive and is not a failure threshold.</p>')
    if a["low_reads"]:
        out.append('<h3>Combined patterns</h3><p>Both required signals must match. Order reflects review priority, not probability. '
                   'Only high and medium flow flags enter this screen. '
                   'Evidence can overlap across patterns. Recurrence compares earlier assessable physical runs of any outcome '
                   'with the same chip type and workflow. This is a different population from the qualified metric peers.</p>')
        matched = {item["id"]:item for item in a["hypotheses"]}
        for key,(core,_,title,_) in mech.RULES.items():
            label = "Matched" if key in matched else "Not matched" if key in a["evaluated"] else "Incomplete"
            signals = ' + '.join(mech.LABEL[k] for k in core)
            out.append(f'<div class="me-card"><strong>{label} · {title}</strong><p>{signals}</p>')
            if key in matched:
                item = matched[key]
                out.append('<p>'+escape(item["review"])+'</p>'+mech._history(item["recurrence"]))
            out.append('</div>')
    out.append('<p class="me-dim">Unverified lots, controls and service findings remain unknown. '
               'These rules do not establish a cause. The separate model ranking is not a per-run measure of causation.</p>')
    return ''.join(out)+'</section></section>'


# Native details elements work in both the offline CSP-restricted brief and live plugin.
CSS = ("""
#U{box-sizing:border-box;border:1px solid #cdded8;border-radius:14px;background:white;color:#173c3e;
 margin:18px 0;padding:clamp(14px,2vw,25px);min-width:0;overflow-wrap:anywhere;font:15px/1.45 system-ui,sans-serif}
#U *{box-sizing:border-box}
#U .cx-top{display:flex;align-items:center;flex-wrap:wrap;gap:6px 20px;justify-content:space-between}
#U .cx-top h2{font:700 21px/1.25 system-ui,sans-serif;margin:0;letter-spacing:-.02em}
#U a{color:#00665a;text-decoration:underline;text-underline-offset:3px;font-size:14px;font-weight:600}
#U .cx-lead,#U .cx-plain{margin:15px 0 13px;padding:13px 17px;background:#eef7f3;border-left:3px solid #078676}
#U .cx-kicker{font-size:11px;color:#006558;letter-spacing:.13em;text-transform:uppercase;font-weight:bold}
#U .cx-lead h3{font:bold clamp(20px,2vw,25px)/1.23 Georgia,serif;color:#133c39;margin:3px 0 6px}
#U p{font-size:14px;margin:4px 0}
#U .me-dim,#U .cx-foot,#U .cx-note,#U .csig-little,#U .cx-hint{font-size:13px;color:#486563}
#U .cx-hint{margin:10px 0}
#U .cx-foot{border-top:1px solid #d3e4df;padding-top:11px}
#U details.cx-row,#U details.cx-ref{margin:0;border:0;border-radius:0;box-shadow:none;background:none;
 border-top:1px solid #d8e6e1;padding:0;min-width:0}
#U .cx-ref>summary{font-weight:650;color:#006558;cursor:pointer;padding:12px 0}
#U details.cx-row>summary{list-style:none;border:0;background:none;display:grid;
 grid-template-columns:minmax(155px, .85fr) 123px minmax(180px, 2.2fr) 18px;align-items:center;
 column-gap:14px;padding:12px 7px;cursor:pointer;line-height:1.4;min-width:0;text-align:left;color:#163938}
#U .cx-row>summary::-webkit-details-marker{display:none}
#U .cx-row>summary:after{content:"+";font-size:20px;color:#00675a;line-height:1;text-align:center}
#U .cx-row[open]>summary:after{content:"−"}
#U details.cx-row[open]>summary,#U details.cx-row>summary:hover{background:#f4f9f7}
#U summary:focus-visible{outline:2px solid #116c67;outline-offset:-2px}
#U .cx-name{font-size:15px;font-weight:675}
#U .cx-ml{margin-top:15px;color:#006558}
#U .cx-rank{display:block;color:#00675a;font-size:12px;font-weight:600;line-height:1.35;margin-top:2px}
#U details[data-best-ml-rank]>summary{border-left:3px solid #148574;padding-left:10px}
#U .cx-status{justify-self:start;font-size:12px;padding:3px 10px;border-radius:10px;font-weight:700}
#U .cx-hit{background:#fceae2;color:#973914}
#U .cx-watch{background:#fff3db;color:#81500d}
#U .cx-ok{background:#e1f3eb;color:#11644d}
#U .cx-na{background:#ebf0ef;color:#495c5b}
#U .cx-summary{font-size:14px;font-variant-numeric:tabular-nums;font-weight:400;color:#344f51}
#U .cx-body{padding:5px 7px 14px;min-width:0}
#U .cx-grid,#U .csig-pair{display:grid;gap:11px;grid-template-columns:repeat(auto-fit,minmax(min(100%,230px),1fr));margin:10px 0}
#U .cx-metric,#U .csig-metric,#U .db-mcard{min-width:0;padding:14px;border:1px solid #d8e5df;border-radius:9px;
 font-size:14px;line-height:1.4;background:#fbfcfb}
#U .cx-num,#U .csig-val,#U .db-value{font-size:19px;font-weight:700;margin:3px 9px 2px 0}
#U .cx-body h3{font:650 15px/1.3 system-ui,sans-serif;margin:2px 0 5px}
#U .cx-model{color:#405c5e;font-weight:650;margin:14px 0 7px}
#U .db-mcat{color:#00675a;font-weight:650;font-size:12px}
#U .db-peerplot,#U .db-source{margin-top:6px}
#U .csig-metric svg,#U .db-mcard svg{max-width:100%;width:265px;height:auto;display:block;margin:7px 0}
#U .csig-pair figure{margin:0;text-align:center;border:1px solid #dae6df;padding:10px;min-width:0}
#U .csig-pair img{width:100%;max-width:600px;display:block;height:auto;margin:auto}
#U .csig-pair figcaption{font:14px system-ui,sans-serif;color:#113433}
#U #vacuum-integrity{background:#f3f8f6;font-size:14px;padding:10px 15px}
#U #vacuum-integrity.csig-warn{background:#fff3e5;border-left:3px solid #a94314}
#U .me-track{background:#eff5f2;height:13px;width:95%;position:relative;display:block;margin:13px 0}
#U .me-track span{position:absolute;top:1px;height:11px;background:#bddbd4}
#U .me-track i{position:absolute;height:13px;border-left:2px solid #173d39}
#U .me-track b{width:9px;height:9px;position:absolute;top:2px;transform:translateX(-4px) rotate(45deg)}
@media(max-width:750px){
 #U details.cx-row>summary{grid-template-columns:minmax(0,1fr) auto 14px;gap:6px;padding:10px 1px}
 #U .cx-row>summary:after{grid-row:1;grid-column:3}
 #U .cx-name{font-size:14px}#U .cx-status{font-size:11px;padding:3px 7px}
 #U .cx-summary{grid-row:2;grid-column:1 / 4;font-size:13px}
 #U .cx-body{padding-inline:0}#U .cx-lead{padding:10px}
}
""").replace("#U", "#csa-diagnostic-evidence")


def _process_tile(title, value, note):
    return (f'<div class="cx-metric"><strong>{escape(title)}</strong>'
            f'<div class="cx-num">{escape(value)}</div><p class="cx-note">{escape(note)}</p></div>')


def _vacuum_row(v, vacuum, warn, *, full=False):
    state = "warning" if warn else v.get("state","unavailable")
    if not full and state != "warning":
        return ""
    lanes = v.get("lanes",[])
    records = v.get("lane_records",{})
    reasons, tiles = [], []
    for lane in lanes:
        r = records.get(lane)
        if not full and not (r and r["count"]):
            continue
        if r is None:
            tiles.append(_process_tile(f"Lane {lane}","Unavailable","No verified lane counts"))
            continue
        labels = [f"{n} suspected {label}" + ("s" if n!=1 else "")
                  for label,n in (("leak",r["leaks"]),("clog",r["clogs"])) if n]
        stages = ", ".join(r["stages"])
        count = f'{r["count"]} flagged ' + ("process" if r["count"]==1 else "processes")
        label = ", ".join(labels) or count
        if r["count"]:
            reasons.append(f"Lane {lane}: {label}" + (f" · {stages}" if stages else ""))
        tiles.append(_process_tile(f"Lane {lane}",label," · ".join(filter(None,[count if labels else "",stages]))))
    if warn or v.get("integrity") in ("all_zero","partial_zero"):
        reasons.append("Zero-pressure log pattern")
    if state=="warning":
        color,status = "watch","Warning" if v.get("flagged_lanes") else "Log warning"
    elif state=="clear":
        color,status = "ok","No flag"
        reasons.append(f"{len(lanes)} " + ("lane" if len(lanes)==1 else "lanes") + " checked · no log warning")
    else:
        color,status = "na","Incomplete"
        reasons.append("Lane counts unavailable" if not records else
                       f"{len(records)} of {len(lanes)} lanes checked · incomplete log coverage")
    body = ""
    if tiles:
        body += '<p class="cx-model">ValkyrieWorkflow · vacuum process flags by lane</p>'
        body += '<div class="cx-grid">' + "".join(tiles) + '</div>'
    elif full:
        body += '<p>No verified lane counts from ValkyrieWorkflow.</p>'
    if warn or full:
        body += vacuum
    body += ('<p class="cx-note">The lane flags and log check can overlap. Neither confirms a physical leak or clog.</p>')
    return _row("vacuum","Vacuum",color,status,reasons,body,state)


def _temperature_audit(prep):
    temp = prep.get("temperature")
    if not temp:
        return ""
    rows = []
    for sensor in thermal.CHANNELS:
        r = temp.get("channels",{}).get(sensor,{})
        count = r.get("events",0)
        if count:
            event = r["largest"]
            verdict = (f'<strong class="me-hit">{count} to review</strong> · '
                       f'peak departure {event["value"]:g} vs {event["local_median"]:g} locally '
                       f'at +{event["elapsed_s"]:,} s ({event["points"]} '
                       + ('reading' if event["points"] == 1 else 'readings') + ')')
        elif r.get("state")=="no_flag":
            verdict = "None flagged"
        else:
            verdict = "Not assessed"
        values = [mech.fmt(r[k]) if r.get(k) is not None else "—" for k in ("minimum","median","maximum")]
        stats = " / ".join(values)
        coverage = f'{r["valid"]:,} / {r["zeros"]:,} / {r["invalid"]:,}' if r else "—"
        rows.append(f'<tr><td>{sensor}</td><td>{stats}</td><td>{coverage}</td>'
                    f'<td>{r.get("tested",0):,}</td><td>{verdict}</td></tr>')
    coverage_note = "" if temp.get("full_window") else " · Incomplete recording window"
    return ('<section id="prep-temperatures"><h3>Library preparation · temperature traces</h3>'
            f'<p>{temp.get("assessed",0)}/{len(thermal.CHANNELS)} channels assessed · '
            f'{temp.get("samples",0):,} records in the preparation window · libPrep_log.csv{coverage_note}</p>'
            '<div class="me-tab"><table><thead><tr><th>Channel</th><th>Min / median / max</th>'
            '<th>Used / zero / invalid</th><th>Windows checked</th><th>Brief excursions</th>'
            '</tr></thead><tbody>'+''.join(rows)+'</tbody></table></div>'
            '<p>Values are in recorded units; the log does not specify a temperature scale. Zeros are counted '
            'separately. A gap, invalid value or stage boundary breaks the comparison.</p>'
            f'<p>Exploratory screen: 1–{thermal.MAX_WIDTH} readings at least {thermal.MIN_STEPS} increments '
            f'from the local median, with {thermal.FLANK} readings on each side spanning at most two increments '
            'together. One increment is 1 for whole-number traces and 0.1 otherwise. '
            'This checks for brief changes within a run, not sustained offsets, departures from setpoints '
            'or a confirmed thermal fault.</p></section>')


def _preparation_row(p, *, full=False):
    state = p.get("state","unavailable")
    if not full and state != "warning":
        return ""
    if state=="not_applicable":
        return _row("preparation","Library preparation","na","Not applicable",
                    ["Library-to-report workflow"],'<p>No on-instrument library preparation expected.</p>',state)
    n,x,u = (p.get(k) for k in ("operations","excluded","unresolved"))
    script, samples = p.get("script",{}),p.get("samples")
    errors = script.get("error_events",0)
    temp = p.get("temperature",{})
    excursions = [k for k in thermal.CHANNELS if k in temp.get("flagged",[])]
    reasons = []
    if excursions:
        reasons.append("Temperature excursion: "+", ".join(excursions))
    if errors:
        reasons.append(f"{errors} recorded error event" + ("s" if errors!=1 else ""))
    if n and (full or x):
        reasons.append(f"{x:,} of {n:,} operations excluded for Er72 ({x/n:.2%})")
        if u:
            reasons.append(f"{u:,} unresolved")
    elif full:
        reasons.append("Preparation trace coverage unavailable")
    if state=="warning":
        color,status = "watch",("Temperature" if excursions else "Log warning" if errors else "Er72 warning")
    elif state=="clear":
        color,status = "ok","No flag"
    else:
        color,status = "na","Incomplete"
        if temp.get("state") in ("incomplete","unavailable"):
            reasons.append("Temperature coverage incomplete")
        if n and not u and not (script.get("starts") and script.get("completions")):
            reasons.append("Stage log incomplete")
    tiles = [
        _process_tile("Preparation QPM", f"{x:,} / {n:,}" if n else "Unavailable",
                      f"Er72 exclusions · {u:,} unresolved" if n else "Stage-specific counts not verified"),
        _process_tile("ScriptStatus.csv",f"{errors} error event" + ("s" if errors!=1 else "") if script else "Unavailable",
                      f'{script["starts"]} starts · {script["completions"]} completions' if script else "No verified stage log"),
        _process_tile("libPrep_log.csv", f"{samples:,} records" if samples is not None else "Unavailable",
                      "Telemetry between first start and last completion" if samples is not None else "No verified time window or telemetry")]
    if not full:
        tiles = [tile for tile,flag in zip(tiles,(x,errors,False)) if flag]
    for k in reversed(excursions if not full else []):
        r = temp["channels"][k]
        e = r["largest"]
        tiles.insert(0,_process_tile(k, f'{e["value"]:g} vs. {e["local_median"]:g} locally',
                f'{r["events"]} flagged · largest change {e["delta"]:+g} recorded units at '
                f'+{e["elapsed_s"]:,} s from preparation start'))
    body = '<div class="cx-grid">'+''.join(tiles)+'</div>'
    if excursions:
        body += '<p class="cx-note">Brief temperature change in this run. Not a confirmed thermal fault.</p>'
    if full or x:
        body += ('<p class="cx-note">Er72 on a command or retry flags the operation. Excluded traces do not '
                 'enter waveform scoring. These counts do not measure failed transfers.</p>')
    return _row("preparation","Library preparation",color,status,reasons,body,state)


def _process_rows(checks, vacuum, warn):
    return _vacuum_row(checks.get("vacuum",{}),vacuum,warn) + _preparation_row(checks.get("preparation",{}))
