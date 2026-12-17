"""Two offline pages and a machine-readable result from the same numerical case."""
from __future__ import annotations

from html import escape as h
import json
from pathlib import Path
import re
import tempfile

from combined_fleet_refresh_20261201.report_metadata import public_instrument, public_lane
from qpm_compact_fleet_evidence import LABEL, render as wave_browser, label, svg, axis, arrays
from qpm_compact_fleet_report import LAYOUT
from qpm_compact_graphics import groups, bars, affected
from qpm_reference_bank import file_sha256
from . import __version__, __author__
from .banks import csa_case
from .evidence_ranking import rank, tier
from .measure import INPUTS
from .screening import classify, headline, outcomes, screen_html

STYLE = """
main{max-width:1340px;padding:clamp(14px,2.8vw,36px);margin:auto}
main>header{align-items:baseline;gap:10px;flex-wrap:wrap}
main>header nav,.links{display:flex;flex-wrap:wrap;gap:10px 18px}
main h1{font-size:clamp(27px,3.7vw,44px);line-height:1.1}
main h2{font-size:21px;line-height:1.25;margin:0 0 12px}
main h3{font-size:17px;margin:12px 0}
main section{min-width:0;scroll-margin-top:14px}
.sq-block{border:1px solid var(--line);border-radius:12px;background:#fff;padding:clamp(12px,2vw,22px);margin:15px 0}
.sq-cols{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,380px),1fr));gap:18px}
.sq-cols .card{min-width:0}
#coverage{border-top:1px solid var(--line);margin-top:16px;padding-top:10px}
.sq-leads svg{max-height:205px;width:100%}
.sq-leads h4{margin:4px 0}
.sq-leads article{padding:12px;border:1px solid var(--line);border-radius:8px}
.sq-leads .kicker{margin:0 0 6px}
.sq-rates td,.sq-rates th{white-space:nowrap}
#stat-priority{margin:18px 0;padding:14px 18px;border:1px solid #cedbd2;border-top:4px solid #21665a;border-radius:10px;background:white}
#stat-priority .tablewrap{overflow-x:auto}
#stat-priority th,#stat-priority td{text-align:left;padding:6px;font-size:14px;border-bottom:1px solid #d4e2de}
.cx-grid .db-mcard{background:#f5f8f5;border:1px solid var(--line);border-radius:8px;padding:12px;min-width:0}
.db-mcard svg{max-width:100%}.db-mcard h3{margin:6px 0}.db-mcard small{display:block}
.db-value{font-size:20px;color:#974018}.db-mcat{font-size:13px;font-weight:bold;color:var(--teal)}
.plugin-metrics,.tablewrap{min-width:0;max-width:100%;overflow:auto}
main .tabs{flex-wrap:wrap}main .cards>article{min-width:0}
main .titlebar{flex-wrap:wrap}
@media(max-width:850px){main .cards,main .cards.two{grid-template-columns:1fr} main header nav{font-size:13px}}
"""


def page(title, identity, body, detail=False):
    # Shared static CSS and local toggle script, never a generated case.
    layout = LAYOUT.read_text(encoding="utf-8")
    css = layout.split("<style>", 1)[1].split("</style>", 1)[0]
    js = layout.split("<script>", 1)[1].split("</script>", 1)[0] if detail else ""
    link = '<a href="report.html">← Case summary</a>' if detail else '<a href="detail.html">Detailed report →</a>'
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="author" content="{__author__}"><title>SeqClue · {h(title)}</title>
<style>{css}\n{STYLE}</style></head><body><main>
<header><b>SeqClue <span class="muted">/ Genexus · v{__version__}</span></b>
<nav>{link}<a href="results.json">Results JSON</a></nav></header>
<div class="kicker">{h(identity)}</div><h1>{h(title)}</h1>{body}
<footer>SeqClue · {__author__} · Retrospective review only. Signals do not establish a cause or delivered volume.</footer>
</main><script>{js}</script></body></html>"""

def _lead_cards(raw, branch, audit, numbers):
    from qpm_compact_fleet_evidence import waves
    from qpm_v30_ranking import _priority
    by_view = {}
    for view, collection in audit.items():
        options = [r for r in collection.values() if r["tier"] in ("supported", "exploratory")]
        by_view[view] = options
    best = min((tier(r) for rows in by_view.values() for r in rows), default=None)
    if best is None:
        if not any(r["e"] is not None and r["d"] is not None for rows in by_view.values() for r in rows):
            return "<p>No operation had both a deviation score and a usable background.</p>", []
        return "<p>No operation passed both waveform screens in the available comparisons.</p>", []
    # As in the case brief, balance views within the strongest tier only.
    # Recompute midranks on copies; never mutate the independent ranking.
    queues = {v: _priority([dict(r) for r in rows if tier(r) == best]) for v, rows in by_view.items()}
    chosen, seen, ops = [], set(), set()
    while len(chosen) < 2:
        before = len(chosen)
        for v, queue in queues.items():
            for row in queue:
                if row["op"] not in ops and label(row) not in seen:
                    seen.add(label(row))
                    ops.add(row["op"])
                    chosen.append((v,row))
                    break
            if len(chosen) == 2:
                break
        if before == len(chosen):
            break
    waves(raw, {"brief": {v:[r for w,r in chosen if w==v] for v in audit}}, branch=="low")
    items, leads = [], []
    for v, row in chosen:
        values = [x for a in arrays(row) for x in a]
        chart = svg(row, axis(values) if values else None, v, branch=="low")
        state = ("Adjusted support", "Nominal only", "Exploratory")[best]
        correction = "BH" if v == "same_run" else "BY"
        desc = f'{LABEL[v]} · {state}'
        score = f'D {row["d"]:.2f} · E {row["e"]:.2f}'
        if row["p"] is not None:
            score += f' · p {row["p"]:.3g}'
            if row["q"] is not None:
                score += f' · {correction} {row["q"]:.3g}'
        else:
            score += " · No valid test"
        name = f'Op {row["op"]} · {label(row)}'
        items.append(f'<article><div class="kicker">{h(desc)}</div><h4>{h(name)}</h4>{chart}<b>{h(score)}</b></article>')
        leads.append(dict(view=v, title=name, support=state, **{k:row[k] for k in ("op","d","e","auc","p","q")}))
    key = ("Green: run trace" if branch=="low" else "Orange: affected path · blue: comparison paths")
    key += " · Dotted: historical median · shaded: 5th–95th percentiles where available"
    return '<div class="sq-cols sq-leads">' + "".join(items) + f'</div><p class="meta">{key}</p>', leads


def _coverage(summary):
    out = ['<section id="coverage"><h3>Coverage, step counts and methods</h3>',
           f'<p>{summary["operations"]:,} recorded commands · {summary["waveforms"]:,} retained waveforms in this analysis.</p>']
    if not summary["views"]:
        return "".join(out) + "<p>No waveform investigation triggered. No inference about pipetting quality.</p></section>"
    out.append('<div id="operation-rates" class="tablewrap"><table class="sq-rates"><thead><tr>'
               '<th>Branch / view</th><th>Scanned</th><th>D scored</th><th>Tested</th><th>Outside</th>'
               '<th>+ raw p</th><th>+ adjusted p</th></tr></thead><tbody>')
    for branch, views in summary["views"].items():
        for view, result in views.items():
            c = result["coverage"]
            def cell(k):
                if not c["total"] or not c["both_scores"] or (k!="outside" and not c["tested"]):
                    return "—"
                return f'{c[k]:,} ({100*c[k]/c["total"]:.1f}%)'
            title = ("Barcode" if branch=="dropout" else "Performance") + " / " + LABEL[view]
            out.append(f'<tr><td>{title}</td><td>{c["scanned"]}</td><td>{c["scored"]}</td><td>{c["tested"]}</td>'
                       f'<td>{cell("outside")}</td><td>{cell("nominal")}</td><td>{cell("adjusted")}</td></tr>')
    out.append('</tbody></table></div><p class="meta">Percentages count distinct steps over all recorded commands. '
               'Outside: D &gt; 1 and E &gt; 1. Successive columns also require p &lt; 0.05 and adjusted p &lt; 0.05. '
               '— means comparison or test unavailable. Ranking includes D = 1 and adjusted p = 0.05.</p>'
               '<p>Same run: path-label permutation with BH correction per material. Historical views: '
               'split calibration using separate prior runs, with joint BY correction. Reference pools overlap. '
               'Pooled sensor amplitudes are assumed comparable, not verified.</p>'
               '<p>D combines available amplitude, shape, timing and local waveform differences. E measures excess '
               'relative to the matched background. It is not a probability. Adjusted findings lead the brief, '
               'then nominal and exploratory findings. Independent rankings average D and E ranks within tier.</p></section>')
    return "".join(out)

def _identity(meta, archive, digest):
    from combined_fleet_refresh_20261201 import report_metadata
    lane = public_lane(meta["chip_lane"])
    if lane == "unknown":
        import sys
        sys.modules.setdefault("report_metadata", report_metadata)
        from combined_fleet_refresh_20261201.primary_lane_evidence import archive_lanes, LaneEvidenceUnavailable
        try:
            lane, _ = archive_lanes(archive, digest)
        except LaneEvidenceUnavailable:
            pass
    def safe(k, pattern):
        text = str(meta.get(k, ""))
        return text if re.fullmatch(pattern, text) else "Not recorded"
    info = dict(instrument=public_instrument(meta["instrument"]), date=safe("run_date", r"\d{4}-\d{2}-\d{2}"),
                chip=safe("chip_type", "GX[5789]"), lane=lane, mode=safe("run_mode", "sampleToReport|libraryToReport"),
                assay=safe("assay_type", r"[A-Za-z0-9 ()+.\-]{2,70}"))
    return info, " · ".join("Lane " + v.replace("_", ", ") if k=="lane" else v for k,v in info.items())


def render_case(raw, dest, ref, total, *, incoming=None):
    case = json.loads((raw / "case.json").read_text())
    source = ref.measurement_source
    if hasattr(ref, "imported"):
        digest = ref.imported.get(case["observation_id"])
        if digest and digest != file_sha256(raw / "case.json"):
            raise ValueError("Imported checkpoint changed")
        source = "verified_036_numeric_checkpoint" if digest else "verified_037_numeric_checkpoint"
    if (case["bank_sha256"] != ref.digest or set(case["files"]) != set(INPUTS) or
            any(file_sha256(raw / name) != case["files"][name] for name in INPUTS)):
        raise ValueError("Changed scoring inputs or reference bank")
    oid, trigger = case["observation_id"], case["trigger"]
    meta = json.loads((raw / "run_metadata.json").read_text())
    if incoming:
        project, archive, expected = incoming.project, incoming.archive, incoming.sha256
    else:
        pid, archive, expected = ref.tasks[oid]
        if pid != case["physical_run_id"]:
            raise ValueError("Mismatched physical run")
        project = None
    if (meta["physical_run_id"] != case["physical_run_id"] or oid != meta["observation_id"]
            or expected != case["archive_sha256"] or oid != dest.name and not incoming):
        raise ValueError("Mismatched measurement case")
    status, peers = classify(trigger), outcomes(raw, trigger)
    info, identity = _identity(meta, archive, expected)
    prepared, numbers, summary = rank(raw, meta, status, total)
    charts, brief = [], []
    for branch, pair in prepared.items():
        low = branch=="low"
        browser, shared, _, _ = wave_browser(raw, raw, low, numbers, branch, assumed=True, prepared=pair)
        charts.append(browser + ('<div class="sharedtable">' + shared + '</div>' if shared else ""))
        cards, leads = _lead_cards(raw, branch, pair[1], numbers)
        summary.setdefault("leads", {})[branch] = leads
        title = "Low performance" if low else "Barcode yield"
        brief.append(f'<section class="sq-block"><h2>{title} · QPM steps to inspect</h2>{cards}'
                     f'<p><a href="detail.html#evidence-{branch}">Compare ranked and matched waveforms →</a></p></section>')
    from .csa_view import render
    csa, peer_count = csa_case(ref, case, project)
    metrics = csa["metrics"]
    short, detail, diagnosis = render(csa, low_reads=status["read_trigger"])
    if 'id="csa-diagnostics"' not in detail:
        detail = '<section id="csa-diagnostics">' + detail + '</section>'
    donors = {**case["donors"], "plugin_metric_peers": peer_count}
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        raise FileExistsError("Choose a new case folder")
    with tempfile.TemporaryDirectory(prefix=".publish-", dir=dest.parent) as tmp:
        stage = Path(tmp) / "case"
        stage.mkdir(mode=0o700)
        barcode = groups(raw)
        label = affected(barcode)
        chart = ""
        if barcode:
            chart = ('<section class="sq-block"><h2>Barcode yield</h2><p>' + h(label) +
                     '</p><div class="sq-cols">' + bars(barcode) + '</div>'
                     '<small>Linear scale by material. Controls are excluded from grouping.</small></section>')
        top = ('<section id="triggers">' + screen_html(status, peers) + '</section>' + chart + "".join(brief))
        main = page(headline(status), identity, top + short)
        nav = ('<nav class="links"><a href="#stat-priority">QPM workflow evidence</a>'
               '<a href="#coverage">Coverage and methods</a><a href="#csa-diagnostics">CSA diagnostic evidence</a></nav>')
        qpm = ('<section id="stat-priority"><h2>QPM workflow evidence</h2>' + "".join(charts) +
               _coverage(summary) + '</section>')
        full = page("Detailed report", identity, nav + qpm + detail, detail=True)
        keys = ("rank","plugin","label","unit","importance_reads","target","median","q05","q95","peer_runs",
                "peer_instruments","reference_mode","strength","status","flag","direction_for_lower_reads","geometry_proxy")
        results = dict(plugin="SeqClue", version=__version__, author=__author__, observation_id=oid,
                       physical_run_id=meta["physical_run_id"], run=info, screening=status, outcome_peers=peers,
                       qpm=summary, csa=diagnosis, plugin_metrics=[{k:r.get(k) for k in keys} for r in
                           (metrics or {}).get("rows", [])], sequencing_flow=csa["sequencing_flow"],
                       provenance=dict({k:case[k] for k in ("bank_sha256","archive_sha256","input_sha256",
                                                             "generated","runtime","warning_count")},
                                       donors=donors, qpm_bank_sha256=ref.qpm_digest, csa_bank_sha256=ref.csa.digest,
                                       qpm_measurements=source,
                                       csa_reference_policy="prior_good_chip_assay_pooled",
                                       csa_targets_sha256=getattr(ref.csa,"targets_digest",None)),
                       pooled_sensor_amplitudes="assumed_comparable_not_verified", causal_conclusion=False)
        for name, data in (("report.html",main), ("detail.html",full),
                           ("results.json",json.dumps(results, indent=2, allow_nan=False, ensure_ascii=False))):
            if any(token in data for token in ("/rhome/", "qpm_dropout_report.html", "qpm_csa_details.html",
                                                "original_images/", "<img ", "QPM Sentinel")):
                raise ValueError(f"Private path or previous report link in {name}")
            (stage / name).write_text(data, encoding="utf-8")
        stage.rename(dest)
    return status["classification"]
