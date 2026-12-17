"""Adapt existing live CSA comparisons for the common case panel and its local audit."""
from hashlib import sha256
from html import escape

from qpm_metric_peer_detail import peer_key, valid_peer_detail
from qpm_v30_metrics import _mplot, metrics_html
from qpm_v30_report import write

DETAIL = "qpm_csa_details.html"


def _cards(rows, table):
    """Only direction-consistent, verified comparisons enter the summary.

    Use the same peer identifier and collision convention as metrics_html.
    Links are emitted only for drill-downs actually available in that table.
    """
    seen = set()
    cards = []
    for r in rows:
        if not valid_peer_detail(r):
            continue
        key = peer_key(r["feature"])
        if key in seen:
            key += "-" + sha256(r["feature"].encode()).hexdigest()[:10]
        seen.add(key)
        if r.get("direction_for_lower_reads") != "agrees with grouped-model sign":
            continue
        links = []
        image = key.replace("metric-peer-", "metric-original-", 1)
        for anchor, name in ((image, "Original image"), (key, "Peer values")):
            if f'id="{anchor}"' in table:
                links.append(f'<a href="{DETAIL}#{anchor}">{name}</a>')
        rank, family, label = int(r["rank"]), r["plugin"], r["label"]
        proxy = " · geometry proxy" if r.get("geometry_proxy") else ""
        body = (f'<article class="db-mcard" data-metric-rank="{rank}">'
                f'<span class="db-mcat">{escape(family)} · #{rank}{proxy}</span>'
                f'<h3>{escape(label)}</h3><span class="db-value">{r["target"]:,.5g}</span> · {escape(r["flag"])}'
                f'<div class="db-peerplot">{_mplot(r)}</div>'
                f'<small>Prior good 5th–95th: <b>{r["q05"]:,.5g}–{r["q95"]:,.5g}</b> · {r["peer_runs"]} runs</small>'
                + ('<div class="db-source">' + ' · '.join(links) + '</div>' if links else '') + '</article>')
        cards.append(dict(family=family, label=label, rank=rank, html=body))
    return cards


def ranked_metrics(diagnosis, result, gallery):
    """Keep the full numerical/visual record even for a read-length-only trigger."""
    low_reads = diagnosis["low_reads"]
    cards, table = [], ""
    if result is not None:
        if result.get("observation_id", diagnosis["observation_id"]) != diagnosis["observation_id"]:
            raise ValueError("Wrong CSA metric observation")
        # The original label uses every outlier, including the opposite model
        # direction. Do not use it to label a cause or explain short reads.
        note = ("Descriptive total-read comparisons; see the direction on each flagged row"
                if low_reads else "Context only; this model does not explain short reads")
        table = metrics_html(dict(result, hypothesis=note), native_images=gallery)
        # The pinned standalone renderer supplies its own heading. The shared
        # CSA section owns the heading and anchor for both publication paths.
        title = '<h2>Top 10 CSA Plugin Metrics Influencing Run Performance</h2>'
        if table.count(title) != 1:
            raise ValueError("Unexpected plugin ranking layout")
        table = table.replace(title, "", 1)
        if low_reads:
            cards = _cards(result["rows"], table)
    diagnosis["ranked_coverage"] = dict(
        applicable=bool(low_reads and result is not None and result["rows"]), total=10,
        compared=result["comparable_count"] if result is not None else 0, supports=len(cards))
    return cards, table


_STYLE = """<style>
*{box-sizing:border-box}body{background:#f4f8f6;color:#193737;margin:0;font:15px/1.45 system-ui,sans-serif}
main{max-width:1400px;padding:clamp(12px,3vw,34px);margin:auto;overflow-wrap:anywhere}
header,nav{display:flex;flex-wrap:wrap;justify-content:space-between;gap:10px}
a,summary{color:#006b60;font-weight:650;text-underline-offset:.15em}summary{cursor:pointer}
h1{font:700 clamp(27px,3vw,39px)/1.1 Georgia,serif;margin:20px 0 10px}h2{font-size:20px}
#stat-priority{margin:18px 0;padding:14px 18px;border:1px solid #cedbd2;border-top:4px solid #21665a;border-radius:10px;background:white}
#stat-priority .tablewrap{overflow-x:auto}
#stat-priority th,#stat-priority td{text-align:left;padding:6px;font-size:14px;border-bottom:1px solid #d4e2de}
.plugin-metrics table{width:100%;border-collapse:collapse;min-width:920px;font-size:14px}
.plugin-metrics td,.plugin-metrics th{text-align:left;padding:6px;border-bottom:1px solid #d4e2de}
.plugin-metrics>small{display:block;margin:8px 0;color:#48635e}
</style>"""


def publish(dest, diagnosis, result, gallery, signals, flow, kicker, reads, *, qpm_methods, branches):
    """Generate both views from one set of measured rows. The extra page is a sibling of the brief."""
    import qpm_csa_unified as panel
    from qpm_compact_fleet_report import PLUGIN_NAME, PLUGIN_AUTHOR

    ranked, table = ranked_metrics(diagnosis, result, gallery)
    compact = panel.render(diagnosis, ranked=ranked, flow_html=flow, signals_html=signals, detail_href=DETAIL)
    sources = []
    if table:
        sources.append('<a href="qpm_top10_plugin_metrics.json">Source comparisons</a>')
    if gallery is not None:
        sources.append('<a href="qpm_original_plugin_images.json">Image sources</a>')
    waveforms = ' · '.join(f'<a href="qpm_dropout_report.html#evidence-{branch}">{label}</a>'
                           for branch,label in (("dropout","Barcode waveforms"),("low","Low-performance waveforms"))
                           if branch in branches)
    qpm = ('<section id="stat-priority"><h2>QPM workflow evidence</h2>'
           + (waveforms or '<p>No QPM investigation was triggered. Waveform differences were not assessed.</p>')
           + '<section id="coverage"><h3>Coverage, step counts and methods</h3>'
           + qpm_methods + '</section></section>')
    if sources:
        table += '<p>' + ' · '.join(sources) + '</p>'
    detail = ('<!doctype html><html lang="en"><head><meta charset="utf-8">'
              '<meta name="viewport" content="width=device-width,initial-scale=1">'
              f'<meta name="author" content="{PLUGIN_AUTHOR}"><title>{PLUGIN_NAME} · Detailed report</title>' + _STYLE + '</head><body><main>'
              f'<header><b>{PLUGIN_NAME} / Genexus</b><a href="qpm_dropout_report.html#csa-diagnostic-evidence">'
              '← Back to the run report</a></header><h1>Detailed report</h1>'
              f'<p>{escape(kicker)}</p><p>{escape(reads)}</p>'
              '<nav><a href="#stat-priority">QPM workflow evidence</a><a href="#csa-diagnostics">CSA diagnostic evidence</a></nav>'
              + qpm + panel.audit(diagnosis, signals_html=signals, flow_html=flow, ranked_html=table) +
              '<p>These comparisons guide review. They cannot establish the cause of a run outcome.</p>'
              f'<footer>{PLUGIN_NAME} · Author: {PLUGIN_AUTHOR}</footer></main></body></html>')
    write(dest / DETAIL, detail)
    return compact, sha256(detail.encode("utf8")).hexdigest()
