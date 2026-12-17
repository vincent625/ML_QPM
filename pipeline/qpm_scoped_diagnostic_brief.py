"""Unvalidated instrument brief modeled on the fleet diagnostic-brief edition.

Scores and traces come from the scoped compact report's full ranking audit.
No historical case data or release receipts are copied into the report.
"""
from collections import defaultdict
from decimal import Decimal
from itertools import groupby
from pathlib import Path
import html
import math
import re

from qpm_compact_fleet_evidence import data, waves, arrays, axis, svg, label
from qpm_compact_graphics import fi, groups, num
from qpm_v30_report import ASSUMPTION_NOTE

VIEWS = ('same_run', 'same_instrument', 'all_instruments')
VIEW_LABELS = {'same_run': 'Same run', 'same_instrument': 'Same instrument', 'all_instruments': 'All instruments'}


def esc(x):
    return html.escape(str(x if x is not None else ''), quote=True)


def _tier(row):
    p, q = row.get('p'), row.get('q')
    if q is not None and q <= .05:
        return 'adjusted'
    if p is not None and p <= .05:
        return 'nominal'
    return 'exploratory'


def _select(audit, limit=2):
    """Match the reference brief: strongest tier, then D/E midranks per view."""
    candidates = {v: [r for r in audit.get(v, {}).values() if r['tier'] in {'supported', 'exploratory'}]
                  for v in VIEWS if v in audit}
    best = next((t for t in ('adjusted', 'nominal', 'exploratory')
                 if any(_tier(r) == t for rows in candidates.values() for r in rows)), None)
    if best is None:
        return None, []
    per_view = {}
    for view, rows in candidates.items():
        rows = [r for r in rows if _tier(r) == best]
        scores = {r['op_id']: Decimal(0) for r in rows}
        for field in ('d', 'e'):
            ordered = sorted(rows, key=lambda r: Decimal(str(r[field])), reverse=True)
            position = 1
            for _, tied in groupby(ordered, key=lambda r: Decimal(str(r[field]))):
                tied = list(tied)
                midrank = Decimal(2 * position + len(tied) - 1) / 2
                for row in tied:
                    scores[row['op_id']] += midrank / 2
                position += len(tied)
        ordered = sorted(rows, key=lambda r: (scores[r['op_id']], r['op'], r['op_id']))
        seen, choices = set(), []
        for row in ordered:
            title = label(row)
            kind = re.sub(r'(?<=\s)(?:[A-P][0-9]{1,2}|[0-9]{1,2})$', '', title).strip().casefold()
            if kind not in seen:
                choices.append((row, title, kind)); seen.add(kind)
        per_view[view] = choices
    selected, kinds, commands = [], set(), set()
    while len(selected) < limit:
        progress = False
        for choices in per_view.values():
            while choices:
                row, title, kind = choices.pop(0)
                command = (row['op'], row['operation'], row['volume'])
                if kind in kinds or command in commands:
                    continue
                selected.append((row, title)); kinds.add(kind); commands.add(command); progress = True
                break
            if len(selected) >= limit:
                break
        if not progress:
            break
    return best, selected


def _value(v):
    return 'unavailable' if v is None or not math.isfinite(float(v)) else f'{float(v):.4g}'


def _barcode_charts(grouped):
    charts = []
    colors = {'low_yield_candidate': '#b55230', 'comparison_candidate': '#247c77',
              'overrepresented_candidate': '#8a77a4', 'control': '#8d999c'}
    for material, rows in sorted(grouped.items()):
        if not rows:
            continue
        vals = [num(r.get('read_count')) for r in rows]
        maximum = max([v for v in vals if v is not None and v >= 0] + [1.])
        width = max(360, 22 * len(rows) + 58); left = 42; right = width - 8
        step = (right - left) / len(rows)
        parts = [f'<figure class="db-bcfig"><h3>{esc(material)} · final assigned reads</h3><div class="db-barscroll">'
                 f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} 129" role="img" '
                 f'aria-label="{esc(material)} final reads by barcode, linear scale from zero">'
                 f'<line x1="{left}" x2="{right}" y1="108" y2="108" stroke="#7e938c"/>'
                 f'<text x="37" y="111" text-anchor="end" font-size="10">0</text>'
                 f'<text x="37" y="30" text-anchor="end" font-size="10">{esc(fi(maximum))}</text>']
        for i, (row, value) in enumerate(zip(rows, vals)):
            x = left + (i + .5) * step; bw = min(step * .68, 27)
            control = str(row.get('is_control', '')).strip().lower() in ('true', '1', '1.0')
            status = 'control' if control else row.get('grouping_label', 'unresolved')
            color = colors.get(status, '#879398')
            order = str(row.get('planned_order') or '?')
            parts.append(f'<g><title>{esc(material)} {esc(order)} · {esc(status)} · {esc(fi(value))} reads</title>')
            if value is not None and value >= 0:
                height = value / maximum * 81
                parts.append(f'<rect x="{x-bw/2:.3f}" y="{108-height:.3f}" width="{bw:.3f}" height="{height:.3f}" fill="{color}"/>')
            else:
                parts.append(f'<text x="{x:.2f}" y="103" text-anchor="middle" font-size="10">?</text>')
            parts.append(f'<text x="{x:.2f}" y="123" text-anchor="middle" fill="{color}" font-size="10">{esc(order)}</text></g>')
        charts.append(''.join(parts) + '</svg></div></figure>')
    return ''.join(charts) or '<p>Barcode counts are unavailable.</p>'


def render_brief(workdir, analysis, summary, detail):
    root = Path(workdir); src = root / 'compact-scope/ranked-historical-evidence'
    meta, trigger = analysis['run_metadata'], analysis['qpm_trigger']
    screen = trigger.get('chip_lane_read_criterion') or {}
    low = bool(trigger.get('below_chip_lane_read_criterion') or trigger.get('low_outcomes'))
    flags = any(trigger.get(k) for k in ('has_dropout', 'has_imbalance', 'has_overrepresented_candidates'))
    wants_barcode = bool(flags and trigger.get('barcode_qpm_enabled'))
    dropout = wants_barcode and (analysis.get('same_run_evidence') or {}).get('enabled') is True
    if wants_barcode:
        if trigger.get('has_imbalance') and not low and screen.get('total_read_criterion_status') == 'passed':
            title = 'Barcode imbalance despite passing the fixed read threshold'
        elif trigger.get('has_overrepresented_candidates') and not trigger.get('has_low_yield_candidates'):
            title = 'Barcode overrepresentation'
        else:
            title = 'Barcode dropout / imbalance' if trigger.get('has_dropout') else 'Relative barcode yield imbalance'
        if low: title += ' and low performance'
    elif low: title = 'Low run performance'
    elif flags: title = 'Barcode outcome flag · barcode-specific QPM not applicable'
    elif screen.get('barcode_screen_status') == 'passed' and screen.get('total_read_criterion_status') == 'passed':
        title = 'No flag on the outcomes assessed'
    else: title = 'Not enough information to clear this run'
    lane = re.sub(r'^ChipLane', '', str(meta.get('chip_lane') or ''), flags=re.I)
    info = ' · '.join(str(x or 'not recorded') for x in (meta.get('instrument'), meta.get('run_date'),
                              meta.get('chip_type'), ('Lane ' + lane if lane else ''), meta.get('assay_type')))
    barcode = groups(root / 'barcode-preview')
    eligible = [r for rows in barcode.values() for r in rows if str(r.get('is_control', '')).lower() in ('false', '0', '0.0')]
    near_count = sum(str(r.get('near_zero_candidate', '')).strip().lower() in ('true', '1', '1.0') for r in eligible)
    low_count = sum(r.get('grouping_label') == 'low_yield_candidate' and
                    str(r.get('near_zero_candidate', '')).strip().lower() not in ('true', '1', '1.0') for r in eligible)
    high_count = sum(r.get('grouping_label') == 'overrepresented_candidate' for r in eligible)
    relation = {'passed': 'Passed fixed threshold', 'below_threshold': 'Below fixed threshold'}.get(screen.get('total_read_criterion_status'), 'Threshold status unavailable')
    barcode_status = screen.get('barcode_screen_status')
    barcode_label = (f'{near_count} near-zero · {low_count} relative low-yield · {high_count} overrepresented' if barcode_status == 'flagged' else
                     'No barcode flag' if barcode_status == 'passed' else 'Barcode screen undetermined')
    kpis = ('<div class="db-kpis"><div class="db-kpi"><small>Chip / lane total reads</small><b>' + esc(fi(screen.get('total_reads_value'))) +
            ' reads</b><small>' + esc(fi(screen.get('total_reads_threshold'))) + ' threshold · ' + esc(relation) + '</small></div>'
            '<div class="db-kpi"><small>Barcode yield</small><b>' + esc(barcode_label) +
            '</b><small>' + str(len(eligible)) + ' non-control barcodes · controls excluded</small></div></div>')
    notice = '<p class="db-notice">Unavailable comparisons do not establish normal performance.</p>'
    outcome = '<section class="panel db-outcome" id="outcome"><div class="db-ohead"><h2>Run outcome</h2><a href="' + esc(Path(detail).name) + '">All outcome screens →</a></div>' + kpis + notice + _barcode_charts(barcode) + '</section>'
    sections = []
    for active, is_low, branch, head in ((dropout, False, 'barcode', 'Barcode paths'), (low, True, 'low', 'Run-level transfers')):
        if not active: continue
        _, audit = data(src, src, is_low)
        tier, chosen = _select(audit)
        gallery = {'lead': {view: [r for r, _ in chosen if r['view'] == view] for view in audit}}
        waves(src, gallery, is_low)
        cards = []
        for row, title_text in chosen:
            p, q = row.get('p'), row.get('q')
            badge = ('Supported after correction' if tier == 'adjusted' else
                     'Raw p only · not significant after correction' if tier == 'nominal' and q is not None else
                     'Raw p only · not corrected' if tier == 'nominal' else
                     'Exploratory · not tested' if p is None else 'Exploratory · test did not pass')
            vals = [x for arr in arrays(row) for x in arr]
            chart = svg(row, axis(vals) if vals else None, row['view'], is_low)
            method = 'BH' if row['view'] == 'same_run' else 'BY'
            cards.append('<article class="bq-card"><div class="bq-copy"><span class="bq-badge">' + esc(badge) + '</span><h4>' + esc(title_text) +
                         '</h4><p>Op ' + esc(row['op']) + ' · ' + esc(VIEW_LABELS[row['view']]) + '</p><p><b>D ' + _value(row['d']) + '</b> · <b>E ' +
                         _value(row['e']) + '</b> · raw p ' + _value(p) + ' · ' + method + ' adj. p ' + _value(q) +
                         '</p></div><figure class="bq-wave">' + chart + '</figure></article>')
        if not cards: cards.append('<p>Not assessable or no step passed both waveform thresholds; see details for coverage.</p>')
        sections.append('<section class="bq-branch"><h3>' + head + '</h3>' + ''.join(cards) + '</section>')
    if wants_barcode and not dropout:
        sections.append('<p>Barcode-path investigation was triggered, but verified path evidence is unavailable.</p>')
    if not sections:
        sections.append('<p>No waveform investigation was triggered. This does not establish normal pipetting.</p>')
    qpm = '<section class="panel bq" id="qpm"><span class="kicker">Workflow evidence</span><h2>QPM steps to inspect</h2>' + ''.join(sections) + '<p><a href="' + esc(Path(detail).name) + '">Earliest deviation, later evidence &amp; matched views →</a></p></section>'
    metric_result = analysis.get('diagnostic_metrics')
    if low and metric_result is not None:
        metric = ('<section class="panel"><h2>CSA diagnostic metrics</h2><p>' +
                  esc(metric_result.get('comparable_count', 0)) + ' comparable metrics · ' +
                  esc(metric_result.get('outside_count', 0)) + ' outside peer range.</p>' +
                  '<p>Target originals are shown only when verified; matched prior-run originals may be unavailable.</p><p><a href="' +
                  esc(Path(detail).name) + '#metrics">Metric comparisons and verified original images →</a></p></section>')
    else:
        metric = '<section class="panel"><h2>CSA diagnostic metrics</h2><p>Unavailable in this development scope; no normality or cause is inferred.</p></section>' if low else ''
    warning = '<section class="panel"><strong>Development preview: unvalidated and incomplete.</strong> Diagnostic metric and original-image coverage may be incomplete; do not use for production decisions.</section>'
    if analysis['historical_background_manifest'].get('pooled_sensor_comparability_policy') == 'assume_comparable':
        warning += '<section class="panel"><strong>Conditional pooled calibration.</strong> ' + esc(ASSUMPTION_NOTE) + '</section>'
    style = (Path(__file__).with_name('qpm_diagnostic_brief.css')).read_text(encoding='utf8')
    style += '.db-barscroll{overflow:auto}.db-barscroll svg{width:100%;min-width:300px;height:auto}.db-bcfig{margin:.25rem 0}.db-kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:10px}.db-kpi{border-left:3px solid #a6bcb5;padding:.2rem .65rem}.db-kpi small{display:block;color:#47645f}.db-kpi b{display:block}.bq-card{border-top:1px solid #d4e0d8;padding:.7rem 0}.bq-wave svg{width:100%;max-width:350px}.bq-badge{font-weight:700;color:#006c63}.db-notice{color:#48635e;font-size:.85rem}'
    if wants_barcode and not low:
        case_body = '<div class="case-pair"><div>' + outcome + '</div><div>' + qpm + '</div></div>'
    else:
        case_body = outcome + '<div class="inspections' + (' twocol' if low else '') + '"><div>' + qpm + '</div>' + ('<div>' + metric + '</div>' if metric else '') + '</div>'
    body = ('<nav class="mast"><span class="wordmark">QPM Sentinel</span><div class="mastlinks"><a class="action" href="' + esc(Path(detail).name) + '">Detailed report →</a></div></nav>'
            '<header class="hero"><p class="eyebrow">Run diagnostic brief</p><h1>' + esc(title) + '</h1><p class="meta">' + esc(info) + '</p></header>' + warning + case_body +
            '<footer class="end"><b>Interpretation:</b> These are investigation leads, not confirmed causes.<div class="footlinks"><a href="' + esc(Path(detail).name) + '">Full evidence, coverage &amp; methods →</a></div></footer>')
    page = root / 'qpm_diagnostic_brief.html'
    page.write_text('<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>' + esc(title) + ' · QPM Sentinel</title><style>' + style + '</style></head><body><main>' + body + '</main></body></html>', encoding='utf8')
    return page
