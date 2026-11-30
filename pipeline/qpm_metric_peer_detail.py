"""Offline, per-metric evidence views rendered from saved physical-run measurements."""
from __future__ import annotations

from html import escape
from math import floor, isclose, isfinite
from re import sub

QUANTILES = (("q05", .05), ("q25", .25), ("median", .5), ("q75", .75), ("q95", .95))


def peer_key(feature):
    return "metric-peer-" + sub(r"[^a-z0-9]+", "-", str(feature).lower()).strip("-")


def _number(x):
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        return None
    return float(x) if isfinite(x) else None


def _fmt(value):
    return format(value, ",.7g")


def _quantile(sorted_values, p):
    i = (len(sorted_values) - 1) * p
    a = floor(i)
    b = min(a + 1, len(sorted_values) - 1)
    return sorted_values[a] + (sorted_values[b] - sorted_values[a]) * (i - a)


def valid_peer_detail(row):
    """Never render a flagged drill-down from missing/duplicated/mismatched evidence."""
    if row.get("status") != "compared" or row.get("flag") not in ("above range", "below range"):
        return False
    values, ids = row.get("peer_values"), row.get("peer_run_ids")
    instruments = row.get("peer_instrument_ids")
    if not all(isinstance(a, (list, tuple)) for a in (values, ids, instruments)):
        return False
    if not (len(values) == len(ids) == len(set(ids)) == row.get("peer_runs") and len(values) >= 8):
        return False
    if (not instruments or len(instruments) != len(set(instruments)) or
            len(instruments) != row.get("peer_instruments") or
            (row.get("reference_mode") == "other instruments" and len(instruments) < 2)):
        return False
    if any(_number(x) is None for x in values) or _number(row.get("target")) is None:
        return False
    ordered = sorted(values)
    if any(_number(row.get(k)) is None or
           not isclose(row[k], _quantile(ordered, p), rel_tol=2e-12, abs_tol=1e-15)
           for k, p in QUANTILES):
        return False
    return (row["target"] < row["q05"] if row["flag"] == "below range"
            else row["target"] > row["q95"])


PEER_STYLE = """<style>
.plugin-metrics .metric-peer-link{font-weight:700;text-decoration:underline;text-underline-offset:.16em}
.plugin-metrics .metric-peer-detail{display:none;scroll-margin:1rem;margin:1em 0;padding:1rem 1.25rem;border:1px solid #adcbc0;border-left:4px solid #287766;border-radius:8px;background:#fff;color:#183c35}
.plugin-metrics .metric-peer-detail:target{display:block}
.plugin-metrics .metric-peer-detail h3{margin:.2em 0 .5em;color:#133e35}
.plugin-metrics .metric-peer-chart{display:block;width:100%;max-width:760px;height:auto;margin:.5rem 0}
.plugin-metrics .metric-peer-values{overflow-wrap:anywhere}
.plugin-metrics .metric-peer-back{display:inline-block;margin-top:.65rem}
.plugin-metrics tr:target{outline:2px solid #287766;outline-offset:-2px}
@media print{.plugin-metrics section.metric-peer-detail{display:block;break-inside:avoid}.plugin-metrics .metric-peer-back{display:none}}
</style>"""


def _svg(row, key):
    values, target = row["peer_values"], row["target"]
    lo, hi = min(min(values), target), max(max(values), target)
    # Flagged targets are outside the range, so a nonzero domain is guaranteed.
    def pos(x):
        return 56 + 616 * ((x - lo) / (hi - lo))

    def attr(x):
        return f'{x:.3f}'

    def stat(name):
        return f'data-stat="{name}" data-value="{row[name]!r}"'

    px = attr(pos(target))
    title = escape(f'{row["plugin"]} · {row["label"]}: this run versus prior good physical runs')
    desc = escape(f'{len(values)} measured peers, one dot per run. Box: 25th to 75th percentile, '
                  f'whiskers: 5th to 95th, center line: median. Diamond: measured target '
                  f'{_fmt(target)} {row["unit"]}, {row["flag"]}.')
    out = [f'<svg class="metric-peer-chart" viewBox="0 0 728 150" role="img" aria-labelledby="{key}-title {key}-desc" xmlns="http://www.w3.org/2000/svg">',
           f'<title id="{key}-title">{title}</title><desc id="{key}-desc">{desc}</desc>',
           '<g font-family="Arial,sans-serif" font-size="12" fill="#28483f">',
           '<text x="8" y="29">Run</text><text x="8" y="62">Peers</text>',
           f'<path d="M {px} 34 V 92" fill="none" stroke="#a74625" stroke-dasharray="3 4" opacity=".5"/>',
           f'<path class="metric-peer-target" data-value="{target!r}" d="M {px} 17 l 7 8 -7 8 -7 -8 Z" fill="#aa3b20" stroke="#722814"><title>Target: {_fmt(target)}</title></path>',
           f'<path d="M {attr(pos(row["q05"]))} 58 H {attr(pos(row["q95"]))}" fill="none" stroke="#327765" stroke-width="2"/>',
           f'<rect x="{attr(pos(row["q25"]))}" y="49" width="{attr(pos(row["q75"])-pos(row["q25"]))}" height="18" fill="#c9e2d8"/>']
    for name in ("q05", "q25", "q75", "q95", "median"):
        x, top, bottom = attr(pos(row[name])), (47 if name == "median" else 49), (69 if name == "median" else 67)
        out.append(f'<line {stat(name)} x1="{x}" x2="{x}" y1="{top}" y2="{bottom}" '
                   f'stroke="#285d4f" stroke-width="{2.5 if name == "median" else 1.4}"><title>{name}: {_fmt(row[name])}</title></line>')
    # One recorded point per physical run. Offsetting dots vertically reduces exact overlaps
    # without jittering values horizontally or discarding points outside the whiskers.
    buckets = {}
    for i, value in sorted(enumerate(values), key=lambda item: item[1]):
        x = pos(value)
        bucket = int(x // 7)
        lane = buckets.get(bucket, 0)
        buckets[bucket] = lane + 1
        y = (83, 88, 78, 93, 73)[lane % 5]
        out.append(f'<circle class="metric-peer-point" data-value="{value!r}" cx="{attr(x)}" cy="{y}" r="3" '
                   f'fill="#387763" fill-opacity=".7"><title>Prior good run {i+1}: {_fmt(value)}</title></circle>')
    out.append('<path d="M56 104H672" fill="none" stroke="#6b827b"/>')
    for frac in (0, .25, .5, .75, 1):
        x = 56 + 616 * frac
        v = lo + (hi - lo) * frac
        out.append(f'<path d="M{x} 104v5" stroke="#6b827b"/><text x="{x}" y="125" text-anchor="middle">{_fmt(v)}</text>')
    out.append(f'<text x="364" y="145" text-anchor="middle">Metric value ({escape(str(row["unit"]))}) · linear scale</text></g></svg>')
    return ''.join(out)


def peer_detail_html(row, key):
    """Call after valid_peer_detail(). Uses only the very same observations behind the flag."""
    e = lambda v: escape(str(v), quote=True)
    target, values, units = row["target"], row["peer_values"], e(row["unit"])
    below = row["flag"] == "below range"
    bound, which, side = (row["q05"], "5th", "below") if below else (row["q95"], "95th", "above")
    extreme = sum(v <= target if below else v >= target for v in values)
    n, ni = row["peer_runs"], row["peer_instruments"]
    evidence = (f'<p><b>This run: {_fmt(target)} {units}.</b> It is {_fmt(abs(target - bound))} {units} {side} '
                f'the empirical {which} percentile. {extreme} of {n} earlier good runs measured at or {side} this target.</p>')
    return (f'<section class="metric-peer-detail" id="{key}" tabindex="-1" aria-labelledby="{key}-heading">'
            f'<h3 id="{key}-heading">{e(row["plugin"])} · {e(row["label"])}: prior good runs</h3>'
            f'<p>{n} prior good physical runs · {ni} instrument{"s" if ni != 1 else ""} · {e(row["reference_mode"])}. '
            'Each dot represents one physical run; sibling measurements contribute one median.</p>'
            + evidence + _svg(row, key) +
            f'<p>Diamond: this run. Dots: measured peers. Box: middle 50% [{_fmt(row["q25"])}, {_fmt(row["q75"])}]; '
            f'median: {_fmt(row["median"])}. Whiskers: empirical 5th–95th [{_fmt(row["q05"])}, {_fmt(row["q95"])}] {units}.</p>'
            f'<p>Direction for lower reads: {e(row.get("direction_for_lower_reads", "not evaluated"))}. '
            f'{e(row.get("source_note",""))} An out-of-range value is an investigation lead, not a confirmed cause.</p>'
            f'<details class="metric-peer-values"><summary>Show all {n} measured peer values</summary><p>'
            + ', '.join(e(repr(v)) for v in sorted(values)) + f' {units}</p></details>'
            f'<a class="metric-peer-back" href="#{key}-row">← Back to this metric in the Top 10 table</a></section>')
