"""Offline read-yield panel. All diagnostic states also have text equivalents."""
from html import escape as esc

LABELS = {
    "int75": ("Spatial C signal", "NucStepSpatialV2 · Int75", "higher"),
    "contrast": ("Image contrast spread", "RawTrace · center minus edge SD", "lower"),
    "middle_g": ("First available G signal", "NucStep · pooled middle blocks", "higher"),
}

STYLE = """<style>
#csa-signals{--ink:#173d40;--mut:#486366;--rule:#d4e2de;--tint:#f2f7f5;
 background:white;border:1px solid var(--rule);border-radius:12px;padding:17px 18px;
 margin:18px 0;font:14px/1.45 system-ui,sans-serif;color:var(--ink);overflow-wrap:anywhere;min-width:0}
#csa-signals,#csa-signals *{box-sizing:border-box}
#csa-signals h2{font:bold 20px/1.28 system-ui,sans-serif;margin:0 0 8px;color:var(--ink)}
#csa-signals h3{font:bold 15px/1.3 system-ui,sans-serif;margin:2px 0;color:var(--ink)}
#csa-signals .csig-lead{font-size:16px;color:#005b50;font-weight:650;margin:0 0 6px}
#csa-signals details{border:0;background:none;box-shadow:none;padding:0;margin:9px 0 0;border-radius:0}
#csa-signals summary{cursor:pointer;color:#075e56;font-size:14px;font-weight:650;display:list-item;
 padding:8px 0;background:none;border-top:1px solid var(--rule)}
#csa-signals summary:hover{text-decoration:underline}
#csa-signals .csig-grid,#csa-signals .csig-pair{display:grid;gap:12px;
 grid-template-columns:repeat(3,minmax(0,1fr));margin:9px 0}
#csa-signals .csig-metric{padding:13px;background:var(--tint);border-radius:7px;min-width:0}
#csa-signals .csig-little{font-size:12.5px;color:var(--mut)}
#csa-signals .csig-val{font-size:23px;letter-spacing:-.02em;font-weight:700;margin-right:9px}
#csa-signals .csig-status{font-size:13px;font-weight:700;display:inline-block}
#csa-signals svg{width:100%;height:auto;display:block;margin:2px 0 4px}
#csa-signals .csig-pair{grid-template-columns:repeat(2,minmax(0,1fr))}
#csa-signals figure{margin:0;text-align:center;padding:8px;border:1px solid var(--rule);border-radius:8px}
#csa-signals figcaption{font-style:normal;font-size:14px;color:var(--ink);margin-bottom:5px}
#csa-signals img{width:100%;max-width:600px;display:block;height:auto;margin:auto}
#csa-signals #vacuum-integrity{margin-top:10px;padding:10px 13px;border-left:3px solid #6e9690;background:var(--tint)}
#csa-signals #vacuum-integrity.csig-warn{border-left-color:#a64314;background:#fff3e5}
#csa-signals .csig-notes{padding:4px 0;font-size:13px;color:var(--mut)}
#csa-signals .csig-notes div{margin:5px 0}
@media(max-width:850px){#csa-signals{padding:12px}#csa-signals .csig-grid,#csa-signals .csig-pair{grid-template-columns:1fr}}
</style>"""


def fmt(x):
    if x is None:
        return "—"
    if abs(x) >= 1000:
        return f"{x:,.2f}"
    return f"{x:.5g}"


def chart(row, color):
    target, lo, left, mid, right, hi = [row[k] for k in ("target", "q05", "q25", "median", "q75", "q95")]
    a, b = min(target, lo), max(target, hi)

    def pos(t):
        return round(14 + 272 * (t-a)/(b-a), 2) if b > a else 150

    ref = f"Peer 5th–95th: {fmt(lo)}–{fmt(hi)}. Median {fmt(mid)}. This run: {fmt(target)}."
    x = pos(target)
    return f"""<svg viewBox="0 0 300 42" role="img" aria-label="{ref}">
<title>{ref}</title><path d="M8 21H292" stroke="#d4e2de"/>
<path d="M{pos(lo)} 21H{pos(hi)} M{pos(lo)} 14v14 M{pos(hi)} 14v14" stroke="#51716e" stroke-width="1.8"/>
<rect x="{pos(left)}" y="10" width="{max(.5,pos(right)-pos(left)):.2f}" height="22" fill="#b8dcd4" stroke="#51716e"/>
<path d="M{pos(mid)} 8v26" stroke="#103939" stroke-width="2"/>
<path d="M{x} 12l9 9-9 9-9-9Z" fill="{color}" stroke="#fff" stroke-width="1.5"/></svg>"""


def metric(key, row, low):
    label, source, _ = LABELS[key]
    state = row["flag"]
    role = row["direction_for_lower_reads"]
    color = {"supports":"#a13613", "opposes":"#5c4684"}.get(role, "#096f65" if state=="within range" else "#536565")
    n = row["peer_runs"]
    body = (f'<h3>{label}</h3><div class="csig-little">{source}</div>'
            f'<div><span class="csig-val">{fmt(row["target"])}</span>'
            f'<span class="csig-status" style="color:{color}">{state.capitalize()}</span></div>')
    if state == "unresolved":
        body += f'<div>{esc("Not verified in this snapshot" if row["status"] == "target not measured" else row["status"].capitalize())}.</div>'
        if row.get("coverage"):
            coverage = (f'{n} prior runs · {esc(row["reference_mode"])}.' if n else "No matched prior runs.")
            body += f'<div class="csig-little">{coverage} Minimum: 8 runs.</div>'
    else:
        if low:
            verdict = {"supports":"Consistent with low reads", "opposes":"Opposite to the low-read pattern",
                       "none":"No deviation from peers"}[role]
        else:
            verdict = "Higher than prior peers" if state == "above range" else (
                      "Lower than prior peers" if state == "below range" else "Inside the peer range")
        count = row["peer_instruments"]
        group = row["reference_mode"].replace("same instrument, all lanes", "same instrument, any lane position")
        body += (chart(row, color) + f'<div style="color:{color}"><b>{verdict}</b></div>'
                 f'<div>5th–95th: {fmt(row["q05"])}–{fmt(row["q95"])}</div>'
                 f'<div>Median: {fmt(row["median"])}</div>'
                 f'<div class="csig-little">{n} prior runs · {esc(group)}'
                 + (f' ({count})' if count > 1 else '') + '</div>')
    return f'<div class="csig-metric" data-csa-metric="{key}">{body}</div>'


def vacuum(raw):
    state = raw["vacuum_state"]
    count = f'{raw["zero_events"]:,} of {raw["events"]:,} matched events'
    if state == "unavailable":
        msg = "Not assessable · missing, incomplete or invalid log coverage."
    elif state == "no_pattern":
        msg = f"No matching warning pattern · {count}."
    else:
        level = "All matched events" if state == "all_zero" else "Some matched events"
        msg = (f"{level} show the zero-pressure pattern ({count}). "
               "Verify the original log and sensor recording before inferring a vacuum fault.")
    warn = ' class="csig-warn"' if state in ("all_zero", "partial_zero") else ""
    return (f'<div id="vacuum-integrity"{warn}><b>Vacuum log integrity</b> · {msg}'
            '<div class="csig-little">Pattern: mean pressure = 0, pump duty = 100 and time to target &lt; 0. '
            'A negative time is a log code, not an elapsed duration.</div></div>')


def images(pair, target):
    if not pair:
        return '<div class="csig-little">No verified pair of spatial images for this lane scope.</div>'
    current, prior, oid, value = pair
    def figure(name, val, payload):
        return (f'<figure><figcaption><b>{name}</b> · Int75 {fmt(val)}</figcaption>'
                f'<img alt="{name}: C spatial distribution" src="data:image/png;base64,{payload["png"]}" '
                f'data-member-sha256="{payload["original_sha256"]}"></figure>')
    return ('<details class="csig-maps"><summary>Compare original C spatial images</summary>'
            '<div class="csig-little">Same analyzed lane positions. The example is the eligible run nearest the peer median '
            'among the selected representatives with this lane scope. These images provide spatial context; '
            'Int75 comes from the numerical results, not the plot.</div><div class="csig-pair">'
            + figure("This run", target, current) + figure("Prior good run", value, prior)
            + f'</div><div class="csig-little">Peer: {esc(oid)} · {esc(current["member"])}</div></details>')


METHODS = """<details><summary>How the comparisons work · sources and limits</summary><div class="csig-notes">
<div><b>Reference.</b> At least eight earlier, qualified physical runs matched by chip, protocol, panel,
lane count, analysis scope and barcode counts. Exclude the target run and flagged runs. Check the same
instrument and lane first, then other lane positions on that instrument, then a separate pool from at least
two other instruments. Each physical run contributes one median. The empirical range is descriptive, not a significance test.</div>
<div><b>Spatial C.</b> NucStepSpatialV2/results.json → lane_N → C_norm_max_diff_spa → Int75.
Use the median over all analyzed lanes, requiring every lane. Int75 is the plugin field name.</div>
<div><b>Image contrast.</b> RawTrace → standard deviation across 32 × 32 grayscale images of center minus edge
contrast. Compare matched image compositions only. This measures rendered appearance, not sensor amplitude.</div>
<div><b>First G.</b> CSA/outputs/SigProcActor-00/block_X*_Y*/NucStep/NucStep_middle_step.txt →
mean across blocks at the first available G point. Not necessarily flow zero or specific to a lane or barcode.</div>
<div><b>Interpretation.</b> Higher Int75, lower contrast spread and higher first G tracked lower read counts
in retrospective data. The two nucleotide metrics may be related. These checks do not explain short reads,
identify a failed component or change the run screen. Vacuum source: CSA/vacuum_log.csv, matched steps on analyzed lanes.</div>
</div></details>"""


def render(raw, rows, low, pair, flow_severity=None):
    n = sum(r["status"] == "compared" for r in rows.values())
    support = {k for k,r in rows.items() if low and r["direction_for_lower_reads"] == "supports"}
    oppose = sum(low and r["direction_for_lower_reads"] == "opposes" for r in rows.values())
    nuc = bool(support & {"int75", "middle_g"})
    lead = ("multiple" if nuc else "contrast") if "contrast" in support else ("nucleotide" if nuc else "none")
    title = {"multiple":"Review nucleotide signals and RawTrace contrast",
             "contrast":"Review RawTrace image contrast",
             "nucleotide":"Review nucleotide signals",
             "none":"No low-read lead among the compared metrics"}[lead]
    if not low:
        title = "Reference check only · no low-read trigger"
    if low and not n:
        title = "No reliable peer comparison available"
    state = raw["vacuum_state"]
    if low or state in ("all_zero", "partial_zero"):
        evidence = []
        if nuc:
            evidence.append("nucleotide signals")
        if "contrast" in support:
            evidence.append("RawTrace contrast")
        if flow_severity in ("high", "medium"):
            evidence.append('<a href="#csa-flow-rate">low sequencing flow</a>')
        if state in ("all_zero", "partial_zero"):
            evidence.append('<a href="#vacuum-integrity">vacuum log integrity</a>')
        if evidence:
            title = ("Multiple clues" if len(evidence)>1 else "Review") + ": " + " · ".join(evidence)
    opened = " open" if low or state in ("all_zero", "partial_zero") else ""
    summary = dict(archive_sha256=raw["archive_sha256"], compared=n, supporting=len(support),
                   opposing=oppose, vacuum=state, maps=bool(pair), lead=lead,
                   **{k:rows[k]["flag"] for k in LABELS})
    count = f"{n} of 3 metrics compared"
    if low and n:
        count += f" · {len(support)} consistent with low reads · {oppose} in the opposite direction"
    if n < 3:
        count += f" · {3-n} unresolved"
    if low and not support and not n:
        count += " · No reliable peer comparison"
    if low and n and not support:
        count = count.replace("0 consistent with low reads", "none consistent with low reads")
    body = '<div class="csig-grid">' + "".join(metric(k,rows[k],low) for k in LABELS) + '</div>'
    if n:
        body += ('<div class="csig-little">◆ This run · line: peer 5th–95th percentiles · box: middle 50% '
                 '· vertical bar: median. Each metric has its own scale.</div>')
    pair_html = (images(pair, rows["int75"]["target"]) if rows["int75"]["flag"] in
                 ("above range", "below range") else "")
    return (f'<section id="csa-signals" data-edition="csa-signals-v1">{STYLE}'
            '<h2>CSA diagnostic metrics · Read yield</h2>'
            f'<div class="csig-lead">{title}</div><div>{count}</div>'
            f'<details class="csig-inspect"{opened}><summary>Peer comparisons and vacuum log</summary>'
            f'{body}{pair_html}{vacuum(raw)}{METHODS}</details></section>', summary)
