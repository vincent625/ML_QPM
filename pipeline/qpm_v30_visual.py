"""Offline, self-contained visual evidence for the v0.30 case report."""
from __future__ import annotations
from collections import defaultdict
import csv
import html
import math
from pathlib import Path


def esc(x): return html.escape(str(x if x is not None else ""),quote=True)


def n(x):
    try:
        y=float(x)
        return y if math.isfinite(y) else None
    except (TypeError,ValueError):
        return None


def fmt(x,d=3):
    v=n(x)
    return "—" if v is None else f"{v:.{d}g}"


def yn(x):return str(x).lower() in {"1","true","1.0"}


LABEL={"same_run":"Same run","same_instrument":"Same instrument","all_instruments":"All instruments"}
TEST={"not_testable":"Not testable","adjustment_unavailable":"Adjustment unavailable","tested_not_supported":"Tested; did not pass","supported":"Passed adjusted-p threshold"}
TIERS={"supported":"Statistically supported","exploratory":"Exploratory","below_screen":"Within screening bounds",
       "background_unavailable":"Background unavailable","not_scoreable":"Not scoreable"}
RED="#b64532";TEAL="#137869";DARK="#233e4d";BAND="#e5cf90";GRAY="#62737b";PURPLE="#71589a"
LEGEND='<span style="color:'+RED+'">━ target operation</span> · <span style="color:'+TEAL+'">━ surviving median</span> · <span style="color:'+PURPLE+'">━ affected median</span>'
HLEGEND='<span style="color:'+DARK+'">┄ historical median</span> · <span style="color:#806015">▧ 5th–95th percentile</span>'


def _reads(v):
    if v>=1e6:return f"{v/1e6:.2f}M"
    if v>=1e3:return f"{v/1e3:.1f}k"
    return f"{int(v):,}"


def barcode_chart(src):
    path=Path(src)/"barcode_dropout_calls.csv"
    if not path.exists():return '<p>No saved barcode outcome table; dropout status unresolved.</p>'
    with path.open(newline="",encoding="utf-8") as f:all_rows=list(csv.DictReader(f))
    grouped=defaultdict(list)
    for r in all_rows:
        if yn(r.get("is_control")) or not yn(r.get("is_planned")):continue
        m=(r.get("material_type") or "").upper()
        if m in ("DNA","RNA"):
            grouped[m].append(r)
    if not grouped:return '<p>No planned, non-control DNA/RNA barcode readings available.</p>'
    parts=[]
    for mat,rs in sorted(grouped.items()):
        rs.sort(key=lambda r:(n(r.get("planned_order")) is None,n(r.get("planned_order")) or 0))
        vals=[n(r.get("read_count")) for r in rs]
        maxv=max([v for v in vals if v is not None]+[1]);gwidth=max(325,len(rs)*23+54);x0=48;end=gwidth-9;bw=(end-x0)/len(rs)
        sub=[f'<svg viewBox="0 0 {gwidth} 139" role="img" aria-label="{mat} assigned reads per barcode; linear axis" style="width:100%;display:block;min-width:{max(245,len(rs)*18)}px"><title>{mat}: assigned reads per planned barcode, linear scale</title>']
        for frac in (0,.5,1):
            y=104-83*frac;sub.append(f'<line x1="{x0}" x2="{end}" y1="{y}" y2="{y}" stroke="#dce5e2"/><text x="{x0-5}" y="{y+3}" text-anchor="end" font-size="9" fill="{GRAY}">{_reads(maxv*frac)}</text>')
        affected=[];high=[]
        for i,(r,v) in enumerate(zip(rs,vals)):
            st=r.get("path_status");c={"failed":RED,"survivor":TEAL,"overrepresented":PURPLE}.get(st,"#879398")
            order=str(int(n(r["planned_order"]))) if n(r.get("planned_order")) is not None else "?"
            x=x0+bw*(i+.16);h=0 if v is None else min(83,max(0,83*v/maxv))
            short=f"{mat}{order}"
            if st=="failed":affected.append(f"{short} ({_reads(v) if v is not None else 'unknown'})")
            if st=="overrepresented":high.append(f"{short} ({_reads(v) if v is not None else 'unknown'})")
            tip=f"{short}: {'unavailable' if v is None else format(v,',.0f')+' reads'}; {r.get('grouping_label') or st}"
            sub.append(f'<g><title>{esc(tip)}</title><rect x="{x:.2f}" y="{104-h:.2f}" width="{.68*bw:.2f}" height="{h:.2f}" fill="{c}"/>')
            if v is None:sub.append(f'<text x="{x+.34*bw:.2f}" y="99" text-anchor="middle" font-size="11" fill="{GRAY}">?</text>')
            elif h<2:sub.append(f'<circle cx="{x+.34*bw:.2f}" cy="104" r="2.5" fill="{c}"/>')
            sub.append(f'<text x="{x+.34*bw:.2f}" y="119" text-anchor="middle" font-size="9" fill="{c}">{esc(order)}</text></g>')
        sub.append(f'<text x="{(end+x0)/2:.1f}" y="135" text-anchor="middle" font-size="10" fill="{GRAY}">Planned barcode order · assigned reads (linear axis)</text></svg>')
        desc=(("Low yield: "+", ".join(affected)+". ") if affected else "No low-yield candidate. ")+(("High representation: "+", ".join(high)+".") if high else "")
        parts.append(f'<div class="card"><b>{mat} · {len(rs)} planned barcodes</b><div class="scroll" style="overflow-x:auto">{"".join(sub)}</div><small>{esc(desc)}</small></div>')
    return ('<div class="grid" style="display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,330px),1fr));gap:.7rem">'+
        "".join(parts)+'</div><p class="tiny">Separate DNA and RNA scales; planned, non-control barcodes. Rust: low yield · teal: comparison · purple: overrepresentation · gray: unresolved. A dot on the axis marks a measured value too small to see at this scale; ? means unavailable.</p>')


def _arr(x):
    return x if isinstance(x,(list,tuple)) and len(x)==32 and all(n(z) is not None for z in x) else None


def _wave(r,view):
    w=r.get("wave") or {}
    vals={k:_arr(w.get(k)) for k in ("target","median","lower","upper","affected","surviving")}
    if not vals["target"]:return '<p class="tiny">Target waveform not available for a verified overlay.</p>'
    paths={k:[p for p in (w.get(k) or []) if _arr(p)] for k in ("affected_paths","surviving_paths")}
    arrays=[v for v in vals.values() if v is not None]+paths["affected_paths"]+paths["surviving_paths"]
    lo=min(min(v) for v in arrays);hi=max(max(v) for v in arrays);pad=max((hi-lo)*.055,1.e-6);lo-=pad;hi+=pad
    x0,x1,y0,y1=42,342,8,115
    def pts(v):return [(x0+i*(x1-x0)/31,y1-(y1-y0)*(j-lo)/(hi-lo)) for i,j in enumerate(v)]
    def coords(x):return ' '.join(f'{a:.2f},{b:.2f}' for a,b in x)
    def line(v,col,width,dash='',opacity=1):
        return (f'<polyline points="{coords(pts(v))}" fill="none" stroke="{col}" stroke-width="{width}" opacity="{opacity}" '
                f'stroke-dasharray="{dash}" stroke-linejoin="round"/>') if v else ''
    cap=f"{LABEL[view]} operation {r['op']}: {r['operation']}; {r['step']}"
    u=w.get("unit") or "unresolved units"
    if u in {"raw_sensor_count_unresolved","raw_sensor_counts","raw_counts","raw_sensor_count"}:u="Raw sensor counts"
    draw=[f'<svg viewBox="0 0 350 145" role="img" aria-label="{esc(cap)}" style="width:100%;display:block"><title>{esc(cap)}</title>']
    for j in range(3):
        y=y0+(y1-y0)*j/2;value=hi-(hi-lo)*j/2
        draw.append(f'<line x1="{x0}" y1="{y}" x2="{x1}" y2="{y}" stroke="#d9e4e1"/><text x="{x0-3}" y="{y+3}" text-anchor="end" fill="{GRAY}" font-size="9">{fmt(value)}</text>')
    if vals["lower"] and vals["upper"]:
        draw.append(f'<polygon points="{coords(pts(vals["lower"])+list(reversed(pts(vals["upper"]))))}" fill="{BAND}" opacity=".56"/>')
    for key,col in (("surviving_paths",TEAL),("affected_paths",PURPLE)):
        for p in paths[key]:draw.append(line(p,col,.7,opacity=.26))
    if view!="same_run":draw.append(line(vals["median"],DARK,2.2,"5 3"))
    draw.extend([line(vals["surviving"],TEAL,1.8),line(vals["affected"],PURPLE,1.7,"3 2"),line(vals["target"],RED,2.4)])
    draw.append(f'<text x="{x0}" y="127" fill="{GRAY}" font-size="9">0%</text><text x="{x1}" y="127" text-anchor="end" fill="{GRAY}" font-size="9">100%</text><text x="191" y="139" text-anchor="middle" fill="{GRAY}" font-size="10">Operation progress · {esc(u)}</text></svg>')
    return "".join(draw)


def _brief(r):
    if not r:return "None qualified"
    return f'#{r["op"]} · {str(r.get("step") or "").replace("_"," ")} · {r.get("operation") or "operation"} {fmt(r.get("volume"))} µL'


def _card(r,v, *, matched=False):
    if r is None:return '<div class="card"><b>Not available for this exact operation</b><p class="tiny">No compatible score; no neighboring operation substituted.</p></div>'
    rank=f'Tied rank {r["rank"]}' if (r.get("tie_n") or 0)>1 else f'Rank {r["rank"]}' if r.get("rank") else "Unranked"
    same=v=="same_run"
    unit='surviving paths' if same else 'prior good physical runs'
    parts=[f'<article class="card"><div class="tiny"><b>{esc(rank)} · {esc(TIERS.get(r["tier"],r["tier"]))}</b></div>',
        f'<div style="font-size:1rem;font-weight:650">{esc(_brief(r))}</div><div class="tiny">{esc(r.get("material") or "")} {esc(r.get("path") or "")} · {esc(r.get("pipette") or "pipette unknown")}</div>',_wave(r,v),
        f'<p style="margin:.2rem 0"><b>D {fmt(r["d"])} · E {fmt(r["e"])}</b></p>']
    if same:
        auc=fmt(r["auc"]) if r.get("auc") is not None else "not estimable"
        parts.append(f'<div class="tiny"><b>Affected vs. surviving path AUC:</b> {auc} · {r.get("n_affected") or 0} affected / {r.get("n_surviving") or 0} surviving</div>')
    adj="BH" if same else "joint BY"
    parts.append(f'<div class="tiny"><b>{"Path-label permutation" if same else "Held-out good-run calibration"}:</b> p {fmt(r["p"])} · {adj}-adjusted p {fmt(r["q"])} · {esc(TEST.get(r["test_status"],r["test_status"]))}</div>')
    if not same:parts.append(f'<div class="tiny">Reference: {r.get("n_reference") or 0} {unit} / {r.get("n_instruments") or 0} instruments · {r.get("n_cal") or 0} calibration runs.</div>')
    details=[]
    if r.get("d_rank") is not None:details.append(f'D rank {fmt(r["d_rank"])}; E rank {fmt(r["e_rank"])}; mean rank {fmt(r["mean_rank"])}.')
    if r.get("background_q95") is not None:details.append(f'Background D median {fmt(r["background_median"])}, 95th percentile {fmt(r["background_q95"])}; n={r.get("n_bg") or 0} {"paths" if same else "physical runs"}.')
    if same and r.get("group_screen"):details.append("Group direction/time screen: "+str(r["group_screen"]).replace("_"," ")+".")
    if r.get("test_reason"):details.append(str(r["test_reason"]).replace("_"," "))
    if r.get("reason"):details.append(str(r["reason"]).replace("_"," "))
    if details:parts.append('<details><summary class="tiny">Score details</summary><p class="tiny">'+esc(" ".join(details))+'</p></details>')
    return "".join(parts)+"</article>"


def _table(data):
    if not data:return '<p>No selected operations.</p>'
    lines=['<div class="scroll" style="overflow-x:auto"><table><thead><tr><th>View / operation</th><th>Role</th><th>D</th><th>E</th><th>AUC · paths (affected/surviving)</th><th>p</th><th>Adjusted p</th><th>Strength</th></tr></thead><tbody>']
    for v,r,role in data:
        auc=f'{fmt(r.get("auc"))} · {r.get("n_affected") or 0}/{r.get("n_surviving") or 0}' if v=="same_run" else "Not applicable"
        lines.append(f'<tr><td>{LABEL[v]} · #{r["op"]}</td><td>{role}</td><td>{fmt(r["d"])}</td><td>{fmt(r["e"])}</td><td>{auc}</td><td>{fmt(r["p"])}</td><td>{fmt(r["q"])}</td><td>{esc(TIERS.get(r["tier"],r["tier"]))}; {esc(TEST.get(r["test_status"],r["test_status"]))}</td></tr>')
    return "".join(lines)+"</tbody></table></div>"


def evidence_block(branch,low=False):
    if not branch:return '<p>This investigation was not triggered.</p>'
    views=branch["views"];names=[v for v in LABEL if v in views]
    grid='style="display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,255px),1fr));gap:.65rem;align-items:start"'
    out=['<div class="strip"><b>How to read the evidence.</b> D measures waveform difference; E compares that difference with ordinary variation for the operation. A high rank is a lead for investigation, not an assigned root cause.</div>']
    out.append('<h4>Independent discovery</h4><p class="tiny">'+('All covered operations were considered separately against each historical pool; barcode-specific mapping is not required.' if low else 'Each view nominates its own events. Same-run tests compare eligible affected and surviving paths; historical tests compare the exact affected operation with compatible prior good runs.')+'</p>')
    out.append('<p class="tiny">'+LEGEND+' · '+HLEGEND+'. Thin curves: individual barcode paths when mapped. Historical bands with one reference run are not drawn.</p>')
    out.append('<div class="grid" '+grid+'>')
    tab=[]
    for v in names:
        val=views[v];c=val["counts"];rows=val["ranked"];early=val["earliest"]
        out.append(f'<div class="col"><h4>{LABEL[v]}</h4><p class="tiny"><b>{c["in_scope"]:,}</b> in scope · {c["scored"]:,} with D · {c["tested"]:,} tested · {c["qualifying"]:,} passed D/E.</p>')
        out.append(f'<p class="strip tiny"><b>Earliest qualifying operation:</b> {esc(_brief(early))}.</p>')
        if rows:
            out.append(_card(rows[0],v))
            # Always expose every exact first-place tie, not only the earliest.
            j=1
            while j<len(rows) and rows[j]["rank"]==rows[0]["rank"]:out.append(_card(rows[j],v));j+=1
            if j<len(rows):
                out.append(f'<details><summary>Other ranked operations ({len(rows)-j})</summary>'+''.join(_card(r,v) for r in rows[j:])+'</details>')
        else:out.append('<p>No operation qualified in this view.</p>')
        if early and all(r["op_id"]!=early["op_id"] for r in rows):
            out.append('<details><summary>Earliest qualifying waveform</summary>'+_card(early,v)+'</details>')
            tab.append((v,early,"Earliest qualifying"))
        if val["unranked"]:
            out.append('<details><summary>Background unavailable · D only</summary><p class="tiny">Shown for context; no E, no combined priority.</p>'+''.join(_card(r,v) for r in val["unranked"])+'</details>')
        out.append('</div>')
        tab.extend((v,r,"Independent rank "+str(r["rank"])) for r in rows)
    out.append('</div>')
    if not low:
        out.append('<h4>Matched workflow events</h4><p class="tiny">Same-run priorities anchor this view. Other columns refer to the identical affected operation, not a nearby step or the independent historical winner.</p>')
        if not branch.get("matched"):out.append('<p>No same-run D/E-qualified anchor. Independently discovered historical events remain visible above.</p>')
        for i,m in enumerate(branch.get("matched",[]),1):
            out.append(f'<details{" open" if i==1 else ""}><summary>Same-run rank {m["anchor"]["rank"]} · {esc(_brief(m["anchor"]))}</summary><div class="grid" {grid}>')
            for v in names:
                a=m.get(v)
                out.append(f'<div><b>{LABEL[v]}</b>{_card(a,v,matched=True)}</div>')
                if a:tab.append((v,a,"Matched to #"+str(m["anchor"]["op"])))
            out.append('</div></details>')
    out.append('<details><summary>Methods, event statistics and coverage</summary><p>Within each view, D ≥ 1 and E &gt; 1 are required for ranking. Statistically supported findings precede exploratory leads. Within each tier, rank D and E separately (largest first) and average the ranks. Equal ranks stay tied; chronology is displayed separately. D and E are related, not independent evidence. The historical pools overlap.</p>')
    if not low:out.append('<p>Same-run E uses leave-one-surviving-path-out D values with the same available components. AUC is an affected-versus-surviving path discrimination measure. The permutation p-value tests waveform energy distance, not AUC: it tests a group difference, not its direction or cause. Time/block and direction warnings are retained in score details. At least three independent eligible paths of each type are required for both. BH adjusts all eligible group tests within DNA or RNA before waveform selection.</p>')
    out.append('<p>Historical E uses one maximum compatible-operation D per qualified physical run; it is descriptive. Historical p uses an independently held-out calibration set when comparable. BY correction covers the complete scored family jointly across both historical views before selecting evidence. Missing measurements are not negative findings.</p>'+_table(tab)+'</details>')
    return "".join(out)
