"""Render Genexus waveform evidence without fitting or altering frozen scores."""
from __future__ import annotations
import csv, gzip, html, json, math, re
from collections import defaultdict
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
import qpm_v30_ranking as q

LABEL={'same_run':'Same run','same_instrument':'Same instrument','all_instruments':'All instruments'}
ROLES={'independent':'Independent discovery','matched':'Matched event','earliest':'First observed deviation','supported':'First statistically supported deviation','top':'Highest-ranked operation','later':'Later support','shared':'Shared operations','unresolved':'D only · background missing','exact':'Exact operation'}
NOTES={'independent':'Each view selects its own operations. Tied priorities share a rank; the slot is only a navigation index.',
 'matched':'Exact operations in same-run display order. Missing checks are not replaced by other operations.',
 'earliest':'Earliest recorded operation passing D ≥ 1 and E > 1 per view, not a proven onset or the strongest effect.',
 'later':'After each view’s first lead: its highest-priority displayed later event in a different group on the same affected barcode path. This is supporting context, not proof of cause.',
 'shared':'The exact operation passes both gates in every displayed view. The historical pools overlap.',
 'unresolved':'Highest observed D where matched-background excess E cannot be estimated. No combined priority is assigned.'}
TIERS={'supported':'Statistically supported','exploratory':'Exploratory','background_unavailable':'D only · background unavailable','below_screen':'Below D/E screen','not_scoreable':'Not scoreable'}
NOTES.update(supported='First D/E-qualified operation with a published adjusted p ≤ 0.05, over the entire scanned view. It is not proof of onset.',
             top='Highest published independent priority. Equal ranks are retained; a position is not workflow chronology.',
             exact='The identical recorded target event across views, including below-screen evidence. No substitute is used.')
NUM='d e p q auc mean_rank d_rank e_rank background_median background_q95 volume liquid_class elapsed_target elapsed_reference'.split()
INT='op rank tie_n n_affected n_surviving n_reference n_instruments n_cal n_bg'.split()
def esc(x):return html.escape('' if x is None else str(x),quote=True)
def fmt(x,n=2):return 'N/A' if x is None else f'{x:,.{n}f}'
def pval(x):return 'N/A' if x is None else f'{x:.5g}'
def equal(x,y):return x is y if None in (x,y) else math.isclose(float(x),float(y),rel_tol=1e-10,abs_tol=1e-13)
def text(x):return str(x or '').replace('_',' ')
def label(r):
    g=(r.get('group') or '').split('|'); s=g[1] if len(g)>1 and not g[1].startswith('Other:') else text(re.sub(r'_[0-9a-f]{12}$','…',r['step']))
    s=r.get("safe_step") or s
    vol=q.num(r.get('volume')); act={'aspirate':'aspiration','dispense':'dispense'}.get(r.get('operation'),r.get('operation') or 'operation')
    return s[:1].upper()+s[1:]+' · '+(f'{vol:g} µL ' if vol is not None else '')+act
def path(r,low):return 'Run-level target · no barcode attribution' if low else (r['material']+' '+r['path'].replace('barcode:','BC ')).strip() or 'Path unavailable'

def clockkey(r):return (math.inf if r['op'] is None else r['op'],r['op_id'])
def numbers_for(r,numbers):
    return numbers.get(r['op_id']) if r.get('op') is not None else None
def wfname(r,numbers):
    z=numbers_for(r,numbers)
    return f'Waveform {z[0]:,} of {z[1]:,}' if z else 'Waveform number unavailable'
def debug(r):return 'debug op '+(str(r['op']) if r['op'] is not None else 'unrecorded')
def jump(r,exact,numbers,branch):
    return (f'<button class="opbtn" type="button" data-branch="{esc(branch)}" data-jump-mode="exact" '
            f'data-jump="{exact[r["op_id"]]}" title="Compare this exact operation across views">{esc(wfname(r,numbers))} ↘</button>')

def data(src,pub,low):
    branch='low' if low else 'dropout'
    m=json.loads((pub/'qpm_v30_manifest.json').read_text())
    if src.resolve()!=Path(m['source_directory']).resolve() or not m[branch]:raise ValueError('Wrong source or trigger')
    if json.loads((src/'run_metadata.json').read_text())['observation_id']!=m['observation_id']:raise ValueError('Wrong source observation')
    names=('same_instrument','all_instruments') if low else tuple(LABEL)
    audit={v:{} for v in names}
    with gzip.open(pub/'qpm_dual_rank_audit.csv.gz','rt',encoding='utf8',newline='') as f:
        for r in csv.DictReader(f):
            if r['branch']!=branch:continue
            for k in NUM+INT:
                x=q.num(r.get(k));r[k]=int(x) if x is not None and k in INT else x
            store=audit[r['view']]
            if not r['op_id'] or r['op_id'] in store:raise ValueError('Missing or duplicate frozen operation ID')
            store[r['op_id']]=r
    views={}
    for v,byid in audit.items():
        vals=list(byid.values());n=m['ranked_counts'][branch][v]
        ranked=sorted((r for r in vals if r['rank'] is not None),key=lambda r:(r['rank'],*clockkey(r)))[:n]
        if len(ranked)!=n:raise ValueError('Incomplete released ranks')
        for a,r in zip(m['top'][branch][v],ranked):
            if any(a[k]!=r[k] for k in ('op','step','tier','tie_n','rank')) or any(not equal(a[k],r[k]) for k in ('d','e','q')):raise ValueError('Published rank mismatch')
        qual=[r for r in vals if r['tier'] in {'supported','exploratory'}]
        support=[r for r in qual if r['tier']=='supported']
        counts=dict(in_scope=len(vals),scored=sum(r['d'] is not None for r in vals),tested=sum(r['p'] is not None for r in vals),qualifying=len(qual))
        unknown=sorted((r for r in vals if r['tier']=='background_unavailable'),key=lambda r:(-r['d'],*clockkey(r)))[:5]
        views[v]=dict(ranked=ranked,earliest=min(qual,key=clockkey,default=None),supported=min(support,key=clockkey,default=None),unranked=unknown,counts=counts)
    return views,audit

def shared_order(ids,audit,names):
    ranks=defaultdict(list)
    for v in names:
        for metric in ('d','e'):
            ls=sorted(ids,key=lambda o:-audit[v][o][metric]);i=0
            while i<len(ls):
                j=i+1
                while j<len(ls) and audit[v][ls[i]][metric]==audit[v][ls[j]][metric]:j+=1
                for k in ls[i:j]:ranks[k].append((i+j+1)/2)
                i=j
    return sorted(ids,key=lambda o:(sum(ranks[o]),max(ranks[o]),audit[names[0]][o]['op'],o))

def modes(views,audit,low):
    names=list(views);first=names[0];qual={'exploratory','supported'}
    shared_ids=set.intersection(*[{o for o,r in audit[v].items() if r['tier'] in qual} for v in names])
    groups=defaultdict(list)
    for oid in shared_ids:
        for k in ('op','path','material','group','step','operation','volume','pipette'):
            if len({audit[v][oid][k] for v in names})!=1:raise ValueError('Inconsistent shared operation identity')
        groups[oid if low else audit[first][oid]['group'] or oid].append(oid)
    ids=shared_order([shared_order(x,audit,names)[0] for x in groups.values()],audit,names)
    gallery={k:{} for k in ROLES}
    for v,x in views.items():
        early=x['earliest'];rank=x['ranked']
        later=next((r for r in rank if early and r['op']>early['op'] and ((low and (r['step'],r['operation'])!=(early['step'],early['operation'])) or
                (not low and r['group']!=early['group'] and r['path']==early['path'] and r['material']==early['material']))),None)
        for role,rows in dict(independent=rank,matched=[audit[v].get(r['op_id']) for r in views[first]['ranked']],
                earliest=[early] if early else [],supported=[x['supported']] if x['supported'] else [],
                top=[r for r in rank if r['rank']==1],later=[later] if later else [],shared=[audit[v][i] for i in ids[:3]],unresolved=x['unranked']).items():
            gallery[role][v]=rows
    # Exact checks include every event in *any* displayed role, not just shared positives.
    targets={}
    for by in gallery.values():
        for ls in by.values():
            for r in ls:
                if r:
                    prev=targets.get(r['op_id'])
                    if prev and prev['op'] is not None and r['op'] is not None and prev['op']!=r['op']:
                        raise ValueError('Conflicting debug indices for exact target')
                    if not prev or r['op'] is not None:targets[r['op_id']]=r
    exact={r['op_id']:n for n,r in enumerate(sorted(targets.values(),key=clockkey),1)}
    for v in names:gallery['exact'][v]=[audit[v].get(o) for o in exact]
    return gallery,ids,exact

def group_curves(src,gids):
    """Load saved source curves for displayed groups only. Use the very same compatible path collapse as 0.30."""
    target=src/'qpm_operation_ledger.parquet'
    if not gids or not target.exists():return {},{}
    available=pq.ParquetFile(target).schema_arrow.names
    columns=list(dict.fromkeys(['group_id','operation_id','observed_profile','path_status','planned_order','location','pressure_unit','internal_context_verified',*q.MATCH_PHYS,*q.QUALITY]))
    if not set(columns)<=set(available):return {},{}
    frame=pq.read_table(target,columns=columns,filters=[('group_id','in',list(gids))],use_threads=False).to_pandas()
    groups={};targets={}
    for gid,fr in frame.groupby('group_id',sort=False):
        valid={q.label(r['operation_id']):r for r in fr.to_dict('records') if r.get('path_status') in ('failed','survivor') and q._eligible(r)}
        if not valid or not q._physical_group(list(valid.values())):continue
        paths=defaultdict(list);w={'affected_paths':[],'surviving_paths':[],'unit':q.label(next(iter(valid.values())).get('pressure_unit'))}
        for r in valid.values():paths[q._path(r)].append(r)
        for evs in paths.values():
            status={r['path_status'] for r in evs}
            if len(status)!=1:raise ValueError('Conflicting independent barcode classes in waveform source')
            cur=[q._curve(r.get('observed_profile')) for r in evs]
            for r,c in zip(evs,cur):
                if c is not None:targets[r['operation_id']]=c.tolist()
            if any(c is None for c in cur):continue
            w['affected_paths' if evs[0]['path_status']=='failed' else 'surviving_paths'].append(np.median(np.stack(cur),axis=0).tolist())
        for k in ('affected','surviving'):
            w[k]=np.median(np.stack(w[k+'_paths']),axis=0).tolist() if w[k+'_paths'] else None
        groups[gid]=w
    return groups,targets

def waves(src,gallery,low):
    need=defaultdict(dict)
    for by in gallery.values():
        for v,ls in by.items():
            for r in ls:
                if r:need[v][r['op_id']]=r
    gids={r['group'] for d in need.values() for r in d.values() if r['group']}
    groups,targets=({}, {}) if low else group_curves(src,gids)
    for v,rows in need.items():
        if v=='same_run':
            for oid,r in rows.items():
                g=groups.get(r['group'],{})
                r['wave']={**g,'target':targets.get(oid),'median':g.get('surviving'),'lower':None,'upper':None}
            continue
        prefix='cross_instrument' if v=='all_instruments' else v
        p=src/f'qpm_baseline_{prefix}_waveforms.parquet'
        t={}
        if p.is_file() and rows:
            df=q._parquet(p,['operation_id',*q.WFIELDS,*q.QUALITY],set(rows))
            t={str(x['operation_id']):x for x in df.to_dict('records') if q._eligible(x)}
        for oid,r in rows.items():
            z=t.get(oid,{});unit=q.label(z.get('reference_profile_unit'));g=groups.get(r['group'],{})
            w={k:g.get(k) for k in ('affected','surviving','affected_paths','surviving_paths') if g.get('unit') in q.RAW_UNITS and unit in q.RAW_UNITS}
            for k,c in [('target','observed'),('median','median'),('lower','q05'),('upper','q95')]:
                w[k]=q._list(z.get('reference_'+c+'_profile')) if k not in ('lower','upper') or (r.get('n_reference') or 0)>1 else None
            if not w['target'] and oid in targets and g.get('unit') in q.RAW_UNITS:
                # Draw the exact verified within-run curves descriptively; no missing history is synthesized.
                unit=g['unit'];w={**g,'target':targets[oid],'median':None,'lower':None,'upper':None,'path_only':True}
            r['wave']={**w,'unit':unit}

INK,MUTED,RUST,BLUE,GOLD,TEAL='#1d393b','#476163','#bb4b0c','#0875a6','#efdda9','#006c60'
def arrays(r):
    w=r.get('wave') or {}
    return [a for a in [w.get(k) for k in ('target','median','lower','upper','affected','surviving')]+(w.get('affected_paths') or [])+(w.get('surviving_paths') or []) if a]
def axis(vals):
    lo,hi=min(0,min(vals)),max(0,max(vals));raw=max(1e-6,hi-lo)/3.5;unit=10**math.floor(math.log10(raw))
    step=next(x*unit for x in (1,2,2.5,5,10) if x*unit>=raw);lo,hi=math.floor(lo/step)*step,math.ceil(hi/step)*step
    return lo,hi if hi>lo else lo+step,step
def svgtext(x,y,t,a='start'):
    return f'<text x="{x:g}" y="{y:g}" text-anchor="{a}" font-family="Arial,sans-serif" font-size="10" fill="{MUTED}">{esc(t)}</text>'
def svg(r,scale,v,low):
    w=r.get('wave') or {}; name=f'{LABEL[v]} · Op {r["op"]} · '+label(r); unit=w.get('unit');unit='baseline-centered sensor counts' if unit in q.RAW_UNITS else text(unit) or 'unit unavailable'
    out=[f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 340 149" role="img" aria-label="{esc(name)}"><title>{esc(name)}</title><desc>{esc(unit)} vs normalized command progress.</desc>']
    if not scale or not w.get('target'):return ''.join(out)+svgtext(170,78,'No compatible recorded waveform','middle')+'</svg>'
    lo,hi,step=scale;x0,x1,y0,y1=43,326,12,119
    def xy(a):return [(x0+i*(x1-x0)/(len(a)-1),y1-(n-lo)*(y1-y0)/(hi-lo)) for i,n in enumerate(a)]
    def pts(a):return ' '.join(f'{x:.2f},{y:.2f}' for x,y in a)
    def line(a,col,width,title,dash='',opacity=1):
        return f'<polyline points="{pts(xy(a))}" stroke="{col}" stroke-width="{width}" stroke-opacity="{opacity}" stroke-dasharray="{dash}" stroke-linejoin="round" fill="none"><title>{esc(title)}</title></polyline>' if a else ''
    if w.get('lower') and w.get('upper'):out.append(f'<polygon fill="{GOLD}" points="{pts(xy(w["lower"])+xy(w["upper"])[::-1])}"><title>Historical 5th–95th percentile</title></polygon>')
    for i in range(round((hi-lo)/step)+1):
        val=lo+i*step;y=y1-(val-lo)*(y1-y0)/(hi-lo)
        out+= [f'<line x1="{x0}" x2="{x1}" y1="{y:.2f}" y2="{y:.2f}" stroke="#dce7e0"/>',svgtext(x0-4,y+3,f'{val:.4g}','end')]
    for k,col,t in [('surviving_paths',BLUE,'Surviving path'),('affected_paths',RUST,'Affected path')]:
        for a in w.get(k) or []:out.append(line(a,col,1,t,opacity=.4))
    if v!='same_run':out.append(line(w.get('median'),INK,1.8,'Historical median','3 3'))
    out+=[line(w.get('surviving'),BLUE,2.2,'Surviving path median','7 3'),line(w.get('affected'),'#a9401e',2,'Affected path median','6 2 1 2'),
          line(w.get('target'),TEAL if low else RUST,2.6,'Exact target operation')]
    for x,t,a in ((x0,'0%','start'),((x0+x1)/2,'50%','middle'),(x1,'100%','end')):out.append(svgtext(x,138,t,a))
    return ''.join(out)+'</svg>'
def natural(s):
    return {'insufficient_disjoint_training_and_calibration_runs':'Too few disjoint fitting and calibration runs.',
            'pooled_raw_sensor_comparability_unverified':'Cross-instrument sensor comparability unverified; test withheld.',
            'disjoint_reference_fit_equal_size_good_run_block_maxima_pooled_amplitudes_assumed_comparable':'Disjoint fitting and calibration runs; comparability of cross-instrument amplitudes is assumed, not verified.',
            'disjoint_reference_fit_equal_size_good_run_block_maxima_exchangeability_assumed':'Disjoint reference and calibration blocks; block comparability is assumed.'}.get(s,text(s))
def card(v,r,scale,low,numbers,exact,branch,*,assumed=False):
    same=v=='same_run';w=r.get('wave') or {};corr='BH' if same else 'BY';test='Path-label permutation' if same else 'Split-conformal rank'
    rank=(f'Priority {int(r["rank"])}'+(' (tie)' if (r.get('tie_n') or 0)>1 else '')) if r.get('rank') else 'No independent priority assigned'
    b,top=r.get('background_median'),r.get('background_q95');digits=4 if b is not None and top is not None and 0<top-b<.01 else 2
    ref=('Historical baseline not used.' if same else (f'{fmt(r.get("n_reference"),0)} prior good runs · {fmt(r.get("n_instruments"),0)} instruments · {fmt(r.get("n_cal"),0)} calibration runs.' if r.get('n_reference') is not None else 'Compatible historical baseline unavailable.'))
    auc=f'<div class="auc"><b>Path AUC: {fmt(r.get("auc"))}</b> · {fmt(r.get("n_affected"),0)} affected / {fmt(r.get("n_surviving"),0)} surviving</div>' if same else ''
    status={'supported':'Passed the adjusted threshold.','tested_not_supported':'Tested; adjusted threshold not met.','not_testable':'Not testable.','adjustment_unavailable':'Adjustment unavailable.'}[r['test_status']]
    conditional='<div class="conditional">Joint BY under the pooled-amplitude assumption.</div>' if assumed and not same else ''
    if assumed and v=='all_instruments':conditional='<div class="conditional">Pooled amplitudes assumed comparable, not verified.</div>'
    badge=TIERS[r["tier"]]
    if assumed and not same and r['tier']=='supported':badge='Conditional statistical support'
    notes=[natural(r.get('test_reason')),natural(r.get('reason'))]
    if r.get('group_screen'):notes.append('Group screen: '+text(r['group_screen'])+'.')
    if r.get('d_rank') is not None:notes.append(f'D rank {fmt(r["d_rank"])} · E rank {fmt(r["e_rank"])} · mean rank {fmt(r["mean_rank"])}.')
    if same:notes.append('Path-label permutation tests waveform energy distance, not AUC.')
    unit=w.get('unit');unit='baseline-centered sensor counts' if unit in q.RAW_UNITS else text(unit) or 'unavailable'
    notes.extend([f'Waveform y: {unit}. Overlays: {len(w.get("affected_paths") or [])} affected and {len(w.get("surviving_paths") or [])} surviving paths.', 'Recorded step: '+str(r['step'])+'; operation ID: '+str(r['op_id'])+'.'])
    why=natural(r.get('test_reason')) if r.get('p') is None else ''
    z=numbers_for(r,numbers)
    return (f'<article class="card" data-view="{v}" data-op="{esc(r["op"])}" data-op-id="{esc(r["op_id"])}" data-waveform-number="{esc(z[0] if z else None)}"><div class="cardtop"><h3>{LABEL[v]}</h3><small class="badge {esc(r["tier"])}">{esc(badge)}</small></div>'
      f'<p class="muted">{esc(rank)} · {esc(path(r,low))}</p><h4>{jump(r,exact,numbers,branch)} · {esc(label(r))}</h4><small class="muted">{esc(debug(r))}</small>'+svg(r,scale,v,low)+
      ('<p class="meta">Only the target run’s paths are shown; no verified historical overlay is available.</p>' if w.get('path_only') else '')+
      f'<div class="scores"><b>Deviation D <strong>{fmt(r["d"])}</strong></b><b>Excess E <strong>{fmt(r["e"])}</strong></b></div>'+auc+
      f'<div class="test"><b>{test} · {corr}</b><br>p: <strong>{pval(r["p"])}</strong> · {corr}-adjusted p: <strong>{pval(r["q"])}</strong><div>{esc(status)} {esc(why)}</div>{conditional}</div>'
      f'<div class="meta">Background D: median {fmt(b,digits)} · 95th {fmt(top,digits)}.'+(' Narrow spread; E is sensitive to this estimate.' if digits==4 else '')+
      f'<br>{esc(ref)}</div><details><summary>Score details</summary>{esc(" ".join(t for t in notes if t))}</details></article>')
def empty(v,mode,counts,anchor):
    msgs={'independent':'No qualifying operation at this display position.','matched':'No compatible audit measurement for this exact anchor.',
          'earliest':'No observed operation passed both D/E gates.','supported':'No statistically supported deviation in this view.',
          'top':'No independently ranked qualifying operation at this position.','later':'No later distinct supporting operation met the display rule.',
          'shared':'No exact operation passed both gates in every view.','unresolved':'No D-only operation at this position.',
          'exact':'No compatible audit measurement for this exact operation.'}
    ctx=' '+anchor+'.' if anchor and mode in ('matched','exact') else ''
    return f'<article class="card unavailable" data-view="{v}"><div class="cardtop"><h3>{LABEL[v]}</h3><small>No qualifying entry</small></div><p>{esc(msgs[mode]+ctx)}</p><p class="meta">{counts["in_scope"]:,} in scope · {counts["scored"]:,} scored · {counts["qualifying"]:,} passed D/E. Missing evidence is not evidence of normal operation.</p></article>'

def overview(views,ids,audit,exact,numbers,branch,low):
    names=list(views);parts=['<div class="sharedtable"><table><caption>Evidence landmarks · click a waveform to match the exact operation</caption><thead><tr><th>Landmark</th>',
          ''.join('<th>'+LABEL[v]+'</th>' for v in names),'</tr></thead><tbody>']
    for key,title in [('earliest','First observed deviation'),('supported','First statistically supported deviation'),('top','Highest-ranked operation')]:
        parts.append('<tr><th scope="row">'+title+'</th>')
        for v,x in views.items():
            rows=[r for r in x['ranked'] if r['rank']==1] if key=='top' else ([x[key]] if x[key] else [])
            if not rows:
                parts.append('<td>'+('No statistically supported event' if key=='supported' else 'None qualified')+'</td>');continue
            ls=[]
            for r in rows:
                z=f'<small>{esc(debug(r))} · {esc(label(r))}<br>{esc(TIERS[r["tier"]])}'
                if r['q'] is not None:z+=f' · adjusted p {pval(r["q"])}'
                elif v=='same_run':z+=f' · {fmt(r.get("n_affected"),0)} affected / {fmt(r.get("n_surviving"),0)} surviving; not statistically established'
                if len(rows)>1:z+=' · tied priority'
                if key=='top' and v=='same_run' and x['supported'] and r['group'] and r['group']==x['supported']['group']:
                    z+=(' · Same waveform as the first supported finding.' if r['op_id']==x['supported']['op_id'] else
                        ' · Same workflow group as the first supported finding; not independent confirmation.')
                ls.append(jump(r,exact,numbers,branch)+z+'</small>')
            parts.append('<td>'+'<br>'.join(ls)+'</td>')
        parts.append('</tr>')
    parts.append('</tbody></table></div>')
    if not ids:
        parts.append('<p class="meta">No operation passed D/E in '+('both historical views.' if low else 'all three views.')+'</p>')
    else:
        parts.append('<div class="sharedtable"><table><caption>Shared operations · D / E</caption><thead><tr><th>Exact target</th>'+''.join(f'<th>{LABEL[v]}</th>' for v in names)+'</tr></thead><tbody>')
        for oid in ids[:3]:
            r=audit[names[0]][oid]
            parts.append('<tr><th>'+jump(r,exact,numbers,branch)+f'<small>{esc(debug(r))} · {esc(path(r,low))}</small></th>'+''.join(f'<td>{fmt(audit[v][oid]["d"])} / {fmt(audit[v][oid]["e"])}</td>' for v in names)+'</tr>')
        parts.append(f'</tbody></table></div><p class="meta">{min(len(ids),3)} of {len(ids)} shared '+('events' if low else 'workflow groups')+' shown. Agreement is not independent replication.</p>')
    return ''.join(parts)

def timeline(audit, exact, numbers, branch):
    """Show the chronology of displayed operations without inventing timestamps."""
    rows = {}
    for view in audit.values():
        for oid, row in view.items():
            if oid in exact and row.get('op') is not None:
                rows.setdefault(oid, row)
    ordered = sorted(rows.values(), key=clockkey)
    if not ordered:
        return '<section class="box"><h3>Workflow timeline and matched event</h3><p>No numbered operations are available for this scope.</p></section>'
    entries = []
    for row in ordered:
        entries.append('<li>' + jump(row, exact, numbers, branch) + ' <span>' + esc(debug(row)) +
                       ' · ' + esc(label(row)) + '</span></li>')
    return ('<section class="box workflow-timeline"><h3>Workflow timeline and matched event</h3>'
            '<p>Displayed operations are ordered by debug index. Select a waveform to compare the exact operation across available views; chronology does not establish cause.</p>'
            '<ol>' + ''.join(entries) + '</ol></section>')

def methods(rows,views,low):
    seen={};positions=defaultdict(list)
    for r in rows:
        key=r['view'],r['op_id'];seen[key]=r;positions[key].append(f'{ROLES[r["display"]]} {r["position"]}')
    head=['View · operation','Panel / position','D','E','Path AUC','p','Adjusted p','Evidence']
    out=['<p><b>Scope coverage.</b> '+' · '.join(f'{LABEL[v]}: {s["counts"]["in_scope"]:,} in scope, {s["counts"]["tested"]:,} tested, {s["counts"]["qualifying"]:,} past D/E' for v,s in views.items())+'.</p>',
         '<p>Ranking requires D ≥ 1 and E &gt; 1. Supported findings (adjusted p ≤ 0.05) precede exploratory leads. D and E midranks are averaged within each tier; ties are preserved. Rankings prioritize investigation, not causes.</p>']
    if not low:out.append('<p>Same-run AUC measures path separation; permutation p tests waveform energy distance (BH within material before selection). Each requires at least three eligible independent affected and surviving paths per group. Same-run E uses leave-one-surviving-path-out D. Plots distinguish the exact target operation from its affected-path group median.</p>')
    out.extend(['<p>Historical E uses prior good physical runs. Split-calibration p uses disjoint fitting and calibration runs when comparable; BY covers the full family across both historical pools before selection. The pools overlap. The shared list uses ordinal D/E across exact common operations; it does not pool p-values.</p>',
       '<div class="tablewrap"><table><caption>Evidence statistics by operation and view</caption><thead><tr>',''.join('<th>'+x+'</th>' for x in head),'</tr></thead><tbody>'])
    for k,r in seen.items():
        wave=(f'Waveform {r["waveform_number"]:,} of {r["waveform_total"]:,}' if r['waveform_number'] else 'Waveform number unavailable')
        a=[LABEL[k[0]]+' · '+wave+' · '+debug(r),'; '.join(positions[k]),fmt(r['d']),fmt(r['e']),fmt(r['auc']) if k[0]=='same_run' else 'Not applicable',pval(r['p']),pval(r['q']),TIERS[r['tier']]]
        out.append('<tr>'+''.join('<td>'+esc(t)+'</td>' for t in a)+'</tr>')
    return ''.join(out)+'</tbody></table></div>'

STATS_FIELDS=('op','op_id','step','stage','path','material','operation','volume','pipette','location','group','d','e','d_rank','e_rank',
              'mean_rank','rank','tie_n','tier','auc','p','q','test_status','test_reason','n_affected','n_surviving',
              'n_reference','n_instruments','n_cal','n_bg','background_median','background_q95','mask','reason','elapsed_target','elapsed_reference')

def render(src,published,low=False,numbers=None,branch_id='barcode',*,assumed=False,prepared=None):
    """Return offline evidence browser, overview, methods, and displayed immutable-audit rows."""
    if not re.fullmatch(r'[a-z][a-z0-9_-]*',branch_id):raise ValueError('Unsafe branch ID')
    src,published=Path(src),Path(published);numbers={} if numbers is None else numbers
    views,audit=prepared if prepared is not None else data(src,published,low)
    names=list(views);gallery,ids,exact=modes(views,audit,low)
    waves(src,gallery,low)
    notes=dict(NOTES)
    if low:
        notes.update(matched='Same-instrument priorities anchor both historical cards to the exact same target operation; no barcode-specific pattern is implied.',
                     later='Later, independently ranked operation in a different workflow step or command. It is not proof of a causal chain.')
    sizes={k:max(1,max(len(s) for s in by.values())) for k,by in gallery.items()}
    buttons=''.join(f'<button type="button" data-branch="{branch_id}" data-role-button="{k}" aria-pressed="{str(k=="independent").lower()}" data-note="{esc(notes[k])}">{esc(t)}</button>' for k,t in ROLES.items())
    slots=''.join(f'<button type="button" data-branch="{branch_id}" data-slot-button="{n}" aria-label="Display position {n}" aria-pressed="{str(n==1).lower()}">{n}</button>' for n in range(1,max(sizes.values())+1))
    legend=('<b style="color:#006c60">━ exact target</b>' if low else '<b style="color:#bb4b0c">━ affected target</b><b style="color:#a9401e">┄ affected median</b><b style="color:#0875a6">┄ surviving median</b>')+' <b>·· historical median</b> <b style="color:#785f19">▰ historical 5th–95th</b>'
    heading='Low-performance QPM evidence' if low else 'Barcode dropout / imbalance QPM evidence'
    out=[f'<section id="evidence-{branch_id}" data-qpm-branch="{branch_id}"><div class="titlebar"><h2>{heading}</h2></div>' + timeline(audit, exact, numbers, branch_id) + f'<h3>Workflow evidence explorer</h3><div class="tabs" aria-label="Evidence view">{buttons}</div><div class="tools"><span class="meta">Display position</span><div class="ranks">{slots}</div></div><p class="desc" id="explain-{branch_id}" data-explain="" aria-live="polite">{esc(notes["independent"])}</p><div class="legend">QPM response (y) vs. normalized operation progress (x) · {legend}</div>']
    stats=[];branch='low' if low else 'dropout'
    for mode,by in gallery.items():
        for i in range(sizes[mode]):
            active={v:ls[i] for v,ls in by.items() if i<len(ls) and ls[i]}
            vals=defaultdict(list);keys={}
            for v,r in active.items():
                unit=(r.get('wave') or {}).get('unit');keys[v]=(r['op_id'],'raw' if unit in q.RAW_UNITS else unit)
                vals[keys[v]].extend(x for a in arrays(r) for x in a)
            hidden='' if mode=='independent' and i==0 else ' hidden';cls='cards two' if low else 'cards'
            out.append(f'<div class="{cls}" data-panel="{mode}" data-slot="{i+1}"{hidden}>')
            for v in names:
                r=active.get(v)
                if r is None:
                    anchor=next(iter(active.values()),None)
                    out.append(empty(v,mode,views[v]['counts'],wfname(anchor,numbers)+' · '+debug(anchor) if anchor else ''))
                    continue
                val=vals[keys[v]];out.append(card(v,r,axis(val) if val else None,low,numbers,exact,branch_id,assumed=assumed))
                z=numbers_for(r,numbers)
                stats.append(dict(branch=branch,display=mode,position=i+1,view=v,display_step=label(r),
                                  waveform_number=z[0] if z else None,waveform_total=z[1] if z else None,
                                  **{k:r.get(k) for k in STATS_FIELDS}))
                if assumed:stats[-1]['pooled_sensor_comparability_policy']='assume_comparable'
            out.append('</div>')
    out.append('<p class="callout">D measures waveform difference; E &gt; 1 exceeds the observed background 95th percentile, not a significance threshold. Numbers identify retained waveforms, not clinical outcomes or evidence ranks. The historical pools overlap. '+('No barcode-specific cause is inferred.' if low else 'Thin lines are individual paths; bold lines identify medians and the exact target. Repeated transfers in a group share a group-level same-run test.')+'</p></section>')
    return ''.join(out),overview(views,ids,audit,exact,numbers,branch_id,low),methods(stats,views,low),stats
