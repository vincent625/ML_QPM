"""Trace views for the descriptive low-flow screen. No influence on scoring."""
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re

import numpy as np
from qpm_flow_series import verified_trace
from qpm_flow_trace_chart import render_chart

ROOT = Path(__file__).resolve().parent
FLEET = ROOT/'combined_fleet_refresh_20261201'
EDITION = FLEET/'trace_fleet_reports'
DONORS = 'flow_trace_donors.json'
FLAGS = ('high','medium','low')


def utc(raw):
    try:
        d=datetime.fromisoformat(str(raw).replace('Z','+00:00'))
        if d.tzinfo is not None:
            return d.astimezone(timezone.utc).isoformat()
    except (ValueError, OverflowError):
        pass
    return ''


def positions(tokens):
    parts=str(tokens).split('_')
    return set(parts) if len(parts)==len(set(parts)) and set(parts)<=set('1234') else set()


def context(core, screen, active, siblings=()):
    lanes=positions(screen.get('evaluated_lane_tokens'))
    if active==4:
        lanes=set('1234')
    elif len(lanes)<active:
        lanes.update(siblings)
    if len(lanes)!=active:
        lanes=set()
    chip=str(screen.get('chip_type','')).strip().upper()
    order=str(core.get('ion_params_00.flow_order','')).strip().upper()
    try:
        n=float(core['ion_params_00.flows'])
        count=int(n) if n.is_integer() and 1<n<=25000 else 0
    except (ValueError,TypeError,KeyError,OverflowError):
        count=0
    reseq=str(core.get('planned_run.object_resequencing','')).strip().lower()
    return dict(run=core['physical_run_id'],date=utc(core.get('run_start_time')),
                chip=chip if chip in ('GX5','GX7','GX8','GX9') else '',
                reseq=reseq if reseq in ('true','false') else '',
                lanes='_'.join(sorted(lanes)),count=count,
                order=order if re.fullmatch('[ACGT]+',order) else '',active=active)


def matches(target,donors):
    """Exact physical positions; one curve per prior physical run, never per archive."""
    keys=('chip','lanes','count','order','active','reseq')
    if not target.get('date') or not all(target.get(k) for k in keys):
        return []
    selected={}
    for d in donors:
        if d['run']==target['run'] or not d['date'] or d['date']>=target['date']:continue
        if all(d[k]==target[k] for k in keys):
            selected.setdefault(d['run'],d)
    return list(selected.values())


def summarize(refs):
    if not refs:return None,None,None
    arr=np.array([r['rates'] for r in refs],dtype=float)
    med=np.median(arr,axis=0).tolist()
    if len(refs)<8:return med,None,None
    lo,hi=np.percentile(arr,[5,95],axis=0)
    return med,lo.tolist(),hi.tolist()


def comparison(ctx,values,donors,reason='',source='flowRate/flowRate.csv'):
    n=len(values) if values else 0
    audit=dict(status='unavailable',points=n,source=source,peers=0,peer_ids=[],lanes=ctx.get('lanes',''))
    if not values:
        msg={'index':'The recording has gaps or repeated flow indices.',
             'mean':'The recorded series does not reproduce the reported mean.',
             'std':'The recorded series does not reproduce the reported spread.',
             'missing':'No original flow series was found.',
             'digest':'The source archive could not be verified.',
             'reseq':'No complete series covering both sequencing passes could be verified.'}
        audit['reason']=reason if reason in msg else 'unavailable'
        return ('<aside id="flow-trace" style="margin:.7rem 0;color:#40575a">'
                '<b>Trace unavailable.</b> '+msg.get(reason,'No verified flow series was available.')+
                ' The mean screen is shown separately.</aside>'),audit
    planned=ctx.get('count',0)*(2 if ctx.get('reseq')=='true' else 1)
    peers=matches(ctx,donors) if planned==n else []
    peers=[p for p in peers if len(p['rates'])==n]
    med,lo,hi=summarize(peers)
    k=len(peers)
    lane_label=ctx.get('lanes','').replace('_',', ')
    lane_label=('Lane '+lane_label if len(lane_label)==1 else 'Lanes '+lane_label) if lane_label else 'Lane set unknown'
    audit.update(status='matched' if k else 'target_only',peers=k,peer_ids=[p['run'] for p in peers],
                 band=lo is not None)
    if peers:
        description=(f'{ctx["chip"]} · {lane_label} · {k} earlier qualifying run{"s" if k!=1 else ""}'
                     f' from {len({p["instrument"] for p in peers})} instrument{"s" if len({p["instrument"] for p in peers})!=1 else ""}.')
        if k==1:
            description+=' One reference trace only; variability is unknown.'
        elif k<8:
            description+=' Limited history; no percentile band.'
    elif planned and planned!=n:
        description=f'{lane_label} · Recorded {n:,} flows; planned {planned:,}. No reference overlaid.'
    else:
        description=lane_label+' · No verified earlier match. Only the recorded trace is shown.'
    notes=('Pointwise median at each flow, matched on chip, active lane positions, flow count, order and resequencing mode. '
           if peers else '')
    if ctx.get('active',1)>1:
        notes+='Run-wide rate across active lanes, not a measurement of one lane. '
    if ctx.get('reseq')=='true':
        notes+='Two passes in order. '
    return ('<section class="panel" id="flow-trace" style="margin:.6rem 0;padding:1rem;background:white;'
            'border-radius:10px;border:1px solid #cedbd2;min-width:0;overflow-wrap:anywhere">'
            '<h2 style="font-size:1.1rem;margin:0">Sequencing flow trace</h2>'
            '<p style="font-size:.92rem;margin:.3rem 0">'+description+'</p>'
            +render_chart(values,med,lo,hi)+
            '<p style="font-size:.82rem;margin:.3rem 0;color:#45625f">'+notes+
            f'Source: {source} · {n:,} flows. Raw rates, before division by active lanes.</p></section>'),audit


def extract_live(path,sha,mean,ctx):
    from qpm_flow_log import log_trace
    reseq=ctx.get('reseq')=='true'
    count=ctx.get('count',0)
    if not reseq:
        try:
            v=verified_trace(path,sha,mean)
            if not count or len(v)==count:return v,'flowRate/flowRate.csv'
        except ValueError as exc:
            if str(exc) not in ('missing','index','mean','std','layout'):raise
    return log_trace(path,sha,mean,None,count,reseq),'explog_final.txt · acquisition FR'


def reference_sha():
    """Only consume the signed donor file from the locally activated edition."""
    try:
        ticket=json.loads((FLEET/'release_control'/'trace_presentation_activated.json').read_bytes())
        if (FLEET/'release_control'/'trace_presentation_restored.json').exists():return None
        seal=(EDITION/'trace_complete.json').read_bytes()
        if hashlib.sha256(seal).hexdigest()!=ticket['trace_seal_sha256']:return None
        expected=json.loads(seal)['files'][DONORS]
        if hashlib.sha256((EDITION/DONORS).read_bytes()).hexdigest()==expected:return expected
    except (KeyError,TypeError,ValueError,OSError):
        pass
    return None


def live_trace(project,meta,screen,flow,path,sha):
    import pyarrow.parquet as pq
    ctx={}
    try:
        cols=['physical_run_id','observation_id','run_start_time','ion_params_00.flow_order',
              'ion_params_00.flows','planned_run.object_resequencing']
        file=Path(project)/'csa_ml_dataset.parquet'
        available=set(pq.read_schema(file).names)
        rows=pq.read_table(file,columns=[k for k in cols if k in available],
                           filters=[('observation_id','=',meta['observation_id'])]).to_pylist()
        if len(rows)==1 and rows[0]['physical_run_id']==meta['physical_run_id']:
            ctx=context(rows[0],screen,flow['active_lanes'])
    except (ValueError,KeyError,TypeError,OSError):
        pass
    try:
        rates,source=extract_live(path,sha,flow['mean'],ctx)
    except Exception:
        return comparison(ctx,None,[],'reseq' if ctx.get('reseq')=='true' else 'missing')
    refs=[]
    try:
        ref=reference_sha()
        if ref:
            content=(EDITION/DONORS).read_bytes()
            if hashlib.sha256(content).hexdigest()==ref:
                refs=json.loads(content)
    except (ValueError,KeyError,TypeError,OSError):
        pass
    return comparison(ctx,rates,refs,source=source)
