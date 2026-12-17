"""Use one independently qualified trace per physical run, without imputing missing scopes."""
from collections import defaultdict
import json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import statistics
import math
from . import trace_extract as extract, trace_recover as fallback
from evidence_release.common import checked, need, sha
import qpm_flow_trace as trace

def load():
    targets,core,qual,metrics=extract.roster()
    siblings=defaultdict(set)
    for oid,r in qual.items():
        siblings[r['physical_run_id']].update(trace.positions(r['evaluated_lane_tokens']))
    reader=sha(Path(extract.reader.__file__))
    logs=sha(Path(fallback.qpm_flow_log.__file__))
    def record(oid):
        row=core[oid]; q=qual[oid]; p=targets[oid]
        ctx=trace.context(row,q,metrics[oid]['active_lanes'],siblings[row['physical_run_id']])
        n,reseq=fallback.spec(row)
        def get(folder,digest):
            d=json.loads(checked(folder/(oid+'.json')).read_bytes())
            need(d['observation_id']==oid and d['reader']==digest and d['sha256']==p[1], 'Trace identity mismatch: '+oid)
            need(d['status'] in {'ok','missing','index','mean','std','layout','ambiguous'},'Trace extraction failed: '+oid)
            return d
        data=get(extract.CACHE,reader)
        source='flowRate/flowRate.csv'
        if reseq or data['status']!='ok' or len(data['rates'])!=n:
            data=get(fallback.LOGS,logs)
            source='explog_final.txt · acquisition FR'
        values=data.get('rates')
        if data['status']=='ok':
            need((len(values)==2*n if reseq else 2<=len(values)<=25000) and all(math.isfinite(x) for x in values)
                 and math.isclose(statistics.fmean(values),p[2],rel_tol=1e-6,abs_tol=1e-5)
                 and (not p[3] or math.isclose(statistics.pstdev(values),float(p[3]),rel_tol=1e-6,abs_tol=1e-5)),
                 'Flow series disagrees with the independently checked summary: '+oid)
        return oid,dict(ctx=ctx,values=values,source=source,reason=data['status'])
    with ThreadPoolExecutor(max_workers=10) as workers:
        details=dict(workers.map(record,sorted(targets)))
    donors={}
    rejected=set()
    for oid,item in details.items():
        meta=item['ctx']
        pid=meta['run']
        if qual[oid]['reference_eligible']!='True' or not item['values'] or not all(meta.values()):continue
        if len(item['values'])!=meta['count']*(2 if meta['reseq']=='true' else 1):continue
        d=dict(meta,rates=item['values'],instrument=core[oid]['instrument_id'])
        if pid in donors and donors[pid]!=d:
            rejected.add(pid)
        else:donors[pid]=d
    refs=[v for k,v in sorted(donors.items()) if k not in rejected]
    need(refs,'No verified reference traces')
    return metrics,details,refs
