"""Use original numeric outputs only, not plugin plots. Never extract files to disk."""
import csv, json, io, tarfile, math, hashlib, os
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
from collections import Counter
import pyarrow.parquet as pq
OUT=Path(__file__).resolve().parent
PROJECT=OUT.parent
BANK=PROJECT.parent/'reference_banks/20261201_fleet_combined'
def rows(path):
    with path.open() as f: return list(csv.DictReader(f))
R=rows(BANK/'reference_observations.csv')
M={r['archive_id']:r for r in rows(BANK/'csa_transfer_manifest.csv')}
K=['mean','std','outliers','perc_outliers','true_active','avg_per_lane']
PRE='plugin.valkyrie_workflow.structured.results_flow_rate_'
def num(x):
    try:
        v=float(x)
        return v if math.isfinite(v) else None
    except (TypeError,ValueError): return None
def source(row):
    i=row['archive_id'];m=M[i]
    assert row['archive_sha256']==m['sha256'] and len(row['archive_sha256'])==64
    return Path(m['local_path'])
def pull(row):
    rec=dict(observation_id=row['observation_id'],archive_id=row['archive_id'],origin='archive',status='no_workflow_results')
    try:
        p=source(row)
        if p.stat().st_size != int(M[row['archive_id']]['size_bytes']):raise ValueError('file size')
        with p.open('rb') as h: raw=h.read()
        if hashlib.sha256(raw).hexdigest()!=row['archive_sha256']:raise ValueError('hash mismatch')
        with tarfile.open(fileobj=io.BytesIO(raw),mode='r:xz') as t:
            for f in t:
                if f.name.lower().strip('./').endswith('valkyrieworkflow/results.json') and f.isfile() and f.size<20_000_000:
                    data=json.loads(t.extractfile(f).read()).get('flow_rate') or {}
                    rec.update({k:num(data.get(k)) for k in K})
                    rec['status']='ok' if rec['perc_outliers'] is not None else 'no_metric'
                    break
    except Exception as e:
        rec['status']=type(e).__name__
    return rec
def key(x):return x['observation_id'],x['archive_id']
if __name__=='__main__':
    p=pq.ParquetFile(PROJECT/'expanded_csa_outcomes_20261027/training_dataset.parquet')
    old={key(a):dict(observation_id=a['observation_id'],archive_id=a['archive_id'],origin='numeric_cache',status='ok' if num(a[PRE+'perc_outliers']) is not None else 'no_cached_metric',
        **{k:num(a[PRE+k]) for k in K}) for a in p.read(columns=['observation_id','archive_id']+[PRE+k for k in K]).to_pylist()}
    assert len(set(key(r) for r in R))==len(R)
    q=[r for r in R if key(r) not in old]
    check=[r for r in R if key(r) in old and old[key(r)]['status']=='ok'][::120]
    print('unmatched',len(q),'sample check',len(check),'max MB',max(int(M[r['archive_id']]['size_bytes']) for r in q)/1e6,flush=True)
    recs={key(r):old[key(r)] for r in R if key(r) in old}
    f=OUT/'additional_observations.csv'
    fields=['observation_id','archive_id','origin','status']+K
    with f.open('w',newline='') as stream,ThreadPoolExecutor(22) as pool:
        w=csv.DictWriter(stream,fieldnames=fields);w.writeheader()
        tasks=[pool.submit(pull,r) for r in check+q]
        for n,item in enumerate(as_completed(tasks),1):
            x=item.result();w.writerow(x)
            if key(x) in old:
                if x['perc_outliers']!=old[key(x)]['perc_outliers']:print('validation disagreement',key(x),flush=True)
            else:recs[key(x)]=x
            if n%50==0 or n==len(tasks):stream.flush();print(n,Counter(v['status'] for v in recs.values()),flush=True)
    assert len(recs)==len(R)
    with (OUT/'flow_numeric.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        for r in R:w.writerow(recs[key(r)])
