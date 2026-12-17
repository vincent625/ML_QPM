"""Reproducible, resumable private numeric trace cache used by the flow overlay."""
import csv
from collections import Counter
from concurrent.futures import ProcessPoolExecutor,as_completed
import hashlib
import json
import sys
from pathlib import Path
from evidence_release.common import mkdir, atomic, checked, need, sha
from . import flow_inputs as inputs

ROOT=Path(__file__).resolve().parents[1]
PROJECT=ROOT.parent
BANK=PROJECT.parent/'reference_banks/20261201_fleet_combined'
CACHE=ROOT/'flow_trace_cache'
sys.path.insert(0,str(PROJECT))
import qpm_flow_series as reader

def roster():
    metrics=inputs.load_inputs()
    manifest=json.loads(inputs._bytes(BANK/'reference_bank_manifest.json',inputs.BANK))
    def table(name,key='observation_id'):
        return inputs._csv(inputs._bytes(BANK/name,manifest['artifacts'][name]['sha256']),key)
    qual=table('waveform_reference_qualification.csv')
    core=table('reference_observations.csv')
    manifest_map=table('csa_transfer_manifest.csv','archive_id')
    n=PROJECT/inputs.STUDY/'flow_numeric.csv'
    numeric=inputs._csv(inputs._bytes(n,inputs.PINNED[inputs.STUDY+'/flow_numeric.csv']))
    targets={}
    for oid,r in metrics.items():
        if r['status']!='ok':continue
        q=qual[oid]
        if r['mean']>=45*r['active_lanes'] and q['reference_eligible']!='True':continue
        obs=core[oid]; src=manifest_map[obs['archive_id']]
        need(q['physical_run_id']==r['physical_run_id'] and q['archive_id']==obs['archive_id']
             and r['archive_sha256']==src['sha256'],'Target identity mismatch')
        targets[oid]=(src['local_path'],r['archive_sha256'],r['mean'],numeric[oid]['std'])
    return targets,core,qual,metrics

def one(task):
    oid,params,digest=task
    dst=CACHE/(oid+'.json')
    key=dict(observation_id=oid,sha256=params[1],reader=digest)
    if dst.exists():
        prev=json.loads(checked(dst).read_bytes())
        if all(prev.get(k)==v for k,v in key.items()) and prev.get('status')=='ok':
            return 'ok'
    try:
        series=reader.verified_trace(*params)
        result=dict(key,status='ok',rates=series)
    except ValueError as exc:
        label=str(exc) if str(exc) in ('size','layout','index','invalid_rate','mean','std','archive','digest','members','ambiguous','path','member','missing') else 'invalid'
        result=dict(key,status=label)
    except Exception as exc:
        result=dict(key,status=type(exc).__name__)
    atomic(dst,json.dumps(result,allow_nan=False,separators=(',',':')).encode())
    return result['status']

if __name__=='__main__':
    targets,_,_,_=roster()
    mkdir(CACHE)
    digest=sha(Path(reader.__file__))
    print('Selected',len(targets),flush=True)
    counts=Counter()
    with ProcessPoolExecutor(max_workers=28) as pool:
        tasks=[pool.submit(one,(oid,t,digest)) for oid,t in targets.items()]
        for i,f in enumerate(as_completed(tasks),1):
            counts[f.result()]+=1
            if i%40==0 or i==len(tasks):print(i,dict(counts),flush=True)
