"""Verify sequencing FR entries for scopes without a complete CSV trace."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
from .trace_extract import ROOT,CACHE,roster,sha,checked,mkdir,atomic
import qpm_flow_log

LOGS=ROOT/'flow_trace_log_cache'

def recover(task):
    oid,params,count,reseq,digest=task
    dst=LOGS/(oid+'.json')
    key=dict(observation_id=oid,sha256=params[1],reader=digest)
    if dst.exists():
        prev=json.loads(checked(dst).read_bytes())
        if all(prev.get(k)==v for k,v in key.items()) and prev.get('status')=='ok':
            return 'ok'
    try:
        series=qpm_flow_log.log_trace(*params,count,reseq)
        result=dict(key,status='ok',rates=series)
    except ValueError as exc:
        label=str(exc) if str(exc) in ('size','mean','std','digest','members','ambiguous','missing') else 'invalid'
        result=dict(key,status=label)
    atomic(dst,json.dumps(result,allow_nan=False,separators=(',',':')).encode())
    return result['status']

def spec(rec):
    count=int(float(rec['ion_params_00.flows']))
    reseq=rec['planned_run.object_resequencing'].lower()=='true'
    return count,reseq

if __name__=='__main__':
    targets,core,_,_=roster()
    mkdir(LOGS)
    digest=sha(Path(qpm_flow_log.__file__))
    todo=[]
    for oid,t in targets.items():
        count,reseq=spec(core[oid])
        src=CACHE/(oid+'.json')
        if not reseq and not src.exists():continue
        if not reseq:
            data=json.loads(checked(src).read_bytes())
            if data['status']=='ok' and len(data['rates'])==count:continue
        todo.append((oid,t,count,reseq,digest))
    print('Selected',len(todo),flush=True)
    counts=Counter()
    with ProcessPoolExecutor(max_workers=12) as pool:
        for i,f in enumerate(as_completed([pool.submit(recover,t) for t in todo]),1):
            counts[f.result()]+=1
            if i%20==0 or i==len(todo):print(i,dict(counts),flush=True)
