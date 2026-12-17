"""Read retained CSA originals for all additional metrics, using verified supplements."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import hashlib
import json
import os
from pathlib import Path
import time
import build_extra_sources as b

FULL = b.OUT / 'full'
PREVIOUS = 'a73917ada1a53bfa64d20fbd9f606d5f2f0442e7c2f464b40025dbf23d4b76d7'

def main():
    os.umask(0o077)
    import train_multimodal_csa,train_expanded_csa_outcomes
    started = time.monotonic()
    ref, qual, _, _, supplement = b.roster()
    assets = json.loads(b.verified(b.B/'reference_bank_manifest.json', b.PIN))['artifacts']
    m = 'csa_transfer_manifest.csv'
    trans = b.table(b.verified(b.B/m, assets[m]['sha256']), 'archive_id')
    prev = {r['observation_id']: r for r in map(json.loads, b.verified(b.OUT/'metrics.jsonl', PREVIOUS).splitlines())}
    tasks = []
    reused = {t[0] for t in supplement}
    records = {t[0]: b.supplement(t) for t in supplement}
    b.require(len(records)==719 and all(records[i]==prev[i] for i in records), 'unsealed previous inputs')
    b.CACHE = FULL / 'decoded'
    b.CACHE.mkdir(mode=0o700, parents=True, exist_ok=True)
    b.require(not (FULL/'manifest.json').exists(), 'already sealed')
    for oid,r in ref.items():
        if oid not in reused:
            tr = trans[r['archive_id']]
            lanes = b.src.lane_ids(qual[oid]['evaluated_lane_tokens'].split('_'))
            tasks.append((oid,tr['local_path'],r['archive_sha256'],lanes))
    b.require(len(tasks)==2019,'unexpected roster')
    print('Decoding',len(tasks),'GB',round(sum(Path(t[1]).stat().st_size for t in tasks)/1e9,2),flush=True)
    failures = []
    with ProcessPoolExecutor(max_workers=20) as pool:
        jobs={pool.submit(b.supplement,t):t[0] for t in tasks}
        for i,f in enumerate(as_completed(jobs),1):
            try:
                record=f.result()
                b.require(record['observation_id']==jobs[f], 'misaligned input')
                records[jobs[f]]=record
            except Exception as exc:
                print('Failed',jobs[f],type(exc).__name__,flush=True)
                failures.append(jobs[f])
            if i%50==0 or i==len(jobs):
                print('Decoded',i,round(time.monotonic()-started,1),'failed',len(failures),flush=True)
    b.require(not failures and set(records)==set(ref),'incomplete')
    counts=Counter()
    delta=Counter()
    for oid,r in records.items():
        b.require(r['archive_sha256']==ref[oid]['archive_sha256'], 'invalid archive identity')
        b.require((r['contrast'] is None)==(r['signature'] is None),'image signature mismatch')
        counts.update(k for k in ['int75','contrast','middle_g'] if r[k] is not None)
        counts.update([r['vacuum_state']])
        for key,x in r.items():
            y=prev[oid][key]
            if x==y or (isinstance(x,float) and isinstance(y,float) and abs(x-y)<1e-8):
                continue
            delta[key+'_'+('gained' if y is None else 'lost' if x is None else 'changed')]+=1
    data=''.join(json.dumps(records[i],sort_keys=True,allow_nan=False,separators=(',',':'))+'\n' for i in sorted(records)).encode()
    spec=dict(n=len(records),schema=b.SCHEMA,sha256=hashlib.sha256(data).hexdigest(),bank_sha256=b.PIN,
              extractor_sha256=b.EXTRACTOR,coverage=dict(counts),reviewed=0,newly_decoded=len(records),
              previous_sha256=PREVIOUS,direct_supplement=len(reused),direct_remaining=len(tasks),
              changes_from_partial=dict(delta))
    b.publish(FULL/'metrics.jsonl',data)
    b.publish(FULL/'manifest.json',(json.dumps(spec,sort_keys=True,indent=2)+'\n').encode())
    print('Ready',spec,flush=True)

if __name__=='__main__':
    main()
