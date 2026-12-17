"""Build once for the checked December fleet. No mutations in the reference bank."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import argparse
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import time
import qpm_extra_sources as src

P=Path(__file__).resolve().parent
B=P.parent/'reference_banks/20261201_fleet_combined'
A=P/'vacuum_csa_review_20261215'
S=P/'expanded_csa_outcomes_20261027_gx8_v2'
OUT=P/'combined_fleet_refresh_20261201/extra_inputs'
CACHE=OUT/'supplement'
PIN='3bc0ad1c4e615114e3e8bdd4923ada733849d6b3c18a074590d4c52b2f69c78a'
EXTRACTOR=hashlib.sha256(Path(src.__file__).read_bytes()).hexdigest()
SCHEMA='qpm-extra-sources-v1'
# Distinct exports share each logical observation ID with the October study.
# Decode these two retained archives from source, never reuse by ID alone.
def _retained_reexports():
    # Only needed when reusing legacy supplements. The roster consumer
    # always selects all primary archives, never these historical exceptions.
    path = OUT / "reexports.local.json"
    if not path.exists():
        return None
    ids = json.loads(path.read_text())
    require(isinstance(ids,list) and len(ids) == len(set(ids)) == 2 and
            all(re.fullmatch("obs_[a-f0-9]{12}", x) for x in ids), "Invalid private re-export list")
    return frozenset(ids)


def require(x, why):
    if not x:
        raise ValueError(why)

def verified(path,digest):
    require(path.is_file() and not path.is_symlink(),'invalid input')
    content=path.read_bytes()
    require(hashlib.sha256(content).hexdigest()==digest,'input digest mismatch')
    return content

def table(content,key):
    rows=list(csv.DictReader(io.StringIO(content.decode('utf-8-sig'))))
    index={r[key]:r for r in rows}
    require(len(index)==len(rows),'duplicate input')
    return index

def roster(*, all_primary=False):
    mf=json.loads(verified(B/'reference_bank_manifest.json',PIN))['artifacts']
    def read(n):return verified(B/n,mf[n]['sha256'])
    ref=table(read('reference_observations.csv'),'observation_id')
    qual=table(read('csa_reference_qualification.csv'),'observation_id')
    trans=table(read('csa_transfer_manifest.csv'),'archive_id')
    snap=json.loads(verified(A/'vacuum_inputs/complete.json','d6f459b4526333ae1ea2311ccaebe85c2b1cbb7f6d742bd5c026d91b3275e1ca'))
    require(snap['bank_sha256']==PIN,'wrong bank')
    sub=table(verified(A/'vacuum_inputs/coverage.csv',snap['csv_sha256']['coverage.csv']),'observation_id')
    require(len(sub)==2021 and len(ref)==2738 and set(sub)<=set(ref)==set(qual),'roster mismatch')
    reexports = None if all_primary else _retained_reexports()
    require(all_primary or reexports is not None, "Private supplement configuration required")
    require(reexports is None or reexports <= sub.keys(), "Unknown re-export")
    tasks=[]
    for oid,r in ref.items():
        m=trans[r['archive_id']]
        q=qual[oid]
        require(re.fullmatch('obs_[0-9a-f]{12}',oid) and q['archive_id']==r['archive_id'] and
            q['physical_run_id']==r['physical_run_id'] and r['archive_sha256']==m['sha256'],'archive key')
        lanes=src.lane_ids(q['evaluated_lane_tokens'].split('_'))
        if oid in sub:
            require(sub[oid]['physical_run_id']==r['physical_run_id'] and
                    sub[oid]['evaluated_lane_tokens']==q['evaluated_lane_tokens'],'cache scope')
        if reexports is None or oid not in sub or oid in reexports:
            tasks.append((oid,m['local_path'],m['sha256'],lanes))
    return ref,qual,sub,snap,tasks

def supplement(task):
    oid,path,sha,lanes=task
    output=CACHE/(oid+'.json')
    if output.is_file():
        obj=json.loads(output.read_bytes())
        require(obj['extractor']==EXTRACTOR and obj['record']['archive_sha256']==sha and
                obj['record']['observation_id']==oid and obj['lanes']==list(lanes),'cached lineage')
        return obj['record']
    record=dict(observation_id=oid,**src.extract(path,sha,lanes))
    data=json.dumps(dict(extractor=EXTRACTOR,lanes=lanes,record=record),allow_nan=False).encode()
    tmp=output.with_suffix('.partial.'+str(os.getpid()))
    with tmp.open('xb') as f:f.write(data)
    os.link(tmp,output)
    tmp.unlink()
    return record

def acquire(workers):
    require(_retained_reexports() is not None, "Private supplement configuration required")
    import train_multimodal_csa,train_expanded_csa_outcomes
    tasks=roster()[-1]
    print('Targets',len(tasks),'size GB',round(sum(Path(t[1]).stat().st_size for t in tasks)/1e9,1),flush=True)
    now=time.monotonic()
    cnt=Counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs={pool.submit(supplement,t):t[0] for t in tasks}
        for i,f in enumerate(as_completed(jobs),1):
            try:
                r=f.result()
                cnt.update(k for k in ('int75','middle_g','contrast','events') if r.get(k))
            except Exception as exc:
                print('Failed',jobs[f],type(exc).__name__,flush=True)
                cnt['failures']+=1
            if i%25==0 or i==len(jobs):print('Supplement',i,round(time.monotonic()-now,1),cnt,flush=True)
    require(not cnt['failures'],'supplement incomplete')

def _signatures(ref):
    reexports = _retained_reexports()
    require(reexports is not None, "Private supplement configuration required")
    """Positive identity and content proof before comparing any archived image."""
    import pyarrow.parquet as pq
    study=json.loads(verified(S/'validation.json','52e6eabebf25d080589e86f0d82bebd63d05bd2c48bd012cf44a625808329016'))
    require(study['passed'],'study unsealed')
    digest=study['artifact_sha256']
    bound=json.loads(verified(S/'extraction_log.json',digest['extraction_log.json']))['archive_hashes']
    guards=table(verified(P/'qpm_v30_original_rawtrace_guard.csv','48a0a40cee8205968e51349899019a56c87416bb2d4a49cab74a99d480afde6e'),'observation_id')
    inventory=verified(P/'update_results_20261027_gx8_v2/plugin_inventory/primary_archive_plugin_inventory.csv',
                       '0e2f5c5c5b454668c9f17ba073a6b80e9260628d7db0ee0bc866846eca98319e')
    counts=defaultdict(list)
    for row in csv.DictReader(io.StringIO(inventory.decode())):
        ext=row['extension'].lower()
        if row['plugin_family']=='rawtrace' and ext in src.IMAGES:
            counts[row['archive_id']].append((ext,int(row['file_count'])))
    columns=['plugin.rawtrace.image.'+name+'.'+metric
             for name in ['aspect_ratio','frame_count'] for metric in ['mean','std','max']]
    data=verified(S/'training_dataset.parquet',digest['training_dataset.parquet'])
    rows=pq.ParquetFile(io.BytesIO(data)).read(columns=['archive_id','observation_id']+columns,use_threads=False)
    sig={}
    for row in rows.to_pylist():
        oid,aid=row['observation_id'],row['archive_id']
        if oid not in ref or oid in reexports:continue
        g=guards.get(oid,{})
        require(ref[oid]['archive_id']==aid and bound[aid]==ref[oid]['archive_sha256'],'study archive identity')
        if (g.get('status')=='verified_original' and g.get('archive_sha256')==bound[aid] and
                re.fullmatch('[0-9a-f]{64}',g['proof_sha256']) and int(g['reseq_images'])==0 and
                int(g['original_images'])==sum(n for _,n in counts[aid])):
            sig[oid]=src.signature(counts[aid],[row[k] for k in columns])
    parent=json.loads(verified(B/'reference_bank_manifest.json',PIN))['artifacts']
    raw=verified(B/'metric_peer_records.jsonl',parent['metric_peer_records.jsonl']['sha256'])
    by_sha={r['archive_sha256']:i for i,r in ref.items()}
    for r in map(json.loads,raw.splitlines()):
        key=r['archive_sha256']
        if key not in by_sha:continue
        oid=by_sha[key]
        if ref[oid]['archive_id'] in bound:continue
        ss=r['signatures'].get('rawtrace')
        proof=r['raw_proof']
        if (ss and r['raw_guard']=='verified_original' and proof.get('proof_sha256')==key and
                proof.get('resequencing_detected') is False and
                proof.get('rawtrace_image_members_checked')==sum(n for _,n in ss[0])):
            sig[oid]=src.signature(ss[0],ss[1:])
    return sig

def reviewed(ref,qual,sub,snap):
    import pyarrow.parquet as pq
    rows=defaultdict(list)
    e=verified(A/'vacuum_inputs/events.csv',snap['csv_sha256']['events.csv'])
    for r in csv.DictReader(io.StringIO(e.decode())):
        if r['reseq']=='0':
            rows[r['observation_id']].append((r['lane'],r['step'],r['mean_pressure'],r['pump_duty_cycle'],r['time_to_target']))
    sig=_signatures(ref)
    i='plugin.nucstep_rendered.structured.results_lane_matched_c_norm_max_diff_spa_int75'
    c='plugin.rawtrace.image.center_minus_edge.std'
    g='nucstep.middle.g.flow_profile.00'
    panel=verified(A/'diagnostic_panel.parquet','cd8e22a7becbb5bd8a81db6a88c622426eb543a0863bd4535e01c8a00b35aea6')
    records={}
    for r in pq.ParquetFile(io.BytesIO(panel)).read(columns=['observation_id',i,c,g]).to_pylist():
        oid=r['observation_id']
        require(oid in sub and oid not in records,'review identity')
        sha=ref[oid]['archive_sha256']
        lanes=src.lane_ids(qual[oid]['evaluated_lane_tokens'].split('_'))
        require(lanes,'reviewed scope missing')
        v=src.vacuum(rows[oid],lanes)
        contrast=src.finite(r[c]) if sig.get(oid) else None
        records[oid]=dict(archive_sha256=sha,observation_id=oid,int75=src.finite(r[i]),
                          middle_g=src.finite(r[g]),contrast=contrast,signature=sig.get(oid) if contrast is not None else None,**v)
    require(set(records)==set(sub) and sum(r['events'] for r in records.values())==75210,'reviewed event totals')
    require(sum(r['vacuum_state']=='all_zero' for r in records.values())==4,'reviewed exception parity')
    print('Reviewed',len(records),Counter(k for r in records.values() for k in ('contrast','int75','middle_g','events') if r[k] is not None and (k!='events' or r[k])),flush=True)
    return records

def publish(target,data):
    tmp=target.with_suffix('.pending.'+str(os.getpid()))
    with tmp.open('xb') as f:f.write(data)
    os.link(tmp,target)
    tmp.unlink()

def assemble():
    require(_retained_reexports() is not None, "Private supplement configuration required")
    ref,qual,sub,snap,tasks=roster()
    records=reviewed(ref,qual,sub,snap)
    for task in tasks:
        oid=task[0]
        require((CACHE/(oid+'.json')).is_file(),'run acquire stage first')
        records[oid]=supplement(task)
    require(set(records)==set(ref),'not all scopes reviewed')
    totals=Counter()
    for r in records.values():
        require((r['contrast'] is None)==(r['signature'] is None),'contrast guard')
        totals.update([k for k in ['contrast','int75','middle_g'] if r[k] is not None])
        totals.update([r['vacuum_state']])
    data=''.join(json.dumps(records[i],sort_keys=True,allow_nan=False,separators=(',',':'))+'\n' for i in sorted(records)).encode()
    spec=dict(n=len(records),schema=SCHEMA,sha256=hashlib.sha256(data).hexdigest(),bank_sha256=PIN,
              extractor_sha256=EXTRACTOR,coverage=dict(totals),reviewed=len(sub)-len(_retained_reexports()),newly_decoded=len(tasks))
    require(not (OUT/'manifest.json').exists(),'manifest already exists')
    publish(OUT/'metrics.jsonl',data)
    publish(OUT/'manifest.json',(json.dumps(spec,sort_keys=True,indent=2)+'\n').encode())
    print('Ready',spec)

def main():
    args=argparse.ArgumentParser()
    args.add_argument('--workers',type=int,choices=range(1,25),default=20)
    args.add_argument('--stage',choices=['acquire','assemble','all'],default='all')
    a=args.parse_args()
    os.umask(0o077)
    CACHE.mkdir(mode=0o700,parents=True,exist_ok=True)
    if a.stage in ('all','acquire'):acquire(a.workers)
    if a.stage in ('all','assemble'):assemble()
if __name__=='__main__':main()
