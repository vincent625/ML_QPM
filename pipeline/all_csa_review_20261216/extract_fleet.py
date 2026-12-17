"""Read hash-matched archives without materializing paths, images or free text."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv, gzip, hashlib, io, json, math, os, re, statistics, sys, time
from pathlib import Path, PurePosixPath

D = Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent))
import build_extra_sources as bank
import qpm_extra_sources as src

CACHE = D/'inputs'
FAMILIES = """autoCal bubblePlots chipDiagnostics edgeEffects flowRate Lane_Diagnostics
NIKF_SignalHistograms NucStepSpatialV2 PixelDriftV2 rawTrace ReferenceCheck True_loading
ValkyrieWorkflow ReseqDiagnostics rawTrace_Reseq""".split()
CANON = {s.lower():s for s in FAMILIES}
DENY = re.compile(r'barcode|input|comment|sample|person|subject|patient|name|serial|user|password|filepath|root|directory|host|efuse|version|lotid|wafer|package|device|run_number|date|timestamp|start_time|end_time|links?$|chiptype|trueperregion|^histogram$|^explog$|^scripts?|^timing|^clog_log|^libpreplog|^modules|^workflow|^bottomlog|^lanesassay|^which_lane|^RFID|^server',re.I)
KEY=re.compile(r'^[a-zA-Z0-9_ %./:+()=-]{1,85}$')
SCHEMA=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()

def tasks():
    ref,qual,sub,_,_ = bank.roster(all_primary=True)
    mf=json.loads(bank.verified(bank.B/'reference_bank_manifest.json',bank.PIN))['artifacts']
    k='csa_transfer_manifest.csv'
    trans=bank.table(bank.verified(bank.B/k,mf[k]['sha256']),'archive_id')
    for oid,r in sorted(ref.items(),key=lambda t:t[0] not in sub):
        yield oid,trans[r['archive_id']]['local_path'],r['archive_sha256'],list(src.lane_ids(qual[oid]['evaluated_lane_tokens'].split('_')))

def safe(obj,depth=0):
    """Only numeric leaves and bounded schema keys. Drop metadata and sample branches."""
    if depth>10:return None
    if isinstance(obj,dict):
        out={}
        for k,x in obj.items():
            if not KEY.fullmatch(k) or '/' in k or re.search(r'\d{7,}',k) or (k!='has_all_inputs' and DENY.search(k)):continue
            v=safe(x,depth+1)
            if v is not None:out[k]=v
        return out or None
    if isinstance(obj,list):
        if len(obj)>4096:return None
        a=[safe(x,depth+1) for x in obj]
        return a if any(x is not None for x in a) else None
    if isinstance(obj,bool):return obj
    return src.finite(obj)

def series(v):
    a=[x for x in v if x is not None]
    if not a or len(a)!=len(v):return {}
    return dict(mean=statistics.fmean(a),std=statistics.pstdev(a),median=statistics.median(a),minimum=min(a),maximum=max(a))

def parse_csv(family,b):
    rows=csv.reader(io.StringIO(b.decode('utf-8-sig','replace')))
    if family=='flowRate':
        return dict(flow=series([src.finite(x) for row in rows for x in row if x.strip()]))
    if family=='bubblePlots':
        head=[re.sub('[^a-z]','',k.lower()) for k in next(rows)]
        cols={i:k for i,k in enumerate(head) if k in ['mediansd','sdthreshold','outlierpct']}
        if not cols:return {}
        vals=defaultdict(list)
        for row in rows:
            for i,k in cols.items():vals[k].append(src.finite(row[i]))
        return {k:series(v) for k,v in vals.items()}

def parse_html(b):
    s=b.decode('utf-8','replace')
    out={}
    for row in re.findall(r'<tr\b[^>]*>(.*?)</tr>',s,re.I|re.S):
        cells=[re.sub('<[^>]+>','',c).strip() for c in re.findall(r'<t[dh]\b[^>]*>(.*?)</t[dh]>',row,re.I|re.S)]
        if cells and cells[0] in ('% Lib in Reference','% Dimer in Reference'):
            out[cells[0]]=[src.finite(x.strip('%')) for x in cells[1:]]
    return out

def scan(blob):
    cnt=defaultdict(Counter)
    docs=defaultdict(dict)
    total=0
    bad=set()
    others=Counter()
    for n,size,op in src._members(blob):
        if n.startswith('CSA/'):continue
        p=PurePosixPath(n)
        if len(p.parts)<2 or p.is_absolute() or '..' in p.parts or '\\' in n or '\x00' in n:continue
        root=p.parts[0].lower()
        if root in ('csa','serverdata'):continue
        family=CANON.get(root)
        if not family:
            if re.fullmatch('[a-z_]{3,36}(?:v[0-9])?',root) and not DENY.search(root):others[root]+=1
            else:others['unclassified']+=1
            continue
        c=cnt[family]
        c['members']+=1
        ext=p.suffix.lower()
        if ext in src.IMAGES:c['images']+=1
        if ext in ('.html','.json','.csv','.txt'):c[ext[1:]]+=1
        low=p.name.lower()
        if len(p.parts)==2 and low=='results.json':
            tag='results'
        elif family in ('rawTrace','rawTrace_Reseq') and re.fullmatch(r'keybkgsub\.(middle|inlet|outlet)\.json',low):
            tag=low.split('.')[1]
        elif family in ('flowRate','bubblePlots') and ext=='.csv' and size<1000000:
            tag='csv'
        elif family=='ReferenceCheck' and low=='referencecheck_block.html':
            tag='block'
        else:continue
        if size<1 or size>src.MAX_FILE:
            c['invalid_size']+=1
            continue
        total+=size
        if total>src.MAX_TOTAL:raise ValueError('byte limit')
        try:
            with op() as fh:b=fh.read(size+1)
            if len(b)!=size:raise ValueError('truncated')
            if tag=='csv':obj=parse_csv(family,b)
            elif tag=='block':obj=parse_html(b)
            else:obj=safe(json.loads(b.decode('utf-8-sig'),object_pairs_hook=src._unique))
            if not obj:continue
            if (family,tag) in bad:continue
            if tag in docs[family]:
                bad.add((family,tag))
                del docs[family][tag]
                c['duplicate']+=1
            else:docs[family][tag]=obj
        except (ValueError,TypeError,IndexError,OverflowError,csv.Error,StopIteration,RecursionError):
            c['parse_errors']+=1
    return dict(inventory=cnt,plugins=docs,other_counts=others)

def cached(task):
    oid,_,sha,lanes=task
    with gzip.open(CACHE/(oid+'.json.gz'),'rb') as f:r=json.load(f)
    bank.require(r['observation_id']==oid and r['sha256']==sha and r['lanes']==lanes and r['extractor']==SCHEMA,'cache lineage')
    return r

def acquire(task):
    oid,path,sha,lanes=task
    output=CACHE/(oid+'.json.gz')
    if output.exists():r=cached(task)
    else:
        path=Path(path)
        bank.require(not path.is_symlink() and path.is_file() and 0<path.stat().st_size<=src.MAX_ARCHIVE,'archive limits')
        blob=bank.verified(path,sha)
        r=dict(observation_id=oid,sha256=sha,lanes=lanes,extractor=SCHEMA,**scan(blob))
        tmp=output.with_suffix('.partial.'+str(os.getpid()))
        with tmp.open('xb') as f:
            f.write(gzip.compress(json.dumps(r,allow_nan=False,separators=(',',':')).encode(),compresslevel=2,mtime=0))
        os.link(tmp,output)
        tmp.unlink()
    return list(r['plugins'])

def main():
    os.umask(0o077)
    CACHE.mkdir(mode=0o700,exist_ok=True)
    parser=argparse.ArgumentParser()
    parser.add_argument('--workers',default=32,type=int,choices=range(1,33))
    args=parser.parse_args()
    jobs=list(tasks())
    t=time.monotonic()
    count=Counter()
    fail=Counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        fs={pool.submit(acquire,j):j[0] for j in jobs}
        for i,f in enumerate(as_completed(fs),1):
            try:count.update(f.result())
            except Exception as e:fail[type(e).__name__]+=1
            if i in [1,10,40] or i%100==0 or i==len(fs):
                print(i,round(time.monotonic()-t,1),count,fail,flush=True)
    bank.require(not fail,'Incomplete cache')

if __name__=='__main__':main()
