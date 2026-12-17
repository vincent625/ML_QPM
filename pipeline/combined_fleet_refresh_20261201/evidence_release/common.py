import csv
import hashlib
import io
import json
import os
from pathlib import Path
import re
import tempfile
from datetime import datetime, timezone

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
SOURCE=ROOT/"fleet_reports"
GALLERY=ROOT/"gallery_fleet_reports"
OUT=ROOT/"evidence_fleet_reports"
CTL=ROOT/"release_control"
PILOT=ROOT/"evidence_first_pilot"
PAGE="qpm_dropout_report.html"
N=2738
OID=re.compile(r"obs_[a-f0-9]{12}")
FINGERPRINT="c8caa56bcf861ed75b8472cb4b9d33d7c640f7d99a1675e065b83fe5546d99df"
BANK="3bc0ad1c4e615114e3e8bdd4923ada733849d6b3c18a074590d4c52b2f69c78a"
GALLERY_FP="4531110c0da9b742514aeb950bb4e0789c99e9f33c7314bbe5df0b2de6fcc3a5"
REV="evidence-first-0350-r1"

def need(ok,msg):
    if not ok: raise ValueError(msg)

def stamp():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")

def checked(p):
    need(p.is_file() and not p.is_symlink() and p.resolve()==p,"Missing or indirect file: "+p.name)
    return p

def read(p):
    return json.loads(checked(p).read_bytes())

def binary_sha(b):
    return hashlib.sha256(b).hexdigest()

def sha(p):
    h=hashlib.sha256()
    with checked(p).open("rb") as f:
        for chunk in iter(lambda:f.read(1<<20),b""): h.update(chunk)
    return h.hexdigest()

def fp(obj):
    return binary_sha(json.dumps(obj,separators=(",",":"),sort_keys=True,allow_nan=False).encode())

def atomic(p,b):
    need(p.parent.is_dir() and p.parent.resolve()==p.parent and not p.is_symlink(),"Unexpected output location")
    if isinstance(b,str): b=b.encode()
    with tempfile.NamedTemporaryFile(dir=p.parent,prefix="."+p.name+".",delete=False) as f:
        f.write(b); f.flush(); os.fsync(f.fileno()); name=f.name
    Path(name).replace(p)

def save(p,obj):
    atomic(p,json.dumps(obj,indent=2,sort_keys=True,allow_nan=False)+"\n")

def immutable(p,obj):
    if os.path.lexists(p):need(read(p)==obj,"Existing report release metadata differs: "+p.name)
    else:save(p,obj)

def csv_rows(p):
    with checked(p).open(encoding="utf8",newline="") as f:return list(csv.DictReader(f))

def csv_bytes(fields,rows):
    f=io.StringIO(newline=""); w=csv.DictWriter(f,fields,lineterminator="\n");w.writeheader();w.writerows(rows)
    return f.getvalue().encode()

def mkdir(p):
    p.mkdir(mode=0o700,exist_ok=True)
    need(p.is_dir() and p.resolve()==p and p.stat().st_mode&0o077==0,"Unsafe output directory: "+p.name)
