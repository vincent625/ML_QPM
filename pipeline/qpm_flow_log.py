"""Recover complete acquisition series from the instrument's final log."""
from pathlib import Path, PurePosixPath
import hashlib
import io
import math
import re
import stat
import statistics
import tarfile
import zipfile
from qpm_flow_series import MAX_ARCHIVE

def acquisition(data,count,reseq):
    """Skip all setup flows. Accept only complete contiguous acquisition pass(es)."""
    rates=[]
    for line in data.splitlines():
        match=re.search(rb'\bacq_(\d+)\.dat\b',line)
        if not match:continue
        fr=re.findall(rb'\bFR=([-+0-9.eE]+)(?=\s|,|$)',line)
        # The log also names acquisition files in non-measurement metadata.
        # Missing measurements still fail the index and exact pass-length checks.
        if not fr:continue
        # A single acquired pass can stop short of (or exceed) the plan.
        expected=len(rates)%count if reseq else len(rates)
        if len(fr)!=1 or int(match[1])!=expected:return None
        y=float(fr[0])
        if not math.isfinite(y):return None
        rates.append(y)
    if not reseq and count is None:
        return rates if 2<=len(rates)<=25000 else None
    return rates if len(rates)==count*(2 if reseq else 1) else None


def log_trace(path,sha,mean,std,count,reseq):
    if not (1<count<=25000 and Path(path).is_file() and Path(path).stat().st_size<=MAX_ARCHIVE):
        raise ValueError('invalid scope')
    with Path(path).open('rb') as src: raw=src.read(MAX_ARCHIVE+1)
    if len(raw)>MAX_ARCHIVE or hashlib.sha256(raw).hexdigest()!=sha:raise ValueError('digest')
    stream=io.BytesIO(raw)
    zipped=zipfile.is_zipfile(stream)
    stream.seek(0)
    chosen=None
    with (zipfile.ZipFile(stream) if zipped else tarfile.open(fileobj=stream,mode='r:*')) as z:
        for i,f in enumerate(z.infolist() if zipped else z):
            if i>=100000:raise ValueError('members')
            name=(f.filename if zipped else f.name).replace('\\','/').lower()
            if name.split('/')[-1]!='explog_final.txt':continue
            p=PurePosixPath(name)
            if p.is_absolute() or '..' in p.parts or ':' in p.parts[0]:raise ValueError('path')
            if zipped:
                regular=f.orig_filename==f.filename and stat.S_IFMT(f.external_attr>>16) in (0,stat.S_IFREG)
                size,opener=f.file_size,z.open
            else:
                regular=f.isfile() and not f.issparse()
                size,opener=f.size,z.extractfile
            if not regular or not 0<size<=12_000_000:continue
            with opener(f) as h: data=h.read(size+1)
            if len(data)!=size:raise ValueError('size')
            v=acquisition(data,count if reseq else None,reseq)
            if v is None:continue
            if chosen is not None and chosen!=v:raise ValueError('ambiguous')
            chosen=v
    if chosen is None:raise ValueError('missing')
    if not math.isclose(statistics.fmean(chosen),float(mean),rel_tol=1e-6,abs_tol=1e-5):raise ValueError('mean')
    if std not in (None,'') and not math.isclose(statistics.pstdev(chosen),float(std),rel_tol=1e-6,abs_tol=1e-5):
        raise ValueError('std')
    return chosen
