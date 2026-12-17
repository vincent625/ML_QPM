"""Extract the measured sequencing flow series (not QPM and not image pixels)."""
import csv
import hashlib
import io
import math
from pathlib import Path, PurePosixPath
import stat
import statistics
import tarfile
import zipfile

LIMIT = 2_000_000
MAX_ARCHIVE = 512 * 1024 * 1024


def parse_series(data, mean, std=None):
    """Rows are measured rates and flow indices. Never fill, reorder or clip a trace."""
    if not (0 < len(data) <= LIMIT):
        raise ValueError('size')
    rows = [r for r in csv.reader(io.StringIO(data.decode('utf-8-sig'))) if r]
    if len(rows) != 2 or len(rows[0]) != len(rows[1]) or len(rows[0]) > 25000:
        raise ValueError('layout')
    values = []
    for y, x in zip(*rows):
        index = float(x)
        if index < 0 and index.is_integer() and not values:
            continue
        if index != len(values):
            raise ValueError('index')
        value = float(y)
        if not math.isfinite(value):
            raise ValueError('invalid_rate')
        values.append(value)
    if len(values) < 2 or not math.isclose(statistics.fmean(values),float(mean),abs_tol=1e-5,rel_tol=1e-6):
        raise ValueError('mean')
    if std not in (None, '') and not math.isclose(statistics.pstdev(values),float(std),abs_tol=1e-5,rel_tol=1e-6):
        raise ValueError('std')
    return values


def verified_trace(path, sha, mean, std=None):
    """Read a bounded, regular, unique flowRate/flowRate.csv inside the verified archive."""
    path=Path(path)
    if not path.is_file() or not 0 < path.stat().st_size <= MAX_ARCHIVE:
        raise ValueError('archive')
    with path.open('rb') as src:
        raw=src.read(MAX_ARCHIVE+1)
    if len(raw)>MAX_ARCHIVE or hashlib.sha256(raw).hexdigest()!=sha:
        raise ValueError('digest')
    f=io.BytesIO(raw)
    is_zip=zipfile.is_zipfile(f)
    f.seek(0)
    data=None
    with (zipfile.ZipFile(f) if is_zip else tarfile.open(fileobj=f,mode='r:*')) as archive:
        for i, item in enumerate(archive.infolist() if is_zip else archive):
            if i>=100000:
                raise ValueError('members')
            name=(item.filename if is_zip else item.name).replace('\\','/').casefold()
            if not name.endswith('flowrate/flowrate.csv'):
                continue
            key=PurePosixPath(name)
            if key.parts[-2:]!=('flowrate','flowrate.csv'):
                continue
            if data is not None:
                raise ValueError('ambiguous')
            if key.is_absolute() or '..' in key.parts or ':' in key.parts[0]:
                raise ValueError('path')
            if is_zip:
                regular=(item.orig_filename==item.filename and stat.S_IFMT(item.external_attr>>16) in (0,stat.S_IFREG))
                size,opener=item.file_size,archive.open
            else:
                regular=item.isfile() and not item.issparse()
                size,opener=item.size,archive.extractfile
            if not regular or not 0 < size <= LIMIT:
                raise ValueError('member')
            with opener(item) as file:
                data=file.read(LIMIT+1)
            if len(data)!=size:
                raise ValueError('size')
    if data is None:
        raise ValueError('missing')
    return parse_series(data,mean,std)
