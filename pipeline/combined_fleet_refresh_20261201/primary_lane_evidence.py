"""Read only lane evidence from sealed primary CSA archives; never extract files.

The input archive's name and storage directory are not evidence. A plugin's
analysis directory is the recorded scope *of the actual analysis*, unlike the
run plan or the acquisition's active-lane mask. Only lane tokens leave here.
"""
import hashlib
import json
import lzma
import os
from pathlib import PurePosixPath
import re
import stat
import tarfile

from report_metadata import LANE_UNKNOWN, public_lane


_ACQUISITION = 'CSA/ion_params_00.json'
_PLUGINS = {name + '/startplugin.json' for name in (
    'NIKF_SignalHistograms', 'bubblePlots', 'rawTrace', 'edgeEffects', 'flowRate',
    'True_loading', 'Lane_Diagnostics', 'autoCal', 'chipDiagnostics', 'ValkyrieWorkflow',
    'NucStepSpatialV2', 'PixelDriftV2', 'ReferenceCheck')}
_LANE_DIR = re.compile(r'ChipLane([1-4](?:_[1-4]){0,3})', re.ASCII)
_MAX_ARCHIVE = 512 << 20
_MAX_EXPANDED = 8 << 30
_MAX_MEMBERS = 20_000
_MAX_DOC = 4 << 20


class LaneEvidenceUnavailable(ValueError):
    """Evidence cannot establish the optional display field, not a SHA mismatch."""


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise LaneEvidenceUnavailable('Ambiguous CSA metadata')
        result[key] = value
    return result


def _path(value):
    if (not isinstance(value, str) or len(value)>4096 or not value.startswith('/')
            or value.startswith('//') or '\\' in value or not value.isprintable()):
        return None
    p=PurePosixPath(value)
    if '..' in p.parts or value.rstrip('/') != str(p):
        return None
    return p


def _analyzed(doc):
    run = doc.get('runinfo') if isinstance(doc, dict) else None
    if not isinstance(run, dict):
        return LANE_UNKNOWN
    analysis = _path(run.get('analysis_dir'))
    if not analysis:
        return LANE_UNKNOWN
    match = _LANE_DIR.fullmatch(analysis.name)
    if not match or any(_LANE_DIR.fullmatch(x) for x in analysis.parts[:-1]):
        return LANE_UNKNOWN
    for key in ('sigproc_dir', 'basecaller_dir'):
        sub = _path(run.get(key))
        if not sub or analysis not in sub.parents or any(_LANE_DIR.fullmatch(x) for x in sub.parts[len(analysis.parts):]):
            return LANE_UNKNOWN
    return public_lane(match[1])


def _active(doc):
    exp = doc.get('exp_json') if isinstance(doc,dict) else None
    log = exp.get('log') if isinstance(exp,dict) else None
    if not isinstance(log,dict):
        return LANE_UNKNOWN
    flags = [log.get('lanesactive'+str(i)) for i in range(1,5)]
    if not all(type(x) is bool for x in flags):
        return LANE_UNKNOWN
    return public_lane('_'.join(str(i) for i,flag in enumerate(flags,1) if flag))


def _metadata_from_stream(src):
    if src.read(6)!=b'\xfd7zXZ\x00':
        return LANE_UNKNOWN,LANE_UNKNOWN  # Other sealed CSA formats have no approved parser here.
    src.seek(0)
    analyzed=[]; active=LANE_UNKNOWN; seen=set()
    with tarfile.open(fileobj=src,mode='r|xz') as archive:
        for i,member in enumerate(archive):
            if i >= _MAX_MEMBERS or member.size<0 or member.offset_data+member.size>_MAX_EXPANDED:
                raise LaneEvidenceUnavailable('Primary archive exceeds metadata review limits')
            name=member.name.removeprefix('./')
            if name!=_ACQUISITION and name not in _PLUGINS:
                continue
            if name in seen or not member.isfile() or not 0<member.size<=_MAX_DOC:
                raise LaneEvidenceUnavailable('Ambiguous or oversized lane metadata record')
            seen.add(name)
            with archive.extractfile(member) as data:
                doc=json.loads(data.read(member.size),object_pairs_hook=_unique)
            if name==_ACQUISITION:
                active=_active(doc)
            else:
                analyzed.append(_analyzed(doc))
    token=analyzed[0] if len(analyzed)>=2 and len(set(analyzed))==1 else LANE_UNKNOWN
    if token!=LANE_UNKNOWN and active!=LANE_UNKNOWN and not set(token.split('_'))<=set(active.split('_')):
        token=LANE_UNKNOWN
    return token,active


def archive_lanes(path, expected_sha256):
    """Return (analyzed lane token, acquisition-active token) or 'unknown' per field.

    Only regular XZ CSA files with exactly the expected SHA provide evidence.
    A SHA-verified unsupported format returns unknown; ambiguous/oversized
    input can raise LaneEvidenceUnavailable. Integrity failures are distinct.
    """
    if not isinstance(expected_sha256,str) or not re.fullmatch('[0-9a-f]{64}',expected_sha256):
        raise ValueError('Invalid primary archive fingerprint')
    with os.fdopen(os.open(path,os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK),'rb') as src:
        before=os.fstat(src.fileno())
        if not stat.S_ISREG(before.st_mode) or not before.st_size:
            raise ValueError('Unexpected primary archive type or size')
        if before.st_size>_MAX_ARCHIVE:
            raise LaneEvidenceUnavailable('Primary archive exceeds metadata review limits')
        digest=hashlib.sha256()
        for piece in iter(lambda:src.read(4<<20), b''):
            digest.update(piece)
        if digest.hexdigest()!=expected_sha256:
            raise ValueError('Primary archive fingerprint mismatch')
        src.seek(0)
        try:
            return _metadata_from_stream(src)
        except (tarfile.TarError,lzma.LZMAError,UnicodeError,json.JSONDecodeError,RecursionError,EOFError) as exc:
            raise LaneEvidenceUnavailable('Unreadable primary lane metadata') from exc
        finally:
            after=os.fstat(src.fileno())
            if (before.st_size,before.st_mtime_ns,before.st_ctime_ns)!=(after.st_size,after.st_mtime_ns,after.st_ctime_ns):
                raise ValueError('Primary archive changed during lane review')
