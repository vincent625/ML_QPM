"""Extract numeric, run-local CSA evidence, without expanding archives to disk.

The allowlist is the 60 lane-step names from the reviewed December CSA study.
Keep the pooled NucStep profile separate from the lane-specific plugin statistic.
"""
from collections import Counter
import csv
import hashlib
import io
import json
import math
from pathlib import Path, PurePosixPath
import re
import statistics
import tarfile
import zipfile

STEPS = frozenset("""
loading_1st_0_1_sds_chip_lane_wash
loading_2nd_0_1_sds_chip_lane_wash
loading_2nd_water_wash_for_sucrose
loading_ab_ipa_chip_lane_wash
loading_ab_wash
loading_ab_wash_and_dry
loading_bleach_wash
loading_bleach_wash_final_vacuum
loading_pre_bleach_vacuum
loading_pre_flush_sds_1_pass_1
loading_pre_flush_sds_1_pass_2
loading_pre_repeat_water_wash
loading_repeat_water_wash_vacuum
loading_sds_1_flush_pass_1_vacuum
loading_sds_1_flush_pass_2_vacuum
loading_w2_from_reagent_check
loading_water_wash_for_sucrose
magload_1st_0_1_sds_chip_lane_wash
magload_2nd_0_1_sds_chip_lane_wash
magload_2nd_water_wash_for_sucrose
magload_60_40_ab_ipa_chip_lane_wash
magload_ab_rinse_for_incubation_loading
magload_ab_wash
magload_ab_wash_and_dry
magload_bleach_wash_2
magload_foam_ab_wash
magload_w2_from_reagent_check
magload_water_wash
magload_water_wash_for_sucrose
magload_waterfrom_chip_rinse
oist_phosphate_water_wash_2
pat_na_oh_water_wash_1
pat_na_oh_water_wash_2
pat_phosphonate_water_wash_1
pre_wet_1
pre_wet_2
presequence_2x_melt_off_and_ab_wash
presequence_ab_prefill_and_amp_mix2
presequence_diluted_psp4
presequence_post_mo_25_sds_wash_1
presequence_post_mo_25_sds_wash_2
presequence_post_mo_ab_ipa_flush
presequence_post_templating_sds_wash_1
presequence_post_templating_sds_wash_2
presequence_seq_primer_mix
template_2x_melt_off_and_ab_wash
template_ab_prefill_and_amp_mix1
template_ab_prefill_and_amp_mix2
template_diluted_psp4
template_final_ab
template_loading_ab_ipa_flush
template_magloading_60_40_flush
template_post_mo_25_sds_wash_1
template_post_mo_25_sds_wash_2
template_post_mo_30_70_flush
template_post_mo_60_40_flush
template_post_templating_sds_wash_1
template_post_templating_sds_wash_2
template_seq_primer_ab_wash
template_seq_primer_mix
""".split())
MIDDLE = re.compile(r"^CSA/outputs/SigProcActor-00/block_X\d+_Y\d+/NucStep/NucStep_middle_step\.txt$", re.I)
IMAGES = {".jpg", ".jpeg", ".tif", ".tiff", ".gif", ".bmp", ".png"}
MAX_FILE = 24 * 2**20
MAX_TOTAL = 160 * 2**20
MAX_ARCHIVE = 512 * 2**20
MAX_MEMBERS = 150000


def finite(x):
    if isinstance(x, bool):
        return None
    try:
        v = float(x)
    except (TypeError, ValueError, OverflowError):
        return None
    return v if math.isfinite(v) else None


def lane_ids(lanes):
    try:
        result = tuple(str(n) for n in lanes)
    except TypeError:
        return ()
    if set(result) <= set('1234') and len(set(result)) == len(result):
        return tuple(sorted(result))
    return ()


def lane_median(values, lanes):
    v = [finite(values.get(n)) for n in lanes]
    return statistics.median(v) if v and None not in v else None


def signature(counts, stats):
    """Stable JSON composition key shared by cache, live CSA and prior donors."""
    if not counts or not 2 <= sum(dict(counts).values()) <= 256:
        return None
    values = [finite(v) for v in stats]
    if len(values) != 6 or None in values:
        return None
    return json.dumps([sorted(counts), *(round(n, 6) for n in values)], separators=(',', ':'))


def vacuum(rows, lanes):
    """Exact original lane/step match; negative time is a sentinel, not a duration."""
    matched = set()
    events = zeros = malformed = 0
    for lane, step, mean, duty, elapsed in rows:
        if lane not in lanes or step not in STEPS:
            continue
        values = [finite(v) for v in (mean, duty, elapsed)]
        if None in values:
            malformed += 1
            continue
        events += 1
        matched.add(lane)
        zeros += int(values[0] == 0 and values[1] == 100 and values[2] < 0)
    if not events or malformed or matched != set(lanes):
        state = 'unavailable'
    else:
        state = 'all_zero' if zeros == events else 'partial_zero' if zeros else 'no_pattern'
    return dict(events=events, zero_events=zeros, matched_lanes=len(matched), vacuum_state=state)


def vacuum_rows(payload):
    rows = csv.reader(io.StringIO(payload.decode("utf-8-sig", "replace")))
    for row in rows:
        if not row:
            continue
        p = {re.sub('[^a-z0-9]', '', k.lower()):v.strip() for k,v in zip(row[::2], row[1::2])}
        if len(row) % 2 or len(p) != len(row)//2 or not p.get("comment"):
            raise ValueError("invalid vacuum event")
        name = re.sub(r"([a-z0-9])([A-Z])",r"\1_\2",p["comment"])
        step = re.sub("[^a-zA-Z0-9]+","_",name).lower().strip("_")
        yield p.get("lane"), step, p.get("meanpressure"), p.get("pumpdutycycle"), p.get("timetotarget")


def _members(blob):
    stream = io.BytesIO(blob)
    if blob.startswith(b'PK'):
        with zipfile.ZipFile(stream) as z:
            for n,info in enumerate(z.infolist()):
                if n >= MAX_MEMBERS:
                    raise ValueError("too many members")
                if info.is_dir() or (info.external_attr >> 16) & 0o170000 not in (0,0o100000):
                    continue
                yield info.filename, info.file_size, lambda: z.open(info)
    else:
        with tarfile.open(fileobj=stream,mode='r:*') as t:
            for n,info in enumerate(t):
                if n >= MAX_MEMBERS or info.offset_data + info.size > 4*2**30:
                    raise ValueError("archive limit")
                if info.isfile() and not info.issparse():
                    yield info.name, info.size, lambda: t.extractfile(info)


def _unique(pairs):
    d = dict(pairs)
    if len(d) != len(pairs):
        raise ValueError("duplicate key")
    return d


def _get_image(name, data):
    from PIL import Image
    import train_multimodal_csa as mm
    from train_expanded_csa_outcomes import FINAL_REPORT
    if FINAL_REPORT.search(name) or mm.TARGET_LEAKAGE_RE.search(name):
        return {}
    with Image.open(io.BytesIO(data)) as img:
        if img.width*img.height > 50_000_000 or getattr(img,'n_frames',1)>128:
            return {}
    return mm.image_descriptors(data)


def _read(blob, lanes):
    lanes = lane_ids(lanes)
    v = vacuum([],lanes)
    values = {}
    profile = []
    first = None
    invalid = set()
    names = set()
    images = []
    counts = Counter()
    total = 0
    for raw,size,opener in _members(blob):
        path = PurePosixPath(raw)
        if path.is_absolute() or '..' in path.parts or '\\' in raw or '\x00' in raw:
            continue
        name = str(path)
        key = name.lower()
        ext = path.suffix.lower()
        if key == 'csa/vacuum_log.csv':
            group = 'vacuum'
        elif key == 'nucstepspatialv2/results.json':
            group = 'int75'
        elif MIDDLE.fullmatch(name):
            group = 'middle_g'
        elif ('rawtrace' in key or 'raw_trace' in key) and ext in IMAGES and not key.startswith('csa/'):
            group = 'contrast'
            dirs = [re.sub('[^a-z0-9]', '', x.lower()) for x in path.parts[:-1]]
            if (not any(x.startswith('rawtrace') for x in dirs) or any('reseq' in x for x in dirs)
                    or len(images)>=256):
                invalid.add(group)
        else:
            continue
        if key in names or size<0 or size>MAX_FILE:
            invalid.add(group)
        if group in invalid:
            continue
        names.add(key)
        total += size
        if total > MAX_TOTAL:
            raise ValueError('selected-member byte limit')
        with opener() as f:
            data = f.read(size+1)
        if len(data) != size:
            invalid.add(group)
            continue
        try:
            if group == 'int75':
                doc = json.loads(data.decode('utf-8-sig'),object_pairs_hook=_unique)
                values = {lane:doc.get('lane_'+lane,{}).get('C_norm_max_diff_spa',{}).get('Int75') for lane in lanes}
            elif group == 'middle_g':
                for line in data.decode('utf-8-sig','replace').splitlines():
                    fields = line.split()
                    if len(fields)<3 or fields[1].upper()!='G':
                        continue
                    index, x = finite(fields[0]), finite(fields[2])
                    if index is None or x is None:
                        continue
                    if first is None or int(index)<first:
                        profile = []
                        first = int(index)
                    if int(index)==first:
                        profile.append(x)
            elif group == 'vacuum':
                v = vacuum(vacuum_rows(data),lanes)
            else:
                desc = _get_image(name, data)
                if not desc:
                    invalid.add(group)
                else:
                    images.append(desc)
                    counts[ext] += 1
        except (ValueError, OSError, AttributeError, csv.Error, RecursionError):
            invalid.add(group)
    contrast = sig = None
    if 'contrast' not in invalid and len(images)>=2:
        shape = []
        for field in ['aspect_ratio','frame_count']:
            xs = [r[field] for r in images]
            shape.extend([statistics.fmean(xs),statistics.pstdev(xs),max(xs)])
        sig = signature(list(counts.items()),shape)
        if sig is not None:
            contrast = statistics.pstdev([r['center_minus_edge'] for r in images])
    if 'vacuum' in invalid:
        v = vacuum([],lanes)
    return dict(int75=None if 'int75' in invalid else lane_median(values,lanes),
                contrast=contrast,signature=sig,
                middle_g=statistics.fmean(profile) if profile and 'middle_g' not in invalid else None,**v)


def extract(path, sha256, lanes):
    """Verify the same bytes being decoded. Never publish paths or raw comments."""
    path = Path(path)
    if path.is_symlink() or not path.is_file() or not 0 < path.stat().st_size <= MAX_ARCHIVE:
        raise ValueError('archive missing or outside limits')
    with path.open('rb') as fh:
        blob = fh.read(MAX_ARCHIVE+1)
    if len(blob)>MAX_ARCHIVE or hashlib.sha256(blob).hexdigest()!=sha256:
        raise ValueError('archive digest mismatch')
    return dict(archive_sha256=sha256, **_read(blob,lanes))
