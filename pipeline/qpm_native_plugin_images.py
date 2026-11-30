"""Find and verify original, passive raster members used by a frozen CSA image descriptor.

Asset filenames are content-addressed. No archive path is used as an output filename.
This module does not pick peers and does not infer causes or change a metric.
"""
from __future__ import annotations

import hashlib
import io
import math
import os
import re
import stat
import tarfile
import tempfile
import zipfile
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath

import numpy as np
from PIL import Image

from csa_low_performance_diagnostics import MAX_IMAGES, MAX_IMAGE_PIXELS, MAX_MEMBERS, MAX_READ_BYTES, _safe_member
from train_expanded_csa_outcomes import FINAL_REPORT, MAX_MEMBER
from train_multimodal_csa import IMAGE_EXTENSIONS, TARGET_LEAKAGE_RE, image_descriptors, plugin_family

VERSION = "qpm-native-plugin-images-1.1"
FAMILIES = frozenset(("rawtrace", "autocal", "chip_diagnostics", "bubbleplots"))
FORMATS = {".png": "PNG", ".gif": "GIF", ".jpg": "JPEG", ".jpeg": "JPEG",
           ".tif": "TIFF", ".tiff": "TIFF", ".bmp": "BMP"}
EXT = {"PNG": ".png", "GIF": ".gif", "JPEG": ".jpg", "TIFF": ".tif", "BMP": ".bmp"}
ROOT_WORDS = {"rawtrace": "rawtrace", "autocal": "autocal", "chip_diagnostics": "chipdiagnostic",
              "bubbleplots": "bubbleplot"}
BUBBLE = re.compile(r"(?:^|[-.])((?:lag|time|res|var)-[0-9]{1,4}|outlier-by-flow|outlier-all|"
                    r"(?:lag\.)?flow(?:\.(?:res|time))?)\.(png|jpg|jpeg|gif|tif|tiff|bmp)$", re.I)
SENSITIVE = re.compile(r"patient|operator|credential|password|(?:^|[^a-z])(?:sample.?id|email|token)(?:[^a-z]|$)|@", re.I)
SHA = re.compile(r"[0-9a-f]{64}\Z")
MAX_TOTAL_PIXELS = 300_000_000  # per image, includes all animation frames which the recipe traverses


def _hash(stream):
    h = hashlib.sha256()
    for block in iter(lambda: stream.read(1 << 20), b""):
        h.update(block)
    return h.hexdigest()


def _publish(asset_dir, name, data):
    """Atomically install new content; never silently replace a stale or conflicting asset."""
    dest = asset_dir / name
    if dest.is_symlink():
        raise ValueError("Asset path is a symbolic link")
    if not dest.exists():
        with tempfile.NamedTemporaryFile(dir=asset_dir, prefix=".qpm-", delete=False) as tmp:
            path = Path(tmp.name)
            try:
                tmp.write(data)
                tmp.flush()
                try:
                    os.link(path, dest)
                except FileExistsError:
                    pass
            finally:
                path.unlink(missing_ok=True)
    if dest.is_symlink() or not stat.S_ISREG(dest.stat().st_mode) or dest.stat().st_size != len(data):
        raise ValueError("Conflicting content-addressed asset")
    with dest.open("rb") as f:
        if _hash(f) != name.split(".")[0]:
            raise ValueError("Content-addressed asset hash differs")


def _sources(stream):
    iszip = zipfile.is_zipfile(stream)
    stream.seek(0)
    if iszip:
        with zipfile.ZipFile(stream) as z:
            infos = z.infolist()
            if len(infos) > MAX_MEMBERS: raise ValueError("Source member count exceeds safety bound")
            for i in infos:
                mode = stat.S_IFMT(i.external_attr >> 16)
                if i.is_dir(): continue
                yield i.filename, i.file_size, (lambda: z.open(i)) if mode in (0, stat.S_IFREG) else None
    else:
        with tarfile.open(fileobj=stream, mode="r|*") as t:
            for index,i in enumerate(t):
                if index >= MAX_MEMBERS: raise ValueError("Source member count exceeds safety bound")
                if i.isdir(): continue
                yield i.name, i.size, (lambda: t.extractfile(i)) if i.isfile() and not i.issparse() else None


def _labels(name,family):
    parts=PurePosixPath(name).parts
    roots=[i for i,p in enumerate(parts[:-1]) if re.sub("[^a-z0-9]","",p.lower()).startswith(ROOT_WORDS[family])]
    if len(roots)!=1: raise ValueError("Image not in a unique original plugin directory")
    rel=list(parts[roots[0]+1:]); base=rel[-1]
    if family=="bubbleplots":
        # Standard plugin embeds the entire run name in filenames. Retain scientific plot
        # type/flow, not the run prefix. The digest resolves the precise original member.
        m=BUBBLE.search(base)
        if m: rel[-1]=m.group(1)+"."+m.group(2).lower()
    if any(len(x)>100 or not re.fullmatch(r"[A-Za-z0-9_.+-]+",x) or SENSITIVE.search(x)
           for x in rel):
        raise ValueError("Member name cannot be safely and unambiguously exposed")
    prefix={"rawtrace":"rawTrace","autocal":"autoCal","bubbleplots":"bubblePlots","chip_diagnostics":"chipDiagnostics"}[family]
    label="/".join([prefix,*rel])
    return label,label.casefold()


def _descriptor(data, suffix):
    with Image.open(io.BytesIO(data)) as im:
        fmt=im.format; w,h=im.size; frames=getattr(im,"n_frames",1)
        if fmt!=FORMATS.get(suffix):
            raise ValueError("Image content does not match expected passive raster format")
        if w*h>MAX_IMAGE_PIXELS or frames>128 or frames*w*h>MAX_TOTAL_PIXELS:
            raise ValueError("Image dimensions or frame count exceed safety bound")
        # Publish exact bytes only if their textual metadata do not reveal identifying
        # fields. Do not silently remove metadata: that would no longer be the original.
        for key,value in im.info.items():
            if isinstance(value,str) and SENSITIVE.search(str(key)+" "+value):
                raise ValueError("Embedded metadata prevented release of the original image")
        if im.info.get("exif") or "Raw profile type exif" in im.info:
            exif=im.getexif()
            if any(exif.get(t) for t in (315,34853,40093)) or any(
                    isinstance(v,str) and SENSITIVE.search(v) for v in exif.values()):
                raise ValueError("Identifying EXIF data prevented release of the original image")
        im.verify()
    ds=image_descriptors(data)
    if not ds or not all(math.isfinite(x) for x in ds.values()): raise ValueError("Source raster descriptor unavailable")
    return w,h,fmt,ds


def feature_value(images, feature):
    """Recompute precisely the frozen mean, population SD, or max across contributors."""
    m=re.fullmatch(r"plugin\.([a-z_]+)\.image\.([a-z0-9_]+)\.(std|mean|max)",feature)
    if not m or m[1] not in FAMILIES or len(images)<2: return None
    vals=[i.get("descriptors",{}).get(m[2]) for i in images]
    if any(v is None or not math.isfinite(v) for v in vals): return None
    return float({"mean":np.mean,"std":np.std,"max":np.max}[m[3]](np.asarray(vals,dtype=float)))


def _result(family,sha,reason):
    return dict(version=VERSION,status="unavailable",reason=reason,archive_sha256=sha,family=family,images=[])


def extract_families(archive_path, archive_sha256, families, asset_dir):
    """Scan and hash one CSA once. Returns family-keyed original files and per-image measurements.

    Caller must check that feature_value(images, feature) reproduces its saved target or
    sibling value before using these files to explain that metric. A missing family does
    not invalidate another independently verified family.
    """
    families=set(families); expected=str(archive_sha256).lower(); out=Path(asset_dir)
    results={f:_result(f,expected,"Not a supported image-derived plugin family") for f in families}
    allowed=families & FAMILIES
    if not allowed: return results
    records=defaultdict(list); payloads=defaultdict(dict); excluded=defaultdict(Counter)
    study_inventory=defaultdict(Counter); live_inventory=defaultdict(Counter); live_ineligible=set()
    raw_seen=Counter(); invalid={}; names=defaultdict(set); keys=defaultdict(set); n=Counter()
    total=0
    try:
        if not SHA.fullmatch(expected): raise ValueError("Missing or malformed source archive SHA-256")
        with Path(archive_path).open("rb") as fh:
            before=os.fstat(fh.fileno())
            if not stat.S_ISREG(before.st_mode): raise ValueError("Source archive is not a regular file")
            if _hash(fh)!=expected: raise ValueError("Source archive SHA-256 mismatch")
            fh.seek(0)
            for raw,size,opener in _sources(fh):
                suffix=PurePosixPath(raw).suffix.lower()
                if suffix not in IMAGE_EXTENSIONS: continue
                f=plugin_family(raw)
                if f not in allowed or f in invalid: continue
                name=_safe_member(raw)
                if not name or any(ord(c)<32 or ord(c)==127 for c in name):
                    invalid[f]="Unsafe or ambiguous source member path";continue
                if name.lower().startswith("csa/"): continue  # separate internal CSA tree not used for model plugin images
                if f=="rawtrace":
                    raw_seen[f]+=1
                    toks=[re.sub(r"[^a-z0-9]","",p.lower()) for p in PurePosixPath(name).parts[:-1]]
                    if "reseq" in name.casefold() or not any(t.startswith("rawtrace") for t in toks):
                        invalid[f]="Mixed, resequencing or unverified RawTrace source";continue
                if name in names[f]:
                    invalid[f]="Duplicate original plugin member";continue
                names[f].add(name)
                if len(names[f])>MAX_IMAGES or raw_seen[f]>MAX_IMAGES:
                    invalid[f]="Plugin raster member-count safety bound exceeded";continue
                if opener is None:
                    invalid[f]="Non-regular plugin image";continue
                # train_expanded_csa_outcomes.extract_one first skips final-report
                # filenames and oversize members. train_multimodal_csa.plugin_member_features
                # then increments the extension inventory before its target-name filter.
                # qpm_v30_metrics._new_target counts oversize images, but invalidates
                # that family (likewise for a target-revealing filename). Never decode
                # a skipped member or treat its presence as an actual contributor.
                if FINAL_REPORT.search(name):
                    excluded[f]["pre_inventory_final_report"]+=1;continue
                live_inventory[f][suffix]+=1
                if size>MAX_MEMBER:
                    excluded[f]["study_pre_inventory_oversize"]+=1;live_ineligible.add(f);continue
                study_inventory[f][suffix]+=1
                if TARGET_LEAKAGE_RE.search(name):
                    excluded[f]["post_inventory_target_named"]+=1;live_ineligible.add(f);continue
                if size<1 or (n[f]+1)>MAX_IMAGES:
                    invalid[f]="Raster member size or count exceeds safety bound";continue
                if total+size>MAX_READ_BYTES:
                    invalid[f]="Selected archive raster bytes exceed safety bound";continue
                total+=size; n[f]+=1
                try:
                    label,match=_labels(name,f)
                    if match in keys[f]: raise ValueError("Ambiguous scientific plugin member key")
                    keys[f].add(match)
                    with opener() as src:
                        data=src.read(size+1)
                    if len(data)!=size: raise ValueError("Original source image size mismatch")
                    w,h,fmt,ds=_descriptor(data,suffix)
                    image_sha=hashlib.sha256(data).hexdigest(); filename=image_sha+EXT[fmt]
                    records[f].append(dict(member=label,match_key=match,sha256=image_sha,filename=filename,
                        archive_member_sha256=hashlib.sha256(raw.encode("utf-8","surrogateescape")).hexdigest(),
                        width=w,height=h,size_bytes=len(data),format=fmt,descriptors=ds))
                    payloads[f][filename]=data
                except (ValueError,OSError,EOFError,Image.DecompressionBombError) as exc:
                    invalid[f]=str(exc) if type(exc) is ValueError else "Source raster could not be decoded"
            after=os.fstat(fh.fileno())
            if (before.st_size,before.st_mtime_ns,before.st_ctime_ns)!=(after.st_size,after.st_mtime_ns,after.st_ctime_ns):
                raise ValueError("Source archive changed during verification")
        for f in allowed:
            if f in invalid or len(records[f])<2:
                results[f]=_result(f,expected,invalid.get(f,"Fewer than two verified contributing plugin images"));continue
            if out.is_symlink(): raise ValueError("Image asset directory is a symbolic link")
            out.mkdir(exist_ok=True,parents=True)
            for name,blob in payloads[f].items(): _publish(out,name,blob)
            results[f]=dict(version=VERSION,status="available",reason="",archive_sha256=expected,family=f,
                            images=records[f],recipe_excluded_counts=dict(excluded[f]),
                            study_inventory_extensions=dict(study_inventory[f]),inventory_extensions=dict(study_inventory[f]),
                            live_inventory_extensions=dict(live_inventory[f]),live_eligible=f not in live_ineligible)
    except (OSError,EOFError,ValueError,RuntimeError,tarfile.TarError,zipfile.BadZipFile) as exc:
        reason=str(exc) if type(exc) is ValueError else f"Source archive unavailable or unreadable ({type(exc).__name__})"
        results.update({f:_result(f,expected,reason) for f in allowed})
    return results


def extract_family(archive_path, archive_sha256, family, asset_dir):
    return extract_families(archive_path,archive_sha256,[family],asset_dir)[family]
