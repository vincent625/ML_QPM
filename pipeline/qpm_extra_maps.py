"""Pair related original C maps, without assuming a heat map measures Int75."""
from base64 import b64encode
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import tarfile
import zipfile

from PIL import Image
from qpm_extra_sources import _members, MAX_ARCHIVE
from qpm_reference_qualification import lane_tokens


def member(lanes):
    if not lanes:
        return None
    if len(lanes) == 1 and lanes[0] in (1, 2, 3, 4):
        scope = "lane_" + str(lanes[0])
    elif sorted(lanes) == [1, 2, 3, 4]:
        scope = "all"
    else:
        return None
    return f"NucStepSpatialV2/multilane_{scope}_C_norm_max_diff_spa_density.png"


def choose(index, lanes, row):
    """Only an observed peer for this exact lane scope, nearest the peer median."""
    if row["flag"] not in ("above range", "below range") or not member(lanes):
        return None
    eligible = [(abs(index.measurements[oid]["int75"] - row["median"]), oid)
                for oid in row["peer_observation_ids"]
                if member(lane_tokens(index.rows[oid]["chip_lane"])) == member(lanes)]
    return min(eligible)[1] if eligible else None


def decode(blob, expected):
    png = None
    for name, size, opener in _members(blob):
        if str(PurePosixPath(name)) != expected:
            continue
        if not 0 < size <= 3*1024**2 or png is not None:
            return None
        with opener() as f:
            png = f.read(size+1)
        if len(png) != size:
            return None
    if not png:
        return None
    with Image.open(io.BytesIO(png), formats=("PNG",)) as im:
        if im.width*im.height > 4_000_000 or im.n_frames != 1:
            return None
        pixels = im.convert("RGBA")
        pixels.info.clear()
        output = io.BytesIO()
        pixels.save(output, format="PNG")
    return dict(png=b64encode(output.getvalue()).decode("ascii"),
                original_sha256=hashlib.sha256(png).hexdigest(), member=expected)


def read_map(path, sha, lanes):
    if not member(lanes):
        return None
    try:
        path = Path(path)
        if path.is_symlink() or not path.is_file() or not 0 < path.stat().st_size <= MAX_ARCHIVE:
            return None
        with path.open("rb") as f:
            data = f.read(MAX_ARCHIVE+1)
        if len(data) > MAX_ARCHIVE or hashlib.sha256(data).hexdigest() != sha:
            return None
        result = decode(data, member(lanes))
        if result:
            return dict(archive_sha256=sha, **result)
    except (OSError, ValueError, EOFError, Image.DecompressionBombError,
            tarfile.TarError, zipfile.BadZipFile):
        return None


def files(index):
    spec = json.loads((index.bank/"reference_bank_manifest.json").read_bytes())
    name = "csa_transfer_manifest.csv"
    data = (index.bank/name).read_bytes()
    if hashlib.sha256(data).hexdigest() != spec["artifacts"][name]["sha256"]:
        raise ValueError("Invalid map archive index")
    return {r["sha256"]:index.bank/r["local_path"]
            for r in csv.DictReader(io.StringIO(data.decode("utf-8-sig")))}


def _task(args):
    oid, source, sha, lanes = args
    return oid, read_map(source, sha, lanes)


def prepare(index, output, workers=10, previous=None):
    paths = files(index)
    requested = set()
    for oid, row in index.rows.items():
        peer = choose(index, lane_tokens(row["chip_lane"]), index.compare(oid)["int75"])
        if peer:
            requested.update((oid, peer))

    existing = previous or {}
    maps, todo = {}, []
    for oid in sorted(requested):
        sha = index.rows[oid]["archive_sha256"]
        lanes = lane_tokens(index.rows[oid]["chip_lane"])
        cached = existing.get(oid)
        if cached and cached["archive_sha256"] == sha and cached["member"] == member(lanes):
            maps[oid] = cached
        else:
            todo.append((oid, paths[sha], sha, lanes))
    print(f"Matched maps: {len(todo)} to read; {len(maps)} verified", flush=True)
    with ProcessPoolExecutor(workers) as pool:
        maps.update(pool.map(_task, todo))
    data = dict(schema="paired-c-maps-v1", source=index.sha256, maps=maps)
    encoded = json.dumps(data, sort_keys=True, separators=(",", ":")).encode()
    with output.open("xb") as f:
        f.write(encoded)
    print("Verified images", sum(bool(x) for x in maps.values()), flush=True)


def attach(index, path):
    cache = json.loads(path.read_bytes())
    if cache["source"] != index.sha256 or cache["schema"] != "paired-c-maps-v1":
        raise ValueError("Map input mismatch")
    for oid, image in cache["maps"].items():
        record = index.rows[oid]
        if image and (image["archive_sha256"] != record["archive_sha256"] or
                      image["member"] != member(lane_tokens(record["chip_lane"]))):
            raise ValueError("Map does not match source or scope")
    index.maps = cache["maps"]


if __name__ == "__main__":
    import argparse
    import os
    from qpm_extra_diagnostics import peer_index, INPUT
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    parser.add_argument("--reuse-sha256", help="Digest of verified earlier map batch for identical source archives")
    expected = parser.parse_args().reuse_sha256
    previous = None
    if expected:
        data = (INPUT.parent/"maps.json").read_bytes()
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError("Map batch changed")
        previous = json.loads(data)["maps"]
    prepare(peer_index(), INPUT/"maps.json", previous=previous)
