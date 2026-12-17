"""Read only the seven audited post-run numeric signals from a supplied CSA."""
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import re

import qpm_extra_sources as src


# Only root plugin exports, never block-level, rerun or whole-chip substitutes.
_RESULTS = {
    "nikf_signalhistograms": ("nikf", "summary.zeromer.lane{}.G.stdv_data"),
    "true_loading": ("beads", "lane{}.true.bead"),
    "lane_diagnostics": ("loading", "lane_{}.loading"),
    "edgeeffects": ("edge_center", "lane{}.bead.center"),
    "pixeldriftv2": ("drift", "w2_drift.prerun_0003.q2"),
    "referencecheck": ("reference", None),
}
_LABELS = ("% Lib in Reference", "% Dimer in Reference")


def _displayed(data):
    """Read optional rounded lane percentages. Column five is the whole chip."""
    out = {}
    for row in re.split(r"</tr>", data.decode("utf-8", "replace"), flags=re.I):
        if not re.search(r"<tr\b", row, re.I) or "in Reference" not in row:
            continue
        cells = [re.sub(r"<[^<>]+>", "", c).strip()
                 for c in re.findall(r"<t[dh]\b[^<>]*>(.{0,2048}?)</t[dh]>", row, re.I | re.S)]
        if cells and cells[0] in _LABELS:
            if cells[0] in out:
                raise ValueError("duplicate reference row")
            if len(cells) == 6:
                out[cells[0]] = [src.finite(x.strip("%")) for x in cells[1:5]]
    return out


def _references(doc, block, lanes):
    lib, dimer = {}, {}
    if not doc or doc.get("has_all_inputs") is not True or block is None:
        return None, None
    for lane in lanes:
        row = doc.get("lane_" + lane)
        if not isinstance(row, dict):
            return None, None
        values = [src.finite(row.get("reference_percent_" + key))
                  for key in ("library", "dimer", "tf", "clean")]
        if any(v is None or not 0 <= v <= 100 for v in values) or abs(math.fsum(values) - 100) > 1e-6:
            return None, None
        for label, value in zip(_LABELS, values):
            if label in block:
                shown = block[label][int(lane) - 1]
                if shown is not None and (not 0 <= shown <= 100 or abs(shown - value) > 0.005000001):
                    return None, None
        lib[lane], dimer[lane] = values[:2]
    return src.lane_median(lib, lanes), src.lane_median(dimer, lanes)


def _number(doc, path):
    value = doc
    for key in path.split("."):
        if not isinstance(value, dict):
            return None
        value = value.get(key)
    if isinstance(value, list) and len(value) == 1:
        value = value[0]
    return src.finite(value)


def _read(blob, lanes, process=None):
    from qpm_process_checks import MEMBERS, decode
    parts = {}
    lanes = src.lane_ids(lanes)
    results = {}
    total = 0
    for raw, size, opener in src._members(blob):
        p = PurePosixPath(raw)
        if p.is_absolute() or ".." in p.parts or "\\" in raw or "\x00" in raw or len(p.parts) < 2:
            continue
        family, name = p.parts[0].lower(), p.name.lower()
        if process is not None and str(p).lower() in MEMBERS:
            field = MEMBERS[str(p).lower()]
            if field in parts or not 0 < size <= src.MAX_FILE:
                parts[field] = None
                continue
            with opener() as fh:
                payload = fh.read(size+1)
            parts[field] = payload if len(payload)==size else None
            continue
        if family == "referencecheck" and name == "referencecheck_block.html":
            field, path = "block", None
        elif family in _RESULTS and len(p.parts) == 2 and name == "results.json":
            field, path = _RESULTS[family]
        else:
            continue
        if field in results or not 0 < size <= src.MAX_FILE:
            results[field] = None
            continue
        results[field] = None
        total += size
        if total > src.MAX_TOTAL:
            raise ValueError("selected-member byte limit")
        with opener() as fh:
            data = fh.read(size + 1)
        try:
            if len(data) != size:
                raise ValueError("truncated member")
            if field == "block":
                results[field] = _displayed(data)
                continue
            doc = json.loads(data.decode("utf-8-sig"), object_pairs_hook=src._unique)
            if not isinstance(doc, dict) or doc.get("has_all_inputs") is False:
                continue
            if field == "reference":
                results[field] = doc
            elif field == "drift":
                results[field] = _number(doc, path)
            else:
                values = {n: _number(doc, path.format(n)) for n in lanes}
                results[field] = src.finite(src.lane_median(values, lanes))
        except (ValueError, RecursionError):
            continue
    out = {key: results.get(key) for key, path in _RESULTS.values() if path}
    out["ref_lib"], out["ref_dimer"] = _references(results.get("reference"), results.get("block", {}), lanes)
    if process is not None:
        process.update(decode(parts,lanes))
    return out


def extract(path, sha, lanes, *, process=None):
    """Verify and parse the same bytes in memory. No archive paths or text leave this function."""
    path = Path(path)
    if path.is_symlink() or not path.is_file() or not 0 < path.stat().st_size <= src.MAX_ARCHIVE:
        raise ValueError("archive missing or outside limits")
    with path.open("rb") as fh:
        blob = fh.read(src.MAX_ARCHIVE + 1)
    if len(blob) > src.MAX_ARCHIVE or hashlib.sha256(blob).hexdigest() != sha:
        raise ValueError("archive digest mismatch")
    result = dict(archive_sha256=sha, **_read(blob, lanes, process))
    if process is not None:
        process["archive_sha256"] = sha
    return result
