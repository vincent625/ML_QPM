"""Associate original plugin images with frozen target/physical-peer measurements.

Presentation only: no new good-run selection, hypothesis test, or score. Any
image offered as evidence must reproduce its source scope's stored descriptor.
"""
from __future__ import annotations

from collections import defaultdict
import csv
from functools import lru_cache
import math
import os
from pathlib import Path
from statistics import median

from qpm_v30_metrics import (DEFAULT_BANK, MATCH, _new_target, _signature_matches,
                             finite, load_metric_context, load_project_metric_context)

VERSION = "qpm-archived-plugin-images-1.1"
FAMILIES = {"rawtrace", "autocal", "bubbleplots", "chip_diagnostics"}
STATES = {"above range", "below range"}


def _close(x, y):
    a, b = finite(x), finite(y)
    return a is not None and b is not None and math.isclose(a, b, rel_tol=2e-9, abs_tol=1e-12)


@lru_cache(maxsize=24)
def _read_manifest(path, size, mtime_ns):
    records = defaultdict(list)
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        for r in csv.DictReader(stream):
            key = (r.get("archive_id"), r.get("sha256"))
            name = r.get("local_path")
            if all(key) and name and (not r.get("state") or r["state"] in {"transferred", "already_present"}):
                p = Path(name)
                p = p if p.is_absolute() else Path(path).parent / p
                if p not in records[key]:
                    records[key].append(p)
    return records


def _resolve(row, project=None):
    key = str(row["archive_id"]), str(row["archive_sha256"])
    for folder in dict.fromkeys(p for p in (project, DEFAULT_BANK) if p):
        p = Path(folder) / "csa_transfer_manifest.csv"
        if p.is_file():
            st = p.stat()
            for source in _read_manifest(p, st.st_size, st.st_mtime_ns).get(key, ()):
                if source.is_file():
                    return source
    raise ValueError("No accessible, digest-matched local source CSA is registered.")


def _priority(image):
    """Preset subject order; do not choose a plot for visually maximized differences."""
    basename = Path(image["match_key"]).name.lower()
    preferred = ("nucsteps.middle.bead.png", "nucsteps.inlet.bead.png", "nucsteps.outlet.bead.png",
                 "nucsmooth.middle.bead.png", "gain_curve.png", "dc_offset.png", "estimate_t0_spatial.png")
    rank = preferred.index(basename) if basename in preferred else len(preferred)
    return (rank, image["match_key"], image["member"])


def _matched_pairs(target, peer):
    """No guessed pairing by rank or an empty/pathological basename match."""
    def index(images):
        by = defaultdict(list)
        for i, im in enumerate(images):
            if im.get("match_key"):
                by[im["match_key"]].append(i)
        return by
    left, right = index(target["images"]), index(peer["images"])
    shared = [k for k in left if len(left[k]) == 1 and len(right.get(k, ())) == 1]
    shared.sort(key=lambda k: _priority(target["images"][left[k][0]]))
    return [{"target_index": left[k][0], "peer_index": right[k][0]} for k in shared]


def _candidates(target, row, bank, *, lane_specific):
    """Return only observed scope values equal to a reproduced physical-run vote."""
    eligible = bank.groups.get(tuple(target.get(k) for k in MATCH), ())
    mode = row.get("reference_mode")
    if mode not in {"same instrument, same lane", "same instrument, all lanes", "other instruments"}:
        return []
    ids, values = row["peer_run_ids"], row["peer_values"]
    if len(ids) != len(values) or len(set(ids)) != len(ids):
        return []
    votes = dict(zip(ids, values)); scopes = defaultdict(list)
    family, f = row["family"], row["feature"]
    for s in eligible:
        run = s["physical_run_id"]
        if (run not in votes or run == target["physical_run_id"] or not s["good"] or
                not (s["latest_sibling"] < target["ts"]) or not (s["ts"] < target["ts"])):
            continue
        same = s["instrument_id"] == target["instrument_id"]
        if (mode == "other instruments") == same:
            continue
        if mode == "same instrument, same lane" and str(s["chip_lane"]) != str(target["chip_lane"]):
            continue
        if family == "rawtrace" and s.get("_raw_guard") != "verified_original":
            continue
        if not _signature_matches(target.get("_sig", {}).get(family), s.get("_sig", {}).get(family)):
            continue
        v = finite(s.get(f))
        if v is not None and v >= 0:
            scopes[run].append((s, v))
    candidates = []
    for run, ss in scopes.items():
        vote = votes[run]
        if not _close(median(v for _, v in ss), vote):
            continue
        for s, v in ss:
            # The median of two siblings may be a synthetic number: do not attach
            # either sibling's image to that physical-run summary in that case.
            if _close(v, vote):
                mismatch = bool(lane_specific and str(s["chip_lane"]) != str(target["chip_lane"]))
                candidates.append((mismatch, abs(vote - row["median"]), str(run), str(s["observation_id"]), s, vote))
    return [(r[-2], r[-1]) for r in sorted(candidates, key=lambda r: r[:4])]


@lru_cache(maxsize=256)
def _extract_one(source, size, mtime_ns, digest, family, asset_dir):
    from qpm_native_plugin_images import extract_family
    return extract_family(source, digest, family, asset_dir)


def _count_proof(s, r, extraction):
    """Pick the recorded pipeline's inventory stage; never try two and accept whichever fits."""
    if (extraction.get("archive_sha256") != s.get("archive_sha256") or
            extraction.get("family") != r["family"]):
        raise ValueError("Original files and recorded source archive/family differ.")
    signature = s.get("_sig", {}).get(r["family"])
    expected = dict(signature[0]) if signature else {}
    policy = s.get("metric_source")
    if policy == "hash-matched archived feature matrix":
        origin = "study"
    elif policy == "Verified source CSA; frozen descriptor recipe, no refit":
        origin = "live"
        if extraction.get("live_eligible") is not True:
            raise ValueError("Original source would not pass the recorded live image-extraction policy.")
    else:
        raise ValueError("The certified inventory policy for this metric is unknown.")
    actual = extraction.get(origin + "_inventory_extensions")
    if not expected or expected != actual:
        raise ValueError("Per-extension source inventory disagrees with the recorded metric extraction policy.")
    excluded = extraction.get("recipe_excluded_counts", {})
    post = excluded.get("post_inventory_target_named", 0) if origin == "study" else 0
    if sum(expected.values()) != len(extraction["images"]) + post:
        raise ValueError("Per-extension inventory does not reconcile to verified contributing images.")
    return {"inventory_policy": origin, "inventory_count": int(sum(expected.values())),
            "inventory_extensions": expected, "recipe_excluded_count": int(post),
            "exclusions_by_processing_stage": dict(excluded)}


def _side(s, r, report_dir, asset_dir, *, project=None, extraction=None):
    from qpm_native_plugin_images import feature_value
    family, feature = r["family"], r["feature"]
    if family == "rawtrace" and s.get("_raw_guard") != "verified_original":
        raise ValueError("Original RawTrace source could not be established.")
    if extraction is None:
        source = _resolve(s, project)
        st = source.stat()
        extraction = _extract_one(source, st.st_size, st.st_mtime_ns, str(s["archive_sha256"]), family, asset_dir)
    if extraction.get("status") != "available":
        raise ValueError(extraction.get("reason") or "Original plugin files could not be verified.")
    originals = extraction.get("images", [])
    proof = _count_proof(s, r, extraction)
    measured = feature_value(originals, feature)
    if not _close(measured, s.get(feature)):
        raise ValueError("Original images did not reproduce the saved metric; no image substituted.")
    images = []
    for im in originals:
        filename = str(im["filename"]); digest = str(im["sha256"])
        path = asset_dir / filename
        if (len(digest) != 64 or not all(c in "0123456789abcdef" for c in digest) or
                Path(filename).name != filename or Path(filename).stem != digest or not path.is_file()):
            raise ValueError("Immutable original image asset is missing or invalid.")
        images.append({**{k: im[k] for k in ("member", "sha256", "width", "height", "match_key")},
                       **{k: im[k] for k in ("archive_member_sha256",) if k in im},
                       "href": os.path.relpath(path, report_dir).replace(os.sep, "/")})
    return {"observation_id": str(s["observation_id"]), "physical_run_id": str(s["physical_run_id"]),
            "instrument": str(s["instrument_id"]), "date": str(s["ts"])[:10],
            "lane": str(s.get("chip_lane", "")), "archive_id": str(s["archive_id"]),
            "archive_sha256": str(s["archive_sha256"]), "value": float(s[feature]),
            "source_count": len(images), **proof,
            "images": sorted(images, key=_priority),
            "recomputed_value": float(measured)}


def _base(r):
    return {"status": "unavailable", "reason": "Unresolved original image source.",
            "target": None, "peer": None, "pairs": [], "peer_pool_count": int(r.get("peer_runs") or 0)}


def build_gallery(metric_result, *, report_dir, target_project=None, config=None, asset_dir=None, metric_context=None):
    """Build an offline, JSON-safe original-file index; leave all saved scores unchanged."""
    result = {"version": VERSION, "observation_id": metric_result.get("observation_id"), "features": {}}
    flagged = [r for r in metric_result.get("rows", ()) if r.get("status") == "compared" and r.get("flag") in STATES]
    pictures = []
    for r in flagged:
        cell = result["features"][r["feature"]] = _base(r)
        if ".structured." in r["feature"]:
            cell.update(status="not_image_metric", reason="This value was calculated from a structured plugin results.json field, not from a plot. No original image generated this metric.")
        elif r["family"] in FAMILIES and r["feature"].startswith("plugin." + r["family"] + ".image."):
            pictures.append(r)
        else:
            cell.update(reason="No verified source-image recipe for this feature.")
    if not pictures:
        return result
    report_dir = Path(report_dir).resolve()
    asset_dir = Path(asset_dir).resolve() if asset_dir else report_dir / "original_images"
    try:
        combined=bool((config or {}).get("combined_fleet_release"))
        if combined and target_project is None:
            raise ValueError("Combined-fleet original sources require the explicit candidate bank")
        oid = result["observation_id"]
        from qpm_v30_metrics import combined_metric_context
        bank = metric_context or (combined_metric_context(target_project,oid) if combined else
                load_project_metric_context(target_project, config) if target_project is not None else load_metric_context())
        target = (_new_target(target_project, oid, bank, config or {}) if target_project is not None
                  else bank.rows.get(oid))
        if target is None:
            raise ValueError("Target is not identified in the certified bank or target project.")
        if target.get("observation_id") != oid:
            raise ValueError("Target observation identity does not match the report.")
        source = _resolve(target, target_project)
        asset_dir.mkdir(parents=True, exist_ok=True)
        from qpm_native_plugin_images import extract_families
        bundles = extract_families(source, str(target["archive_sha256"]), sorted({r["family"] for r in pictures}), asset_dir)
    except (ValueError, OSError, KeyError) as exc:
        for r in pictures:
            result["features"][r["feature"]]["reason"] = "Target original images unavailable: " + str(exc)
        return result
    for r in pictures:
        cell = result["features"][r["feature"]]
        f = r["feature"]
        try:
            if (str(r.get("source_archive")) != str(target["archive_id"]) or
                    not _close(r["target"], target.get(f))):
                raise ValueError("The target archive identity or measure disagrees with the saved result.")
            t = _side(target, r, report_dir, asset_dir, project=target_project, extraction=bundles[r["family"]])
        except (ValueError, OSError, KeyError) as exc:
            cell["reason"] = "Target original images unavailable: " + str(exc)
            continue
        cell.update(target=t, status="target_only", reason="Target originals verified; no verified same-view prior good-run example.")
        scope_specific = any("lane" in im["match_key"].lower() for im in t["images"])
        candidates = _candidates(target, r, bank, lane_specific=scope_specific)
        cell["eligible_measured_peer_scope_count"] = len(candidates)
        for candidate, vote in candidates:
            try:
                side = _side(candidate, r, report_dir, asset_dir, project=target_project) if combined else _side(candidate, r, report_dir, asset_dir)
            except (OSError, KeyError, ValueError):
                continue
            pairs = _matched_pairs(t, side)
            if not pairs:
                continue
            side["physical_run_value"] = float(vote)
            cell.update(peer=side, pairs=pairs, status="available", reason=(
                "An observed prior good physical run, not an average image. Select a measured sibling reproducing the run vote; "
                "for lane-specific images prefer the same lane, then the run closest to the saved peer median with verified matching views. "
                "Pairs match unique original plugin views; all verified contributing originals are listed."))
            break
    return result
