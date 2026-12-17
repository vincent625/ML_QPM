"""Read-yield diagnostics: shared live and audited fleet entry points."""
import csv
from hashlib import sha256
import io
import json
from pathlib import Path
import tarfile
import zipfile

import qpm_extra_maps as maps
from qpm_extra_peers import PeerIndex, LOW_READ_TAIL
from qpm_extra_sources import extract
from qpm_reference_qualification import lane_tokens

ROOT = Path(__file__).resolve().parent
FLEET = ROOT / "combined_fleet_refresh_20261201"
INPUT = FLEET / "extra_inputs" / "full"
BANK = ROOT.parent / "reference_banks/20261201_fleet_combined"
PIN = "3bc0ad1c4e615114e3e8bdd4923ada733849d6b3c18a074590d4c52b2f69c78a"
VERSION = "csa-signals-v1"
CODE = ("qpm_extra_diagnostics.py", "qpm_extra_maps.py", "qpm_extra_panel.py",
        "qpm_extra_peers.py", "qpm_extra_sources.py", "build_extra_sources.py",
        "qpm_reference_qualification.py", "qpm_v30_metrics.py", "outcome_reference.py",
        "train_multimodal_csa.py", "train_expanded_csa_outcomes.py", "build_extra_full.py")
INPUTS = ("manifest.json", "metrics.jsonl")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def dependencies():
    paths = [ROOT / f for f in CODE] + [INPUT / f for f in (*INPUTS, "maps.json")]
    return {p.name: digest(p) for p in paths}


def peer_index(expected=None):
    meta = json.loads((INPUT/"manifest.json").read_bytes())
    if (digest(BANK/"reference_bank_manifest.json") != PIN or meta["n"] != 2738
            or meta["newly_decoded"] != meta["n"] or meta["reviewed"] != 0
            or meta["extractor_sha256"] != digest(ROOT/"qpm_extra_sources.py")):
        raise ValueError("Wrong CSA input or extractor version")
    return PeerIndex(BANK, INPUT/"metrics.jsonl", expected_sha256=expected)


def fleet_index():
    idx = peer_index()
    maps.attach(idx, INPUT/"maps.json")
    prior = FLEET / "flow_panel_fleet_reports"
    seal = (prior/"flow_panel_complete.json").read_bytes()
    if sha256(seal).hexdigest() != "4c71d845699011d1b6034b4bcca1b3740416c1d10a6126169dcfa01742177a33":
        raise ValueError("Flow screen reference changed")
    data = (prior/"flow_diagnostics.csv").read_bytes()
    if sha256(data).hexdigest() != json.loads(seal)["files"]["flow_diagnostics.csv"]:
        raise ValueError("Flow screening inputs changed")
    idx.flow = {}
    for r in csv.DictReader(io.StringIO(data.decode("utf-8-sig"))):
        oid = r["observation_id"]
        if oid in idx.flow or idx.rows[oid]["physical_run_id"] != r["physical_run_id"]:
            raise ValueError("Wrong or duplicate flow target")
        idx.flow[oid] = r["severity"]
    if set(idx.flow) != set(idx.rows):
        raise ValueError("Missing flow comparison")
    return idx


def _pair(first, second, peer, index):
    if first and second and first["member"] == second["member"]:
        return first, second, peer, index.measurements[peer]["int75"]
    return None


def fleet_case(index, oid):
    from qpm_extra_panel import render
    rows = index.compare(oid)
    lanes = lane_tokens(index.rows[oid]["chip_lane"])
    peer = maps.choose(index, lanes, rows["int75"])
    pair = _pair(index.maps[oid], index.maps[peer], peer, index) if peer else None
    return render(index.measurements[oid], rows, index.is_low_reads(oid), pair, index.flow[oid])


def active_inputs():
    """Only borrow from the activated release. A standalone plugin can abstain."""
    ctl = FLEET/"release_control"
    try:
        ticket = json.loads((ctl/"extra_presentation_activated.json").read_bytes())
        seal = (FLEET/"extra_fleet_reports"/"extra_complete.json").read_bytes()
        if ((ctl/"extra_presentation_restored.json").exists() or
                sha256(seal).hexdigest() != ticket["extra_seal_sha256"]):
            return None
        proof = json.loads(seal)
        if proof["status"] != "passed" or proof["bank_sha256"] != PIN:
            return None
        expected = proof["renderer_sha256"]
        if (all(digest(ROOT / f) == expected[f] for f in CODE)
                and all(digest(INPUT / f) == expected[f] for f in INPUTS)):
            return expected["metrics.jsonl"]
    except (KeyError, TypeError, ValueError, OSError):
        pass
    return None


def live_fingerprint():
    return dict(version=VERSION, modules={f:digest(ROOT/f) for f in CODE if (ROOT/f).is_file()},
                comparison_inputs=active_inputs())


def cache_valid(compact, row):
    audit = compact.get("csa_signals") or {}
    return (audit.get("archive_sha256") == row.get("archive_sha256")
            and audit.get("fingerprint") == live_fingerprint()
            and audit.get("status") == "checked")


def live_case(project, meta, trigger, source, flow_severity=None):
    from qpm_extra_panel import render
    oid = meta["observation_id"]
    screen = trigger.get("chip_lane_read_criterion") or {}
    low = bool(trigger.get("below_chip_lane_read_criterion")
               or "total_reads" in (trigger.get("low_outcomes") or []))
    fp = live_fingerprint()
    raw = dict(archive_sha256=None, events=0, zero_events=0, matched_lanes=0, vacuum_state="unavailable")
    rows = pair = None
    reason = "unverified target archive"
    status = "unavailable"
    try:
        if source:
            path, sha = source
            lane_field = screen.get("evaluated_lane_tokens")
            if isinstance(lane_field, (list, tuple)):
                lane_field = "_".join(map(str, lane_field))
            lanes = lane_tokens(lane_field) or lane_tokens(meta.get("chip_lane"))
            noted = lane_tokens(meta.get("chip_lane"))
            if lanes and noted and sorted(lanes) != sorted(noted):
                raise ValueError("Scope and outcome disagree on analyzed lanes")
            if lanes and screen.get("evaluated_lane_count") and len(lanes) != int(screen["evaluated_lane_count"]):
                lanes = None
            raw = extract(path, sha, lanes or ())
            reason = "verified reference unavailable"
            if fp["comparison_inputs"]:
                idx = peer_index(fp["comparison_inputs"])
                rows = idx.compare_live(project, oid, raw)
                status = "checked"
                peer = maps.choose(idx, lanes, rows["int75"])
                if peer:
                    ref = idx.rows[peer]["archive_sha256"]
                    pair = _pair(maps.read_map(path, sha, lanes),
                                 maps.read_map(maps.files(idx)[ref], ref, lanes), peer, idx)
    except (ValueError, KeyError, OSError, RuntimeError, TypeError, EOFError, ImportError,
            tarfile.TarError, zipfile.BadZipFile):
        # A missing source or unavailable historical bank cannot be interpreted as normal.
        pass
    if rows is None:
        rows = {k:dict(target=raw.get(k), flag="unresolved", status=reason,
                       direction_for_lower_reads="none", peer_runs=0) for k in LOW_READ_TAIL}
    html, audit = render(raw, rows, low, pair, flow_severity)
    audit.update(fingerprint=fp, status=status, measurements=raw, comparisons=rows)
    return html, audit
