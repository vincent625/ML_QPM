"""SeqClue v0.37 numeric CSA references. No historical archives or images at inference."""
from __future__ import annotations

import argparse
from collections import defaultdict
import gzip
from hashlib import sha256
import json
import os
from pathlib import Path
from statistics import median

import numpy as np
import pandas as pd

from outcome_reference import normalize
from qpm_extra_peers import LOW_READ_TAIL
import qpm_flow_trace as trace
from qpm_mechanism_peers import TAIL, METRICS
from qpm_mechanisms import LABEL
from qpm_preparation_temperature import CHANNELS, MIN_VALID
from qpm_process_checks import combine
from qpm_v30_metrics import finite, _signature_matches, _result

SCHEMA = "seqclue-numeric-csa-037-1"
# Reviewed snapshots. Self-consistent edits to the manifest are not approval.
REFERENCE_SHA = "b3d28090618eff199344c4a52e328271203bca378f29bac4fa28dfed2f109246"
TARGETS_SHA = "05a19debe9e9381c6e0fcb9828c43feed83a7ac5f2bfbace569fd10e7a6a42ec"
MODE = "chip and assay, all instruments"
UNITS = {"loading": "%", "ref_lib": "%", "ref_dimer": "%", "beads": "beads",
         "edge_center": "beads", "contrast": "normalized luminance"}
PROCESS = {"flow_per_lane": ("Recorded flow per active lane", "recorded units/lane"),
           "vacuum_per_lane": ("Abnormal vacuum processes per evaluated lane", "events/lane"),
           **{k: (k + " · preparation median", "recorded units") for k in CHANNELS}}
RULES = dict(matching=["chip_type", "assay_type"], baseline_rule=MODE,
             eligibility="All sibling scopes meet the QPM qualification ledger",
             direction={**TAIL, **LOW_READ_TAIL},
             time_policy="Strictly prior recorded time; an entire physical run contributes once",
             strength={"single": 1, "exploratory": 2, "limited": 8, "standard": 20},
             minimum_runs_for_flag=8,
             uncertainty="Empirical 5th–95th percentiles are descriptive, not significance tests",
             process={k: list(v) for k,v in PROCESS.items()},
             metrics={k: [LABEL[k], UNITS.get(k, "plugin units")] for k in METRICS})


def encoded(obj):
    return json.dumps(obj, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()


def _read(folder, name, digest=None):
    path = folder / name
    if path.is_symlink() or not path.is_file():
        raise ValueError("Missing or indirect CSA resource: " + name)
    data = path.read_bytes()
    if digest is not None and sha256(data).hexdigest() != digest:
        raise ValueError("CSA checksum mismatch: " + name)
    raw = gzip.decompress(data) if name.endswith(".gz") else data
    item = json.loads(raw)
    if encoded(item) != raw:
        raise ValueError("Noncanonical CSA data: " + name)
    return item, sha256(data).hexdigest()


def _process_values(checks, flow):
    vac = checks["vacuum"]
    counts = vac["lane_records"]
    prep = checks["preparation"].get("temperature") or {}
    out = dict(flow_per_lane=flow["normalized_mean"], vacuum_per_lane=None)
    if vac["complete"] and counts:
        out["vacuum_per_lane"] = sum(c["count"] for c in counts.values()) / len(counts)
    for key in CHANNELS:
        row = prep.get("channels", {}).get(key, {})
        out[key] = (finite(row.get("median")) if prep.get("full_window")
                    and row.get("valid", 0) >= MIN_VALID else None)
    return out


def make_record(meta, ranks, measurements, extra, process, quality, flow, flow_trace):
    """Same projection for historical records, replay targets and isolated inputs."""
    sha = meta["archive_sha256"]
    if any(r.get("archive_sha256") != sha for r in (extra, process, measurements)):
        raise ValueError("Measurement source differs from target")
    details = combine(process, mode=meta["run_mode"], vacuum=extra, quality=quality, sha=sha)
    values = _process_values(details, flow)
    values.update({k: finite(measurements.get(k)) for k in METRICS})
    if not extra.get("signature"):
        values["contrast"] = None
    for rank in ranks:
        f, fam = rank["feature"], rank["family"]
        value = finite(meta.get(f))
        if (value is None or value < 0 or
                (fam == "rawtrace" and meta.get("_raw_guard") != "verified_original") or
                (".image." in f and not meta["_sig"].get(fam)) or
                meta.get("metric_source", "").startswith("Source archive failed")):
            value = None
        values[f] = value
    common = ("observation_id", "physical_run_id", "archive_id", "archive_sha256", "instrument_id",
              "chip_type", "assay_type", "run_mode", "chip_lane")
    base = {key: normalize(meta.get(key)) for key in common}
    # Round-trip tuples in composition signatures as JSON lists for both live and stored cases.
    sig = json.loads(encoded(meta["_sig"]))
    return dict(**base, timestamp=trace.utc(meta.get("ts")), values=values, signatures=sig,
                measurements=extra, process=details, flow=flow, trace=flow_trace)


class CSABank:
    """Validated, reusable numeric reference. Private targets are never index members."""

    def __init__(self, bank_dir, targets_dir=None):
        bank = Path(bank_dir)
        self.manifest, self.digest = _read(bank, "manifest.json", REFERENCE_SHA)
        m = self.manifest
        if m["schema"] != SCHEMA:
            raise ValueError("Wrong CSA schema")
        self.source_digest = m["source_sha256"]

        def read(name):
            return _read(bank, name, m["artifacts"][name])[0]

        if read("diagnostic_rules.json") != RULES:
            raise ValueError("Unsupported diagnostic policy")
        self.ranks = read("model_summary.json")["ranks"]
        if [r["rank"] for r in self.ranks] != list(range(1,11)):
            raise ValueError("Missing or changed top-ten order")
        self.donors = read("metric_references.json.gz")
        self.traces = read("flow_traces.json.gz")
        self.groups = defaultdict(list)
        self.last = {}
        instruments = {}
        for oid, rec in self.donors.items():
            k = (rec["chip_type"], rec["assay_type"])
            pid = rec["physical_run_id"]
            stamp = rec["timestamp"]
            if (not all(k) or not pid or oid != rec["observation_id"] or not stamp or trace.utc(stamp) != stamp
                    or not rec["instrument_id"] or instruments.setdefault(pid, rec["instrument_id"]) != rec["instrument_id"]):
                raise ValueError("Incomplete reference identity")
            self.last[pid] = max(stamp, self.last.get(pid, ""))
            self.groups[k].append(rec)
        self.good = set(self.last)
        if (len(self.donors) != m["scopes"] or len(self.good) != m["good_runs"]
                or sha256(encoded(sorted(self.good))).hexdigest() != m["qualified_sha256"]
                or len(self.traces) != m["traces"] or len({d["run"] for d in self.traces}) != len(self.traces)
                or any(d["run"] not in self.good or d["instrument"] != instruments[d["run"]]
                       for d in self.traces)):
            raise ValueError("Inconsistent qualified CSA donor roster")
        self.targets = {}
        if targets_dir is not None:
            path = Path(targets_dir)
            info, _ = _read(path, "manifest.json", TARGETS_SHA)
            if info["schema"] != SCHEMA or info["bank_sha256"] != self.digest:
                raise ValueError("Target measurements bound to a different CSA bank")
            rows, self.targets_digest = _read(path, "targets.json.gz", info["targets_sha256"])
            if (len(rows) != info["count"] or any(k != r["observation_id"] for k,r in rows.items())
                    or any(rows.get(k) != v for k,v in self.donors.items())):
                raise ValueError("Mismatched replay roster")
            self.targets = rows


    def compare(self, oid, *, project=None, trigger=None):
        """Score from scratch against earlier physical runs, never old report HTML."""
        if project is None:
            target = self.targets[oid]
            allowed = None
        else:
            from .csa_target import extract
            target, allowed = extract(self, Path(project), oid, trigger)
        key = (target["chip_type"], target["assay_type"])
        peers = [p for p in self.groups.get(key, ())
                 if self.last[p["physical_run_id"]] < target["timestamp"]
                 and p["physical_run_id"] != target["physical_run_id"]
                 and p["archive_sha256"] != target["archive_sha256"]
                 and (allowed is None or p["observation_id"] in allowed)]
        pids = {p["physical_run_id"] for p in peers}
        base = target["trace"] or dict(ctx={}, values=None, source="unavailable", reason="missing")
        # Exact physical lane positions, active count, flow count/order and pass
        # mode are additional requirements for comparable time-series overlays.
        curves = trace.matches(base["ctx"], [d for d in self.traces if d["run"] in pids])
        ml_rows = [_compare(target, peers, rank["feature"], rank) for rank in self.ranks]
        extra_rows = {k: _compare(target, peers, k) for k in METRICS}
        processes = {k: _compare(target, peers, k) for k in PROCESS}
        for row in [*ml_rows, *extra_rows.values(), *processes.values()]:
            if not set(row["peer_run_ids"]) <= pids or len(set(row["peer_run_ids"])) != row["peer_runs"]:
                raise ValueError("Invalid or duplicate bank vote")
        provenance = dict(csa_bank_sha256=self.digest, source_sha256=self.source_digest,
                          schema=SCHEMA, match_fields=RULES["matching"], eligible_runs=len(pids),
                          eligible_instruments=len({p["instrument_id"] for p in peers}))
        identity = dict(observation_id=oid, physical_run_id=target["physical_run_id"],
                        archive_sha256=target["archive_sha256"], chip=key[0], assay=key[1],
                        date=target["timestamp"][:10], run_mode=target["run_mode"])
        return dict(metrics=_result(ml_rows, RULES, oid), comparisons=extra_rows,
                    sequencing_flow=target["flow"], flow_trace=dict(**base, donors=curves),
                    measurements=target["measurements"], process_checks=target["process"],
                    process_comparisons=processes, target=identity, provenance=provenance)


def strength(n):
    return ("standard" if n >= 20 else "limited" if n >= 8 else "exploratory" if n >= 2
            else "single" if n == 1 else "unavailable")


def _compare(target, peers, key, rank=None):
    """One median vote per physical acquisition; no vote for unmeasured data."""
    value = target["values"].get(key)
    if rank:
        row = dict(rank)
    else:
        label, unit = PROCESS.get(key) or RULES["metrics"][key]
        row = dict(label=label, unit=unit)
    row.update(target=value, status="unresolved", flag="unresolved",
               q05=None, q25=None, median=None, q75=None, q95=None, strength="unavailable",
               peer_values=[], peer_run_ids=[], peer_instrument_ids=[], peer_runs=0,
               peer_instruments=0, reference_mode="none", direction_for_lower_reads="none",
               source_archive=target["archive_id"])
    if value is None:
        row["status"] = "target not measured"
        return row
    if not target["chip_type"] or not target["assay_type"] or not target["timestamp"]:
        row["status"] = "incomplete matching metadata"
        return row

    votes = defaultdict(list)
    instruments = set()
    for p in peers:
        v = p["values"].get(key)
        if v is None:
            continue
        if key == "contrast" and target["measurements"]["signature"] != p["measurements"]["signature"]:
            continue
        if rank and ".image." in key:
            fam = rank["family"]
            if not _signature_matches(target["signatures"].get(fam), p["signatures"].get(fam)):
                continue
        votes[p["physical_run_id"]].append(v)
        instruments.add(p["instrument_id"])
    if not votes:
        row["status"] = "no compatible prior measurements"
        return row
    runs = sorted(votes)
    vals = [float(median(votes[run])) for run in runs]
    n = len(vals)
    row.update(peer_run_ids=runs, peer_values=vals, peer_runs=n, reference_mode=MODE,
               peer_instrument_ids=sorted(instruments), peer_instruments=len(instruments),
               strength=strength(n))
    if n == 1:
        row.update(median=vals[0], status="single reference")
        return row
    for k, q in zip(("q05", "q25", "median", "q75", "q95"), np.quantile(vals, [.05,.25,.5,.75,.95])):
        row[k] = float(q)
    if n < 8:
        row["status"] = "exploratory only"
        return row
    lo, hi = row["q05"], row["q95"]
    tol = 16 * np.finfo(float).eps * max(1., abs(lo), abs(hi), abs(value))
    flag = ("below range" if value < lo - tol else "above range" if value > hi + tol else "within range")
    row.update(flag=flag, status="compared")
    if flag != "within range":
        if rank and rank.get("direction") in {"negative_conditional_association", "positive_conditional_association"}:
            support = (flag == "above range") == (rank["direction"] == "negative_conditional_association")
            row["direction_for_lower_reads"] = ("agrees with grouped-model sign" if support
                                                  else "opposes grouped-model sign")
        elif key in RULES["direction"]:
            row["direction_for_lower_reads"] = "supports" if RULES["direction"][key] == flag else "opposes"
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--build", action="store_true")
    p.add_argument("--bank", type=Path, required=True)
    p.add_argument("--targets", type=Path)
    args = p.parse_args()
    if args.build:
        if not args.targets:
            p.error("A separate private --targets directory is required to build")
        from .csa_bank_build import build
        os.umask(0o077)
        build(args.bank, args.targets)
    else:
        bank = CSABank(args.bank, args.targets)
        print(f"{len(bank.good)} qualified physical runs; {len(bank.traces)} flow traces")


if __name__ == "__main__":
    main()
