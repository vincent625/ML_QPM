"""Offline CSA coverage audit: replay the frozen tiered policy and numeric-bank policy.

This is not imported by the plugin. No report HTML, source images or raw archives
are needed. Columns are counts across the frozen ten total-read metrics, at the
analysis-scope level. Coverage is not diagnostic accuracy.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from hashlib import sha256
import json
import os
from pathlib import Path
import tempfile

import qpm_extra_diagnostics as source
import qpm_v30_metrics as legacy
from qpm_reference_bank import MANIFEST, file_sha256

from .csa_bank import CSABank, strength


def _roster(bank):
    core = source.BANK
    if file_sha256(core / MANIFEST) != bank.source_digest:
        raise ValueError("Wrong comparison roster")
    manifest = json.loads((core / MANIFEST).read_text())
    name = "peer_screen_by_observation.csv"
    raw = (core / name).read_bytes()
    if sha256(raw).hexdigest() != manifest["artifacts"][name]["sha256"]:
        raise ValueError("Unverified read screens")
    screens = {r["observation_id"]: r for r in csv.DictReader(raw.decode("utf-8-sig").splitlines())}
    old = legacy.load_metric_context(bank=core)
    if (screens.keys() != bank.targets.keys() or old.rows.keys() != bank.targets.keys()
            or old.ranks != bank.ranks or any(bank.manifest["inputs"][Path(k).name] != v
                                              for k, v in old.policy["source_sha256"].items())):
        raise ValueError("CSA roster or ML study changed")
    good = {r["physical_run_id"] for r in old.rows.values() if r["good"]}
    if (bank.good != good or set(bank.donors) != {k for k,r in old.rows.items() if r["good"]}):
        raise ValueError("Different qualified reference population")
    return screens, old


def _summary(rows):
    return dict(scopes=len(rows), physical_runs=len({r["physical_run_id"] for r in rows}),
                v036_scopes_with_comparison=sum(r["v036_compared"] > 0 for r in rows),
                v037_scopes_with_comparison=sum(r["v037_compared"] > 0 for r in rows),
                v036_all_ten=sum(r["v036_compared"] == 10 for r in rows),
                v037_all_ten=sum(r["v037_compared"] == 10 for r in rows),
                v037_any_history=sum(r["v037_any_reference"] > 0 for r in rows),
                v037_any_standard=sum(r["standard"] > 0 for r in rows),
                v036_metric_comparisons=sum(r["v036_compared"] for r in rows),
                v037_metric_comparisons=sum(r["v037_compared"] for r in rows),
                v037_scopes_with_support=sum(r["supporting"] > 0 and r["low_reads"] for r in rows),
                newly_covered=sum(r["v036_compared"] == 0 and r["v037_compared"] > 0 for r in rows),
                lost_coverage=sum(r["v036_compared"] > 0 and r["v037_compared"] == 0 for r in rows))


def _audit_votes(row, allowed):
    ids = row["peer_run_ids"]
    n = row["peer_runs"]
    if (len(ids) != n or len(set(ids)) != n or len(row["peer_values"]) != n
            or not set(ids) <= allowed or row["strength"] != strength(n)
            or (row["status"] == "compared") != (n >= 8)
            or (n < 8 and row["flag"] != "unresolved")):
        raise ValueError("Unexpected vote, age, duplication or strength")


def audit(bank):
    screens, old = _roster(bank)
    rows = []
    qualified = [r for r in old.rows.values() if r["good"]]
    for oid, target in sorted(bank.targets.items()):
        record = old.rows[oid]
        screen = screens[oid]
        pid = target["physical_run_id"]
        if (screen["physical_run_id"] != pid or record["physical_run_id"] != pid
                or target["archive_sha256"] != record["archive_sha256"]):
            raise ValueError("Replay target mismatch")
        fixed = screen["total_read_criterion_status"] == "below_threshold"
        relative = "total_reads" in screen["low_outcomes"].split(";")
        prior = legacy.compare_metrics(old, oid)
        current = bank.compare(oid)
        # Independently reconstruct admissibility using the original timestamps,
        # physical sibling groups and quality audit, not the new index.
        allowed = {r["physical_run_id"] for r in qualified
                   if r["physical_run_id"] != pid and r["archive_sha256"] != record["archive_sha256"]
                   and r["latest_sibling"] < record["ts"] and r["chip_type"] == record["chip_type"]
                   and r["assay_type"] == record["assay_type"]}
        evaluated = current["metrics"]["rows"]
        for r in [*evaluated, *current["comparisons"].values(), *current["process_comparisons"].values()]:
            _audit_votes(r, allowed)
        curves = current["flow_trace"]["donors"]
        ids = {c["run"] for c in curves}
        if len(ids) != len(curves) or not ids <= allowed:
            raise ValueError("Unexpected flow reference")
        counts = Counter(r["strength"] for r in evaluated)
        rows.append(dict(observation_id=oid, physical_run_id=pid,
                         chip=target["chip_type"], assay=target["assay_type"],
                         low_reads=fixed or relative, below_fixed=fixed, below_peers=relative,
                         qualified_prior_physical_runs=len(allowed),
                         v036_compared=prior["comparable_count"],
                         v037_compared=current["metrics"]["comparable_count"],
                         v037_any_reference=10-counts["unavailable"],
                         standard=counts["standard"], limited=counts["limited"],
                         exploratory=counts["exploratory"], single=counts["single"],
                         unavailable=counts["unavailable"],
                         supporting=sum(r["direction_for_lower_reads"] == "agrees with grouped-model sign"
                                        for r in evaluated) if fixed or relative else 0,
                         **{f"rank_{r['rank']}_peers": r["peer_runs"] for r in evaluated}))
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bank", type=Path, required=True)
    p.add_argument("--targets", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    os.umask(0o077)
    out = args.output.resolve()
    if out.exists() or out.is_relative_to(args.bank.resolve()) or out.is_relative_to(args.targets.resolve()):
        raise ValueError("Choose a new independent private audit directory")
    bank = CSABank(args.bank, args.targets)
    print("Verifying historical and current inputs, replaying metrics", flush=True)
    rows = audit(bank)
    with tempfile.TemporaryDirectory(dir=out.parent, prefix=".coverage_") as scratch:
        path = Path(scratch)
        table = path / "coverage.csv"
        with table.open("w", newline="", encoding="utf8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        summary = dict(csa_sha256=bank.digest, source_sha256=bank.source_digest,
                       replay_sha256=bank.targets_digest, table_sha256=file_sha256(table),
                       eligible_runs=len(bank.good), all_scopes=_summary(rows),
                       low_reads=_summary([r for r in rows if r["low_reads"]]),
                       verified="All CSA votes strictly prior, matched, qualified, unique per physical run",
                       policy="v036: frozen tiered comparison. v037: pooled by chip and assay. At least eight "
                              "measured physical runs for either to flag. Replay uses saved numeric measurements.",
                       interpretation="Comparison availability only; not diagnostic accuracy. "
                                      "Read screen: below fixed threshold or low total reads vs peers. "
                                      "All-scope totals include simulations on runs without low-read flags.")
        (path / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
        os.rename(path, out)
    print(json.dumps(summary["low_reads"], indent=2))


if __name__ == "__main__":
    main()
