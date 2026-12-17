"""Separate QA only: compare the current published cases to the v0.35 numerical roster."""
import argparse
import csv
import gzip
import json
import math
import os
import tempfile
from pathlib import Path

from qpm_reference_bank import file_sha256


def same_number(current, original):
    if original in ("", "nan", None):
        return current is None
    return current is not None and math.isclose(current, float(original), rel_tol=1e-8, abs_tol=1e-10)


def check_ranked(result, table, errors):
    """Use archived numbers only for independent QA, never as a scoring input."""
    views = result["qpm"]["views"]
    if not views:
        return 0
    oid = result["observation_id"]
    if not table.is_file():
        errors.append((oid, "missing prior scan"))
        return 0
    lookup = {}
    with gzip.open(table,"rt",newline="") as f:
        for row in csv.DictReader(f):
            key = (row["branch"], row["view"], row["op"])
            lookup.setdefault(key, []).append(row)
    count = 0
    for branch, group in views.items():
        for name, view in group.items():
            for r in view["ranked"]:
                key = (branch, name, str(r["op"]))
                count += 1
                if not any(all(same_number(r[k], old[k]) for k in ("d","e","p","q","auc"))
                           for old in lookup.get(key, [])):
                    errors.append((oid, "ranked scores", *key))
    return count


def validate(root, prior, coverage=None):
    with prior.open(newline="") as f:
        original = {r["observation_id"]:r for r in csv.DictReader(f)}
    with (root / "cases.csv").open(newline="") as f:
        current = list(csv.DictReader(f))
    checks = {}
    if coverage:
        report = json.loads((coverage / "summary.json").read_bytes())
        if report["table_sha256"] != file_sha256(coverage / "coverage.csv"):
            raise ValueError("CSA comparison ledger changed")
        with (coverage / "coverage.csv").open(newline="") as f:
            checks = {r["observation_id"]:r for r in csv.DictReader(f)}
        if set(checks) != set(original):
            raise ValueError("CSA and QPM checks use different scopes")
    seen, errors = set(), []
    ranked = 0
    for row in current:
        oid = row["observation_id"]
        if oid not in original or oid in seen:
            raise ValueError("Invalid or repeated case")
        seen.add(oid)
        folder = root / "cases" / oid
        for name in ("results.json", "detail.html", "report.html"):
            if file_sha256(folder / name) != row[name.split(".")[0]+"_sha256"]:
                errors.append((oid, name))
        result = json.loads((folder / "results.json").read_text())
        if checks:
            source = checks[oid]
            metrics = result["plugin_metrics"]
            comparable = sum(r["status"]=="compared" for r in metrics)
            if (result["provenance"].get("csa_bank_sha256") != report["csa_sha256"]
                    or result["provenance"].get("csa_targets_sha256") != report["replay_sha256"]
                    or result["physical_run_id"] != source["physical_run_id"]
                    or result["screening"]["read_trigger"] != (source["low_reads"] == "True")
                    or len(metrics) != 10 or comparable != int(source["v037_compared"])
                    or any(r["peer_runs"] != int(source[f'rank_{r["rank"]}_peers']) for r in metrics)
                    or result["csa"]["ranked_coverage"]["supports"] != int(source["supporting"])):
                errors.append((oid,"CSA coverage or reference mismatch"))
            if {p.name for p in folder.iterdir()} != {"report.html","detail.html","results.json"}:
                errors.append((oid,"unexpected assets"))
        for key in ("classification","physical_run_id"):
            if row[key] != original[oid][key]:
                errors.append((oid,key))
        for key in ("archive_sha256","bank_sha256"):
            if result["provenance"][key] != original[oid][key.replace("bank_", "bank_manifest_")]:
                errors.append((oid,key))
        if result["qpm"]["waveforms"] != int(original[oid]["waveform_count"]):
            errors.append((oid,"waveform_count"))
        ranked += check_ranked(result, prior.parent/"reports"/oid/"all_scanned_operations.csv.gz", errors)
    return dict(planned=len(original), checked=len(seen), ranked_events_checked=ranked,
                csa_scopes_checked=len(seen) if checks else 0, differences=errors,
                complete=seen==set(original) and not errors)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--coverage", type=Path, help="Verify per-metric counts against the checked CSA coverage ledger")
    parser.add_argument("--save", action="store_true", help="Write validation.json inside the checked release")
    args = parser.parse_args()
    prev = Path(__file__).resolve().parent / "combined_fleet_refresh_20261201/fleet_reports/all_scope_reports.csv"
    result = validate(args.root, prev, args.coverage)
    if args.save:
        with tempfile.NamedTemporaryFile(mode="w", dir=args.root, delete=False) as f:
            json.dump(result, f, indent=2)
        os.replace(f.name, args.root / "validation.json")
    print(json.dumps(result))
    if result["differences"]:
        raise SystemExit(1)
