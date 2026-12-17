"""Fresh scan → display priorities, coverage and a compact numerical audit."""
from __future__ import annotations

import re
from collections import defaultdict
from qpm_v30_ranking import rank_scope
from qpm_compact_fleet_evidence import clockkey
from qpm_compact_fleet_report import waveform_index

WORKFLOWS = ("adapter ligation", "barcode transfer", "reaction well", "amplification", "magnetic",
             "magmax", "purification", "library preparation", "normalization", "chip loading", "sequencing",
             "loading", "templating", "ligation", "digest", "udg", "pooling", "cleanup", "wash", "elution")
PUBLIC = ("op", "step", "operation", "volume", "d", "e", "auc", "p", "q", "tier", "rank",
          "n_affected", "n_surviving", "n_reference", "n_instruments", "n_cal", "background_median",
          "background_q95", "elapsed_target", "elapsed_reference", "tie_n", "material")


def tier(row):
    if row["tier"] == "supported":
        return 0
    return 1 if row["p"] is not None and row["p"] <= .05 else 2


def coverage(rows, total):
    """Each operation counts once per view, even in multiple display roles."""
    measured = set()
    counts = [set() for _ in range(3)]
    for r in rows:
        op = r["op"]
        if op is None or r["d"] is None or r["e"] is None:
            continue
        measured.add(op)
        if r["d"] > 1 and r["e"] > 1:
            counts[0].add(op)
            if r["p"] is not None and r["p"] < .05:
                counts[1].add(op)
                if r["q"] is not None and r["q"] < .05:
                    counts[2].add(op)
    return dict(total=total, scanned=len(rows), scored=sum(r["d"] is not None for r in rows),
                both_scores=len(measured), tested=sum(r["p"] is not None for r in rows),
                qualifying=sum(r["tier"] in ("supported", "exploratory") for r in rows),
                outside=len(counts[0]), nominal=len(counts[1]), adjusted=len(counts[2]))

def _workflow(r):
    text = " ".join(str(r.get(k) or "") for k in ("step", "group", "stage")).lower()
    text = re.sub("[-_]+", " ", text)
    return next((s.capitalize() for s in WORKFLOWS if re.search(r"\b" + s + r"\b", text)), "Workflow step")


def rank(raw, meta, status, total):
    numbers, _, _ = waveform_index(raw, meta)
    if len(numbers) > total:
        raise ValueError("Retained waveforms exceed recorded command count")
    scans = {}
    ranking = rank_scope(raw, dropout="dropout" in status["branches"], low="low" in status["branches"],
                         frames_out=scans)
    summary = {"operations": total, "waveforms": len(numbers), "views": {}}
    prepared = {}
    for branch, audit in scans.items():
        views = ranking[branch]["views"]
        summary["views"][branch] = {}
        for view, rows in audit.items():
            records = list(rows.values())
            for r in records:
                if r["d"] is not None and r["op_id"] not in numbers:
                    raise ValueError("Scored event missing from quality-eligible stream")
                r["step"] = _workflow(r)
                r["safe_step"] = r["step"]
            views[view]["supported"] = min((r for r in records if r["tier"] == "supported"),
                                           key=clockkey, default=None)
            summary["views"][branch][view] = dict(
                coverage=coverage(records, total),
                ranked=[{k: r.get(k) for k in PUBLIC} for r in views[view]["ranked"]])
        prepared[branch] = (views, audit)
    return prepared, numbers, summary

def totals(project):
    import pandas as pd
    raw = pd.read_parquet(project / "qpm_operation_waveforms.parquet",
                          columns=["observation_id", "archive_id", "operation_index"], use_threads=False)
    if raw.operation_index.isna().any() or (raw.operation_index < 1).any():
        raise ValueError("Missing or invalid operation in command roster")
    if raw.duplicated(["observation_id", "operation_index"]).any():
        raise ValueError("Ambiguous command index in archive")
    if raw.groupby("observation_id").archive_id.nunique().gt(1).any():
        raise ValueError("Commands from multiple archives in one case")
    return raw.groupby("observation_id").size().to_dict()
