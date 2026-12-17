"""Resumable numerical rerun of every scope on the active combined bank."""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import fcntl
import json
import multiprocessing
import os
from pathlib import Path
import tempfile
import traceback

from .measure import measure
from .reference import file_sha256

PILOT_SIZE = 5
_ref = _index = None


def save(path, data):
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as out:
        json.dump(data, out, allow_nan=False, indent=2)
    os.replace(out.name, path)


def score(args):
    oid, dest = args
    try:
        return measure(_ref, oid, dest, index=_index), None
    except Exception as exc:
        return None, traceback.format_exc(limit=12)


def run(folder, workers=8, *, pilot=False, reference=None):
    global _ref, _index
    if not 1 <= workers <= 12:
        raise ValueError("Use 1–12 workers")
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    lock = (folder / "scoring.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    print("Verifying bank and roster", flush=True)
    if reference is None:
        from .banks import DEFAULT_TARGETS, open_banks
        reference = open_banks(targets=DEFAULT_TARGETS)
    from .qpm_bank import COMPACT_SHA256, CORE_SHA256
    compact = reference.digest == COMPACT_SHA256
    if compact and getattr(reference, "replay_path", None) is None:
        raise ValueError("Fleet scoring requires full replay inputs, not just the compact bank")
    _ref = reference
    active = sorted(_ref.tasks)
    if pilot:
        active = active[:PILOT_SIZE]
    root = Path(__file__).resolve().parents[1]
    sources = [root / name for name in ("qpm_dropout_plugin.py", "qpm_baseline_comparison.py",
               "seqclue_pipeline/qpm_analysis.py", "seqclue_pipeline/measure.py", "seqclue_pipeline/reference.py",
               "seqclue_pipeline/screening.py", "seqclue_pipeline/batch.py")]
    plan = dict(bank=_ref.digest, qpm_bank=_ref.qpm_digest, scopes=len(_ref.tasks), runs=len(_ref.times),
                code={str(p.relative_to(root)):file_sha256(p) for p in sources})
    if compact:
        plan["replay_source"] = CORE_SHA256
        plan["code"]["seqclue_pipeline/compact_replay.py"] = file_sha256(root / "seqclue_pipeline/compact_replay.py")
    if (folder / "plan.json").exists():
        from .plan import compatible
        if not compatible(folder / "plan.json", plan):
            raise ValueError("Measurement plan has changed. Choose a new folder.")
    else:
        save(folder / "plan.json", plan)
    pending = [(oid, folder / oid) for oid in active if not (folder / oid / "case.json").is_file()]
    done = len(active) - len(pending)
    failed = []
    def progress(state):
        save(folder / "progress.json", dict(state=state, planned=len(active), completed=done, failed=failed))
    progress("preparing")
    if pending:
        print(f"Loading QPM profiles for {len(pending)} cases", flush=True)
        _index = _ref.profiles()
        progress("scoring")
        print("Scoring", flush=True)
        with cf.ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("fork")) as pool:
            stream = iter(pending)
            futures = {}
            def submit():
                task = next(stream, None)
                if task:
                    futures[pool.submit(score, task)] = task[0]
            for _ in range(workers):
                submit()
            while futures:
                for f in cf.wait(futures, return_when=cf.FIRST_COMPLETED)[0]:
                    oid = futures.pop(f)
                    result, error = f.result()
                    if error:
                        failed.append(oid)
                        (folder / (oid + ".error")).write_text(error)
                    else:
                        done += 1
                    if done < 8 or done % 25 == 0 or error:
                        print(oid, result or "failed", done, flush=True)
                    progress("scoring")
                    if len(failed) < max(4, workers):
                        submit()
    progress("complete" if done == len(active) else "incomplete")
    if failed:
        raise RuntimeError("One or more cases failed; inspect private error files")
    _ref = _index = None


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    run(args.folder, args.workers, pilot=args.pilot)
