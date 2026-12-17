"""Atomically publish cases as their fresh measurements become available."""
from collections import Counter
import concurrent.futures as cf
import csv
from datetime import datetime, timezone
import fcntl
from html import escape
import io
import json
import multiprocessing
import os
from pathlib import Path
import tempfile
import time
import traceback

from . import __version__, csa_diagnostics
from .batch import save
from .evidence_ranking import totals
from .reference import Reference, file_sha256
from .report import render_case

_ref = _counts = None


def case_info(dest):
    result = json.loads((dest / "results.json").read_text())
    if result["observation_id"] != dest.name or result["version"] != __version__:
        raise ValueError("Wrong output identity")
    pid, _, sha = _ref.tasks[dest.name]
    if (result["physical_run_id"] != pid or result["provenance"]["archive_sha256"] != sha
            or result["provenance"]["bank_sha256"] != _ref.digest):
        raise ValueError("Changed case provenance")
    status = result["screening"]
    return dict(observation_id=dest.name, physical_run_id=pid, **result["run"],
                classification=status["classification"], reads=status["reads"], threshold=status["threshold"],
                report=f"cases/{dest.name}/report.html",
                **{name.split(".")[0]+"_sha256":file_sha256(dest/name) for name in ("report.html","detail.html","results.json")})


def publish(pair):
    source, dest = pair
    try:
        if not dest.exists():
            render_case(source, dest, _ref, _counts.get(dest.name, 0))
        return case_info(dest), None
    except Exception:
        return None, traceback.format_exc(limit=10)


def write(path, txt):
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as f:
        f.write(txt)
    os.replace(f.name, path)

def index(output, completed, failures, state):
    rows = sorted(completed.values(), key=lambda r: (r["date"],r["observation_id"]), reverse=True)
    counts = Counter(r["classification"] for r in rows)
    expected = len(_ref.tasks)
    complete = len(rows) == expected and not failures and set(completed) == set(_ref.tasks)
    state = "complete" if complete else state
    updated = datetime.now(timezone.utc).isoformat(timespec="seconds")
    status = dict(state=state, total=expected, completed=len(rows), pending=expected-len(rows)-len(failures),
                  failures=sorted(failures), physical_runs=len({r["physical_run_id"] for r in rows}),
                  by_class=counts, updated=updated)
    if rows:
        buf = io.StringIO()
        csvout = csv.DictWriter(buf, fieldnames=list(rows[0]))
        csvout.writeheader()
        csvout.writerows(rows)
        write(output / "cases.csv", buf.getvalue())
    body = [f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>SeqClue · Fleet</title>
<style>body{{font:15px/1.45 system-ui;color:#163d3a;background:#f6f9f7;max-width:1200px;margin:auto;padding:24px}}
table{{width:100%;background:white;border-collapse:collapse}}td,th{{text-align:left;padding:10px;border-bottom:1px solid #d8e4dd}}
h1{{font:700 36px Georgia}}a{{color:#006b60}}input,select{{border:1px solid #a8bfb4;border-radius:6px;font:inherit;padding:8px}}
</style><h1>SeqClue · Fleet reports</h1>
<p>v{__version__} · {state} · <b>{len(rows):,} / {expected:,}</b> cases · {len(failures)} failures · {updated}</p>
<label>Find a case <input id="filter" type="search" placeholder="Instrument, date or case"></label>
<select id="category" aria-label="Classification"><option value="">All screens</option>"""]
    for name,n in sorted(counts.items()):
        body.append(f'<option value="{name}">{name.replace("_"," ")} ({n})</option>')
    body.append('</select> <span id="n"></span><div style="overflow:auto"><table><thead><tr><th>Date</th><th>Instrument</th>'
                '<th>Chip / lanes</th><th>Screen</th><th>Reads</th><th>Case</th></tr></thead><tbody>')
    for r in rows:
        reads = f'{r["reads"]:,.0f}' if r["reads"] is not None else "Unavailable"
        name = r["classification"]
        body.append(f'<tr data-kind="{name}"><td>{r["date"]}</td><td>{r["instrument"]}</td>'
                    f'<td>{r["chip"]} / {r["lane"]}</td><td>{name.replace("_"," ")}</td><td>{reads}</td>'
                    f'<td><a href="{r["report"]}">{r["observation_id"]}</a></td></tr>')
    body.append("""</tbody></table></div><script>
const s=document.querySelector('#filter'),c=document.querySelector('#category');
function find(){let n=0;for(const r of document.querySelectorAll('tbody tr')){
r.hidden=!!(c.value&&r.dataset.kind!==c.value)||!r.textContent.toLowerCase().includes(s.value.toLowerCase());
if(!r.hidden)n++}document.querySelector('#n').textContent=n+' cases'}
s.oninput=c.onchange=find;find()</script></html>""")
    write(output / "index.html", "".join(body))
    save(output / "progress.json", status)
    return complete

def publish_fleet(cache, output, workers, *, watch=False):
    global _ref, _counts
    _ref = Reference()
    plan = json.loads((cache / "plan.json").read_text())
    if plan["bank"] != _ref.digest or plan["scopes"] != len(_ref.tasks):
        raise ValueError("Numerical stage belongs to another bank")
    output.mkdir(parents=True, exist_ok=True, mode=0o700)
    lock = (output / "publication.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    dest = output / "cases"
    dest.mkdir(mode=0o700, exist_ok=True)
    reports, errors = {}, set()
    index(output, reports, errors, "checking sources")
    _counts = totals(_ref.path)
    csa_diagnostics.fleet_inputs()
    print("Diagnostic references verified; generating reports", flush=True)
    with cf.ProcessPoolExecutor(max_workers=min(4,workers), mp_context=multiprocessing.get_context("fork")) as pool:
        while True:
            progress = json.loads((cache / "progress.json").read_text())
            ready = set(p.name for p in cache.iterdir() if p.name in _ref.tasks)
            pending = ready - reports.keys() - errors
            futures = {pool.submit(publish, (cache / oid, dest / oid)): oid for oid in sorted(pending)}
            for f in cf.as_completed(futures):
                oid = futures[f]
                item, error = f.result()
                if error:
                    errors.add(oid)
                    (cache / (oid + ".publish_error")).write_text(error)
                    print(oid, "failed", flush=True)
                else:
                    reports[oid] = item
                if len(reports)<10 or len(reports)%25 == 0:
                    index(output, reports, errors, "publishing")
            terminal = progress["state"] in {"complete","incomplete"}
            if index(output, reports, errors, "incomplete" if terminal or not watch else "publishing"):
                print("Verified all reports", flush=True)
                return
            if len(errors) >= 4 or terminal:
                raise RuntimeError("Incomplete run: inspect progress.json and private job logs")
            if not watch:
                return
            time.sleep(15)
