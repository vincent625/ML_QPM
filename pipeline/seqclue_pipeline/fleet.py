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

from . import __version__
from .batch import save
from .evidence_ranking import totals
from .reference import file_sha256
from .report import render_case

_ref = _counts = None
# QPM numerical checkpoint release accepted for the 0.37 migration. Never read
# case HTML, old metric decisions or old image galleries. Verify all input hashes.
PREVIOUS_PLAN = "be3b446bde0c103541cda8980027affb7e45bb95eb9cceaf3dee65437110b4ad"
MIGRATION = "ddcb15c363bb891f6ce43717735990068f1472073173bd0e4014a1ba421ef4c2"


def check_plan(cache, ref):
    path = cache / "plan.json"
    plan = json.loads(path.read_bytes())
    if (plan["bank"] != ref.digest or plan["scopes"] != len(ref.tasks)
            or plan["runs"] != len(ref.times)):
        raise ValueError("Numerical stage belongs to another bank")
    legacy = file_sha256(path) == PREVIOUS_PLAN
    if not legacy and plan.get("qpm_bank") != ref.qpm_digest:
        raise ValueError("QPM release changed or unknown checkpoint plan")
    root = Path(__file__).resolve().parents[1]
    stable = {"qpm_dropout_plugin.py", "qpm_baseline_comparison.py",
              "seqclue_pipeline/qpm_analysis.py", "seqclue_pipeline/screening.py"}
    for name in stable:
        if file_sha256(root / name) != plan["code"].get(name):
            raise ValueError("Incompatible QPM engine: " + name)
    migration = cache / "migration.json"
    if migration.exists():
        if legacy or file_sha256(migration) != MIGRATION:
            raise ValueError("Unverified checkpoint migration")
        ref.imported = json.loads(migration.read_bytes())["imported"]
        return "verified_036_and_037_numeric_checkpoints"
    if getattr(ref, "replay_path", None) is not None:
        return "verified_038_compact_replay"
    return "verified_036_numeric_checkpoint" if legacy else "verified_037_numeric_checkpoint"


def case_info(dest):
    if {p.name for p in dest.iterdir()} != {"report.html","detail.html","results.json"}:
        raise ValueError("Unexpected case files")
    result = json.loads((dest / "results.json").read_text())
    if result["observation_id"] != dest.name or result["version"] != __version__:
        raise ValueError("Wrong output identity")
    pid, _, sha = _ref.tasks[dest.name]
    if (result["physical_run_id"] != pid or result["provenance"]["archive_sha256"] != sha
            or result["provenance"]["bank_sha256"] != _ref.digest
            or result["provenance"]["qpm_bank_sha256"] != _ref.qpm_digest
            or result["provenance"]["csa_bank_sha256"] != _ref.csa.digest
            or result["provenance"]["csa_targets_sha256"] != _ref.csa.targets_digest):
        raise ValueError("Changed case provenance")
    status = result["screening"]
    metrics = result["plugin_metrics"]
    if [r["rank"] for r in metrics] != list(range(1,11)):
        raise ValueError("Missing ranked CSA measurement")
    for row in metrics:
        if (row["peer_runs"] < 8 and row["flag"] in ("above range","below range")
                or row["peer_runs"] > len(_ref.good)):
            raise ValueError("Inconsistent CSA comparison coverage")
    return dict(observation_id=dest.name, physical_run_id=pid, **result["run"],
                classification=status["classification"], reads=status["reads"], threshold=status["threshold"],
                low_reads=status["read_trigger"], comparable_metrics=sum(r["status"]=="compared" for r in metrics),
                supporting_metrics=result["csa"]["ranked_coverage"]["supports"],
                report=f"cases/{dest.name}/report.html",
                **{name.split(".")[0]+"_sha256":file_sha256(dest/name) for name in ("report.html","detail.html","results.json")})


def refresh_layout(source, dest, previous):
    """Refresh generated HTML only after a byte-for-byte check of all result data."""
    info = case_info(dest)
    for k in ("report_sha256", "detail_sha256", "results_sha256"):
        if info[k] != previous[k]:
            raise ValueError("Published case was modified: " + dest.name)
    with tempfile.TemporaryDirectory(prefix="seqclue-layout-") as tmp:
        new = Path(tmp) / dest.name
        render_case(source, new, _ref, _counts.get(dest.name, 0))
        if file_sha256(new / "results.json") != info["results_sha256"]:
            raise ValueError("Results changed during layout refresh: " + dest.name)
        for name in ("detail.html", "report.html"):
            write(dest / name, (new / name).read_text(encoding="utf-8"))


def publish(pair):
    source, dest = pair
    try:
        if not dest.exists():
            render_case(source, dest, _ref, _counts.get(dest.name, 0))
        elif dest.name in _ref.refresh_rows:
            refresh_layout(source, dest, _ref.refresh_rows[dest.name])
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
                  by_class=counts, updated=updated, version=__version__, qpm_bank_sha256=_ref.qpm_digest,
                  csa_bank_sha256=_ref.csa.digest, qpm_measurements=_ref.measurement_source)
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

def publish_fleet(cache, output, workers, *, watch=False, reference, refresh=False):
    global _ref, _counts
    _ref = reference
    _ref.measurement_source = check_plan(cache, _ref)
    output.mkdir(parents=True, exist_ok=True, mode=0o700)
    lock = (output / "publication.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    dest = output / "cases"
    dest.mkdir(mode=0o700, exist_ok=True)
    _ref.refresh_rows = {}
    if refresh:
        with (output / "cases.csv").open(newline="") as f:
            _ref.refresh_rows = {r["observation_id"]: r for r in csv.DictReader(f)}
        if set(_ref.refresh_rows) != {d.name for d in dest.glob("obs_*")}:
            raise ValueError("Published case inventory is incomplete")
    reports, errors = {}, set()
    existing_count = sum(1 for d in dest.glob("obs_*") if d.is_dir())
    if not (output / "cases.csv").exists():
        index(output, reports, errors, "checking sources")
    _counts = totals(_ref.replay_path or _ref.path)
    print("Diagnostic references verified; generating reports", flush=True)
    with cf.ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("fork")) as pool:
        while True:
            progress = json.loads((cache / "progress.json").read_text())
            ready = {p.name for p in cache.iterdir() if p.name in _ref.tasks and
                     p.name not in reports and (p / "case.json").is_file()}
            pending = ready - reports.keys() - errors
            sequence = sorted(pending)
            futures = {pool.submit(publish, (cache / oid, dest / oid)): oid for oid in sequence}
            for f in cf.as_completed(futures):
                oid = futures[f]
                item, error = f.result()
                if error:
                    errors.add(oid)
                    (output / (oid + ".publish_error")).write_text(error)
                    print(oid, "failed", flush=True)
                else:
                    reports[oid] = item
                if len(reports) >= existing_count and (len(reports)<10 or len(reports)%25 == 0):
                    index(output, reports, errors, "publishing")
            _ref.refresh_rows.clear()
            terminal = progress["state"] in {"complete","incomplete"}
            if index(output, reports, errors, "incomplete" if terminal or not watch else "publishing"):
                print("Verified all reports", flush=True)
                return
            if len(errors) >= 4 or terminal:
                raise RuntimeError("Incomplete run: inspect progress.json and private job logs")
            if not watch:
                return
            time.sleep(15)
