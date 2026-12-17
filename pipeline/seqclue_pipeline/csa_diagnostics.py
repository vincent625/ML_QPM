"""SeqClue CSA review: validated numerical inputs to one common report panel.

Fleet inputs are immutable for the lifetime of a job. No previously published
report is read. Fresh targets use isolated references, never a fleet ID lookup.
"""
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
import json
import os
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile

import qpm_extra_diagnostics as extra
import qpm_mechanism_sources as sources
import qpm_process_checks as checks

PROCESS_CACHE = extra.ROOT / "seqclue_cache" / "process"


def _process_signature():
    modules = (sources, sources.src, checks, checks.thermal)
    return sha256("".join(extra.digest(Path(m.__file__)) for m in modules).encode()).hexdigest()


def _process(task):
    oid, path, digest, lanes = task
    result = {}
    sources.extract(path, digest, lanes, process=result)
    if result["archive_sha256"] != digest or result["lanes"] != lanes:
        raise ValueError(f"Unexpected process identity: {oid}")
    return oid, result


def _encoded(data):
    return json.dumps(data, allow_nan=False, sort_keys=True, separators=(",", ":")).encode()


def _cached_process(tasks, workers):
    """Extract once per source and parser release. Only numeric process checks persist."""
    parser = _process_signature()
    key = sha256(_encoded([extra.PIN, parser])).hexdigest()
    dst = PROCESS_CACHE / (key + ".json")
    if dst.exists():
        if dst.is_symlink():
            raise ValueError("Indirect process cache")
        saved = json.loads(dst.read_bytes())
        records = saved["records"]
        if saved["sha256"] != sha256(_encoded(records)).hexdigest():
            raise ValueError("Invalid process cache digest")
    elif workers is None:
        # An individual case can be run before a batch has been prepared.
        return {}
    else:
        records = {}
        with ProcessPoolExecutor(max_workers=workers) as pool:
            jobs = [pool.submit(_process, t) for t in tasks]
            for job in as_completed(jobs):
                oid, data = job.result()
                records[oid] = data
                if len(records) % 250 == 0 or len(records) == len(tasks):
                    print(f"CSA process checks: {len(records)}/{len(tasks)}", flush=True)
        if parser != _process_signature():
            raise ValueError("Process parser changed during extraction")
        dst.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        content = _encoded(dict(sha256=sha256(_encoded(records)).hexdigest(), records=records))
        with NamedTemporaryFile(dir=dst.parent, delete=False) as tmp:
            tmp.write(content)
        os.replace(tmp.name, dst)
    if len(records) != len(tasks):
        raise ValueError("Incomplete process roster")
    for oid, _, digest, lanes in tasks:
        record = records[oid]
        if record["archive_sha256"] != digest or record["lanes"] != lanes:
            raise ValueError(f"Invalid process lineage: {oid}")
    return records


def process_inputs(workers=8):
    from all_csa_review_20261216.extract_fleet import tasks
    return _cached_process(list(tasks()), workers)


@dataclass(frozen=True)
class Fleet:
    outcomes: object
    comparisons: dict
    history: dict
    flow: dict
    traces: dict
    donors: list
    quality: dict
    process: dict
    tasks: dict
    provenance: dict


def _trace_inputs():
    """The verified numeric trace reader requires the release's sibling package."""
    previous = sys.path[:]
    try:
        sys.path.insert(0, str(extra.FLEET))
        from diagnostic_brief.trace_data import load
    finally:
        sys.path[:] = previous
    return load()


@lru_cache(maxsize=1)
def fleet_inputs():
    """Load once in the parent before forking workers. No prior case files needed."""
    from all_csa_review_20261216.extract_fleet import tasks
    import qpm_mechanism_peers as peers
    import qpm_mechanisms as m
    import qpm_preparation_coverage as coverage
    from qpm_mechanism_history import build_history
    from qpm_sequencing_flow import classify_flow

    bank = peers.build_index()
    outcomes = extra.peer_index(peers.EXTRA_SEAL)
    maps = extra.INPUT / "maps.json"
    maps_sha = extra.digest(maps)
    if maps_sha != "58f19ff7c8b32679e9ba0ca6e5489fdfea99e895e60799bb7f95acadb9b507e4":
        raise ValueError("Invalid CSA map reference")
    extra.maps.attach(outcomes, maps)
    raw, traces, donors = _trace_inputs()
    donor_sha = sha256(_encoded(donors)).hexdigest()
    if donor_sha != "2d63b67ab159496b9c740136ea24eefb4d921ab6af670f7ce00188739f968df3":
        raise ValueError("Trace donor roster changed")
    items = list(tasks())
    roster = {t[0]: t for t in items}
    if len(roster) != len(items) or not (roster.keys() == raw.keys() == bank.rows.keys() == outcomes.rows.keys()):
        raise ValueError("Incomplete or duplicate CSA roster")
    flows, comparisons, records = {}, {}, []
    for oid, row in bank.rows.items():
        target = raw[oid]
        digest = row["archive_sha256"]
        if (target["physical_run_id"] != row["physical_run_id"] or target["archive_sha256"] != digest
                or roster[oid][2] != digest or outcomes.measurements[oid]["archive_sha256"] != digest):
            raise ValueError(f"Inconsistent source for {oid}")
        flow = classify_flow(target["mean"], target["active_lanes"], target["analyzed_lanes"],
                             status=target["status"])
        flows[oid] = dict(flow, source_sha256=digest)
        comparisons[oid] = bank.compare(oid)
        records.append(m.record(row, m.interpret(comparisons[oid], flow)))
    quality = coverage.fleet()
    if not quality:
        raise ValueError("Fleet preparation coverage could not be verified")
    provenance = dict(bank=extra.PIN, measurements=peers.EXTRA_SEAL, maps=maps_sha,
                      peer_source=peers.REVIEW_SEAL, process_parser=_process_signature(), flow_donors=donor_sha)
    return Fleet(outcomes, comparisons, build_history(records), flows, traces, donors, quality,
                 _cached_process(items, None), roster, provenance)


def _live(meta, trigger, stats, dropout, project):
    from qpm_compact_fleet_report import _live_flow
    from qpm_mechanisms import live_assessment

    traces, sources_used = [], []
    measurement = _live_flow(project, meta, trigger.get("chip_lane_read_criterion") or {},
                             trace_parts=traces, source_parts=sources_used)
    source = sources_used[0] if sources_used else None
    signals, audit = extra.live_case(project, meta, trigger, source, measurement["severity"])
    diagnosis = live_assessment(project, meta, trigger, source, audit, measurement, stats, dropout)
    return diagnosis, signals, audit, measurement, "".join(traces)


def _fleet(meta, trigger, stats, dropout):
    import qpm_flow_trace as trace
    import qpm_mechanisms as m
    from qpm_extra_panel import render

    data = fleet_inputs()
    oid = meta["observation_id"]
    index = data.outcomes
    row = index.rows[oid]
    if (row["physical_run_id"] != meta["physical_run_id"] or
            any(meta.get(k) and row[k] != meta[k] for k in ("archive_id", "archive_sha256"))):
        raise ValueError("CSA case does not match sealed roster")
    low = index.is_low_reads(oid)
    if trigger is not None and low != bool(trigger.get("below_chip_lane_read_criterion")
                                           or "total_reads" in (trigger.get("low_outcomes") or [])):
        raise ValueError(f"CSA total-read trigger mismatch: {oid}")
    measurement = data.flow[oid].copy()
    chart = ""
    if measurement["severity"] in trace.FLAGS:
        r = data.traces[oid]
        chart, measurement["trace"] = trace.comparison(r["ctx"], r["values"], data.donors,
                                                       r["reason"], r["source"])
    raw = index.measurements[oid]
    comparisons = data.comparisons[oid]
    lanes = extra.lane_tokens(row["chip_lane"])
    peer = extra.maps.choose(index, lanes, comparisons["int75"])
    pair = extra._pair(index.maps[oid], index.maps[peer], peer, index) if peer else None
    selected = {k: comparisons[k] for k in extra.LOW_READ_TAIL}
    signals, audit = render(raw, selected, low, pair, measurement["severity"])
    audit.update(status="checked", measurements=raw, comparisons=comparisons)
    info = m.interpret(comparisons, measurement)
    diagnosis = m.assessment(info, low, dropout, stats, data.history[oid])
    process = data.process.get(oid) or _process(data.tasks[oid])[1]
    result = checks.combine(process, mode=row["run_mode"], vacuum=raw,
                            quality=data.quality.get(oid), sha=row["archive_sha256"])
    diagnosis.update(status="checked", observation_id=oid, archive_sha256=row["archive_sha256"],
                     process_checks=result, fingerprint=data.provenance,
                     history_status="checked" if low and info["leads"] else "not applicable")
    return diagnosis, signals, audit, measurement, chart


def diagnose(meta, trigger, stats, dropout, *, project=None):
    """Supply structured checks plus freshly generated inline graphics to the renderer.

    For fleet scoring meta must identify the sealed observation and physical run;
    trigger may be None. A new archive requires its isolated project and trigger.
    """
    from qpm_flow_panel import combine
    from qpm_sequencing_flow import render_flow

    if project is None:
        inputs = _fleet(meta, trigger, stats, dropout)
    else:
        inputs = _live(meta, trigger, stats, dropout, project)
    diagnosis, signals, audit, measurement, chart = inputs
    return dict(diagnosis=diagnosis, signals=signals, flow=combine(render_flow(measurement), chart),
                sequencing_flow=measurement, csa_signals=audit)
