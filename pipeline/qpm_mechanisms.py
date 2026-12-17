"""Read-only post-run evidence synthesis. These rules do not assign cause or change scores."""
from hashlib import sha256
from html import escape
import math
from pathlib import Path
import tarfile
import zipfile

ROOT = Path(__file__).resolve().parent
VERSION = "combined-review-v1"
DATA = ROOT / "combined_diagnostics_20261216"
FLEET = ROOT / "combined_fleet_refresh_20261201"
FLOW = FLEET / "extra_fleet_reports/flow_diagnostics.csv"
FLOW_SHA = "75c5549eb861f4ad1ebe165327f19786ccbeacbf20a2b32ebbf5e594b3adfdf9"
PEER_SHA = "bbd0856343c39a956d62b903a8cd9af0e0a7160b29ae6e32127f244746ec5998"
# Metric, display label. Native units except explicit percentages. No rank or probability.
LABEL = {
    "flow": "Flow per active lane", "int75": "NucStepSpatialV2 · C Int75",
    "middle_g": "NucStep · middle, first G", "contrast": "RawTrace · image contrast SD",
    "nikf": "NIKF · zero-mer G SD", "drift": "PixelDriftV2 · pre-run W2 Q2",
    "beads": "True Loading · bead count", "loading": "Lane Diagnostics · loading (%)",
    "edge_center": "Edge Effects · center bead count",
    "ref_lib": "ReferenceCheck · % Lib in Reference",
    "ref_dimer": "ReferenceCheck · % Dimer in Reference",
}
# Fixed conjunctions: support requires ALL core terms. Optional concordant terms
# can enrich the narrative, never rescue a missing or contradictory core term.
RULES = {
    "flow_response": (("flow","int75"), ("middle_g","contrast"),
        "Low recorded flow with a shifted nucleotide response",
        "Review the flow trace beside the spatial map. This does not isolate a pump, a consumable or a sensor."),
    "loading": (("beads","loading"), ("edge_center",),
        "Reduced bead occupancy",
        "Compare the lane loading and bead maps. Counts alone cannot separate poor loading from masking or signal loss."),
    "signal": (("nikf","int75"), ("contrast","middle_g"),
        "Variable background with an altered nucleotide response",
        "Review the signal histogram and spatial response. Neither establishes a reagent defect."),
    "readout": (("drift","nikf"), ("contrast",),
        "Pre-run baseline shift with variable background",
        "Compare the signed drift and signal distributions with earlier runs. A higher signed value can be less negative."),
    "composition": (("ref_lib","nikf"), (),
        "Reference composition and signal variability",
        "Review reference composition and control records. Dimer percentage is context only, not a directional test."),
    "morphology": (("contrast","middle_g"), ("int75",),
        "RawTrace and numerical signal differ from peers",
        "Check the original rendered plots against the numerical signal. Image contrast is not signal amplitude."),
}
VIEWS = {"same_run": "Same run", "same_instrument": "Same instrument", "all_instruments": "All instruments"}
ERRORS = (ValueError, KeyError, OSError, RuntimeError, TypeError, EOFError, ImportError,
          tarfile.TarError, zipfile.BadZipFile)


def number(v):
    try:
        f = float(v)
        return f if math.isfinite(f) and not isinstance(v, bool) else None
    except (ValueError, TypeError, OverflowError):
        return None


def interpret(comparisons, flow):
    """Apply the same screens to every scope, irrespective of the outcome."""
    from qpm_mechanism_peers import TAIL
    from qpm_extra_peers import LOW_READ_TAIL, MIN_RUNS, MODES
    from qpm_sequencing_flow import classify_flow
    tails = {**TAIL, **LOW_READ_TAIL}
    f = classify_flow(flow.get("mean"), flow.get("active_lanes"), flow.get("analyzed_lanes"),
                      status=flow.get("status","unavailable"))
    severity = f["severity"]
    valid = f["status"] == "ok" and f["normalized_mean"] > 0
    rows = {"flow": dict(target=f["normalized_mean"], active_lanes=f["active_lanes"],
                         status="screened" if valid else "unavailable or nonpositive flow",
                         flag=severity, state=("unresolved" if not valid else "supports"
                         if severity in ("high","medium") else "mild" if severity == "low" else "within"))}
    for k in LABEL:
        if k == "flow":
            continue
        c = comparisons.get(k, {})
        row = {key:c.get(key) for key in ("target","status","flag","median","q05","q95",
                                           "reference_mode","peer_runs","peer_instruments")}
        row["status"] = row["status"] or "comparison unavailable"
        row["state"] = "unresolved"
        valid_range = all(number(row[v]) is not None for v in ("q05","median","q95","target"))
        mode = row["reference_mode"]
        if row["status"] == "compared":
            if (valid_range and row["q05"] <= row["median"] <= row["q95"]
                    and (number(row["peer_runs"]) or 0) >= MIN_RUNS and mode in MODES
                    and (mode != MODES[2] or (number(row["peer_instruments"]) or 0) >= 2)):
                flag = row["flag"]
                if flag == "within range":
                    row["state"] = "within"
                elif ((flag == "below range" and row["target"] < row["q05"])
                      or (flag == "above range" and row["target"] > row["q95"])):
                    row["state"] = ("context" if k not in tails else
                                    "supports" if flag == tails[k] else "opposite")
            if row["state"] == "unresolved":
                row["status"] = "comparison not verified"
        rows[k] = row
    hit = {k for k,r in rows.items() if r["state"] == "supports"}
    known = {k for k,r in rows.items() if r["state"] != "unresolved"}
    assessed = [name for name,(core,*_) in RULES.items() if set(core) <= known]
    leads = [name for name in assessed if set(RULES[name][0]) <= hit]
    return dict(metrics=rows, evaluated=assessed, leads=leads, compared=len(known-{"flow"}))


def best_qpm(stats, barcode):
    """Summarize the plugin's displayed shortlist, never recompute or combine p-values."""
    candidates = []
    for r in stats:
        view = r.get("view")
        if (r.get("branch") not in (("dropout","barcode") if barcode else ("low",))
                or view not in VIEWS or (not barcode and view == "same_run")
                or r.get("display") != "independent" or number(r.get("op")) is None):
            continue
        d,e,p,q = (number(r.get(k)) for k in ("d","e","p","q"))
        if d is None or e is None or d < 1 or e <= 1:
            continue
        if view == "same_run" and any((number(r.get(k)) or 0) < 3 for k in ("n_affected","n_surviving")):
            p = q = None
        if p is None or not 0 <= p <= 1:
            p = q = None
        if q is not None and not p <= q <= 1:
            q = None
        corrected = q is not None and q <= .05
        title = r.get("display_step") or " · ".join(str(x) for x in (r.get("workflow") or r.get("step"),
            (str(number(r.get("volume"))).removesuffix(".0")+" µL") if number(r.get("volume")) else None,
            r.get("operation")) if x)
        priority = (not corrected, p is None or p > .05, view != "same_run",
                    number(r.get("rank")) or 1e6, int(float(r["op"])))
        candidates.append((priority, dict(op=int(float(r["op"])), step=title, view=view,
            d=d, e=e, p=p, q=q, auc=number(r.get("auc")), corrected=corrected,
            n_affected=number(r.get("n_affected")),n_surviving=number(r.get("n_surviving")))))
    return min(candidates, key=lambda pair:pair[0])[1] if candidates else None


def assessment(interpretation, low_reads, barcode, stats, history=None):
    result = dict(interpretation, version=VERSION, low_reads=bool(low_reads), barcode=bool(barcode),
                  attribution="unresolved", hypotheses=[], qpm={})
    if barcode:
        result["qpm"]["barcode"] = best_qpm(stats, True)
    if low_reads:
        result["qpm"]["low"] = best_qpm(stats, False)
        for key in result["leads"]:
            core, more, title, note = RULES[key]
            extras = [m for m in more if result["metrics"][m]["state"] == "supports"]
            result["hypotheses"].append(dict(id=key, title=title, review=note,
                core=list(core), concordant=extras, recurrence=(history or {}).get(key)))
    return result


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def fingerprint():
    from qpm_mechanism_peers import input_hashes
    inputs = input_hashes()
    for path in [*map(lambda f: ROOT/f, ("qpm_mechanisms.py", "qpm_mechanism_history.py",
                 "qpm_mechanism_sources.py","qpm_sequencing_flow.py",
                 "qpm_csa_unified.py","qpm_csa_live.py","qpm_process_checks.py",
                 "qpm_preparation_coverage.py","qpm_preparation_temperature.py")), FLOW,
                 DATA/"peer_comparisons.jsonl", DATA/"peer_manifest.json"]:
        inputs[path.name] = digest(path) if path.is_file() else None
    return inputs


def cache_valid(compact, row):
    try:
        audit = compact.get("combined_diagnosis") or {}
        return bool(audit.get("version") == VERSION and audit.get("status") == "checked"
            and audit.get("archive_sha256") and audit["archive_sha256"] == row["archive_sha256"]
            and audit.get("observation_id") == row["observation_id"]
            and audit.get("fingerprint") == fingerprint())
    except ERRORS:
        return False


def fleet_patterns(idx, allowed=None):
    """Verified historical patterns, including passing outcomes. Not the reference donor pool."""
    import json, csv, io
    import qpm_mechanism_peers as peers
    manifest = json.loads((DATA/"peer_manifest.json").read_bytes())
    peer_data = (DATA/"peer_comparisons.jsonl").read_bytes()
    flow_data = FLOW.read_bytes()
    if (manifest["sha256"] != PEER_SHA or sha256(peer_data).hexdigest() != PEER_SHA
            or sha256(flow_data).hexdigest() != FLOW_SHA
            or manifest["input_hashes"] != peers.input_hashes()):
        raise ValueError("Pattern history inputs changed")
    flows = {r["observation_id"]:r for r in csv.DictReader(io.StringIO(flow_data.decode()))}
    out = {}
    for line in peer_data.splitlines():
        item = json.loads(line)
        oid = item["observation_id"]
        if allowed is not None and oid not in allowed:
            continue
        if (oid in out or item["archive_sha256"] != idx.rows[oid]["archive_sha256"]
                or flows[oid]["physical_run_id"] != idx.rows[oid]["physical_run_id"]):
            raise ValueError("Pattern history identity mismatch")
        cs = item["comparisons"]
        if allowed is not None:
            cs = {k:r for k,r in cs.items() if set(r["peer_observation_ids"]) <= allowed}
        out[oid] = interpret(cs, flows[oid])
    expected = set(idx.rows) if allowed is None else set(allowed)
    if set(out) != expected:
        raise ValueError("Pattern history scope mismatch")
    return out, flows


def record(target, outcome):
    return dict(observation_id=target["observation_id"], physical_run_id=target["physical_run_id"],
                ts=target.get("ts"), instrument_id=target.get("instrument_id"),
                chip_type=target.get("chip_type"), workflow=target.get("workflow_script"),
                evaluated=outcome["evaluated"], leads=outcome["leads"])


def live_assessment(project, meta, trigger, source, signals_audit, flow, stats, dropout):
    """Read existing verified measurements, with independent abstention on unavailable history."""
    from qpm_reference_qualification import lane_tokens
    from qpm_mechanism_history import build_history
    from qpm_mechanism_sources import extract
    import qpm_process_checks
    import qpm_preparation_coverage
    import qpm_mechanism_peers as peers
    oid = meta["observation_id"]
    low = bool(trigger.get("below_chip_lane_read_criterion") or
               "total_reads" in (trigger.get("low_outcomes") or []))
    fp, sha, hist, rows = {}, None, {}, {}
    if source and source[1] and signals_audit.get("status") == "checked" and (
            signals_audit.get("archive_sha256") == source[1]):
        # Keep the three existing verified comparisons when the extended
        # diagnostic bank is unavailable. Never reuse them across targets.
        existing = signals_audit.get("comparisons") or {}
        rows = {k: existing[k] for k in ("int75", "contrast", "middle_g") if k in existing}
    status, prior = "unavailable", "not applicable"
    # A separately verified run-wide flow result survives missing peer coverage.
    # Without matched CSA metrics this cannot generate a paired hypothesis.
    valid_flow = flow if source and source[1] and flow.get("source_sha256") == source[1] else {}
    process, quality = {}, None
    raw = signals_audit.get("measurements") or {}
    try:
        if not source:
            raise ValueError("Unverified target inputs")
        path, sha = source
        if not sha or flow.get("source_sha256",sha) != sha:
            raise ValueError("Unmatched archives")
        lanes = lane_tokens(meta.get("chip_lane"))
        if not lanes:
            raise ValueError("No verified scope")
        screen = trigger.get("chip_lane_read_criterion") or {}
        expected = screen.get("evaluated_lane_tokens")
        if isinstance(expected,(list,tuple)):
            expected = "_".join(map(str,expected))
        if ((expected and sorted(lane_tokens(expected)) != sorted(lanes))
                or (screen.get("evaluated_lane_count") and int(screen["evaluated_lane_count"])!=len(lanes))):
            raise ValueError("Lane scope mismatch")
        readings = extract(path,sha,lanes,process=process)
        quality = qpm_preparation_coverage.target(project,meta,sha)
        if signals_audit.get("status") != "checked" or raw.get("archive_sha256") != sha:
            raise ValueError("Unverified comparison inputs")
        fp = fingerprint()
        measurements = {**raw, **readings, "lanes":list(lanes)}
        idx = peers.build_index()
        target, allowed = idx.live_target(project, oid, measurements)
        if target["physical_run_id"] != meta["physical_run_id"]:
            raise ValueError("Different physical run")
        rows = idx.compare_live(project, oid, measurements)
        valid_flow = flow
        status = "checked"
    except ERRORS:
        pass
    info = interpret(rows, valid_flow)
    if low and info["leads"] and status == "checked":
        prior = "unavailable"
        try:
            past, _ = fleet_patterns(idx, allowed)
            records = [record(idx.rows[k],v) for k,v in past.items() if k != oid
                       and idx.rows[k]["archive_sha256"] != sha]
            records.append(record(target, info))
            hist = build_history(records)[oid]
            prior = "checked"
        except ERRORS:
            pass
    elif low and info["leads"]:
        prior = "unavailable"
    verified_log = raw if signals_audit.get("status")=="checked" and signals_audit.get("archive_sha256")==sha else {}
    checks = qpm_process_checks.combine(process,mode=meta.get("run_mode"),vacuum=verified_log,quality=quality,sha=sha)
    return dict(assessment(info, low, dropout, stats, hist), fingerprint=fp, status=status,process_checks=checks,
                history_status=prior, observation_id=oid, archive_sha256=sha)


def fmt(value):
    if number(value) is None:
        return "—"
    return f"{value:,.0f}" if abs(value)>=1000 else f"{value:.4g}"


def headline(a):
    if a["hypotheses"]:
        return a["hypotheses"][0]["title"]
    if a["barcode"]:
        return "Compare affected and surviving barcode paths"
    if not a["low_reads"]:
        return "No low-read or barcode investigation triggered"
    if not a["evaluated"]:
        return "Not enough matched evidence to combine signals"
    return "No combined pattern in the assessable metrics"


STYLE = """
#combined-diagnosis{box-sizing:border-box;font:15px/1.45 system-ui,sans-serif;border:1px solid #c5dcd6;
background:#fff;color:#163f40;border-radius:12px;margin:18px 0;padding:clamp(14px,2vw,25px);text-align:left}
#combined-diagnosis h2{font:bold clamp(20px,2vw,27px)/1.2 Georgia,serif;margin:8px 0;color:#123b39}
#combined-diagnosis p{margin:6px 0;line-height:1.45;font-size:14px}
#combined-diagnosis .me-k{font-weight:700;color:#087e70;font-size:12px;letter-spacing:1.5px}
#combined-diagnosis .me-box{border-left:3px solid #138978;padding:8px 13px;background:#edf7f3;margin:12px 0}
#combined-diagnosis .me-q{border-color:#5983b0;background:#f0f6fc}
#combined-diagnosis .me-card{padding:11px 0;border-top:1px solid #d8e5df}
#combined-diagnosis .me-dim{font-size:13px;color:#4a6566}
#combined-diagnosis .me-tab{overflow-x:auto}
#combined-diagnosis th,#combined-diagnosis td{padding:8px 10px 8px 0;border:0;border-bottom:1px solid #deebe6;
text-align:left;vertical-align:middle;font-size:13px;color:inherit;background:white;white-space:nowrap}
#combined-diagnosis table{width:100%;border-collapse:collapse;table-layout:auto;font-variant-numeric:tabular-nums}
#combined-diagnosis td:first-child,#combined-diagnosis td:last-child,#combined-diagnosis td:nth-child(6){
white-space:normal;min-width:90px;line-height:1.35}
#combined-diagnosis td:first-child{min-width:137px}
#combined-diagnosis td:last-child{padding-right:0}
#combined-diagnosis details{margin-top:10px;padding:6px 0;color:inherit}
#combined-diagnosis summary{cursor:pointer;color:#006859;font-weight:bold;font-size:14px}
#combined-diagnosis .me-hit{color:#ae431f;font-weight:700}
#combined-diagnosis .me-track{background:#f2f6f5;height:13px;width:124px;position:relative;display:block}
#combined-diagnosis .me-track span{position:absolute;top:1px;height:11px;background:#bddbd4}
#combined-diagnosis .me-track i{position:absolute;height:13px;border-left:2px solid #173d39}
#combined-diagnosis .me-track b{width:9px;height:9px;position:absolute;top:2px;transform:translateX(-4px) rotate(45deg)}
"""


def _plot(r):
    lo, hi, mid, target = (r[k] for k in ("q05","q95","median","target"))
    a,b = min(lo,target),max(hi,target)
    def x(v):
        return 50 if a==b else round(6+88*(v-a)/(b-a),2)
    color = "#b84722" if r["state"]=="supports" else "#315b88"
    return (f'<span class="me-track" aria-hidden="true"><span style="left:{x(lo)}%;width:{x(hi)-x(lo):.2f}%"></span>'
            f'<i style="left:{x(mid)}%"></i><b style="left:{x(target)}%;background:{color}"></b></span>')


def metric_table(a, keys):
    rows = []
    for k in keys:
        m = a["metrics"][k]
        state = m["state"]
        median = band = plot = ref = "—"
        if state == "unresolved":
            note = escape(m["status"])
        elif k == "flow":
            note = {"high":"High flag","medium":"Medium flag","low":"Mild flag","no_flag":"Not flagged"}[m["flag"]]
            ref = f'{m["active_lanes"]} active · run mean ÷ active lanes'
            band = "Fixed screen"
        else:
            median = fmt(m["median"])
            band = f'{fmt(m["q05"])} – {fmt(m["q95"])}'
            note = {"within":"Within range","context":"Context only","opposite":"Opposite direction",
                    "supports":"High" if m["flag"]=="above range" else "Low"}[state]
            ref = f'{m["peer_runs"]} · {escape(m["reference_mode"])}'
            if m["reference_mode"] == "other instruments":
                ref = f'{m["peer_runs"]} runs · {m["peer_instruments"]} other instruments'
            plot = _plot(m)
        style = "me-hit" if state == "supports" else ""
        rows.append(f'<tr><td>{LABEL[k]}</td><td class="{style}">{fmt(m["target"])}</td><td>{plot}</td>'
                    f'<td>{median}</td><td>{band}</td><td class="{style}">{note}</td><td>{ref}</td></tr>')
    return ('<div class="me-tab"><table><thead><tr><th>Signal</th><th>Run</th><th>◆ vs. peers</th>'
            '<th>Median</th><th>5th–95th</th><th>Interpretation</th><th>Prior runs / source</th>'
            '</tr></thead><tbody>'+''.join(rows)+'</tbody></table></div>')


def _history(h):
    if not h:
        return '<p class="me-dim">Prior recurrence unavailable.</p>'
    def count(key):
        item = h[key]
        return f'{item["k"]}/{item["n"]}' if item["n"] else "not assessable"
    msg = (f'Prior pattern · same instrument: {count("same_instrument")} · '
           f'other instruments: {count("other_instruments")}.')
    for lot in ("chip_lot","reagent_lot"):
        if h["lot_known"][lot]:
            msg += (f' Same {lot.replace("_"," ")} elsewhere: {count("same_"+lot+"_other_instruments")}.'
                    f' Different lot here: {count("same_instrument_different_"+lot)}.')
    if h["service"]!="unknown" or h["control"]!="unknown":
        msg += f' Independent record · service: {h["service"]}; controls: {h["control"]}.'
    return f'<p class="me-dim">{escape(msg)}</p>'


def qpm_text(q):
    if not q:
        return "No qualifying operation in the displayed shortlist. Coverage may be incomplete."
    corr = "BH" if q["view"] == "same_run" else "BY"
    status = ("Passed correction" if q["corrected"] else
              "Exploratory · not tested" if q["p"] is None else "Exploratory")
    s = (f'{VIEWS[q["view"]]} · op {q["op"]} · {q["step"]} · D {fmt(q["d"])} / E {fmt(q["e"])}'
         f' · {status}')
    if q["p"] is not None:
        s += f' · p = {fmt(q["p"])} · {corr} adjusted p = {fmt(q["q"])}'
    if q["view"] == "same_run":
        s += f' · AUC {fmt(q["auc"])} · {fmt(q["n_affected"])} affected / {fmt(q["n_surviving"])} surviving'
    return s


def render(a):
    items = a["hypotheses"]
    out = [f'<style>{STYLE}</style><section id="combined-diagnosis"><div class="me-k">COMBINED EVIDENCE · REVIEW ONLY</div>',
           f'<h2>{escape(headline(a))}</h2>']
    if a["low_reads"]:
        out.append(f'<p>{a["compared"]}/10 metrics compared with earlier good runs · '
                   f'{len(a["evaluated"])}/{len(RULES)} patterns assessable · flow screened separately.</p>')
        if items:
            first = items[0]
            out.append('<div class="me-box">'+escape(first["review"])+
                       _history(first["recurrence"])+'</div>')
            show = first["core"] + first["concordant"]
            if first["id"] != "flow_response" and a["metrics"]["flow"]["state"] != "unresolved":
                show = show + ["flow"]
            out.append(metric_table(a, show))
            if "loading" not in a["evaluated"]:
                out.append('<p class="me-dim">Loading pattern unassessed: no complete pair of bead count and lane loading comparisons.</p>')
        else:
            out.append('<p>Single flags are retained below. Missing evidence cannot rule out a problem.</p>')
    for branch,q in a["qpm"].items():
        label = "Barcode paths" if branch == "barcode" else "Run-level QPM"
        out.append(f'<div class="me-box me-q"><strong>{label}</strong> · {escape(qpm_text(q))}</div>')
    if not a["low_reads"]:
        out.append('<p>Total-read patterns are not used to explain barcode differences or short reads alone.</p>')
    if items or a["qpm"]:
        out.append('<p><strong>Origin unresolved.</strong> These associations cannot identify a hardware, consumable or sample fault.</p>')
        h = items[0].get("recurrence") if items else None
        if h and not any(h["lot_known"].values()) and h["service"]=="unknown" and h["control"]=="unknown":
            out.append('<p class="me-dim">No verified chip or reagent lot, control result or service finding available.</p>')
    if len(items)>1:
        out.append(f'<details><summary>{len(items)-1} additional patterns · overlapping evidence</summary>')
        for item in items[1:]:
            terms = " + ".join(LABEL[k] for k in item["core"])
            out.append(f'<div class="me-card"><b>{item["title"]}</b><p>{terms}</p><p>{item["review"]}</p>'+
                       _history(item["recurrence"])+'</div>')
        out.append('</details>')
    if a["low_reads"]:
        out.append('<details><summary>All metrics, missing comparisons and screening rules</summary>'+
                   metric_table(a,LABEL)+
                   '<p class="me-dim">◆ target · band: earlier good-run 5th–95th percentiles · line: median. '
                   'Each row has its own scale. At least 8 matched physical runs, same instrument first; '
                   'otherwise at least 2 other instruments. Flow is run-wide, not a lane measurement: '
                   'positive values below 25 / 35 / 45 per active lane are high / medium / mild flags. '
                   'Only high and medium enter the combined screen.</p>'
                   '<p class="me-dim">Both core criteria must match. Display order reflects review priority, not probability. '
                   'Recurrence counts distinct earlier assessable runs matched by chip and workflow, including passing runs. '
                   'It is not the good-run reference. Missing lots, controls and service evidence remain unknown.</p>')
        for k,(core,_,title,_) in RULES.items():
            state = "Matched" if k in a["leads"] else "Not matched" if k in a["evaluated"] else "Not assessable"
            out.append(f'<p class="me-dim"><b>{state}</b> · {title}: '+" + ".join(LABEL[v] for v in core)+'</p>')
        out.append('</details>')
    return "".join(out)+'</section>'
