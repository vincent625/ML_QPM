"""Read-only instrument warning summaries. No scores, clinical labels or transfer estimates."""
import csv
from datetime import datetime
import io
import json
import re

from qpm_extra_sources import _unique, lane_ids
import qpm_preparation_temperature as thermal

MEMBERS = {"valkyrieworkflow/results.json":"workflow", "csa/scriptstatus.csv":"script",
           "csa/libprep_log.csv":"telemetry"}
PHASES = {"PRESEQUENCE":"Presequencing", "TEMPLATE":"Templating", "LOADING":"Loading",
          "MAGLOAD":"Magnetic loading", "PAT":"PAT", "PRE-WET":"Pre-wet"}
ERRORS = (ValueError,TypeError,OverflowError,IndexError,KeyError,csv.Error,RecursionError)


def _count(x):
    return x if type(x) is int and 0 <= x < 10**7 else None


def _vacuum(data, lanes):
    doc = json.loads(data.decode("utf-8-sig"),object_pairs_hook=_unique)
    if not isinstance(doc,dict) or doc.get("has_all_inputs") is not True or doc.get("plugin_error"):
        return {}, False
    vac = doc.get("vacLog")
    records = {}
    for lane in lanes:
        row = vac.get("lane " + lane) if isinstance(vac,dict) else None
        if not isinstance(row,dict):
            continue
        n, leaks, clogs = (_count(row.get(k)) for k in
                           ("abnormal_process_count","suspected_leaks_count","suspected_clogs_count"))
        if None in (n,leaks,clogs) or max(leaks,clogs) > n:
            continue
        stages = set()
        for key,count in (("suspected_leaks",leaks),("suspected_clogs",clogs)):
            raw = row.get(key)
            if count and isinstance(raw,str):
                for event in raw.split(","):
                    name, sep, _ = event.partition(":")
                    if sep and name.strip().upper() in PHASES:
                        stages.add(PHASES[name.strip().upper()])
        records[lane]=dict(count=n, leaks=leaks, clogs=clogs, stages=sorted(stages))
    return records,True


def _csv(data):
    return csv.DictReader(io.StringIO(data.decode("utf-8-sig")),skipinitialspace=True,strict=True)


def _script(data):
    rows = _csv(data)
    if not rows.fieldnames or not {"module","time","status"} <= set(rows.fieldnames):
        return {}
    start, done, errors = [], [], 0
    for row in rows:
        if re.sub("[^a-z]","",(row.get("module") or "").lower()) not in ("librarypreparation","libprep"):
            continue
        state = (row.get("status") or "").strip().lower()
        if state in ("error","failed","aborted","failure"):
            errors += 1
        if state in ("started","completed"):
            (start if state=="started" else done).append(datetime.strptime((row.get("time") or "").strip(),"%Y_%m_%d-%H:%M:%S"))
    return dict(starts=len(start), completions=len(done), error_events=errors,
                begin=min(start,default=None), end=max(done,default=None), boundaries=sorted(set(start+done)))



def decode(parts, lanes):
    """Only coded states and counts may leave the archive reader."""
    lane_set = lane_ids(lanes)
    out = dict(lanes=list(lane_set),lane_records={},workflow_complete=False,script={},samples=None)
    if parts.get("workflow"):
        try:
            out["lane_records"],out["workflow_complete"] = _vacuum(parts["workflow"],lane_set)
        except ERRORS:
            pass
    if parts.get("script"):
        try:
            script = _script(parts["script"])
            first,last = script.pop("begin",None),script.pop("end",None)
            boundaries = script.pop("boundaries",[])
            out["script"] = script
            if parts.get("telemetry"):
                temperature = thermal.analyze(parts["telemetry"],first,last,boundaries)
                if temperature:
                    out.update(samples=temperature["samples"],temperature=temperature)
        except ERRORS:
            pass
    return out


def combine(process, *, mode, vacuum, quality, sha):
    """Separate lane-specific log checks from preparation-stage trace exclusions."""
    if not sha or process.get("archive_sha256") != sha:
        process = {}
    if not sha or vacuum.get("archive_sha256") != sha:
        vacuum = {}
    lanes = process.get("lanes",[])
    records = process.get("lane_records",{})
    flagged = [k for k in lanes if records.get(k,{}).get("count",0)>0]
    full = bool(lanes and set(records)==set(lanes))
    integrity = vacuum.get("vacuum_state","unavailable")
    state = ("warning" if flagged or integrity in ("all_zero","partial_zero")
             else "clear" if full and integrity=="no_pattern" else "unavailable")
    vac = dict(state=state,flagged_lanes=flagged,lanes=lanes,lane_records=records,complete=full,
               workflow_complete=process.get("workflow_complete",False),integrity=integrity,
               events=vacuum.get("events"),zero_events=vacuum.get("zero_events"))
    mode = str(mode or "").strip().lower()
    script = process.get("script",{})
    prep = dict(state="unavailable",operations=None,excluded=None,unresolved=None,
                script=script,samples=process.get("samples"))
    if mode == "librarytoreport":
        prep["state"] = "not_applicable"
    elif mode == "sampletoreport":
        if quality and sha and quality.get("archive_sha256")==sha:
            n,x,u = (_count(quality.get(k)) for k in ("operations","excluded","unresolved"))
            if n and x is not None and u is not None and x+u<=n:
                prep.update(operations=n,excluded=x,unresolved=u)
                if x:
                    prep["state"]="warning"
                elif not u and script.get("starts") and script.get("completions"):
                    prep["state"]="clear"
        temp = process.get("temperature") or {"state":"unavailable","flagged":[],"channels":{}}
        prep["temperature"] = temp
        if temp["state"]=="warning" or script.get("error_events"):
            prep["state"]="warning"
        elif prep["state"]=="clear" and temp["state"]!="no_flag":
            prep["state"]="unavailable"
    return dict(vacuum=vac,preparation=prep)
