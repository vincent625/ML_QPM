"""QPM Sentinel v0.30: full-scan D/E priority, distinct from evidence strength.

Read ONLY complete pre-shortlist scope tables. A target's v0.29 historical D,
matched-good-run E and split-calibration p can be reused. Neither D nor E is
a p-value. Never average p across the overlapping historical reference views.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import csv
import gzip
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from qpm_background_calibration import by_adjust, excess_score
from qpm_elapsed_comparison import verified_elapsed
from qpm_weighted_deviation import weighted_deviation

POLICY = "full-scan-before-shortlist; support tiers; equal midranks of D and E; exact ties preserved; chronological earliest separate"
VIEWS = ("same_run", "same_instrument", "all_instruments")
RAW_UNITS = {"raw_sensor_count_unresolved", "raw_sensor_counts", "raw_counts", "raw_sensor_count"}
COMMON = "operation_id operation_index process_step workflow_stage operation programmed_volume_ul pipette liquid_class_index location".split()
QUALITY = "qpm_trace_quality_status qpm_waveform_eligible qpm_has_er72".split()
H_FIELDS = COMMON + QUALITY + """waveform_deviation_score historical_excess_e historical_background_median historical_background_q95
historical_calibration_p historical_calibration_q_by historical_calibration_status historical_calibration_reason historical_background_reason
historical_background_physical_runs historical_calibration_runs historical_calibration_reference_runs historical_test_family_size
reference_physical_runs reference_instruments reference_profile_unit reference_shape_only waveform_component_mask
discovery_path_status discovery_material_type discovery_planned_order discovery_location""".split()
WFIELDS = "observed_profile reference_observed_profile reference_median_profile reference_q05_profile reference_q95_profile reference_profile_unit".split()
MATCH_PHYS = "material_type internal_context_fingerprint operation pipette programmed_volume_ul pressure_unit liquid_class_fingerprint container_geometry_fingerprint deck_geometry_fingerprint command_settings_fingerprint".split()
M_FIELDS = list(dict.fromkeys(COMMON + QUALITY + MATCH_PHYS + """group_id path_status planned_order observed_profile internal_context_verified
command_elapsed_verified command_elapsed_s command_elapsed_status command_elapsed_timestamp_resolution_s waveform_component_calibration_json""".split()))


def num(v):
    try:
        n = float(v)
        return n if math.isfinite(n) else None
    except (TypeError, ValueError, OverflowError):
        return None


def label(v):
    return "" if v is None or str(v).strip().lower() in {"nan","none","<na>","nat"} else str(v).strip()


def truth(v):
    return label(v).lower() in {"1","1.0","true"}


def _integer(v):
    x = num(v)
    return None if x is None or x != int(x) else int(x)


def _curve(v):
    try:
        a=np.asarray(json.loads(v) if isinstance(v,str) else v, dtype=float)
    except (TypeError,ValueError):
        return None
    return a if a.shape==(32,) and np.isfinite(a).all() else None


def _list(v):
    a=_curve(v)
    return None if a is None else a.tolist()


def _parquet(path, cols, ids=None):
    f=pq.ParquetFile(path)
    cols=[c for c in cols if c in f.schema_arrow.names]
    if not cols or not f.metadata.num_rows:
        return pd.DataFrame(columns=cols)
    return pq.read_table(path, columns=cols, filters=None if ids is None else
                         [("operation_id","in",list(ids))],use_threads=False).to_pandas()


def _csv(path):
    if path.stat().st_size < 2:
        return []
    with path.open(newline="",encoding="utf-8") as fp:
        return list(csv.DictReader(fp))


def _base(r,view):
    return dict(view=view, op=_integer(r.get("operation_index")),op_id=label(r.get("operation_id")),
        step=label(r.get("process_step")) or label(r.get("workflow_stage")) or "Workflow step unavailable",
        stage=label(r.get("workflow_stage")),operation=label(r.get("operation")),volume=num(r.get("programmed_volume_ul")),
        pipette=label(r.get("pipette")),liquid_class=num(r.get("liquid_class_index")),location=label(r.get("location")),
        group="",path="",material="",d=None,e=None,p=None,q=None,auc=None,n_affected=None,n_surviving=None,n_reference=None,
        n_instruments=None,n_bg=None,n_cal=None,background_median=None,background_q95=None,mask="",reason="",test_reason="",
        group_screen="",d_rank=None,e_rank=None,mean_rank=None,rank=None,tie_n=None)


def _eligible(r):
    return truth(r.get("qpm_waveform_eligible")) and label(r.get("qpm_has_er72")).lower() in {"false","0","0.0"} and r.get("qpm_trace_quality_status")=="checked_no_er72"


def _interpret(row):
    p,q=row["p"],row["q"]
    if (p is not None and not 0<=p<=1) or (q is not None and (p is None or not p-1.e-10<=q<=1)):
        raise ValueError("Invalid raw/adjusted p encountered in complete scope export")
    row["test_status"]=("not_testable" if p is None else "adjustment_unavailable" if q is None else
        "supported" if q<=.05 else "tested_not_supported")
    d,e=row["d"],row["e"]
    row["tier"]=("not_scoreable" if d is None else "background_unavailable" if e is None else
        "below_screen" if d<1 or e<=1 else "supported" if row["test_status"]=="supported" else "exploratory")
    return row


def _priority(rows):
    """Return all rows with qualifying effects; each tier gets its own ordinals."""
    result=[]
    for tier in ("supported","exploratory"):
        part=[r for r in rows if r["tier"]==tier]
        if not part: continue
        for key in ("d","e"):
            scores=sorted(range(len(part)),key=lambda i:-part[i][key])
            j=0
            while j<len(scores):
                k=j+1
                while k<len(scores) and part[scores[j]][key]==part[scores[k]][key]:k+=1
                for pos in scores[j:k]:part[pos][key+"_rank"]=(1+j+k)/2
                j=k
        for r in part:r["mean_rank"]=(r["d_rank"]+r["e_rank"])/2
        part.sort(key=lambda r:(r["mean_rank"],r["op"],r["op_id"]))
        j=0; offset=len(result)
        while j<len(part):
            k=j+1
            while k<len(part) and part[k]["mean_rank"]==part[j]["mean_rank"]:k+=1
            for r in part[j:k]:r["rank"],r["tie_n"]=offset+j+1,k-j
            j=k
        result.extend(part)
    return result


def select(rows, *, limit, nonredundant=False):
    rows=list(rows)
    if nonredundant:
        groups=defaultdict(list)
        for r in rows:groups[r["group"] or r["op_id"]].append(r)
        representatives=[]
        for g in groups.values():
            sub=_priority([dict(x) for x in g])
            if sub:
                # Exactly one observed representative per group. Use operation order
                # only if its within-group D/E ranks tie, never a claim of chronology.
                representatives.append(next(x for x in g if x["op_id"]==sub[0]["op_id"]))
    else: representatives=rows
    ranked=_priority(representatives)
    top=[r for r in ranked if r["rank"]<=limit]
    qualifying=[r for r in rows if r["tier"] in {"supported","exploratory"}]
    unknown=sorted((r for r in rows if r["tier"]=="background_unavailable"), key=lambda r:(-r["d"],r["op"],r["op_id"]))
    counts=dict(Counter(r["tier"] for r in rows))
    counts.update(in_scope=len(rows),scored=sum(r["d"] is not None for r in rows),tested=sum(r["p"] is not None for r in rows),
        qualifying=len(qualifying),ranked_all=len(ranked),selected=len(top),supported_groups=sum(r["tier"]=="supported" for r in ranked))
    earliest=min(qualifying,key=lambda r:(r["op"],r["op_id"])) if qualifying else None
    return dict(ranked=top,earliest=earliest,unranked=unknown[:limit],counts=counts)


def _physical_group(rows):
    for c in MATCH_PHYS:
        vals={label(r.get(c)).lower() for r in rows}
        if len(vals)!=1 or vals.intersection({"","unknown","unresolved"}):return False
    return all(truth(r.get("internal_context_verified")) for r in rows)


def _path(r):
    n=_integer(r.get("planned_order"))
    return ("barcode:"+str(n)) if n is not None else "location:"+label(r.get("location"))


def _bh(steps):
    """One energy-distance test per eligible independent group, not per target op."""
    by_material=defaultdict(list)
    for g,s in steps.items():
        if truth(s.get("eligible_internal_comparison")) and min(_integer(s.get("n_failed")) or 0,_integer(s.get("n_survivor")) or 0)>=3:
            p=num(s.get("permutation_p"))
            if p is not None:
                if not 0<=p<=1:raise ValueError("Invalid group permutation p")
                by_material[label(s.get("material_type"))].append((p,g))
    out={}
    for pairs in by_material.values():
        pairs.sort();q=1.
        for i in range(len(pairs)-1,-1,-1):
            p,g=pairs[i];q=min(q,p*len(pairs)/(i+1));out[g]=q
    return out


def _median_valid(values):
    vals=[v for v in values if v is not None]
    return float(np.median(vals)) if vals else None


def _same(root):
    table=_parquet(root/"qpm_operation_ledger.parquet",M_FIELDS)
    steps={label(r.get("group_id")):r for r in _csv(root/"qpm_step_evidence.csv")}
    adj=_bh(steps)
    events={};group_waves={};mapping={}
    if table.empty or "group_id" not in table:return events,group_waves,mapping
    for gid,frame in table.groupby("group_id",sort=False):
        group=[r for r in frame.to_dict("records") if r.get("path_status") in {"failed","survivor"}]
        # All historical affected IDs can still be recognized when their same-run
        # comparison is not possible. Keep overrepresented separate / unassigned.
        for r in group:
            oid=label(r.get("operation_id"));key=(label(gid),_path(r),r["path_status"],label(r.get("material_type")))
            if oid in mapping and mapping[oid]!=key:raise ValueError("Conflicting path mapping")
            mapping[oid]=key
        failed=[r for r in group if r.get("path_status")=="failed"]
        if not failed:continue
        unique={label(r["operation_id"]):r for r in group if _eligible(r)}
        valid=list(unique.values());physical=bool(valid) and _physical_group(valid)
        paths=defaultdict(list);by_path={}
        if physical:
            for r in valid:paths[_path(r)].append(r)
            for path,evs in paths.items():
                if len({r["path_status"] for r in evs})!=1:raise ValueError("Conflicting independent path classes")
                curves=[_curve(r.get("observed_profile")) for r in evs]
                if any(x is None for x in curves):continue
                by_path[path]=(evs[0]["path_status"],np.median(np.stack(curves),axis=0),_median_valid([verified_elapsed(r) for r in evs]))
        survivors=[v for v in by_path.values() if v[0]=="survivor"]
        affected=[v for v in by_path.values() if v[0]=="failed"]
        peer=np.median(np.stack([v[1] for v in survivors]),axis=0) if survivors else None
        peer_t=_median_valid([v[2] for v in survivors])
        group_waves[gid]={"affected_paths":[v[1].tolist() for v in affected],"surviving_paths":[v[1].tolist() for v in survivors],
            "affected":None if not affected else np.median(np.stack([v[1] for v in affected]),axis=0).tolist(),
            "surviving":None if peer is None else peer.tolist(),"unit":label(valid[0].get("pressure_unit")) if valid else ""}
        # Cache one leave-one-surviving-path-out D distribution per exact
        # component calibration; target rows can have different timing masks.
        bgcache={};step=steps.get(gid,{})
        for src in failed:
            oid=label(src.get("operation_id"));row=_base(src,"same_run")
            row.update(group=gid,path=_path(src),material=label(src.get("material_type")),n_affected=len(affected),
                n_surviving=len(survivors),n_reference=len(survivors),n_instruments=None,
                group_screen=label(step.get("screen_label")),test_reason=label(step.get("screen_label")))
            gvalid=truth(step.get("eligible_internal_comparison")) and min(len(affected),len(survivors))>=3
            if gvalid:
                row.update(p=num(step.get("permutation_p")),q=adj.get(gid),auc=num(step.get("failed_path_deviation_auc")))
            else:row["test_reason"]="At least 3 verified independent affected and 3 surviving paths are required."
            obs=_curve(src.get("observed_profile"))
            if not (_eligible(src) and physical and obs is not None and peer is not None and _path(src) in by_path):
                row["reason"]="Missing verified, compatible affected/surviving waveform or unresolved trace quality."
            else:
                cal=src.get("waveform_component_calibration_json");key=label(cal)
                t=verified_elapsed(src)
                score=weighted_deviation(obs,peer,calibration=cal or None,target_duration_s=t,reference_duration_s=peer_t,timing_verified=t is not None and peer_t is not None)
                row.update(d=num(score["waveform_deviation_score"]),mask=label(score["waveform_component_mask"]),
                    elapsed_target=t,elapsed_reference=peer_t)
                if key not in bgcache:
                    bg=defaultdict(list)
                    if len(survivors)>=3:
                        for i,(_,curve,dur) in enumerate(survivors):
                            others=survivors[:i]+survivors[i+1:]
                            rtime=_median_valid([v[2] for v in others])
                            ref=np.median(np.stack([v[1] for v in others]),axis=0)
                            sc=weighted_deviation(curve,ref,calibration=cal or None,target_duration_s=dur,
                                reference_duration_s=rtime,timing_verified=dur is not None and rtime is not None)
                            bg[sc["waveform_component_mask"]].append(sc["waveform_deviation_score"])
                    bgcache[key]=bg
                bg=bgcache[key].get(row["mask"],[])
                exc=excess_score(row["d"],bg,minimum_runs=3)
                row.update(e=exc["historical_excess_e"],background_median=exc["historical_background_median"],
                    background_q95=exc["historical_background_q95"],n_bg=len(bg),
                    reason="One leave-one-surviving-path-out D per independent path, same component mask." if exc["historical_excess_e"] is not None else
                    "Background unavailable: <3 compatible survivor paths or effectively flat background.")
            row["_curve"]=_list(obs) if _eligible(src) and physical else None
            events[oid]=_interpret(row)
    return events,group_waves,mapping


def _historical(root, mode):
    prefix="cross_instrument" if mode=="all_instruments" else mode
    path=root/f"qpm_baseline_{prefix}_waveforms.parquet"
    evidence=_parquet(path,H_FIELDS)
    rows={}
    for src in evidence.to_dict("records"):
        row=_base(src,mode)
        if not row["op_id"] or row["op_id"] in rows:raise ValueError("Duplicate/missing historical operation ID")
        if not _eligible(src) and num(src.get("waveform_deviation_score")) is not None:
            raise ValueError("Historical score for an uncleared trace")
        row.update(d=num(src.get("waveform_deviation_score")),e=num(src.get("historical_excess_e")),
            p=num(src.get("historical_calibration_p")),q=num(src.get("historical_calibration_q_by")),
            n_reference=_integer(src.get("reference_physical_runs")),n_instruments=_integer(src.get("reference_instruments")),
            n_cal=_integer(src.get("historical_calibration_runs")),n_bg=_integer(src.get("historical_background_physical_runs")),
            background_median=num(src.get("historical_background_median")),background_q95=num(src.get("historical_background_q95")),
            reason=label(src.get("historical_background_reason")),test_reason=label(src.get("historical_calibration_reason")),
            mask=label(src.get("waveform_component_mask")),material=label(src.get("discovery_material_type")),
            hist_path_status=label(src.get("discovery_path_status")),family_size=_integer(src.get("historical_test_family_size")))
        rows[row["op_id"]]=row
    # Coverage is the scanned target cohort, not only matchable or shortlisted ops.
    for src in _csv(root/f"qpm_baseline_{prefix}_coverage.csv"):
        oid=label(src.get("operation_id"))
        if oid and oid not in rows:
            row=_base(src,mode);row.update(n_reference=_integer(src.get("reference_physical_runs")),reason=label(src.get("reason")) or "No compatible reference.")
            rows[oid]=row
    return rows,path


def _check_by(hist):
    scores=[r for rows in hist.values() for r in rows.values() if "family_size" in r]
    # Existing policy counts unavailable p as one inside the family but never
    # displays an invented raw or adjusted p. Check frozen/full fresh export.
    adjusted=by_adjust([1. if r["p"] is None else r["p"] for r in scores]) if scores else []
    for r,q in zip(scores,adjusted):
        if r["family_size"]!=len(scores) or (r["p"] is not None and (r["q"] is None or abs(float(q)-r["q"])>1e-9)):
            raise ValueError("Historical BY family mismatch; not a complete pre-shortlist scope")
    for rows in hist.values():
        for r in rows.values():_interpret(r)


def _enrich(out, histories, groups, same):
    wanted=defaultdict(list)
    for branch in ("dropout","low"):
        section=out.get(branch) or {}
        for view,v in section.get("views",{}).items():
            for row in v["ranked"]+v["unranked"]+([v["earliest"]] if v["earliest"] else []):wanted[view].append(row)
        for m in section.get("matched",[]):
            for view in VIEWS:
                if m.get(view):wanted[view].append(m[view])
    for view,rows in wanted.items():
        curves={}
        if view!="same_run" and rows:
            ids={r["op_id"] for r in rows}
            curves={str(r["operation_id"]):r for r in _parquet(histories[view],["operation_id"]+WFIELDS,ids).to_dict("records")}
        for r in rows:
            group=groups.get(r["group"],{})
            if view=="same_run":
                r["wave"]={**group,"target":same[r["op_id"]].get("_curve"),"median":group.get("surviving"),"lower":None,"upper":None}
            else:
                h=curves.get(r["op_id"],{});unit=label(h.get("reference_profile_unit"))
                # Some legacy shape-only histories have different units than the target's
                # same-run counts. Don't overlay incompatible scales.
                overlay=group if unit in RAW_UNITS and group.get("unit") in RAW_UNITS else {}
                r["wave"]={"unit":unit,"target":_list(h.get("reference_observed_profile")) if h else None,
                    "median":_list(h.get("reference_median_profile")),"lower":_list(h.get("reference_q05_profile")) if (r["n_reference"] or 0)>1 else None,
                    "upper":_list(h.get("reference_q95_profile")) if (r["n_reference"] or 0)>1 else None,
                    "affected":overlay.get("affected"),"surviving":overlay.get("surviving"),
                    "affected_paths":overlay.get("affected_paths",[]),"surviving_paths":overlay.get("surviving_paths",[])}
    # The same object can appear as a rank, a chronological first, and a
    # matched anchor. Strip private arrays only after populating every card.
    for rows in wanted.values():
        for r in rows:r.pop("_curve",None)


def rank_scope(source_dir, *, dropout, low, limit=5, audit_path=None, frames_out=None):
    """Replay full frozen operation exports or run immediately after fresh extraction.

    Results are JSON-compatible. Optional compressed audit has every in-scope
    target observation × operation × comparison, including decisions not promoted.
    """
    if not isinstance(limit,int) or limit<1:raise ValueError("limit must be positive")
    root=Path(source_dir);out={"policy":POLICY,"dropout":None,"low":None}
    if not (dropout or low):return out
    same,gr,mp=_same(root) if dropout else ({},{},{})
    hist={};paths={}
    for v in VIEWS[1:]:
        hist[v],paths[v]=_historical(root,v)
    _check_by(hist)
    # Include targeted operations excluded before reference scoring (e.g. Er72).
    # Never read huge elapsed provenance strings merely to count target command IDs.
    for src in _csv(root/"qpm_excluded_traces.csv"):
        for v in VIEWS[1:]:
            oid=label(src.get("operation_id"))
            if not oid:continue
            if oid in hist[v] and hist[v][oid]["d"] is not None:raise ValueError("An excluded trace received a score")
            if oid not in hist[v]:
                row=_base(src,v);row["reason"]=label(src.get("qpm_exclusion_reason")) or "Trace excluded before scoring"
                hist[v][oid]=_interpret(row)
    frames={}
    if dropout:
        dv={"same_run":same}
        for v,srcrows in hist.items():
            candidates={}
            for oid,h in srcrows.items():
                if oid not in mp or mp[oid][2]!="failed":continue
                gid,path,_,material=mp[oid];r={**h,"group":gid,"path":path,"material":material}
                if oid in same:r.update(n_affected=same[oid]["n_affected"],n_surviving=same[oid]["n_surviving"])
                candidates[oid]=r
            dv[v]=candidates
        frames["dropout"]=dv
        views={v:select(z.values(),limit=limit,nonredundant=True) for v,z in dv.items()}
        matched=[]
        for a in views["same_run"]["ranked"]:
            matched.append(dict(anchor=a,**{v:z.get(a["op_id"]) for v,z in dv.items()}))
        out["dropout"]=dict(views=views,matched=matched)
    if low:
        frames["low"]=hist
        out["low"]=dict(views={v:select(z.values(),limit=limit) for v,z in hist.items()},matched=[])
    if audit_path is not None:
        keys=list(_base({},"same_run"))+["test_status","tier","elapsed_target","elapsed_reference"]
        opn=gzip.open if str(audit_path).endswith(".gz") else open
        with opn(audit_path,"wt",encoding="utf-8",newline="") as f:
            w=csv.DictWriter(f,fieldnames=["branch"]+keys,extrasaction="ignore");w.writeheader()
            for branch,views in frames.items():
                for rows in views.values():
                    for r in rows.values():w.writerow({"branch":branch,**r})
    if frames_out is not None:
        # The single-pass renderer loads the curves for every visible role
        # together. Share this scan instead of writing and re-reading an audit.
        frames_out.update(frames)
    else:
        _enrich(out,paths,gr,same)
    return out
