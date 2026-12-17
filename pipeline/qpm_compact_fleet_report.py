"""Genexus presentation release: format frozen results, never re-fit or re-rank."""
from __future__ import annotations
import csv, hashlib, io, json, re
import xml.etree.ElementTree as ET
from pathlib import Path
from qpm_compact_graphics import affected, bars, evidence_svg, fi, groups, h, lane_text, link
from qpm_v30_report import RELEASE as SCORE_VERSION, ASSUMED_RELEASE, ASSUMPTION_NOTE, sensor_policy, read, write
from qpm_run_mode_policy import barcode_qpm_policy

PLUGIN_NAME = "SeqClue"
PLUGIN_AUTHOR = "Yan Zhu"
DISPLAY_VERSION = "0.34.1"
VERSION = f"qpm-barcode-dropout-plugin-{DISPLAY_VERSION}-original-plugin-images"
COMBINED_DISPLAY_VERSION = "0.35.0"
COMBINED_VERSION = "qpm-barcode-dropout-plugin-0.35.0-combined-fleet"
PRESENTATION_CHANGE = "presentation only: original CSA plugin images for flagged image-derived metrics"
IMAGE_MANIFEST = "qpm_original_plugin_images.json"
LAYOUT = Path(__file__).with_name("qpm_compact_fleet_layout.html")
BASE_COLUMNS = "branch display position view op_id op waveform_number waveform_total step group tier rank tie_n d e auc p q".split()

def waveform_index(src, meta):
    """Number all retained, quality-eligible waveforms before selection. Keep unpaired timings."""
    receipt=read(src/"qpm_command_elapsed_audit.json")
    total=receipt["target_waveform_operations"]
    if type(total) is not int or total<0 or receipt.get("counts_apply_to_loaded_quality_eligible_waveforms_only") is not True:
        raise ValueError("Unverified target-waveform denominator")
    rows,seen,archives,indices=[],set(),set(),set()
    with (src/"qpm_command_elapsed_target.csv").open(encoding="utf8",newline="") as f:
        for r in csv.DictReader(f):
            oid=r["operation_id"]; idx=int(r["operation_index"])
            if r["observation_id"]!=meta["observation_id"] or r["physical_run_id"]!=meta["physical_run_id"]:
                raise ValueError("Waveform belongs to another scope or run")
            if not oid or not r["archive_id"] or idx<1 or idx in indices or oid in seen:
                raise ValueError("Ambiguous retained waveform identity")
            archives.add(r["archive_id"]);seen.add(oid);indices.add(idx)
            rows.append((idx,oid,r["operation"],r["pipette"],r["programmed_volume_ul"],r.get("process_step"),r.get("command_sent_timestamp")))
    if len(rows)!=total or len(archives)>1: raise ValueError("Partial or ambiguous waveform stream")
    rows.sort();sig=hashlib.sha256()
    for idx,_,*fields in rows:
        sig.update(json.dumps([idx,*fields],ensure_ascii=False,separators=(",",":")).encode()+b"\n")
    return {r[1]:(i,total) for i,r in enumerate(rows,1)},sig.hexdigest(),receipt["status"]

def export_csv(rows):
    s=io.StringIO(newline="")
    names=dict.fromkeys((*BASE_COLUMNS,*(k for r in rows for k in r)))
    w=csv.DictWriter(s,fieldnames=names,lineterminator="\n");w.writeheader();w.writerows(rows)
    return s.getvalue()

def combined_svg(charts,empty):
    if len(charts)==1:return charts[0]
    root=ET.Element("svg",xmlns="http://www.w3.org/2000/svg",role="img")
    ET.SubElement(root,"title").text="QPM investigation — independent waveform evidence"
    width,height=0,0
    for s in charts:
        part=ET.fromstring(s);w,hh=int(part.get("width")),int(part.get("height"))
        part.set("x","0");part.set("y",str(height));root.append(part)
        width,height=max(width,w),height+hh
    if not width:
        width,height=800,100
        ET.SubElement(root,"text",{"x":"20","y":"48","font-size":"15","font-family":"sans-serif"}).text=empty
    root.attrib.update(width=str(width),height=str(height),viewBox=f"0 0 {width} {height}")
    return ET.tostring(root,encoding="unicode")

TRACE_SEVERITIES = {"high", "medium", "low"}


def flow_trace_dependencies():
    """Pin the trace renderer, numerical reader and lane reference separately from QPM."""
    from qpm_flow_trace import reference_sha

    modules = ("qpm_flow_trace.py", "qpm_flow_series.py", "qpm_flow_log.py", "qpm_flow_trace_chart.py",
               "qpm_flow_panel.py")
    return {
        "trace_module_sha256": {
            name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
            for name in modules
        },
        "trace_reference_sha256": reference_sha(),
    }


def _live_flow(project, meta, screen, *, trace_parts=None, source_parts=None):
    """Bind the diagnostic to the retained target, never to an image-gallery peer."""
    import pyarrow.parquet as pq
    from qpm_sequencing_flow import classify_flow, from_archive

    project = Path(project)
    analyzed = screen.get("evaluated_lane_count")
    unresolved = classify_flow(None, None, analyzed, status="unverified_archive")
    oid, archive = meta["observation_id"], screen.get("archive_id")
    if not archive or any(screen.get(k) != meta[k] for k in ("observation_id", "physical_run_id")):
        return unresolved
    try:
        core = project / "csa_ml_dataset.parquet"
        columns = ["observation_id", "physical_run_id", "archive_id"]
        # Earlier isolated projects carry the archive digest only in the transfer manifest.
        if "archive_sha256" in pq.read_schema(core).names:
            columns.append("archive_sha256")
        rows = pq.read_table(core, columns=columns, filters=[("observation_id", "=", oid)]).to_pylist()
        if len(rows) != 1 or rows[0]["physical_run_id"] != meta["physical_run_id"] or rows[0]["archive_id"] != archive:
            return unresolved
        with (project / "csa_transfer_manifest.csv").open(encoding="utf8", newline="") as f:
            matches = {(row["local_path"], row["sha256"]) for row in csv.DictReader(f)
                       if row["archive_id"] == archive}
        if len(matches) != 1:
            return unresolved
        path, sha = matches.pop()
        if not path or not re.fullmatch(r"[0-9a-fA-F]{64}", sha or "") or rows[0].get("archive_sha256", sha) != sha:
            return unresolved
        path = (project / path).resolve(strict=True)
    except (OSError, RuntimeError, ValueError, TypeError, KeyError, csv.Error):
        return unresolved
    result = {**from_archive(path, sha, analyzed_lanes=analyzed), "source_sha256": sha}
    if source_parts is not None:
        source_parts.append((path, sha))
    if trace_parts is not None and result["severity"] in TRACE_SEVERITIES:
        from qpm_flow_trace import live_trace

        dependencies = flow_trace_dependencies()
        fragment, audit = live_trace(project, meta, screen, result, path, sha)
        result.update(trace=audit, **dependencies)
        if fragment:
            trace_parts.append(fragment)
    return result

def publish_case(src,published,dest,*,image_target_project=None,image_config=None,image_asset_dir=None):
    from qpm_compact_fleet_evidence import render
    from qpm_v30_metrics import metrics_html
    src,pub,dest=(Path(p).resolve() for p in (src,published,dest))
    man=read(pub/"qpm_v30_manifest.json");meta=read(src/"run_metadata.json")
    trigger=read(src/"initial_failure_candidates.json")["qpm_trigger"]
    mode=sensor_policy(man); assumed=mode=="assume_comparable"
    if man["version"]!=(ASSUMED_RELEASE if assumed else SCORE_VERSION) or src!=Path(man["source_directory"]).resolve() or (
        man["observation_id"],man["physical_run_id"])!=(meta["observation_id"],meta["physical_run_id"]):
        raise ValueError("Score release, source directory or scope identity mismatch")
    dest.mkdir(exist_ok=True,parents=True)
    low,dropout=man["low"],man["dropout"]; screen=trigger.get("chip_lane_read_criterion") or {}
    flagged=any(trigger.get(k) for k in ("has_dropout","has_imbalance","has_overrepresented_candidates"))
    eligible=barcode_qpm_policy(meta.get("run_mode"))["enabled"]
    if dropout!=bool(trigger.get("barcode_qpm_enabled") and flagged) or (dropout and not eligible):
        raise ValueError("Inconsistent barcode workflow gate")
    if low!=bool(trigger.get("below_chip_lane_read_criterion") or trigger.get("low_outcomes")):
        raise ValueError("Low-performance gate changed")
    numbers,sig,wave_status=waveform_index(src,meta)
    barcode=groups(src);label=affected(barcode)
    low_only=low and not flagged and screen.get("barcode_screen_status")=="passed"
    if dropout:
        title=("Barcode overrepresentation" if trigger.get("has_overrepresented_candidates") and not trigger.get("has_low_yield_candidates")
               else "Barcode dropout / imbalance" if trigger.get("has_dropout") else "Relative barcode yield imbalance")
        if low:title+=" and low performance"
    elif low:title="Low performance without detected barcode imbalance" if low_only else "Low run performance"
    elif flagged:title="Barcode outcome flag · barcode-specific QPM not applicable"
    elif screen.get("barcode_screen_status")=="passed" and screen.get("total_read_criterion_status")=="passed":title="No barcode or low-performance flag"
    else:title="No investigation triggered · screening incomplete"
    kicker=" · ".join(str(x or "not recorded") for x in [meta.get("instrument"),meta.get("run_date"),meta.get("chip_type"),
        meta.get("assay_type"),lane_text(meta.get("chip_lane")),meta.get("run_mode")])
    relation={"below_threshold":"below","passed":"at or above"}.get(screen.get("total_read_criterion_status"),"not classified against")
    reads=f'{fi(screen.get("total_reads_value"))} total reads · {relation} {fi(screen.get("total_reads_threshold"))} chip/lane review threshold'
    if label:reads+=" · Barcode screen: "+label
    if trigger.get("low_outcomes"):reads+=" · Below prior peers: "+", ".join(map(str,trigger["low_outcomes"]))
    browsers,methods,shared,stats,svgs,branches=[],[],[],[],[],[]
    notes=[]
    if flagged and not dropout:notes.append("Barcode counts are retained. Barcode-path QPM requires a verified sampleToReport workflow.")
    if not dropout and not low:notes.append("No waveform investigation was triggered by the recorded screening results. This does not establish normal pipetting.")
    if screen.get("barcode_screen_status") not in ("passed","flagged"):notes.append("Barcode screening status: "+str(screen.get("barcode_screen_status") or "unavailable")+".")
    for active,is_low,branch,heading in [(dropout,False,"dropout","Barcode dropout / imbalance"),(low,True,"low","Low performance · QPM operations")]:
        if not active:continue
        branches.append(branch)
        browser,sh,met,st=render(src,pub,low=is_low,numbers=numbers,branch_id=branch,assumed=assumed)
        for r in st:
            r["branch"]=branch; ordinal=numbers.get(r.get("op_id")) if r.get("op") is not None else None
            if ordinal is None:
                if r.get("waveform_number") is not None or r.get("d") is not None:
                    raise ValueError(f'No certified waveform number for scored operation: {r.get("op_id")}')
            elif (r.get("waveform_number"),r.get("waveform_total"))!=ordinal:
                raise ValueError("Inconsistent ordinal across views")
        if dropout and low:
            sh="<h3>"+h(heading)+"</h3>"+sh
            browser='<div class="branch-head"><span>Investigation</span><h2>'+h(heading)+'</h2></div>'+browser
            met="<h3>"+h(heading)+"</h3>"+met
        shared.append(sh);browsers.append(browser);methods.append(met);stats.extend(st)
        svgs.append(evidence_svg(browser,st,heading,kicker,is_low,assumed=assumed))
    empty="No active QPM evidence branch for this run scope."
    stpath,svgpath=dest/"qpm_compact_evidence_statistics.csv",dest/"qpm_compact_evidence.svg"
    write(stpath,export_csv(stats));write(svgpath,combined_svg(svgs,empty))
    nav=[link(dest,svgpath,"Waveform figure (SVG)"),link(dest,stpath,"Evidence statistics (CSV)")]
    detail=pub/"qpm_dropout_report.html" if pub!=dest else src/"qpm_detailed_measurement_report.html"
    if assumed:
        full=pub/"qpm_pooled_full_scan.csv.gz"
        if not full.is_file():full=src/"qpm_historical_background_audit.csv"
        if full.is_file():nav.append(link(dest,full,"Full historical test family"))
        receipt=pub/"qpm_pooled_replay_manifest.json"
        if not receipt.is_file():receipt=src/"qpm_historical_background_manifest.json"
        if receipt.is_file():methods.append("<p>"+link(dest,receipt,"Historical calibration method and assumption")+"</p>")
    elif detail.is_file() and not (src == pub == dest and image_target_project is not None):
        nav.append(link(dest,detail,"Detailed source diagnostics"))
    for p,title_ in [(src/"run_metadata.json","Recorded run metadata"),(pub/"qpm_dual_rank_audit.csv.gz","Full operation audit"),
                      (src/"qpm_command_elapsed_target.csv","Debug indices and command/reply provenance"),
                      (pub/"qpm_v30_manifest.json","Updated evidence manifest" if assumed else "Frozen score manifest")]:
        if p.is_file():methods.append("<p>"+link(dest,p,title_)+"</p>")
    live = src == pub == dest and image_target_project is not None
    if numbers:basis=f"{len(numbers):,} retained waveforms, numbered in debug order before grouping or comparison."
    else:basis="Waveforms not loaded or not requested for this scope." if wave_status=="not_loaded_or_not_requested" else "No quality-eligible waveforms in the loaded inputs."
    methods.insert(0,"<p>"+h(basis)+" Debug IDs are retained; missing elapsed timing does not exclude an otherwise usable waveform.</p>")
    metric=""; gallery_file=None
    result = gallery = None
    if low:
        p=pub/"qpm_top10_plugin_metrics.json";result=read(p)
        if len(result["rows"])!=man["metric_rows"] or man["issue"]!=result["hypothesis"]:raise ValueError("Metrics changed")
        from qpm_native_image_bank import build_gallery
        flagged_features={r["feature"] for r in result["rows"]
                          if r["status"]=="compared" and r["flag"] in ("above range","below range")}
        if flagged_features and not (image_config or {}).get("defer_original_image_publication"):
            gallery=build_gallery(result,report_dir=dest,target_project=image_target_project,
                                  config=image_config,asset_dir=image_asset_dir)
            if (gallery.get("observation_id")!=meta["observation_id"] or
                set(gallery.get("features",{}))!=flagged_features):
                raise ValueError("Original image gallery scope or metric identity mismatch")
            gallery_file=dest/IMAGE_MANIFEST
            write(gallery_file,json.dumps(gallery,allow_nan=False,ensure_ascii=False,indent=2))
            if not live:
                methods.append("<p>"+link(dest,gallery_file,"Original plugin images: source files and checksums")+"</p>")
        if not live:
            metric='<div class="branch-head"><span>Low performance · CSA metrics</span></div>'+metrics_html(result,native_images=gallery)
            methods.append("<p>"+link(dest,p,"Plugin metric measurements and prior peers")+"</p>")
    # Only the live plugin publishes in place with a target project. Offline
    # republication of frozen scores must not silently read a different CSA.
    flow = None
    if live:
        import qpm_sequencing_flow
        import qpm_csa_live
        from qpm_extra_diagnostics import live_case
        trace_parts, source_parts = [], []
        flow = _live_flow(image_target_project, meta, screen, trace_parts=trace_parts, source_parts=source_parts)
        signals, signals_audit = live_case(image_target_project, meta, trigger,
                                           source_parts[0] if source_parts else None, flow["severity"])
        import qpm_mechanisms
        diagnosis = qpm_mechanisms.live_assessment(image_target_project, meta, trigger,
            source_parts[0] if source_parts else None, signals_audit, flow, stats, dropout)
        flow["module_sha256"] = hashlib.sha256(Path(qpm_sequencing_flow.__file__).read_bytes()).hexdigest()
        from qpm_flow_panel import combine
        flow_html = combine(qpm_sequencing_flow.render_flow(flow), "".join(trace_parts))
        metric, details_sha = qpm_csa_live.publish(dest, diagnosis, result, gallery, signals,
                                                    flow_html, kicker, reads, qpm_methods="".join(methods),
                                                    branches=branches)
        nav.append(f'<a href="{qpm_csa_live.DETAIL}">Detailed report →</a>')
    methods_block = (f'<p class="meta"><a href="{qpm_csa_live.DETAIL}#coverage">Coverage, step counts and methods →</a></p>'
                     if live else '<details class="audit"><summary>Methods, run information &amp; source data</summary>'
                     + "".join(methods) + '</details>')
    intro="".join('<p class="callout">'+h(n)+'</p>' for n in notes)
    if dropout and low:intro+='<nav class="subnav"><a href="#evidence-dropout">Barcode QPM</a><a href="#evidence-low">Low-performance QPM</a><a href="#metrics">CSA metrics</a></nav>'
    policy_note=('<aside class="assumption"><strong>Conditional pooled calibration.</strong> '+h(ASSUMPTION_NOTE)+'</aside>') if assumed else ''
    combined=bool((image_config or {}).get("combined_fleet_release"))
    fields=dict(DISPLAY_VERSION=COMBINED_DISPLAY_VERSION if combined else DISPLAY_VERSION,TITLE=h(title),META=h(kicker),READS=h(reads),RUN=h(meta.get("run_name") or meta["observation_id"]),POLICY_NOTE=policy_note,
        YIELDS=bars(barcode),SHARED="".join(shared) or ("<p>"+h(empty)+"</p>"),NAVLINKS=" ".join(nav),
        BROWSER=intro+"".join(browsers),EXTRA='<div id="metrics">'+metric+'</div>' if metric else "",METHODS=methods_block)
    fields.update(PLUGIN_NAME=PLUGIN_NAME,PLUGIN_AUTHOR=PLUGIN_AUTHOR)
    template=LAYOUT.read_text(encoding="utf8")
    if set(re.findall(r"@@([A-Z_]+)@@",template))!=set(fields):raise ValueError("Bad report template")
    report = re.sub(r"@@([A-Z_]+)@@",lambda m:fields[m.group(1)],template)
    write(dest/"qpm_dropout_report.html",report)
    summary=dict(plugin_name=PLUGIN_NAME,author=PLUGIN_AUTHOR,version=COMBINED_VERSION if combined else VERSION,frozen_score_version=man.get("source_score_version",man["version"]),
        result_score_version=man["version"],pooled_sensor_comparability_policy=mode,observation_id=meta["observation_id"],
        physical_run_id=meta["physical_run_id"],branches=branches,waveform_count=len(numbers),waveform_numbering_status=wave_status,
        waveform_numbering_sha256=sig,report="qpm_dropout_report.html",exported_evidence_records=len(stats),
        scoring_changed=False,change_scope=PRESENTATION_CHANGE,original_plugin_images=gallery_file.name if gallery_file else None)
    if flow is not None:
        summary.update(sequencing_flow=flow, csa_signals=signals_audit, combined_diagnosis=diagnosis,
                       csa_details=qpm_csa_live.DETAIL, csa_details_sha256=details_sha,
                       report_sha256=hashlib.sha256(report.encode("utf8")).hexdigest(),
                       change_scope=PRESENTATION_CHANGE + "; unified CSA diagnostic evidence and linked comparison audit")
    write(dest/"qpm_compact_manifest.json",json.dumps(summary,allow_nan=False,indent=2))
    return summary
