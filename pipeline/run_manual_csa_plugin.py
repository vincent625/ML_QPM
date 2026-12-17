#!/usr/bin/env python3
"""Isolated local CSA-bundle replay. Never promote targets into the baseline bank."""
from __future__ import annotations
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import tarfile
import zipfile
import re
import inspect
import io
import time
import gc

import joblib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

VERSION = "manual-csa-plugin-replay-1.0.8-direct-tar-accuracy"
ACCURACY_POLICY = "explicit-run-qc-inner-first-1"
ACCURACY = "raw_read_accuracy_pct"
MAX_INFO_BYTES = 2 * 1024**2
MAX_ALL_INFO_BYTES = 16 * 1024**2
MAX_INFO_MEMBERS = 128
MAX_INFO_ROWS = 20_000
MAX_ACCURACY_ROWS = 2_048


def bounded_info_members(archive):
    members = [m for m in archive.infolist() if not m.is_dir()
               and m.filename.replace("\\", "/").rsplit("/", 1)[-1].casefold() == "info.csv"]
    if (len(members) > MAX_INFO_MEMBERS or sum(m.file_size for m in members) > MAX_ALL_INFO_BYTES
            or any(m.file_size > MAX_INFO_BYTES or m.flag_bits & 1
                   or (m.external_attr >> 16) & 0o170000 == 0o120000 for m in members)):
        raise ValueError("Outer Info.csv members exceeded a limit or were not eligible regular files")
    return members


def bundle_accuracy(record, row):
    """Reconcile explicit run-QC percentages only. Never report raw CSV text or sample paths."""
    observations, invalid = [], 0
    path = record["input_path"]
    is_zip = zipfile.is_zipfile(path)
    is_bundle = bool(record.get("embedded_member"))
    if is_bundle and not is_zip:
        raise ValueError("Cached bundle metadata disagrees with input content")
    if is_bundle:
        with zipfile.ZipFile(path) as archive:
            for ordinal, member in enumerate(bounded_info_members(archive), 1):
                with archive.open(member) as stream:
                    raw = stream.read(MAX_INFO_BYTES + 1)
                if len(raw) != member.file_size or len(raw) > MAX_INFO_BYTES:
                    raise ValueError("Outer Info.csv size check failed")
                in_run_qc = False
                for lineno, cells in enumerate(csv.reader(io.StringIO(raw.decode("utf-8-sig", "replace"))), 1):
                    if lineno > MAX_INFO_ROWS:
                        raise ValueError("Outer Info.csv row limit exceeded")
                    cells = [x.strip() for x in cells]
                    filled = [x for x in cells if x]
                    first = cells[0].casefold().strip("[] :") if cells else ""
                    if first != "raw read accuracy" and len(filled) == 1:
                        in_run_qc = first == "run qc evaluation metrics"
                    if not in_run_qc or first != "raw read accuracy":
                        continue
                    if len(observations) + invalid >= MAX_ACCURACY_ROWS:
                        raise ValueError("Too many outer run-QC accuracy rows")
                    value = cells[1].removesuffix("%").strip() if len(cells) > 1 else ""
                    if not re.fullmatch(r"(?:\d+(?:\.\d*)?|\.\d+)", value) or not 0 <= float(value) <= 100:
                        invalid += 1
                    else:
                        observations.append({"info_member_ordinal": ordinal, "row": lineno, "value": float(value)})
    values = sorted({o["value"] for o in observations})
    inner = row.get(ACCURACY)
    inner = None if pd.isna(inner) else float(inner)
    conflict = len(values) > 1 or (inner is not None and any(v != inner for v in values))
    prior_conflict = row.get(ACCURACY+"__discrepancy", False)
    conflict = conflict or (not pd.isna(prior_conflict) and bool(prior_conflict))
    row[ACCURACY+"__discrepancy"] = bool(conflict)
    if conflict:
        status = "conflict_inner_retained" if inner is not None else "conflict_withheld"
    elif not is_bundle:
        status = "standalone_no_outer_source"
    elif invalid:
        status = "invalid_outer_row_inner_retained" if inner is not None else "invalid_outer_row_withheld"
    elif not values:
        status = "no_explicit_outer_value"
    elif inner is not None:
        status = "sources_agree_inner_retained"
    else:
        status = "outer_consensus_used"
        row[ACCURACY] = values[0]
        row[ACCURACY+"__source_file"] = "outer_bundle_Info.csv_repeated_run_QC_consensus"
        row[ACCURACY+"__source_field"] = "Run QC Evaluation Metrics / Raw Read Accuracy"
    return {"policy": ACCURACY_POLICY, "status": status, "discrepancy": bool(conflict),
            "outer_values": values, "outer_provenance": observations, "invalid_outer_rows": invalid}


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(2**20), b""):
            h.update(b)
    return h.hexdigest()


def unpack_inputs(folder, out):
    out.mkdir(parents=True, exist_ok=True)
    dest = out / "inputs"
    dest.mkdir(exist_ok=True)
    rows = []
    for path in sorted(folder.iterdir()):
        if not path.is_file() or not path.name.lower().endswith((".txz", ".zip", ".tgz", ".tar.xz", ".tar.gz")):
            continue
        outer_hash = digest(path)
        record = {"input_filename": path.name, "input_path": str(path), "input_sha256": outer_hash,
                  "input_size_bytes": path.stat().st_size, "version": VERSION}
        if not zipfile.is_zipfile(path):
            if not tarfile.is_tarfile(path):
                raise ValueError("Supplied input is neither a readable tar archive nor a ZIP")
            record.update(local_path=str(path), archive_sha256=outer_hash, container="tar", embedded_member=None)
        else:
            with zipfile.ZipFile(path) as z:
                bounded_info_members(z)  # check limits before the outer CRC sweep
                invalid = z.testzip()
                if invalid:
                    raise ValueError("ZIP CRC failed for supplied archive")
                nested = [i for i in z.infolist() if i.filename.lower().endswith((".txz", ".tar.xz", ".tar.gz", ".tgz"))]
                if len(nested) > 1:
                    raise ValueError("Multiple embedded archives require an explicit selection")
                if not nested:
                    record.update(local_path=str(path), archive_sha256=outer_hash, container="zip", embedded_member=None)
                else:
                    info = nested[0]
                    target = dest / f"{outer_hash[:16]}.CSA.txz"
                    if not target.exists():
                        if shutil.disk_usage(dest).free < info.file_size*1.1:
                            raise ValueError("Insufficient local space to stage embedded CSA")
                        partial = target.with_suffix(target.suffix+".partial")
                        with z.open(info) as source, partial.open("xb") as sink:
                            shutil.copyfileobj(source, sink, length=8*1024*1024)
                        partial.rename(target)
                    inner_hash = digest(target)
                    if not tarfile.is_tarfile(target):
                        raise ValueError("Embedded CSA is not a readable tar archive")
                    record.update(local_path=str(target), archive_sha256=inner_hash, container="tar",
                                  embedded_member=info.filename, embedded_size_bytes=info.file_size)
        rows.append(record)
        print(f"Validated {path.name}; staged raw CSA {record['archive_sha256'][:12]}", flush=True)
    (out / "input_bundles.json").write_text(json.dumps({"version": VERSION, "executed_utc": datetime.now(timezone.utc).isoformat(), "archives": rows}, indent=2))
    return rows


def inspect_inputs(rows):
    wanted = {"CSA/ion_params_00.json", "CSA/analysisSamples.json", "CSA/planned_run.json",
              "CSA/outputs/BaseCallingActor-00/ionstats_basecaller.json", "CSA/outputs/BaseCallingActor-00/BaseCaller.json"}
    for r in rows:
        found = {}
        with tarfile.open(r["local_path"], "r|*") as t:
            for m in t:
                if m.name.lstrip("./") in wanted and m.isfile():
                    f = t.extractfile(m)
                    if f:
                        found[m.name.lstrip("./")] = json.load(f)
        print("\nINPUT", r["input_filename"], flush=True)
        p = found.get("CSA/ion_params_00.json", {})
        print("ion params safe metadata", {k:p.get(k) for k in ["expName", "chipType", "chipLane", "flows", "flowOrder", "analysisName"]})
        exp=p.get("exp_json", {}); exp=json.loads(exp) if isinstance(exp,str) else exp
        print("experiment metadata",{k:exp.get(k) for k in ["expName", "chipType", "flows"]})
        log=exp.get("log",{}); log=json.loads(log) if isinstance(log,str) else log
        print("instrument fields", {k:v for k,v in log.items() if any(x in k.lower() for x in ["hostname", "device_name", "devicename", "platform", "instrumentname"])})
        a=found.get("CSA/analysisSamples.json", {})
        print("barcode arrays", {k:len(a.get(k,[])) for k in ["barcodeIds","relations","mergedBarcodeIds","nucleicAcidTypes"]})
        planned=found.get("CSA/planned_run.json",{}).get("object",{})
        print("planned contexts", {k:planned.get(k) for k in ["runType","scriptName","requiredChipLanes","templatingSize","flows"]})
        print("deck lane contexts", [(i+1,d.get("chipLane"),len(d.get("sampleBarcodeMapping",[]))) for i,d in enumerate(planned.get("deckConfig",[]))])
        for key,d in found.items():
            if key.endswith("BaseCaller.json"):
                print("Final library reads",d.get("Filtering",{}).get("LibraryReport",{}).get("final_library_reads"))
            if key.endswith("ionstats_basecaller.json"):
                print("ionstats full",{k:d.get("full",{}).get(k) for k in ["num_reads","mean_read_length"]},"read groups",len(d.get("read_group_metrics",{})))


def root_params(path):
    with tarfile.open(path, "r|*") as t:
        for m in t:
            if m.name.lstrip("./") == "CSA/ion_params_00.json":
                return json.load(t.extractfile(m))
    raise ValueError("Root ion_params_00.json missing")


def parse_target(record, baseline, out):
    import analyze_csa as core
    import train_multimodal_csa as multi
    import qpm_waveform_reference as physical
    from analyze_dna_rna_barcode_balance import safe_barcode_plan, attach_read_counts, classify_barcodes
    from find_qpm_failure_examples import read_root_analysis_samples, normalize_barcode
    from outcome_reference import SOURCES, PANEL_COLUMNS

    params = root_params(record["local_path"])
    expname = params.get("expName", "")
    from qpm_instrument_identity import instrument_from_run_name
    label = instrument_from_run_name(expname)
    hosts = pd.read_csv(baseline / "csa_inventory.csv").hostname.unique()
    matches = [h for h in hosts if h.split(".")[0].lower() == label]
    hostname = matches[0] if len(matches) == 1 else label
    lane_match = re.search(r"ChipLane(\d+(?:_\d+)*)", record["input_filename"], re.I)
    lane = lane_match.group(1) if lane_match else "lane_unknown"
    archive_id = record["archive_sha256"][:20]
    inv = {"archive_id": archive_id, "hostname": hostname, "ssh_user": "", "remote_path": record["local_path"],
           "run_name": re.sub(r"\.ChipLane.*$", "", record["input_filename"]),
           "physical_experiment_name": expname, "chip_lane": lane, "plugin_version": "local_bundle",
           "filename": record["input_filename"], "size_bytes": Path(record["local_path"]).stat().st_size,
           "remote_mtime_utc": datetime.fromtimestamp(Path(record["input_path"]).stat().st_mtime, timezone.utc).isoformat(),
           "match_reason": "explicit_user_supplied_local_CSA_bundle"}
    manifest = {"archive_id": archive_id, "hostname": hostname, "remote_path": record["local_path"],
                "local_path": record["local_path"], "sha256": record["archive_sha256"], "state": "already_present",
                "size_bytes": inv["size_bytes"], "container_format": "xz_tar", "validation_result": "bundle_CRC_and_embedded_content_validated"}
    print(f"Parsing {hostname}, lane scope {lane}", flush=True)
    parsed = core.parse_archive(inv, manifest)
    obs = parsed["observation"]
    fields = list(SOURCES.values())+PANEL_COLUMNS
    row = dict(obs)
    for name in fields:
        f = [x for x in parsed["features"] if x["feature_name"] == name]
        vals = [x["numeric_value"] if x["data_type"] == "numeric" else x["value"] for x in f]
        distinct = pd.Series(vals, dtype=object).dropna().astype(str).unique()
        row[name] = vals[0] if len(distinct) == 1 else None
    row["analysis_lane_scope"] = "combined_multilane" if "_" in lane else "single_lane"
    raw_warnings = len(parsed["parse_warnings"])
    pd.DataFrame(parsed["vacuum"]).to_csv(out / f"{archive_id}_vacuum_step_features.csv", index=False)
    pd.DataFrame(parsed["pipette"]).to_csv(out / f"{archive_id}_measured_pressure_features.csv", index=False)
    # Keep exact provenance for the selected canonical outcomes; no sample names.
    chosen_provenance = [dict(r) for r in parsed["outcome_provenance"] if r.get("selected")]
    del parsed
    gc.collect()
    plan_document = read_root_analysis_samples(record["local_path"])
    plan = pd.DataFrame(safe_barcode_plan(archive_id, plan_document))
    del plan_document
    base = {k: obs[k] for k in ["observation_id","physical_run_id","instrument_id","archive_id","chip_lane","run_start_time"]}
    qpm_rows, context_rows, tables, stats = [], [], {}, None
    with tarfile.open(record["local_path"], "r|*") as t:
        for m in t:
            if not m.isfile():
                continue
            clean = m.name.lstrip("./")
            basename = Path(clean).name
            if clean == "CSA/debug":
                # Parse the existing waveform and command parsers from the same
                # bytes, transiently in memory. Never write raw debug text.
                if m.size > 1_000_000_000:
                    raise ValueError("Raw debug member exceeds local replay size limit")
                raw = t.extractfile(m).read()
                qpm_rows = multi.parse_qpm_stream(io.BytesIO(raw), base)
                context_rows = physical.parse_command_context(io.BytesIO(raw))
                del raw
            elif basename in physical.TABLES and m.size <= 2_000_000:
                tables[basename] = json.load(t.extractfile(m))
            elif clean.lower() == "csa/outputs/basecallingactor-00/ionstats_basecaller.json":
                stats = json.load(t.extractfile(m))
    maps = physical.definition_maps(tables)
    for r in context_rows:
        r["archive_id"] = archive_id
        for kind, prefix, key in [("lc","liquid_class","command_liquid_class_index"),
                                  ("cg","container_geometry","command_container_geometry_index"),
                                  ("dg","deck_geometry","command_deck_geometry_index")]:
            entry = maps[kind].get(r.get(key), {})
            r[f"{prefix}_fingerprint"] = entry.get("fingerprint")
            r[f"{prefix}_name"] = entry.get("name")
            r[f"{prefix}_source"] = entry.get("source_file")
            if kind == "cg":
                r["container_model"] = entry.get("definition",{}).get("tubeModel")
        if r["command_context_status"] == "command_verified" and any(not r.get(f"{p}_fingerprint") for p in ["liquid_class","container_geometry","deck_geometry"]):
            r["command_context_status"] = "missing_or_conflicting_configuration_definition"
    counts = {}
    for key, value in (stats or {}).get("read_group_metrics", {}).items():
        match = re.search(r"(?i)(ion[_-]?(?:hd)?dual[_-]?\d{4})", key)
        if match and isinstance(value, dict):
            token = normalize_barcode(match.group(1))
            n = value.get("read_count")
            if n is not None:
                counts[token] = counts.get(token, 0)+float(n)
    required_tokens = {t for v in plan.barcode_tokens for t in v}
    for token in required_tokens:
        counts.setdefault(token, np.nan)
    barcode_table = pd.DataFrame([{"archive_id": archive_id, **counts}]).set_index("archive_id")
    barcodes = attach_read_counts(pd.DataFrame([row]), plan, barcode_table, pd.DataFrame([inv]))
    barcodes, mat = classify_barcodes(barcodes)
    balance = {"observation_id": obs["observation_id"]}
    for material in ["dna", "rna"]:
        g = barcodes[(~barcodes.is_control) & barcodes.material_type.eq(material.upper())]
        balance[f"{material}_n_planned_noncontrol_barcodes"] = len(g)
        balance[f"{material}_median_reads"] = g.read_count.median() if len(g) else np.nan
        balance[f"{material}_apparent_dropout_count"] = int(g.apparent_dropout.sum())
    accuracy_audit = bundle_accuracy(record, row)
    if accuracy_audit["status"] == "outer_consensus_used":
        chosen_provenance.append({"outcome": ACCURACY, "value": row[ACCURACY], "selected": True,
                                  "source_file": row[ACCURACY+"__source_file"], "source_field": row[ACCURACY+"__source_field"],
                                  "discrepancy": False})
    for candidate in chosen_provenance:
        if candidate["outcome"] == ACCURACY:
            candidate["discrepancy"] = accuracy_audit["discrepancy"]
    pd.DataFrame(chosen_provenance).to_csv(out / f"{archive_id}_canonical_outcome_provenance.csv", index=False)
    metadata = {**record, "observation_id": obs["observation_id"], "physical_run_id": obs["physical_run_id"],
                "hostname": hostname, "chip_lane": lane, "analysis_scope": row["analysis_lane_scope"],
                "parse_warning_count": raw_warnings, "qpm_operations": len(qpm_rows),
                "qpm_waveforms": sum(r.get("qpm_available",False) for r in qpm_rows),
                "context_operations": len(context_rows), "barcode_rows": len(barcodes),
                "noncontrol_barcode_read_counts_known": int(barcodes.loc[~barcodes.is_control,"read_count"].notna().sum()),
                "explicit_accuracy_values": accuracy_audit["outer_values"], "raw_accuracy_audit": accuracy_audit,
                "combined_lane_warning": "Combined four-lane outcomes and barcode counts; lane-specific failure localization is not established." if "_" in lane else None}
    joblib.dump({"row":row,"inventory":inv,"manifest":manifest,"qpm":pd.DataFrame(qpm_rows),
                 "context":pd.DataFrame(context_rows),"barcodes":barcodes,"balance":balance,"metadata":metadata}, out / f"{archive_id}_parsed.joblib", compress=3)
    print(f"Parsed {hostname}: {len(barcodes)} barcodes; {metadata['qpm_waveforms']}/{len(qpm_rows)} QPM waves", flush=True)
    return archive_id


def manual_target_physical_runs(core, records):
    """Remove renamed exports too: raw IDs, exact archives or acquisition time."""
    excluded={r["row"]["physical_run_id"] for r in records}
    ids={r["row"]["archive_id"] for r in records}
    excluded.update(core.loc[core.archive_id.isin(ids),"physical_run_id"])
    if "archive_sha256" in core:
        hashes={r.get("manifest", {}).get("sha256") for r in records} - {None, ""}
        excluded.update(core.loc[core.archive_sha256.isin(hashes),"physical_run_id"])
    times=pd.to_datetime(core.run_start_time,utc=True,errors="coerce",format="mixed")
    for r in records:
        time=pd.to_datetime(r["row"].get("run_start_time"),utc=True,errors="coerce")
        if pd.notna(time):
            mask=core.instrument_id.eq(r["row"]["instrument_id"])&times.eq(time)
            excluded.update(core.loc[mask,"physical_run_id"])
    return excluded


def _stage_timing_history(baseline, project, donors, *, compact):
    """Seed the isolated timing cache, never treating a donor slice as a full target."""
    from qpm_command_elapsed import CACHE_NAME, MANIFEST_NAME
    if not compact:
        for name in (CACHE_NAME, MANIFEST_NAME):
            if (baseline / name).is_file():
                shutil.copy2(baseline / name, project / name)
        return

    # A compact bank can contain only *some* of a returning target's commands.
    # Removing just its manifest entry would duplicate keys on append; removing
    # just the table rows would cause the timing extractor to skip that target.
    from collections import Counter
    import pyarrow as pa
    import pyarrow.compute as pc

    source = baseline / CACHE_NAME
    metadata = json.loads((baseline / MANIFEST_NAME).read_bytes())
    if digest(source) != metadata["cache_sha256"]:
        raise ValueError("Unverified compact timing cache")
    if any((project / name).exists() or (project / name).is_symlink()
           for name in (CACHE_NAME, MANIFEST_NAME)):
        raise FileExistsError("Choose a fresh isolated timing directory")
    table = pq.read_table(source, use_threads=False)
    ids = table.column("archive_id")
    table = table.filter(pc.is_in(ids, value_set=pa.array(sorted(donors), type=ids.type)))
    history = [a for a in metadata["archives"] if a["archive_id"] in donors]
    if ({a["archive_id"] for a in history} != donors or len(history) != len(donors)
            or set(pc.unique(table.column("archive_id")).to_pylist()) != donors):
        raise ValueError("Incomplete compact timing history")
    target = project / CACHE_NAME
    pq.write_table(table, target, compression="zstd")
    metadata.update(archives=history, operations=len(table),
                    verified_operations=pc.sum(table.column("command_elapsed_verified")).as_py() or 0,
                    operation_status_counts=Counter(table.column("command_elapsed_status").to_pylist()),
                    compact_cache_sha256=metadata["cache_sha256"], cache_sha256=digest(target),
                    missing_archive_records=[])
    (project / MANIFEST_NAME).write_text(json.dumps(metadata, sort_keys=True))


def prepare_cases(baseline, out):
    from qpm_reference_bank import resolve_reference_bank, DEPLOYMENT, MANIFEST, VIEW_INPUTS
    baseline = resolve_reference_bank(baseline)
    combined = (baseline / "combined_bank_receipt.json").is_file()
    if combined:
        if resolve_reference_bank(DEPLOYMENT) != baseline or Path(out).resolve().is_relative_to(baseline):
            raise ValueError("Prepare a separate manual view only from the activated combined bank")
        seal = json.loads((baseline / MANIFEST).read_text())
        for filename, rec in seal["artifacts"].items():
            artifact = (baseline / filename).resolve()
            if not artifact.is_relative_to(baseline) or digest(artifact) != rec["sha256"]:
                raise ValueError("Combined bank changed before preparing a manual view")
    import qpm_waveform_reference as physical
    from outcome_reference import SOURCES, PANEL_COLUMNS, normalize
    from analyze_csa import stable_hash
    rows = json.loads((out / "input_bundles.json").read_text())["archives"]
    ids=[]
    for r in rows:
        aid=r["archive_sha256"][:20]
        if not (out / f"{aid}_parsed.joblib").exists():
            parse_target(r,baseline,out)
        ids.append(aid)
    meta_fields=["observation_id","physical_run_id","instrument_id","archive_id","chip_lane","run_start_time", "total_reads","mean_read_length_bp","raw_read_accuracy_pct",*SOURCES.values(),*PANEL_COLUMNS]
    if combined: meta_fields.append("archive_sha256")
    if "analysis_lane_scope" in pq.read_schema(baseline / "csa_ml_dataset.parquet").names:
        meta_fields.append("analysis_lane_scope")
    core=pd.read_parquet(baseline / "csa_ml_dataset.parquet",columns=meta_fields)
    if "analysis_lane_scope" not in core:
        core["analysis_lane_scope"]="single_lane"
    wave_fields=["observation_id","physical_run_id","instrument_id","archive_id","chip_lane","run_start_time",
                 "operation_id","operation_index","operation","pipette","programmed_volume_ul","event_time",
                 "workflow_stage","process_step","source_file","pressure_unit","liquid_class_index","loc",
                 "qpm_available","qpm_profile","container_geometry_index","deck_geometry_index"]
    waves=pd.read_parquet(baseline / "qpm_operation_waveforms.parquet",columns=wave_fields)
    context=pd.read_parquet(baseline / "qpm_physical_operation_context.parquet")
    context_meta=json.loads((baseline / "qpm_physical_operation_context_manifest.json").read_text())
    inv=pd.read_csv(baseline / "csa_inventory.csv",dtype={"archive_id":str})
    transfers=pd.read_csv(baseline / "csa_transfer_manifest.csv",dtype={"archive_id":str})
    bars=pd.read_csv(baseline / "qpm_failure_examples/dna_rna_barcode_counts.csv")
    balance=pd.read_csv(baseline / "qpm_failure_examples/dna_rna_balance_by_run.csv")
    parser_hash=physical.digest([physical.CONTEXT_PARSER_VERSION,str(physical.OP_RE.pattern),str(physical.SEND_RE.pattern),physical.TABLES,
                  inspect.getsource(physical.parse_command_context),inspect.getsource(physical.definition_maps),inspect.getsource(physical.extract_archive)])
    if context_meta["parser_sha256"] != parser_hash:
        raise ValueError("Baseline context cache does not match current parser; rebuild must be separately authorized")
    case_rows=[]
    case_records={aid:joblib.load(out / f"{aid}_parsed.joblib") for aid in ids}
    if any(r["metadata"].get("raw_accuracy_audit",{}).get("policy") != ACCURACY_POLICY for r in case_records.values()):
        raise ValueError("Cached outcomes predate the explicit accuracy check; use a fresh --out directory")
    manual_physical_runs=manual_target_physical_runs(core,list(case_records.values()))
    for aid in ids:
        r=case_records[aid]
        # Normalize the filename's exact lane token. A separator before Final
        # is not an additional lane. This only repairs local ingest metadata.
        lane=re.search(r"ChipLane(\d+(?:_\d+)*)",r["metadata"]["input_filename"],re.I).group(1)
        corrected_obs=stable_hash(f"{r['row']['physical_run_id']}|{lane}","obs_")
        if r["row"]["chip_lane"] != lane:
            previous_id=r["row"]["observation_id"]
            for name in ["row","metadata"]:
                r[name]["observation_id"]=corrected_obs
                r[name]["chip_lane"]=lane
            for name in ["qpm","barcodes"]:
                r[name]["observation_id"]=corrected_obs
                r[name]["chip_lane"]=lane
            r["inventory"]["chip_lane"]=lane
            r["balance"]["observation_id"]=corrected_obs
            r["row"]["analysis_lane_scope"]="combined_multilane" if "_" in lane else "single_lane"
            r["metadata"]["analysis_scope"]=r["row"]["analysis_lane_scope"]
            r["metadata"]["combined_lane_warning"]=("Combined four-lane outcomes and barcode counts; lane-specific failure localization is not established." if "_" in lane else None)
            r["metadata"]["ingestion_corrections"]=["Removed filename separator from lane token before any plugin diagnostic run."]
            for tail in ["vacuum_step_features.csv","measured_pressure_features.csv","canonical_outcome_provenance.csv"]:
                path=out / f"{aid}_{tail}"
                frame=pd.read_csv(path)
                if "observation_id" in frame:
                    frame["observation_id"]=corrected_obs
                frame.to_csv(path,index=False)
            joblib.dump(r,out / f"{aid}_parsed.joblib",compress=3)
        case=out / r["row"]["observation_id"]
        project=case / "project"
        project.mkdir(parents=True,exist_ok=True)
        (project / "qpm_failure_examples").mkdir(exist_ok=True)
        # Reuse the audited bank status; only this target needs an incremental
        # debug scan. Targets still never enter the shared reference archive bank.
        for name in ["qpm_trace_quality.parquet", "qpm_trace_quality_manifest.json"]:
            if (baseline / name).exists():
                shutil.copy2(baseline / name, project / name)
        for name in ["outcome_reference_policy.json","qpm_waveform_reference_policy.json","qpm_dropout_plugin_config.json"]:
            shutil.copy2(baseline/name,project/name)
        qualification_policy = baseline / "reference_qualification_policy.json"
        if qualification_policy.is_file():
            shutil.copy2(qualification_policy, project / qualification_policy.name)
        for name in ["known_low_performance_runs.csv", "known_low_performance_runs_manifest.json"]:
            if (baseline / name).is_file():
                shutil.copy2(baseline / name, project / name)
        volume_registry = baseline / "qpm_nominal_volume_model.json"
        if volume_registry.is_file():
            shutil.copy2(volume_registry, project / volume_registry.name)
        new_row=dict(r["row"])
        if combined: new_row["archive_sha256"] = r["manifest"]["sha256"]
        for column in [*SOURCES.values(),*PANEL_COLUMNS]:
            if isinstance(new_row.get(column),(bool,np.bool_)):
                # The established core parser serializes booleans as title-case
                # strings. Preserve that representation for exact peer matching.
                new_row[column]=str(bool(new_row[column]))
        # A newly supplied CSA can already occur in the expanded bank. Remove
        # ALL its physical-run lanes/reanalyses before appending the target;
        # manual targets must never become their own (or sibling) references.
        target_physical = manual_physical_runs
        case_core = core[~core.physical_run_id.isin(target_physical)].copy()
        case_waves = waves[~waves.physical_run_id.isin(target_physical)].copy()
        case_archive_ids = set(case_waves.archive_id)
        case_context = context[context.archive_id.isin(case_archive_ids)].copy()
        case_bars = bars[~bars.physical_run_id.isin(target_physical)].copy()
        case_balance = balance[~balance.observation_id.isin(set(core.loc[core.physical_run_id.isin(target_physical), "observation_id"]))].copy()
        combined_core=pd.concat([case_core,pd.DataFrame([new_row])],ignore_index=True)
        # The reference normalizer already maps booleans/numbers consistently;
        # apply it before Arrow sees mixed older-string/new-boolean contexts.
        for column in [*SOURCES.values(),*PANEL_COLUMNS]:
            combined_core[column]=combined_core[column].map(normalize)
        combined_core.to_parquet(project / "csa_ml_dataset.parquet",index=False)
        case_inventory=inv.loc[inv.archive_id.ne(aid)] if combined else inv
        case_transfers=transfers.loc[transfers.archive_id.ne(aid)] if combined else transfers
        pd.concat([case_inventory,pd.DataFrame([r["inventory"]])],ignore_index=True).to_csv(project / "csa_inventory.csv",index=False)
        merged_transfers=pd.concat([case_transfers,pd.DataFrame([r["manifest"]])],ignore_index=True)
        merged_transfers.to_csv(project / "csa_transfer_manifest.csv",index=False)
        pd.concat([case_bars,r["barcodes"]],ignore_index=True).to_csv(project / "qpm_failure_examples/dna_rna_barcode_counts.csv",index=False)
        pd.concat([case_balance,pd.DataFrame([r["balance"]])],ignore_index=True).to_csv(project / "qpm_failure_examples/dna_rna_balance_by_run.csv",index=False)
        pd.concat([case_waves,r["qpm"].reindex(columns=wave_fields)],ignore_index=True).to_parquet(project / "qpm_operation_waveforms.parquet",index=False)
        pd.concat([case_context,r["context"]],ignore_index=True).to_parquet(project / "qpm_physical_operation_context.parquet",index=False)
        ids_in_waves=case_archive_ids.union(r["qpm"].get("archive_id", []))
        selected=merged_transfers[merged_transfers.archive_id.isin(ids_in_waves)].drop_duplicates("archive_id")
        cache=json.loads(json.dumps(context_meta))
        # Bank signatures were checked at validation; the normal cache loader
        # rechecks all actual files (in parallel) when scoring starts.
        def signature(a):
            old=context_meta["input_signatures"].get(a.archive_id)
            if a.archive_id != aid and old and old[0]==a.sha256:
                return old
            info=Path(a.local_path).stat()
            return [a.sha256,info.st_size,info.st_mtime_ns]
        cache["input_signatures"]={a.archive_id:signature(a) for a in selected.itertuples()}
        cache["archives"]=[entry for entry in cache["archives"] if entry["archive_id"] in case_archive_ids and entry["archive_id"] != aid]
        if aid in ids_in_waves:
            cache["archives"].append({"archive_id":aid,"sha256":r["manifest"]["sha256"],"size_bytes":r["inventory"]["size_bytes"],
                                      "mtime_ns":Path(r["manifest"]["local_path"]).stat().st_mtime_ns,"status":"parsed","operations":len(r["context"])})
        cache["operations"]=len(case_context)+len(r["context"])
        (project / "qpm_physical_operation_context_manifest.json").write_text(json.dumps(cache,indent=2))
        # Work only on this isolated copy. Retain compatible bank timing and
        # add the new target's matched command/reply intervals from its CSA.
        from qpm_command_elapsed import ensure_target_command_elapsed_cache
        _stage_timing_history(baseline, project, case_archive_ids,
                              compact=combined and bool(seal.get("compact_source_sha256")))
        ensure_target_command_elapsed_cache(project, archive_ids={aid}, workers=2)
        cfg=json.loads((project / "qpm_dropout_plugin_config.json").read_text())
        if r["row"]["analysis_lane_scope"] == "combined_multilane":
            cfg.setdefault("outcome_reference_policy_overrides",{})["extra_match_columns"]=["analysis_lane_scope"]
        (case / "case_config.json").write_text(json.dumps(cfg,indent=2))
        r["metadata"].update(project=str(project),report_dir=str(case / "report"),config=str(case / "case_config.json"),
                             reference_bank_target_count=1, reference_bank_observations=len(case_core),
                             scope_guard="Each isolated view excludes all manually supplied physical runs, including renamed exports matched by instrument/acquisition time, and appends ONLY its own target.")
        (case / "input_audit.json").write_text(json.dumps(r["metadata"],indent=2))
        from qpm_reference_bank import reference_bank_info
        origin = reference_bank_info(baseline)
        origin.update(isolated_target_observation_id=r["row"]["observation_id"],
                      target_physical_run_removed_from_bank=True, other_manual_targets_excluded=True)
        if combined:
            origin.update(isolated_target_archive_sha256=r["manifest"]["sha256"],
                          view_input_sha256={n: digest(project / n) for n in VIEW_INPUTS})
        (project / "reference_bank_origin.json").write_text(json.dumps(origin,indent=2))
        case_rows.append(r["metadata"])
        print(f"Isolated project ready for {r['metadata']['observation_id']}",flush=True)
    (out / "cases.json").write_text(json.dumps(case_rows,indent=2))


def original_image_cache_valid(report, expected_manifest_sha=None):
    """A standalone case is not reusable if a linked original is missing or replaced."""
    try:
        report = Path(report).resolve()
        compact = json.loads((report / "qpm_compact_manifest.json").read_text())
        local = compact["original_plugin_images"]
        if "low" not in compact["branches"]:
            return local is None
        data = json.loads((report / "qpm_top10_plugin_metrics.json").read_text())
        expected = {r["feature"] for r in data["rows"] if r["status"] == "compared" and
                    r["flag"] in ("below range", "above range")}
        if not expected:
            return local is None
        if local != "qpm_original_plugin_images.json":
            return False
        if expected_manifest_sha is not None and digest(report / local) != expected_manifest_sha:
            return False
        gallery = json.loads((report / local).read_text())
        if gallery["observation_id"] != compact["observation_id"] or set(gallery["features"]) != expected:
            return False
        seen = set()
        for item in gallery["features"].values():
            for role in ("target","peer"):
                for image in (item.get(role) or {}).get("images", ()):
                    path = (report / image["href"]).resolve()
                    if (path.parent != report / "original_images" or path.stem != image["sha256"] or
                        not re.fullmatch(r"[0-9a-f]{64}",path.stem) or not path.is_file()):
                        return False
                    if path not in seen:
                        if digest(path) != image["sha256"]:
                            return False
                        seen.add(path)
        return True
    except (OSError,ValueError,KeyError,TypeError):
        return False


def sequencing_flow_cache_valid(report, compact, row):
    """Require the live diagnostic, its exact source and the matching trace reference."""
    from qpm_compact_fleet_report import TRACE_SEVERITIES, flow_trace_dependencies
    from qpm_sequencing_flow import VERSION as FLOW_VERSION
    try:
        flow = compact["sequencing_flow"]
        if flow["severity"] in TRACE_SEVERITIES:
            if not isinstance(flow.get("trace"), dict):
                return False
            if any(flow[key] != expected for key, expected in flow_trace_dependencies().items()):
                return False
        elif any(key in flow for key in ("trace", "trace_reference_sha256", "trace_module_sha256")):
            return False
        return (flow["version"] == FLOW_VERSION
                and flow["source_sha256"] == row["archive_sha256"]
                and flow["status"] != "unverified_archive"
                and compact["observation_id"] == row["observation_id"]
                and compact == json.loads((report / "qpm_compact_manifest.json").read_text(encoding="utf8"))
                and compact["report_sha256"] == digest(report / "qpm_dropout_report.html"))
    except (OSError, ValueError, KeyError, TypeError):
        return False


def report_cache_matches(log, row, config, report):
    """A cached pre-update report must not hide newly required comparators."""
    from qpm_dropout_plugin import VERSION as PLUGIN_VERSION, COMBINED_VERSION
    if config.get("combined_fleet_release"):
        from qpm_reference_bank import combined_source, reference_bank_info
        source, _ = combined_source(Path(row["project"]), row["observation_id"], verify_view_files=True)
        if log.get("reference_bank", {}).get("manifest_sha256") != reference_bank_info(source)["manifest_sha256"]:
            return False
        PLUGIN_VERSION = COMBINED_VERSION
    comparison = log.get("baseline_comparison", {})
    if (log.get("plugin_version") != PLUGIN_VERSION
            or log.get("archive_sha256") != row["archive_sha256"]
            or log.get("config") != config
            or not comparison.get("always_evaluated_independently")
            or {x.get("baseline_id") for x in comparison.get("summary", [])}
               != {"within_run", "same_instrument", "cross_instrument"}):
        return False
    compact = log.get("compact_report")
    if not sequencing_flow_cache_valid(report, compact, row):
        return False
    from qpm_extra_diagnostics import cache_valid as signals_cache_valid
    if not signals_cache_valid(compact, row):
        return False
    from qpm_mechanisms import cache_valid as diagnosis_cache_valid
    if not diagnosis_cache_valid(compact, row):
        return False
    detail = report / "qpm_csa_details.html"
    if (compact.get("csa_details") != detail.name or not detail.is_file()
            or compact.get("csa_details_sha256") != digest(detail)):
        return False
    # The flow report extension is versioned independently of the sealed score release.
    hashes = {**log.get("code_sha256", {}),
              **compact["sequencing_flow"].get("trace_module_sha256", {}),
              "qpm_sequencing_flow.py": compact["sequencing_flow"].get("module_sha256")}
    if not {"qpm_baseline_comparison.py", "qpm_trace_quality.py", "qpm_reference_qualification.py", "qpm_run_metadata.py",
            "csa_low_performance_diagnostics.py", "qpm_same_run_curves.py", "qpm_command_elapsed.py",
            "qpm_elapsed_comparison.py", "qpm_compact_graphics.py", "qpm_compact_fleet_evidence.py",
            "qpm_compact_fleet_report.py", "qpm_compact_fleet_layout.html",
            "qpm_v30_metrics.py", "qpm_metric_peer_detail.py", "qpm_native_image_bank.py",
            "qpm_native_plugin_images.py", "qpm_native_image_html.py"} <= set(hashes):
        return False
    code_root = Path(__file__).resolve().parent
    if any(not (code_root / name).is_file() or digest(code_root / name) != value
           for name, value in hashes.items()):
        return False
    # A helper may be imported lazily. Conservatively replay a report if any
    # protected source changed during its run, even when its final file hash
    # happens to match the currently installed source.
    try:
        generated = pd.Timestamp(log["generated_utc"])
        started = generated.timestamp() - float(log["runtime_seconds"])
        if any((code_root / name).stat().st_mtime > started for name in hashes):
            return False
    except (ValueError, KeyError, TypeError):
        return False
    for filename in ["qpm_baseline_comparison_summary.csv", "qpm_baseline_comparison_manifest.json",
                     "qpm_baseline_comparison.png", "qpm_baseline_comparison.pdf", "qpm_baseline_comparison.svg",
                     "qpm_dropout_report.html", "qpm_compact_manifest.json", "qpm_compact_evidence.svg",
                     "qpm_compact_evidence_statistics.csv", "qpm_excluded_traces.csv",
                     "qpm_trace_quality_manifest.json", "qpm_displayed_evidence.csv", "run_metadata.json",
                     "qpm_command_elapsed_target.csv", "qpm_command_elapsed_audit.json",
                     "csa_low_performance_manifest.json", "diagnostic_workflow.json",
                     "qpm_same_run_curve_manifest.json", "qpm_same_run_curves.html",
                     "qpm_same_run_curve_fragment.html", "qpm_same_run_curves.csv", "qpm_same_run_curve_coverage.csv"]:
        if not (report / filename).is_file():
            return False
    if (log.get("compact_report", {}).get("original_plugin_images") and
        not log.get("original_plugin_images_manifest_sha256")):
        return False
    if not original_image_cache_valid(report, log.get("original_plugin_images_manifest_sha256")):
        return False
    from csa_low_performance_diagnostics import cache_artifacts_valid
    if not cache_artifacts_valid(report / "csa_low_performance_manifest.json"):
        return False
    from qpm_same_run_curves import cache_artifacts_valid as same_run_cache_valid
    if not same_run_cache_valid(report / "qpm_same_run_curve_manifest.json"):
        return False
    if not all((report / name).is_file() for name in ["reference_qualification_manifest.json", "historical_reference_qualification.csv"]):
        return False
    inputs = log.get("outcome_reference", {}).get("input_and_code_sha256", {})
    project = Path(row["project"])
    from qpm_command_elapsed import CACHE_NAME as ELAPSED_CACHE, MANIFEST_NAME as ELAPSED_MANIFEST
    recorded_elapsed = log.get("relative_command_elapsed", {}).get("source", {})
    elapsed_cache, elapsed_manifest = project / ELAPSED_CACHE, project / ELAPSED_MANIFEST
    if elapsed_cache.is_file():
        if recorded_elapsed.get("cache_sha256") != digest(elapsed_cache):
            return False
    elif recorded_elapsed.get("cache_sha256"):
        return False
    if elapsed_manifest.is_file():
        current_elapsed = json.loads(elapsed_manifest.read_text())
        if recorded_elapsed.get("parser_code_sha256") != current_elapsed.get("parser_code_sha256"):
            return False
    from qpm_grouping_runtime import load_runtime_qualification
    _, qualification = load_runtime_qualification(project, config)
    if log.get("reference_qualification", {}).get("policy_sha256") != qualification["policy_sha256"]:
        return False
    current_gate = qualification.get("recorded_low_performance_gate", {})
    recorded_gate = log.get("reference_qualification", {}).get("recorded_low_performance_gate", {})
    if any(current_gate.get(key) != recorded_gate.get(key)
           for key in ["applied", "csv_sha256", "manifest_sha256"]):
        return False
    volume_registry = project / "qpm_nominal_volume_model.json"
    recorded_registry = log.get("volume_proxy", {}).get("registry_sha256")
    if volume_registry.is_file() and recorded_registry != digest(volume_registry):
        return False
    if recorded_registry and not volume_registry.is_file():
        return False
    for filename, path in [("csa_ml_dataset.parquet", project / "csa_ml_dataset.parquet"),
                           ("dna_rna_balance_by_run.csv", project / "qpm_failure_examples/dna_rna_balance_by_run.csv"),
                           ("dna_rna_barcode_counts.csv", project / "qpm_failure_examples/dna_rna_barcode_counts.csv")]:
        if inputs.get(filename) != digest(path):
            return False
    return True


def manual_report_policy(row, config, override=None):
    """Never overwrite a verified-only manual report with an assumption analysis."""
    from qpm_background_calibration import check_pooled_sensor_policy
    policy = check_pooled_sensor_policy(override if override is not None else config.get('pooled_sensor_comparability_policy','verified_only'))
    report = Path(row['report_dir'])
    if policy == 'assume_comparable':
        report = report.with_name(report.name + '_assumed_comparable')
    return report, {**config, 'pooled_sensor_comparability_policy': policy}


def run_reports(out, pooled_sensor_comparability_policy=None):
    from qpm_dropout_plugin import run_plugin,load_config
    rows=json.loads((out / "cases.json").read_text())
    logs=[]
    for row in rows:
        if row.get("raw_accuracy_audit",{}).get("policy") != ACCURACY_POLICY:
            raise ValueError("Prepared case predates the explicit accuracy check; use a fresh --out directory")
        report,config=manual_report_policy(row,load_config(Path(row["config"])),pooled_sensor_comparability_policy)
        log=None
        if (report / "plugin_run_log.json").exists():
            candidate=json.loads((report / "plugin_run_log.json").read_text())
            if report_cache_matches(candidate,row,config,report):
                log=candidate
            else:
                print(f"Refreshing stale plugin report for {row['hostname']}",flush=True)
        if log is None:
            print(f"Running SeqClue for {row['hostname']} / {row['observation_id']}",flush=True)
            log=run_plugin(Path(row["project"]),row["observation_id"],report,config)
        logs.append({"observation_id":row["observation_id"],"report":log["outputs"]["report"],"branch":log["report_branch"],"warnings":log["warnings"],"pooled_sensor_comparability_policy":config['pooled_sensor_comparability_policy']})
        print(f"Report complete: {log['report_branch']}",flush=True)
    conditional = pooled_sensor_comparability_policy == 'assume_comparable' or any(r['pooled_sensor_comparability_policy']=='assume_comparable' for r in logs)
    (out / ('replay_report_index_assumed_comparable.json' if conditional else 'replay_report_index.json')).write_text(json.dumps(logs,indent=2))


def main():
    from qpm_compact_fleet_report import PLUGIN_NAME, PLUGIN_AUTHOR
    p=argparse.ArgumentParser(description=f"{PLUGIN_NAME} for Genexus: inspect CSA archives and generate local diagnostic reports.",
                              epilog=f"Author: {PLUGIN_AUTHOR}")
    p.add_argument("--input-dir",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--stage",choices=["inspect","prepare","reports","all"],default="inspect")
    p.add_argument("--baseline",type=Path,default=Path(__file__).resolve().parent)
    p.add_argument('--pooled-sensor-comparability-policy', choices=('verified_only','assume_comparable'),
                   help='For reports only: explicitly assume comparability of raw sensor amplitudes across instruments; does not verify instrument calibration.')
    args=p.parse_args()
    if not (args.out / "input_bundles.json").exists():
        unpack_inputs(args.input_dir,args.out)
    if args.stage == "inspect":
        inspect_inputs(json.loads((args.out / "input_bundles.json").read_text())["archives"])
    if args.stage in {"prepare","all"}:
        prepare_cases(args.baseline,args.out)
    if args.stage in {"reports","all"}:
        run_reports(args.out,args.pooled_sensor_comparability_policy)


if __name__ == "__main__":
    main()
