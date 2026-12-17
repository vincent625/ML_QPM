"""Top ten plugin-only held-out total-read predictors versus earlier good physical runs.

Designed for both the published fleet and a previously unseen CSA. No model fitting, target-
dependent feature selection, imputed 'normal' values, or sibling-lane replicates in the boxes.
"""
from __future__ import annotations
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
from html import escape
from pathlib import Path
import hashlib
import io
import json
import re
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from outcome_reference import SOURCES, PANEL_COLUMNS, normalize, panel_signature
from qpm_metric_peer_detail import PEER_STYLE, peer_detail_html, peer_key, valid_peer_detail
from qpm_native_image_html import STYLE as ORIGINAL_IMAGE_STYLE, gallery_markup

ROOT = Path(__file__).resolve().parent
DEFAULT_BANK = ROOT.parent / "reference_banks/20261117_command_elapsed"
DEFAULT_STUDY = ROOT / "expanded_csa_outcomes_20261027_gx8_v2"
DEFAULT_INVENTORY = ROOT / "update_results_20261027_gx8_v2/plugin_inventory/primary_archive_plugin_inventory.csv"
DEFAULT_RAWTRACE_GUARD=ROOT/"qpm_v30_original_rawtrace_guard.csv"
FLEET = ROOT / "qpm_background_cohort_20261118/background_qpm_all_runs.csv"
FAMILIES = {"rawtrace": "RawTrace", "chip_diagnostics": "ChipDiagnostics", "autocal": "AutoCal",
            "bubbleplots": "BubblePlots"}
ALLOW = {"rawtrace","chip_diagnostics","autocal","bubbleplots","flowrate","nucstep_rendered","signal_histograms"}
MATCH = [*SOURCES, "panel_signature", "dna_barcode_count", "rna_barcode_count", "analysis_lane_scope", "evaluated_lane_count"]
SIGNATURE = ("image.aspect_ratio.mean", "image.aspect_ratio.std", "image.aspect_ratio.max",
             "image.frame_count.mean", "image.frame_count.std", "image.frame_count.max")
IMAGE_EXT = {".png", ".jpg", ".jpeg", ".gif", ".bmp", ".tif", ".tiff"}
LABELS = {
    "image.pixel_median.std": ("Image-median spread", "normalized image luminance"),
    "structured.results_offset_pixel_in_range.mean": ("In-range pixel-count proxy", "native pixel-count aggregate"),
    "structured.results_edge_metrics_pixels_n.std": ("Edge-region pixel-count spread", "native pixel count"),
    "image.pixel_q90.std": ("Image 90th-percentile spread", "normalized image luminance"),
    "image.entropy.std": ("Image-entropy spread", "bits"),
    "image.gradient_x.mean": ("Mean horizontal image gradient", "normalized luminance / resized pixel"),
    "image.gradient_y.mean": ("Mean vertical image gradient", "normalized luminance / resized pixel"),
    "structured.results_edge_metrics_pixels_center": ("Center-region pixel count", "native pixel count"),
    "image.pixel_q10.max": ("Maximum image 10th percentile", "normalized image luminance")}
GEO = {"structured.results_offset_pixel_in_range.mean","structured.results_edge_metrics_pixels_n.std",
       "structured.results_edge_metrics_pixels_center"}
PIN = "plugin.chip_diagnostics.structured.results_offset_perc_pinned"
POLICY = {"reference":"Strictly earlier, comparison-compatible physical runs; no flagged or unknown prior scopes. Sibling scopes count once (median).",
          "baseline_rule":"Prefer same instrument and lane, then same instrument, then other instruments. At least 8 measured physical runs; other-instrument tier requires ≥2 instruments.",
          "matching":MATCH, "minimum_runs":8,
          "importance":"Increase in held-out total-read MAE after permuting one feature; five physical-run-grouped Elastic Net folds. Not a per-run causal contribution.",
          "uncertainty":"The peer 5th–95th range is descriptive, not a test or a failure probability. Ten correlated comparisons are not independent evidence.",
          "image_guard":"Image count and extension composition plus image aspect-ratio/frame-count summaries must match, not just plugin presence. Actual image layout is not guaranteed identical.",
          "interpretation":"Nuc/Salt and Chip are investigation labels, not established physical failures. Counts/geometry alone cannot distinguish a damaged chip from a changed mask; RawTrace images do not assay salt or nucleotide concentration.",
          "rawtrace_originals":"Only SHA-bound, positively verified original RawTrace image sources are comparable on either side. Mixed/resequencing, unmatched composition, or unverified sources abstain. Direct source checks verify member names against model image composition; they do not chemically validate a trace.",
          "version":"top10-plugin-good-prior-v30-original-source-guard"}

def finite(x):
    if isinstance(x,(bool,np.bool_)): return None
    try: v=float(x)
    except (TypeError,ValueError): return None
    return v if np.isfinite(v) else None

def truth(x): return str(x).strip().lower() in {"true","1"}

def digest(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""): h.update(b)
    return h.hexdigest()

def _rows(path, cols):
    p=pq.ParquetFile(path)
    return p.read(columns=[c for c in dict.fromkeys(cols) if c in set(p.schema_arrow.names)]).to_pandas()

def rankings(study):
    study=Path(study)
    perf=pd.read_csv(study/"model_performance.csv")
    v=perf[perf.model.eq("elastic_net") & perf.outcome.eq("total_reads")]
    schemes={"grouped","leave_one_instrument_out","chronological"}
    if not schemes.issubset(set(v.validation_scheme)) or not (v[v.validation_scheme.isin(schemes)].mae < v[v.validation_scheme.isin(schemes)].baseline_mae).all():
        raise ValueError("Total-read model does not beat the baseline in each prespecified validation design.")
    f=pd.read_csv(study/"feature_rankings.csv")
    f=f.loc[f.outcome.eq("total_reads") & f.model.eq("elastic_net") & f.validation_scheme.eq("grouped")].copy()
    f=f.loc[f.tier.eq("C") & f.component.isin({"plugin:"+a for a in ALLOW})]
    if f.feature_name.duplicated().any() or not np.isfinite(f.heldout_mae_increase).all():
        raise ValueError("Invalid frozen ranking")
    result=[]
    for r in f.sort_values(["heldout_mae_increase","feature_name"],ascending=[False,True]).head(10).itertuples():
        name=r.feature_name; family=r.component.split(":",1)[1]
        if not name.startswith(f"plugin.{family}."): raise ValueError("Component/name mismatch")
        suffix=name.split(".",2)[-1]; label,unit=LABELS.get(suffix,(suffix,"native model feature units"))
        result.append(dict(rank=len(result)+1,feature=name,family=family,plugin=FAMILIES.get(family,family),label=label,unit=unit,
                           importance_reads=float(r.heldout_mae_increase),direction=str(r.direction),
                           model_support=str(r.support_status),geometry_proxy=suffix in GEO,
                           source=("Rendered plugin images" if ".image." in name else "Plugin results.json (normalized field)"),
                           source_field=suffix))
    return result

def _metadata(project, bank=False):
    project=Path(project)
    ids=["observation_id","archive_id","archive_sha256","physical_run_id","instrument_id","run_start_time","chip_lane","analysis_lane_scope"]
    d=_rows(project/"csa_ml_dataset.parquet",[*ids,*SOURCES.values(),*PANEL_COLUMNS])
    for field,source in SOURCES.items(): d[field]=d[source].map(normalize) if source in d else None
    d["panel_signature"]=d.apply(panel_signature,axis=1)
    balance=project/"qpm_failure_examples/dna_rna_balance_by_run.csv"
    if balance.is_file():
        names=["dna_n_planned_noncontrol_barcodes","rna_n_planned_noncontrol_barcodes"]
        b=pd.read_csv(balance,usecols=["observation_id",*names])
        d=d.merge(b,on="observation_id",how="left",validate="1:1")
        for col,other in [names,names[::-1]]:
            d[col[:3]+"_barcode_count"]=d[col].mask(d[col].isna() & d[other].notna(),0)
    qname=project/("waveform_reference_qualification.csv" if bank else "csa_reference_qualification.csv")
    if qname.is_file():
        q=pd.read_csv(qname)
        keys=["observation_id","physical_run_id","archive_id"]
        cols=[*keys,"evaluated_lane_count","reference_eligible","barcode_screen_status","total_read_criterion_status",
              "recorded_low_performance_run","dropout_barcode_count","partial_imbalance_barcode_count","overrepresented_barcode_count","unresolved_barcode_count"]
        d=d.merge(q[[c for c in cols if c in q]],on=keys,how="left",validate="1:1")
        if bank:
            d["good"]=d.reference_eligible.map(truth) & d.barcode_screen_status.eq("passed") & d.total_read_criterion_status.eq("passed")
            for field in ["dropout_barcode_count","partial_imbalance_barcode_count","overrepresented_barcode_count","unresolved_barcode_count"]:
                d["good"] &= pd.to_numeric(d[field],errors="coerce").eq(0)
            d["good"] &= d.recorded_low_performance_run.eq(False)
            d["good"]=d.groupby("physical_run_id",dropna=False)["good"].transform("all")
    elif bank: raise FileNotFoundError(f"Missing certified good-run ledger: {qname}")
    if "archive_sha256" not in d:
        manifest=project/"csa_transfer_manifest.csv"
        if manifest.is_file():
            hashes=pd.read_csv(manifest,usecols=["archive_id","sha256"]).drop_duplicates()
            hashes=hashes[~hashes.archive_id.duplicated(False)].rename(columns={"sha256":"archive_sha256"})
            d=d.merge(hashes,on="archive_id",how="left",validate="m:1")
    for c in MATCH: d[c]=d[c].map(normalize) if c in d else None
    d["ts"]=pd.to_datetime(d.run_start_time,utc=True,errors="coerce")
    return d

def _image_inventory(path,families):
    inv=pd.read_csv(path,usecols=["archive_id","plugin_family","extension","file_count"])
    inv=inv[inv.plugin_family.isin(families) & inv.extension.str.lower().isin(IMAGE_EXT)].drop_duplicates()
    if inv.duplicated(["archive_id","plugin_family","extension"]).any(): raise ValueError("Conflicting archive image counts")
    sig=defaultdict(dict)
    for (a,f),g in inv.groupby(["archive_id","plugin_family"],sort=False):
        counts=sorted((str(s).lower(),int(n)) for s,n in zip(g.extension,g.file_count) if finite(n) is not None and 0<float(n)<=256 and int(n)==float(n))
        if len(counts)==len(g) and 2<=sum(n for _,n in counts)<=256:
            sig[a][f]=tuple(counts)
    return sig

def image_signature(row,family,inventory):
    inv=inventory.get(str(row.get("archive_id")),{}).get(family)
    nums=[finite(row.get("plugin."+family+"."+f)) for f in SIGNATURE]
    if inv is None or any(n is None for n in nums): return None
    return (inv,*nums)

def _signature_matches(a,b):
    return a is not None and b is not None and a[0]==b[0] and np.allclose(a[1:],b[1:],rtol=1e-6,atol=1e-8)

def _combined_measurements(bank, ranks, study):
    """Independent of the frozen fit: verified source measurements for added archives."""
    meta=bank/"metric_peer_registry.json"
    if not meta.is_file(): return {},{}
    info=json.loads(meta.read_text())
    path=bank/"metric_peer_records.jsonl"
    if (info.get("schema")!="qpm-fleet-source-metrics-v1" or info.get("bank_id")!=bank.name
            or digest(path)!=info.get("records_sha256")
            or digest(study/"feature_rankings.csv")!=info.get("rankings_sha256")):
        raise ValueError("Combined plugin metric registry identity mismatch")
    allowed={r["feature"] for r in ranks}|{PIN}
    families={r["family"] for r in ranks}
    data={}
    with path.open() as fh:
        for line in fh:
            rec=json.loads(line); sha=rec["archive_sha256"]
            if sha in data or not re.fullmatch("[0-9a-f]{64}",sha):
                raise ValueError("Invalid or duplicate metric source digest")
            if not set(rec["values"]).issubset(allowed) or any(finite(v) is None for v in rec["values"].values()):
                raise ValueError("Unrecognized or nonfinite plugin metric")
            if rec["state"]!="decoded" and (rec["values"] or rec["signatures"] or rec["raw_guard"]=="verified_original"):
                raise ValueError("Unverified archive cannot supply plugin metrics")
            sig={}
            for fam, s in rec["signatures"].items():
                if fam not in families or len(s)!=1+len(SIGNATURE): raise ValueError("Invalid plugin family signature")
                counts=tuple((str(e),int(n)) for e,n in s[0])
                if (not counts or any(e not in IMAGE_EXT or n<1 for e,n in counts)
                        or not 2<=sum(n for _,n in counts)<=256 or any(finite(v) is None for v in s[1:])):
                    raise ValueError("Invalid image signature")
                sig[fam]=(counts,*s[1:])
            if rec["raw_guard"]=="verified_original" and ("rawtrace" not in sig or rec["raw_proof"].get("proof_sha256")!=sha):
                raise ValueError("Unverified original RawTrace")
            if rec["raw_guard"]!="verified_original": sig.pop("rawtrace",None)
            data[sha]={**{k:rec["values"].get(k) for k in allowed},"_sig":sig,
                       "_raw_guard":rec["raw_guard"],"_raw_proof":rec["raw_proof"],
                       "metric_source":("hash-matched direct CSA measurements; frozen descriptor recipe" if rec["state"]=="decoded"
                                        else "Source archive failed content validation; all plugin values withheld")}
    if info.get("records")!=len(data): raise ValueError("Combined metric registry row count mismatch")
    return data,{str(meta):digest(meta),str(path):info["records_sha256"]}

@dataclass
class MetricContext:
    rows:dict
    groups:dict
    ranks:list
    image_inventory:dict
    policy:dict

def combined_metric_context(project, observation_id):
    from dataclasses import replace
    from qpm_reference_bank import combined_source
    source, allowed = combined_source(project, observation_id)
    ctx = load_metric_context(bank=source)
    if allowed is None: return ctx
    # The target is measured in its isolated view. Other manually supplied
    # physical runs (including renamed exports) are not metric or image peers.
    return replace(ctx, groups={key:[r for r in rows if r["observation_id"] in allowed]
                                for key, rows in ctx.groups.items()})
def load_project_metric_context(project, config=None):
    """Bind compact-report peer data to the target's recorded baseline."""
    project = Path(project).resolve()
    origin_path = project / "reference_bank_origin.json"
    if origin_path.is_file():
        origin = json.loads(origin_path.read_text())
        bank_name = origin.get("path")
        expected = origin.get("manifest_sha256")
        if not bank_name or not expected or origin.get("status") != "passed":
            raise ValueError("Target project has no verified reference-bank origin")
        bank = Path(bank_name).resolve(strict=True)
        manifest = bank / "reference_bank_manifest.json"
        if not manifest.is_file() or digest(manifest) != expected:
            raise ValueError("Target reference-bank manifest does not match its origin")
        if json.loads(manifest.read_text()).get("validation_status") != "passed":
            raise ValueError("Target reference bank is not validated")
    elif (project / "reference_bank_manifest.json").is_file():
        bank = project
        if json.loads((bank / "reference_bank_manifest.json").read_text()).get("validation_status") != "passed":
            raise ValueError("Target reference bank is not validated")
    else:
        raise ValueError("Target project has no verified reference-bank origin")
    config = config or {}
    return load_metric_context(bank=bank,
        study=config.get("csa_diagnostic_model_study"),
        inventory=config.get("csa_diagnostic_plugin_inventory"),
        rawtrace_guard=config.get("csa_diagnostic_rawtrace_guard"))


@lru_cache(maxsize=3)
def load_metric_context(bank=None,study=None,inventory=None,rawtrace_guard=None):
    bank=Path(bank or DEFAULT_BANK); study=Path(study or DEFAULT_STUDY); inventory=Path(inventory or DEFAULT_INVENTORY)
    rawtrace_guard=Path(rawtrace_guard or DEFAULT_RAWTRACE_GUARD)
    ranks=rankings(study); fam={r["family"] for r in ranks if ".image." in r["feature"]}
    all_features=[r["feature"] for r in ranks]+[f"plugin.{family}.{s}" for family in fam for s in SIGNATURE]+[PIN]
    x=_rows(study/"training_dataset.parquet",["observation_id","archive_id",*all_features])
    d=_metadata(bank,True)
    # Identity must match both the archive ID and the source digest at training extraction.
    extraction=json.loads((study/"extraction_log.json").read_text())["archive_hashes"]
    x["_training_sha"]=x.archive_id.map(extraction)
    d=d.merge(x,on=["observation_id","archive_id"],how="left",validate="1:1")
    verified=d["_training_sha"].notna() & d.archive_sha256.eq(d["_training_sha"])
    d.loc[~verified,[c for c in all_features if c in d]]=np.nan
    d["metric_source"]=np.where(verified,"hash-matched archived feature matrix","unresolved archive identity")
    # Later physical scopes veto earlier siblings; veto only, never certify an unqualified bank row.
    default_bank=bank.resolve()==DEFAULT_BANK.resolve()
    if default_bank and FLEET.is_file():
        fleet=pd.read_csv(FLEET,usecols=["physical_run_id","physical_run_nonlow_status","low_yield_candidate_count","overrepresented_candidate_count"])
        ok=fleet.physical_run_nonlow_status.eq("passed_all_retained_scopes") & fleet.low_yield_candidate_count.eq(0) & fleet.overrepresented_candidate_count.eq(0)
        d["good"] &= d.physical_run_id.isin(fleet.loc[ok.groupby(fleet.physical_run_id).transform("all"),"physical_run_id"])
    im=_image_inventory(inventory,fam) if inventory.is_file() else {}
    guards={}
    if rawtrace_guard.is_file():
        gd=pd.read_csv(rawtrace_guard,dtype={"archive_sha256":str,"proof_sha256":str}).fillna("")
        if gd.duplicated(["observation_id","archive_sha256"]).any(): raise ValueError("Duplicate original-source guard row")
        guards={(r["observation_id"],r["archive_sha256"]):r for r in gd.to_dict("records")}
    d["latest_sibling"]=d.groupby("physical_run_id").ts.transform("max")
    d["good"] &= d.ts.notna().groupby(d.physical_run_id).transform("all")
    additional,registry_hashes=_combined_measurements(bank,ranks,study)
    if registry_hashes:
        roster=bank/"known_low_performance_runs.csv"
        veto=pd.read_csv(roster,usecols=["physical_run_id","exclude_from_waveform_reference"])
        if veto.physical_run_id.isna().any() or veto.physical_run_id.duplicated().any():
            raise ValueError("Invalid certified physical-run exclusion ledger")
        allow=veto.exclude_from_waveform_reference.astype(str).str.lower().isin({"false","0"})
        d["good"] &= d.physical_run_id.isin(veto.loc[allow,"physical_run_id"])
        registry_hashes[str(roster)]=digest(roster)
    rows={}; groups=defaultdict(list)
    for row in d.to_dict("records"):
        row["_sig"]={f:image_signature(row,f,im) for f in fam}
        guard=guards.get((row["observation_id"],row.get("archive_sha256")),{})
        status=guard.get("status","unverified original RawTrace source")
        if status in {"unresolved_source_CalledProcessError","unresolved_source_BadZipFile","archive_digest_mismatch"}:
            # A matching stored digest can describe an already damaged compressed stream.
            for f in all_features: row[f]=None
            row["_sig"]={};row["metric_source"]="Source archive failed content validation; all plugin values withheld"
        counts=im.get(str(row["archive_id"]),{}).get("rawtrace",())
        if status=="verified_original" and (not re.fullmatch(r"[0-9a-f]{64}",str(guard.get("proof_sha256",""))) or
                finite(guard.get("original_images"))!=sum(n for _,n in counts) or finite(guard.get("reseq_images"))!=0):
            status="unresolved original source/image-count reconciliation"
        row["_raw_guard"]=status
        row["_raw_proof"]={k:guard.get(k) for k in ("source","proof_sha256","original_images","reseq_images")}
        if status!="verified_original":row["_sig"]["rawtrace"]=None
        if row.get("archive_sha256") in additional: row.update(additional[row["archive_sha256"]])
        rows[row["observation_id"]]=row
        if row["good"] and all(normalize(row.get(k)) is not None for k in MATCH):
            groups[tuple(row[k] for k in MATCH)].append(row)
    paths=[study/"feature_rankings.csv",study/"training_dataset.parquet",study/"model_performance.csv",
           study/"extraction_log.json",bank/"csa_ml_dataset.parquet",bank/"waveform_reference_qualification.csv",
           bank/"qpm_failure_examples/dna_rna_balance_by_run.csv",inventory,rawtrace_guard]
    if default_bank and FLEET.is_file(): paths.append(FLEET)
    return MetricContext(rows,dict(groups),ranks,im,{**POLICY,"good_physical_runs_before_metadata_filter":int(d.loc[d.good,"physical_run_id"].nunique()),
        "source_sha256":{**{str(p):digest(p) for p in paths if p.is_file()},**registry_hashes}})

def _new_target(project,oid,ctx,config):
    """For a new CSA use the fitted study's descriptor recipe, not a surrogate measurement."""
    project=Path(project)
    d=_metadata(project)
    m=d[d.observation_id.eq(oid)]
    if len(m)!=1: raise ValueError("Target does not resolve uniquely in CSA project")
    r=m.iloc[0].to_dict(); arc=str(r["archive_id"])
    if not normalize(r.get("evaluated_lane_count")):
        from qpm_reference_qualification import load_reference_qualification
        ledger,_=load_reference_qualification(project)
        q=ledger[ledger.observation_id.eq(oid)&ledger.archive_id.eq(arc)]
        if len(q)==1: r["evaluated_lane_count"]=normalize(q.iloc[0].evaluated_lane_count)
    # When an existing frozen ID is presented, still check the physical and archive identities.
    bank_row=ctx.rows.get(oid)
    if (bank_row and bank_row["physical_run_id"]==r["physical_run_id"] and bank_row["archive_id"]==r["archive_id"]
            and normalize(r.get("archive_sha256")) and r["archive_sha256"]==bank_row["archive_sha256"] and bank_row["metric_source"].startswith("hash-matched")
            and bank_row.get("_raw_guard") not in {"unverified original RawTrace source","unresolved_unverified_original_source"}):
        return bank_row
    manifest=pd.read_csv(project/"csa_transfer_manifest.csv",usecols=["archive_id","local_path","sha256"])
    paths=manifest[manifest.archive_id.eq(arc)].drop_duplicates()
    paths=paths[paths.sha256.eq(r.get("archive_sha256"))]
    if len(paths)!=1: raise ValueError("Unique source archive with matching SHA-256 not found")
    path=Path(paths.iloc[0].local_path); path=path if path.is_absolute() else project/path
    if not path.is_file() or digest(path)!=paths.iloc[0].sha256: raise ValueError("Source CSA not found or SHA-256 mismatch")
    return decode_source_metrics(path,r,{i["family"] for i in ctx.ranks})

def decode_source_metrics(path,r,families):
    """Decode the frozen recipe from a caller-verified CSA, without extracting files."""
    from csa_low_performance_diagnostics import _safe_member,_members,MAX_IMAGES,MAX_IMAGE_PIXELS,MAX_READ_BYTES
    from train_expanded_csa_outcomes import FINAL_REPORT,MAX_MEMBER
    import train_multimodal_csa as mm
    from PIL import Image
    from collections import Counter
    r=dict(r); arc=str(r["archive_id"])
    image_counts=defaultdict(Counter); values=defaultdict(list)
    invalid=set(); total=0; raw_names=[]; reseq_seen=False; ambiguous_raw=False
    for raw,size,fh in _members(path):
        name=_safe_member(raw)
        if not name or name.lower().startswith("csa/"): continue
        family=mm.plugin_family(name); ext=Path(name.lower()).suffix
        if family=="rawtrace" and ext in IMAGE_EXT:
            toks=[re.sub(r"[^a-z0-9]","",p.lower()) for p in Path(name).parts[:-1]]
            raw_names.append(name)
            if any("reseq" in p for p in toks):reseq_seen=True
            if not any(p.startswith("rawtrace") for p in toks):ambiguous_raw=True
        if FINAL_REPORT.search(name): continue
        if family not in families or (ext not in IMAGE_EXT and not (family=="chip_diagnostics" and ext==".json" and Path(name.lower()).name=="results.json")):
            continue
        if ext in IMAGE_EXT: image_counts[family][ext]+=1
        if size>MAX_MEMBER or sum(image_counts[family].values())>MAX_IMAGES:
            invalid.add(family); continue
        total+=size
        if total>MAX_READ_BYTES: raise ValueError("CSA diagnostic extraction safety byte limit")
        b=fh.read(size+1)
        if len(b)!=size: invalid.add(family); continue
        if ext in IMAGE_EXT:
            try:
                with Image.open(io.BytesIO(b)) as im:
                    if im.width*im.height>MAX_IMAGE_PIXELS or getattr(im,"n_frames",1)>128:
                        invalid.add(family); continue
                desc=mm.image_descriptors(b)
                if not desc or mm.TARGET_LEAKAGE_RE.search(name): invalid.add(family); continue
                for k,v in desc.items(): values[f"plugin.{family}.image.{k}"].append(v)
            except (OSError,ValueError,Image.DecompressionBombError):
                invalid.add(family)
        else:
            mm.plugin_member_features(name,b,size,values,{},[],[])
    if reseq_seen or ambiguous_raw or len(set(raw_names))!=len(raw_names): invalid.add("rawtrace")
    agg=mm.aggregate_plugin_values(values)
    r.update({k:v for k,v in agg.items() if k.split(".")[1] not in invalid})
    inv={arc:{f:tuple(sorted(c.items())) for f,c in image_counts.items() if f not in invalid and sum(c.values())>=2}}
    r["_sig"]={f:image_signature(r,f,inv) for f in families}
    r["_raw_guard"]=("mixed_or_resequencing_rawtrace_excluded" if reseq_seen else
        "unresolved original source/composition" if "rawtrace" in invalid or not r["_sig"].get("rawtrace") else "verified_original")
    r["_raw_proof"]={"source":"live original-source archive decode audit","proof_sha256":r.get("archive_sha256"),
                     "rawtrace_image_members_checked":len(raw_names),"resequencing_detected":reseq_seen}
    r["metric_source"]="Verified source CSA; frozen descriptor recipe, no refit"
    return r

def _metric_row(rank,target,compatible):
    feature=rank["feature"]; family=rank["family"]
    value=finite(target.get(feature)); image_metric=".image." in feature
    r={**rank,"target":value,"q05":None,"q25":None,"median":None,"q75":None,"q95":None,"peer_values":[],
        "peer_run_ids":[],"peer_instrument_ids":[],"peer_runs":0,"peer_instruments":0,
        "reference_mode":"none","status":"unresolved","flag":"unresolved","coverage":{},
        "direction_for_lower_reads":"not evaluated","source_archive":target.get("archive_id"),"target_source":target.get("metric_source"),
        "source_note":"Count/mask/geometry proxy—not validated chip damage or loading." if rank.get("geometry_proxy") else
        "Rendered-image descriptor, not a native signal or concentration measurement." if image_metric else "Native plugin field."}
    if finite(value) is not None and (value<0 or (feature==PIN and value>100)): r["target"]=value=None
    if family=="rawtrace":
        r["original_source_guard"]=target.get("_raw_guard","unverified original RawTrace source")
        r["original_source_audit"]=target.get("_raw_proof",{})
        if r["original_source_guard"]!="verified_original":
            r.update(target=None,status=r["original_source_guard"]); return r
    if target.get("metric_source")=="Source archive failed content validation; all plugin values withheld":
        r.update(target=None,status="source archive failed content validation");return r
    missing=[k for k in MATCH if normalize(target.get(k)) is None]
    gt=target.get("ts")
    if missing or pd.isna(gt) or not normalize(target.get("instrument_id")) or not normalize(target.get("physical_run_id")):
        r["status"]="unresolved target metadata"+(": "+", ".join(missing) if missing else ""); return r
    sig=target.get("_sig",{}).get(family)
    if image_metric and sig is None:
        r["status"]="target not measured" if value is None else "unresolved target image composition"; return r
    bymode=[defaultdict(list) for _ in range(3)]; inst_by_mode=[set() for _ in range(3)]
    for peer in compatible:
        # A whole physical run, not a second observation from target (or future), is the unit.
        if peer["physical_run_id"]==target["physical_run_id"] or pd.isna(peer.get("latest_sibling")) or peer["latest_sibling"]>=gt: continue
        val=finite(peer.get(feature))
        if val is None or val<0 or (feature==PIN and val>100): continue
        if family=="rawtrace" and peer.get("_raw_guard")!="verified_original": continue
        if image_metric and not _signature_matches(sig,peer["_sig"].get(family)): continue
        same=peer["instrument_id"]==target["instrument_id"]
        modes=([0,1] if str(peer["chip_lane"])==str(target.get("chip_lane")) else [1]) if same else [2]
        for i in modes:
            bymode[i][peer["physical_run_id"]].append(val)
            inst_by_mode[i].add(str(peer["instrument_id"]))
    names=["same instrument, same lane","same instrument, all lanes","other instruments"]
    for i,g in enumerate(bymode): r["coverage"][names[i]]={"runs":len(g),"instruments":len(inst_by_mode[i])}
    i=next((j for j,g in enumerate(bymode) if len(g)>=8 and (j!=2 or len(inst_by_mode[j])>=2)),None)
    enough=i is not None
    if not enough: i=max(range(3),key=lambda j:len(bymode[j]))
    votes=bymode[i]
    r.update(reference_mode=names[i] if votes else "none",peer_runs=len(votes),peer_instruments=len(inst_by_mode[i]),
             peer_run_ids=sorted(votes),peer_instrument_ids=sorted(inst_by_mode[i]))
    vals=[float(np.median(votes[pid])) for pid in r["peer_run_ids"]]; r["peer_values"]=vals
    if vals:
        for k,num in zip(["q05","q25","median","q75","q95"],np.quantile(vals,[.05,.25,.5,.75,.95])): r[k]=float(num)
    if value is None: r["status"]="target not measured"; return r
    if not enough: r["status"]="insufficient compatible good runs"; return r
    lo,hi=r["q05"],r["q95"]
    # Float roundoff is not an observed anomaly (esp. for discrete, constant pixel counts).
    tol=16*np.finfo(float).eps*max(1.,abs(value),abs(lo),abs(hi))
    r["flag"]="below range" if value<lo-tol else "above range" if value>hi+tol else "within range"
    r["status"]="compared"
    if r["flag"]!="within range":
        direction=rank.get("direction")
        if direction in {"negative_conditional_association","positive_conditional_association"}:
            concordant=(r["flag"]=="above range")==(direction=="negative_conditional_association")
            r["direction_for_lower_reads"]="agrees with grouped-model sign" if concordant else "opposes grouped-model sign"
    return r

def _result(rows,policy,oid):
    outside=[r for r in rows if r["status"]=="compared" and r["flag"] in {"above range","below range"}]
    families={r["family"] for r in outside}
    tags=[s for f,s in [("rawtrace","Nuc/Salt"),("chip_diagnostics","Chip")] if f in families]
    label=("Possible Nuc/Salt and Chip issues" if len(tags)==2 else f"Possible {tags[0]} issue" if tags else
           "Other plugin deviation" if outside else "No out-of-range metric among comparisons" if any(r["status"]=="compared" for r in rows)
           else "Unresolved: no comparable target/peer measurements")
    return {"observation_id":oid,"status":"available" if any(r["status"]=="compared" for r in rows) else "unresolved",
            "hypothesis":label,"rows":rows,"policy":policy,"outside_count":len(outside),
            "comparable_count":sum(r["status"]=="compared" for r in rows),"outside_metrics":[r["feature"] for r in outside],
            "geometry_only_chip_flag":bool("chip_diagnostics" in families and all(r.get("geometry_proxy") for r in outside if r["family"]=="chip_diagnostics")),
            "causal_conclusion":False}

def compare_metrics(context,observation_id,*,target_project=None,config=None):
    ctx=context; problem=None
    target=ctx.rows.get(observation_id)
    if target_project is not None:
        try: target=_new_target(target_project,observation_id,ctx,config or {})
        except (FileNotFoundError,OSError,ValueError,KeyError) as exc:
            target=None; problem=f"Unresolved target source: {type(exc).__name__}: {exc}"
    if target is None:
        target={"_sig":{},"metric_source":"unresolved","ts":pd.NaT}
        problem=problem or "No hash-matched target feature row; provide the target CSA project."
    compatible=ctx.groups.get(tuple(target.get(c) for c in MATCH),())
    rows=[_metric_row(rank,target,compatible) for rank in ctx.ranks]
    if problem:
        for row in rows: row["status"]=problem
    return _result(rows,ctx.policy,observation_id)

def _num(v):
    return "—" if finite(v) is None else f"{float(v):,.5g}"

def _mplot(r):
    pts=r["peer_values"]; v=r["target"]; lo,hi=r["q05"],r["q95"]
    if not pts: return "<small>No compatible measured peers</small>"
    if (any(finite(x) is None for x in [*pts,lo,hi,r["q25"],r["median"],r["q75"]]) or
            (v is not None and finite(v) is None)):
        return "<small>Measured peer plot unavailable</small>"
    # Values are shown on a per-metric, linear native scale; never a shared unit.
    domain=pts+[v] if v is not None else pts
    a,b=min(domain),max(domain)
    def pos(n): return 90 if a==b else round(8+165*(n-a)/(b-a),2)
    pp=lambda x:pos(r[x])
    svg=['<svg width="180" height="27" viewBox="0 0 182 27" role="img" aria-label="Peer physical-run measurements, median, interquartile and 5th to 95th percentile range; diamond marks the target">']
    if len(pts)<100:
        svg.extend(f'<circle cx="{pos(n)}" cy="{6+(i%5)*3}" r="1.6" fill="#71928a" opacity=".52"/>' for i,n in enumerate(pts))
    svg.append(f'<path d="M{pp("q05")} 15H{pp("q95")} M{pp("q05")} 11v8 M{pp("q95")} 11v8" stroke="#49776b" fill="none"/>')
    svg.append(f'<rect x="{pp("q25")}" y="9" width="{max(.6,pp("q75")-pp("q25")):.2f}" height="12" fill="#d8eae4" stroke="#49776b"/><path d="M{pp("median")} 9v12" stroke="#274e44"/>')
    if v is not None:
        color="#b2472f" if r["flag"] in {"above range","below range"} else "#22796b" if r["flag"]=="within range" else "#525e66"
        p=pos(v); svg.append(f'<path d="M{p} 6l6 7 -6 7 -6 -7z" fill="{color}" stroke="#fff"/>')
    return "".join(svg)+"</svg>"

def metrics_html(result, native_images=None):
    e=lambda s:escape(str(s),quote=True)
    rows=result.get("rows",[])
    body=[]; details=[]; originals=[]; keys=set()
    for r in rows:
        flag=r["flag"] if r["status"]=="compared" else r["status"]
        warn=" <small> · geometry proxy</small>" if r.get("geometry_proxy") else ""
        row_id=""; result_text=e(flag); plot=_mplot(r)
        if flag in {"above range","below range"}:
            if valid_peer_detail(r):
                key=peer_key(r["feature"])
                if key in keys: key += "-" + hashlib.sha256(r["feature"].encode()).hexdigest()[:10]
                keys.add(key)
                row_id=f' id="{key}-row" tabindex="-1"'
                result_text=(f'<a class="metric-peer-link" href="#{key}" aria-label="{e(flag)}: compare '
                             f'{e(r["plugin"])} {e(r["label"])} with {r["peer_runs"]} prior good runs">'
                             f'{e(flag)} · view peers</a>')
                if native_images is not None:
                    action, original=gallery_markup(native_images,result.get("observation_id"),r,key)
                    result_text=(f'<b>{e(flag)}</b><br>{action}<br><a class="metric-peer-link" href="#{key}" '
                                 f'aria-label="View numerical peer distribution for {e(r["plugin"])} {e(r["label"])}">'
                                 'Peer distribution</a>')
                    if original: originals.append(original)
                details.append(peer_detail_html(r,key))
            else:
                result_text += "<br><small>Peer detail unavailable: saved measurements could not be verified.</small>"
                plot="<small>Measured peer plot unavailable</small>"
        body.append(f'<tr{row_id}><td>{r["rank"]}</td><td><b>{e(r["plugin"])}</b> · {e(r["label"])}{warn}<br><small>{e(r["unit"])}</small></td><td>{r["importance_reads"]/1e6:.2f} M</td><td><b>{_num(r["target"])}</b></td><td>{plot}</td><td>{_num(r["median"])} [{_num(r["q05"])}, {_num(r["q95"])}]</td><td>{r["peer_runs"]} / {r["peer_instruments"]}<br><small>{e(r["reference_mode"])}</small></td><td>{result_text}<br><small>{e(r["direction_for_lower_reads"]) if r["flag"] in ["above range","below range"] else ""}</small></td></tr>')
    hint=('<p>Select an <b>above range</b> or <b>below range</b> result to see the measured target and each prior good run.</p>' if details else
          '<p>No out-of-range metric among the measured comparisons.</p>' if result["comparable_count"] and not result["outside_count"]
          else '')
    return ('<section class="plugin-metrics"><h2>Top 10 CSA Plugin Metrics Influencing Run Performance</h2>'
            '<p>Ranked by the total-read model. A peer comparison is descriptive, not an estimated cause of lost reads.</p>'
            f'<p><strong>Investigation label: {e(result["hypothesis"])}</strong> · {result["outside_count"]} outside / {result["comparable_count"]} comparable; {len(rows)-result["comparable_count"]} unresolved.</p>'
            + ('<p>Chip flag rests only on count/geometry proxies; verify mask geometry and native chip evidence before suspecting a fault.</p>' if result.get("geometry_only_chip_flag") else '')
            + (PEER_STYLE if details else '') + (ORIGINAL_IMAGE_STYLE if originals else '')
            + ('<p>Choose <b>View original plugin images</b> for the archived images behind a flagged image metric. '
               'Choose <b>Peer distribution</b> for measurements from all matched good runs.</p>' if originals else
               '<p>Choose <b>Peer distribution</b> to compare a flagged metric with all matched good runs.</p>'
               if native_images is not None and details else hint)
            + '<div style="overflow-x:auto"><table><thead><tr><th>#</th><th>Plugin metric</th><th>Held-out MAE increase (reads)</th><th>Target</th><th>Target ◆ vs prior good runs</th><th>Peer median [5th, 95th]</th><th>Runs / instruments</th><th>Result</th></tr></thead><tbody>'
            + ''.join(body)+'</tbody></table></div><small>Each mini-plot uses its own linear native scale. Box: peer IQR; whiskers: empirical 5th–95th; diamond: measured target. Sparse distributions are descriptive and never trigger a flag. Missing values are not normal. RawTrace is a rendered-image proxy; it cannot identify nucleotide or salt chemistry on its own. Multiple metrics from one plugin are not independent confirmations.</small>'
            + ''.join(originals)+''.join(details)+'</section>')
