"""Publish a local, offline fleet review from complete scored observation tables."""
import html
import json
import math
import os
from pathlib import Path

RELEASE = 'qpm-barcode-dropout-plugin-0.30.1-source-guarded-dual-rank-plugin-peers'
ASSUMED_RELEASE = 'qpm-barcode-dropout-plugin-0.32.0-conditional-pooled-inference'
ASSUMPTION_NOTE = ("Cross-instrument raw sensor amplitudes are assumed comparable, not independently verified. "
                   "Pooled p-values and historical adjusted p-values are conditional on that assumption. "
                   "Missing calibration remains untested; the two historical pools overlap.")

def sensor_policy(config):
    mode=(config or {}).get('pooled_sensor_comparability_policy','verified_only')
    if mode not in ('verified_only','assume_comparable'):
        raise ValueError('Unknown pooled sensor comparability policy')
    return mode
CSS = """*{box-sizing:border-box}body{font:16px/1.5 system-ui,sans-serif;color:#193b42;background:#f5f7f4;margin:0}
main{max-width:1380px;margin:auto;padding:18px clamp(12px,3vw,50px) 40px}header,section{background:white;border:1px solid #d2dfd8;border-radius:12px;margin:14px 0;padding:clamp(14px,2vw,26px)}
header{border-top:5px solid #10776b}h1,h2,h3,h4{line-height:1.18;margin:0 0 .55em}h1{font-size:clamp(26px,3vw,42px)}h2{font-size:clamp(21px,2vw,29px)}
.k{color:#087468;text-transform:uppercase;letter-spacing:.065em;font-weight:750;font-size:12px}p{margin:.55em 0}a{color:#00665f}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,265px),1fr));gap:14px;align-items:start}.col{min-width:0;padding:14px;background:#f7faf7;border:1px solid #d9e5de;border-radius:8px}
summary{cursor:pointer;color:#21585b;font-weight:670}details{margin:.7em 0}.card{border-top:1px solid #c9d8cf;padding-top:.65em}
small,figcaption{color:#4c6466}.strip{border-left:4px solid #317762;background:#eaf4ef;padding:8px 12px}.tiny{font-size:13px}.scroll{overflow:auto}
svg{max-width:100%;height:auto}figure{margin:.6em 0}table{width:100%;border-collapse:collapse;font-size:14px}td,th{text-align:left;padding:6px;border-bottom:1px solid #dae4dd}
nav a{margin-right:1em}.wrap{overflow-wrap:anywhere}"""

def esc(x):
    return html.escape(str(x if x is not None else ''),quote=True)

def reads(x):
    try:
        x=float(x)
        return format(x,',.0f') if math.isfinite(x) else 'unavailable'
    except (TypeError,ValueError):return 'unavailable'

def read(path):
    with path.open(encoding='utf8') as f:return json.load(f)

def write(path,content):
    tmp=path.with_name(f'.{path.name}.{os.getpid()}.partial')
    tmp.write_text(content,encoding='utf8')
    os.replace(tmp,path)

def publish_scope(source_dir,output_dir,project_root=None,*,metric_context=None,target_project=None,config=None):
    from qpm_v30_ranking import rank_scope
    from qpm_v30_metrics import load_metric_context,load_project_metric_context,combined_metric_context,compare_metrics,metrics_html
    from qpm_v30_visual import barcode_chart,evidence_block
    src,dest=Path(source_dir).resolve(),Path(output_dir).resolve()
    mode=sensor_policy(config);assumed=mode=='assume_comparable'
    background=src/'qpm_historical_background_manifest.json'
    if background.is_file() and sensor_policy(read(background))!=mode:
        raise ValueError('Report policy differs from the scored historical family')
    dest.mkdir(parents=True,exist_ok=True)
    meta=read(src/'run_metadata.json');obs=meta['observation_id']
    trigger=read(src/'initial_failure_candidates.json')['qpm_trigger']
    crit=trigger.get('chip_lane_read_criterion') or {}
    low=bool(trigger.get('below_chip_lane_read_criterion') or trigger.get('low_outcomes'))
    flagged=bool(trigger.get('has_dropout') or trigger.get('has_imbalance') or trigger.get('has_overrepresented_candidates'))
    dropout=bool(trigger.get('barcode_qpm_enabled') and flagged)
    audit=dest/'qpm_dual_rank_audit.csv.gz'
    ranked=rank_scope(src,dropout=dropout,low=low,audit_path=audit)
    metrics=None
    if low:
        if (config or {}).get("combined_fleet_release") and target_project is None:
            raise ValueError("Combined-fleet CSA metrics require the explicit candidate bank")
        ctx=metric_context or (combined_metric_context(target_project,obs) if
                               (config or {}).get("combined_fleet_release") else
                               load_project_metric_context(target_project, config) if target_project is not None else load_metric_context())
        if target_project is None and obs not in ctx.rows:
            # A retained CSA absent from the training table can still supply target values.
            isolated=src.parents[2]/'isolated_projects'/obs
            if isolated.is_dir():target_project=isolated
        metrics=compare_metrics(ctx,obs,target_project=target_project,config=config)
        write(dest/'qpm_top10_plugin_metrics.json',json.dumps(metrics,allow_nan=False,ensure_ascii=False))
    reason=(['below the chip/lane read minimum'] if trigger.get('below_chip_lane_read_criterion') else [])
    reason+=['below prior peers: '+str(x) for x in trigger.get('low_outcomes') or []]
    event='Barcode dropout / imbalance' if flagged else ('Barcode screen passed' if crit.get('barcode_screen_status')=='passed' else 'Barcode screen unresolved')
    perf='Low performance' if low else ('Chip/lane read minimum passed' if crit.get('total_read_criterion_status')=='passed' else 'No low flag · read minimum unresolved')
    info=' · '.join(str(meta.get(k) or 'unrecorded') for k in ('run_date','instrument','chip_type','assay_type','run_mode'))
    o=['<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>'+esc(obs)+' · QPM Sentinel</title><style>'+CSS+'</style></head><body><main>',
       '<header><span class="k">QPM Sentinel / fleet diagnostic review · '+('0.32.0' if assumed else '0.30.1')+'</span><h1>'+esc(event if flagged else perf)+'</h1>',
       '<p>'+esc(info)+' · Lane '+esc(meta.get('chip_lane'))+'</p><p class="wrap"><small>'+esc(meta.get('run_name') or obs)+'</small></p>',
       '<p><b>'+esc(event)+' · '+esc(perf)+'</b></p><p>'+reads(crit.get('total_reads_value'))+' total reads · chip/lane minimum '+reads(crit.get('total_reads_threshold'))+'</p>']
    if assumed:o.append('<p class="strip"><b>Conditional pooled calibration.</b> '+esc(ASSUMPTION_NOTE)+'</p>')
    if reason:o.append('<p class="strip">Performance trigger: '+esc('; '.join(reason))+'</p>')
    o.append('</header><nav aria-label="On this page"><a href="#barcodes">Barcode outcome</a>'+('<a href="#dropout">Barcode QPM</a>' if dropout else '')+('<a href="#low">Low-performance QPM</a><a href="#metrics">Top 10 metrics</a>' if low else '')+'<a href="#methods">Methods and data</a></nav>')
    o.append('<section id="barcodes"><h2>Barcode yields</h2>'+barcode_chart(src)+'</section>')
    if dropout:
        o.append('<section id="dropout"><span class="k">Barcode evidence</span><h2>Which pipetting steps differed on the affected paths?</h2>')
        if not trigger.get('has_low_yield_candidates') and trigger.get('has_overrepresented_candidates'):
            o.append('<p class="strip">Overrepresentation only: no low-yield path to compare. High and low barcodes are never combined into one affected group.</p>')
        o.append(evidence_block(ranked['dropout'])+'</section>')
    elif flagged:o.append('<section>Barcode outcomes were flagged. Barcode-specific waveform attribution requires a sampleToReport workflow.</section>')
    if low:
        o.append('<section id="low"><span class="k">Low performance · 1 of 2</span><h2>Which operations stood out against good runs?</h2><p>This scan includes all available operations, not just those mapped to barcodes. The list prioritizes steps to investigate, not steps proven responsible for a low outcome.</p>'+evidence_block(ranked['low'],low=True)+'</section>')
        o.append('<div id="metrics"><span class="k">Low performance · 2 of 2</span>'+metrics_html(metrics)+'</div>')
    o.append('<section id="methods"><details><summary>Methods, coverage and source data</summary><p>D measures waveform difference; E measures excess over the matched background. Within each view, rank operations with D ≥ 1 and E &gt; 1 by the mean of their D and E ranks, within evidence tier. D and E are related, not independent confirmations. Ties are preserved. The earliest qualifying operation is not necessarily the strongest or the first cause.</p><p>Statistical support requires adjusted p ≤ 0.05. Within-run path AUC needs three independent affected and three surviving paths; the energy-distance permutation test is not a test of AUC. It uses BH adjustment within material. The two historical tests use joint BY adjustment before shortlisting. Their reference pools overlap. Missing evidence is not a negative result.</p>')
    detail=src/('qpm_detailed_measurement_report.html' if src==dest else 'qpm_dropout_report.html')
    for path,title in [(audit,'Full operation ranking audit (compressed CSV)'),(dest/'qpm_top10_plugin_metrics.json','Metric values, peer distributions and provenance'),(src/'run_metadata.json','Recorded run metadata'),(src/'qpm_step_evidence.csv','Same-run full group tests'),(src/'qpm_historical_background_manifest.json','Historical calibration and test family'),(detail,'Underlying measurement report (earlier selection rules)')]:
        if path.is_file():o.append('<p><a href="'+esc(os.path.relpath(path,dest))+'">'+title+'</a></p>')
    o.append('</details></section></main></body></html>')
    write(dest/'qpm_dropout_report.html',''.join(o))
    branches={k:b['views'] for k,b in ranked.items() if k in ('dropout','low') and b}
    summary={'version':ASSUMED_RELEASE if assumed else RELEASE,'pooled_sensor_comparability_policy':mode,'observation_id':obs,'physical_run_id':meta['physical_run_id'],'instrument':meta.get('instrument'),
        'dropout':dropout,'low':low,'issue':(metrics or {}).get('hypothesis'),'comparable_metrics':(metrics or {}).get('comparable_count'),
        'metric_status':(metrics or {}).get('status'),'metric_rows':len((metrics or {}).get('rows') or []),
        'ranked_counts':{k:{m:len(v.get('ranked') or []) for m,v in vv.items()} for k,vv in branches.items()},
        'top':{k:{m:[{f:r.get(f) for f in ('op','step','rank','d','e','q','tier','tie_n')} for r in (v.get('ranked') or [])[:2]] for m,v in vv.items()} for k,vv in branches.items()},
        'source_directory':str(src),'report':'qpm_dropout_report.html'}
    write(dest/'qpm_v30_manifest.json',json.dumps(summary,allow_nan=False,indent=2))
    return summary
