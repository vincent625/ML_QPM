"""Development compact report using the pipeline's layout and evidence renderer.

The scope lacks the complete diagnostic model and source-image evidence. This
presentation does not certify full report parity or validate clinical use.
"""
import html
import json
import re
from pathlib import Path

from qpm_compact_fleet_evidence import render
from qpm_compact_fleet_report import LAYOUT, PLUGIN_AUTHOR, PLUGIN_NAME, combined_svg, export_csv
from qpm_compact_graphics import affected, bars, evidence_svg, fi, groups, lane_text
from qpm_scoped_ranked_report import prepare_scoped_ranking
from qpm_v30_report import ASSUMPTION_NOTE, ASSUMED_RELEASE, RELEASE


def _esc(value):
    return html.escape(str(value if value is not None else ''), quote=True)


def render_scoped_compact_report(workdir, analysis, summary, submission, details):
    workdir = Path(workdir)
    meta = analysis['run_metadata']
    trigger = analysis['qpm_trigger']
    if not isinstance(trigger, dict) or not meta.get('observation_id') or not meta.get('physical_run_id'):
        raise ValueError('scoped compact report requires a resolved run identity and screening result')
    flags = any(trigger.get(k) for k in ('has_dropout', 'has_imbalance', 'has_overrepresented_candidates'))
    wants_barcode = bool(trigger.get('barcode_qpm_enabled') and flags)
    dropout = wants_barcode and (analysis.get('same_run_evidence') or {}).get('enabled') is True
    low = bool(trigger.get('below_chip_lane_read_criterion') or trigger.get('low_outcomes'))
    scope_parent = workdir / 'compact-scope'
    scope_parent.mkdir(mode=0o700, exist_ok=False)
    src, ranked = prepare_scoped_ranking(analysis, scope_parent, dropout=dropout, low=low)
    (src / 'run_metadata.json').write_text(json.dumps(meta, allow_nan=False), encoding='utf8')
    branches = {k: v['views'] for k, v in ranked.items() if k in ('dropout', 'low') and v}
    assumed = analysis['historical_background_manifest'].get('pooled_sensor_comparability_policy') == 'assume_comparable'
    manifest = {'source_directory': str(src.resolve()), 'observation_id': meta['observation_id'],
                'physical_run_id': meta['physical_run_id'], 'low': low, 'dropout': dropout,
                'version': ASSUMED_RELEASE if assumed else RELEASE,
                'ranked_counts': {k: {view: len(v.get('ranked') or []) for view, v in views.items()}
                                  for k, views in branches.items()},
                'top': {k: {view: [{field: r.get(field) for field in ('op', 'step', 'rank', 'd', 'e', 'q', 'tier', 'tie_n')}
                                   for r in (v.get('ranked') or [])[:2]] for view, v in views.items()}
                        for k, views in branches.items()}}
    (src / 'qpm_v30_manifest.json').write_text(json.dumps(manifest, allow_nan=False), encoding='utf8')
    target = analysis['target_waveform_context']
    if len(target) != summary['target_operations'] or target['operation_id'].isna().any() or target['operation_id'].duplicated().any():
        raise ValueError('scoped target waveform numbering is incomplete or ambiguous')
    indices = target['operation_index']
    if indices.isna().any() or indices.duplicated().any() or any(float(i) < 1 or float(i) != int(i) for i in indices):
        raise ValueError('scoped target debug indices are invalid or ambiguous')
    ordered = target.sort_values('operation_index')
    numbers = {r.operation_id: (i, len(ordered)) for i, r in enumerate(ordered.itertuples(), 1)}
    barcode_root = workdir / 'barcode-preview'
    barcode_root.mkdir(mode=0o700, exist_ok=True)
    analysis['barcode_calls'].to_csv(barcode_root / 'barcode_dropout_calls.csv', index=False)
    barcode = groups(barcode_root)
    screen = trigger.get('chip_lane_read_criterion') or {}
    label = affected(barcode)
    if wants_barcode:
        title = 'Barcode dropout / imbalance' if trigger.get('has_dropout') else 'Relative barcode yield imbalance'
        if low: title += ' and low performance'
    elif low:
        title = 'Low run performance'
    elif flags:
        title = 'Barcode outcome flag · barcode-specific QPM not applicable'
    elif screen.get('barcode_screen_status') == 'passed' and screen.get('total_read_criterion_status') == 'passed':
        title = 'No barcode or low-performance flag'
    else:
        title = 'No investigation triggered · screening incomplete'
    lane = re.sub(r'^ChipLane', '', str(meta.get('chip_lane') or ''), flags=re.IGNORECASE)
    metadata = ' · '.join(str(v or 'not recorded') for v in [meta.get('instrument'), meta.get('run_date'),
        meta.get('chip_type'), meta.get('assay_type'), lane_text(lane), meta.get('run_mode')])
    relation = {'below_threshold': 'below', 'passed': 'at or above'}.get(screen.get('total_read_criterion_status'), 'not classified against')
    reads = f'{fi(screen.get("total_reads_value"))} total reads · {relation} {fi(screen.get("total_reads_threshold"))} chip/lane review threshold'
    if label: reads += ' · Barcode screen: ' + label
    if trigger.get('low_outcomes'): reads += ' · Below prior peers: ' + ', '.join(map(str, trigger['low_outcomes']))
    browsers, overview, methods, stats, figures = [], [], [], [], []
    for enabled, is_low, branch, heading in ((dropout, False, 'dropout', 'Barcode dropout / imbalance'),
                                              (low, True, 'low', 'Low performance · QPM operations')):
        if not enabled: continue
        browser, shared, method, records = render(src, src, low=is_low, numbers=numbers, branch_id=branch, assumed=assumed)
        browsers.append(browser); overview.append(shared); methods.append(method); stats.extend(records)
        figures.append(evidence_svg(browser, records, heading, metadata, is_low, assumed=assumed))
    (workdir / 'qpm_compact_evidence_statistics.csv').write_text(export_csv(stats), encoding='utf8')
    (workdir / 'qpm_compact_evidence.svg').write_text(combined_svg(figures, 'No active QPM evidence branch for this run scope.'), encoding='utf8')
    metric_result = analysis.get('diagnostic_metrics')
    warning = ('<p class="assumption"><strong>Development preview: unvalidated and incomplete.</strong> '
               'Diagnostic comparisons and image coverage may be incomplete. Do not use for production decisions.</p>')
    if wants_barcode and not dropout:
        warning += '<p class="callout">Barcode-path investigation was triggered but verified path evidence is unavailable.</p>'
    if not dropout and not low:
        warning += '<p class="callout">No waveform investigation was triggered. Missing screening evidence does not establish normal performance.</p>'
    metric_section = ''
    if low:
        if metric_result is None:
            metric_section = ('<section id="metrics" class="box"><h2>CSA diagnostic metrics</h2>'
                              '<p>Unavailable in this development scope; no normality or cause is inferred.</p></section>')
        else:
            from qpm_v30_metrics import metrics_html
            metric_section = '<div id="metrics">' + metrics_html(metric_result, native_images=analysis.get('original_images')) + '</div>'
            (workdir / 'qpm_scoped_diagnostic_metrics.json').write_text(json.dumps(metric_result, allow_nan=False, indent=2))
            (workdir / 'qpm_original_plugin_images.json').write_text(json.dumps(analysis.get('original_images'), allow_nan=False, indent=2))
    if assumed: warning += '<aside class="assumption"><strong>Conditional pooled calibration.</strong> ' + _esc(ASSUMPTION_NOTE) + '</aside>'
    audit_links = [('run_metadata.json', 'Recorded run metadata'),
                   ('qpm_dual_rank_audit.csv.gz', 'Full operation audit'),
                   ('qpm_excluded_traces.csv', 'Excluded waveform traces'),
                   ('qpm_baseline_same_instrument_coverage.csv', 'Same-instrument coverage'),
                   ('qpm_baseline_cross_instrument_coverage.csv', 'All-instruments coverage')]
    audit = ('<p>' + f'{len(numbers):,}' + ' retained waveforms, numbered in debug order before grouping or comparison. '
             'Debug IDs are retained; missing elapsed timing does not exclude an otherwise usable waveform.</p>'
             '<p>Baseline manifest SHA-256: ' + _esc(summary['baseline_manifest_sha256']) + '</p>'
             '<p>' + _esc(submission) + '</p><p>Automatic baseline updates are not available.</p>'
             + ''.join('<p><a href="' + _esc((src / name).relative_to(workdir).as_posix()) + '">'
                       + _esc(label) + '</a></p>' for name, label in audit_links if (src / name).is_file())
             + (('<p><a href="qpm_scoped_diagnostic_metrics.json">Plugin metric measurements and prior peers</a></p>'
                 '<p><a href="qpm_original_plugin_images.json">Original plugin image provenance</a></p>')
                if metric_result is not None and low else '') + ''.join(methods))
    fields = {'PLUGIN_NAME': _esc(PLUGIN_NAME), 'PLUGIN_AUTHOR': _esc(PLUGIN_AUTHOR),
              'DISPLAY_VERSION': '0.35.0 development preview', 'TITLE': _esc(title), 'META': _esc(metadata),
              'READS': _esc(reads), 'RUN': _esc(meta.get('run_name') or meta['observation_id']),
              'POLICY_NOTE': warning, 'YIELDS': bars(barcode),
              'SHARED': ''.join(overview) or '<p>No active QPM evidence branch for this run scope.</p>',
              'NAVLINKS': '<a href="qpm_compact_evidence.svg">Waveform figure (SVG)</a> '
                          '<a href="qpm_compact_evidence_statistics.csv">Evidence statistics (CSV)</a> '
                          '<a href="' + _esc(Path(details).name) + '">Detailed component results</a>',
              'BROWSER': ''.join(browsers), 'EXTRA': metric_section, 'METHODS': audit}
    template = LAYOUT.read_text(encoding='utf8')
    if set(re.findall(r'@@([A-Z_]+)@@', template)) != set(fields):
        raise ValueError('compact report template does not match renderer')
    path = workdir / 'qpm_compact_preview.html'
    path.write_text(re.sub(r'@@([A-Z_]+)@@', lambda m: fields[m.group(1)], template), encoding='utf8')
    return path
