"""Development integration for scoped outcome and waveform analysis.

The remaining diagnostic models, native images, report integration and trusted
production provenance are not provided here. Results must not be published as
a complete diagnostic report.
"""
from outcome_reference import build_outcome_benchmark
from qpm_background_calibration import finalize_historical_tests
from qpm_cross_instrument_reference import scan_cross_instrument_fallback
from qpm_deviation_calibration import attach_component_calibration
from qpm_diagnostic_extensions import add_volume_proxies, diagnostic_trigger
from qpm_dropout_plugin import load_config
from qpm_grouping_runtime import apply_runtime_qualification, load_runtime_qualification, qualification_overrides
from qpm_reference_qualification import classify_barcode_outcomes
from qpm_scoped_outcome_adapter import assemble_outcome_project
from qpm_scoped_model_adapter import validate_model_scope
from qpm_scoped_same_run import build_scoped_same_run
from qpm_scoped_waveform_adapter import assemble_waveform_profiles
from qpm_trace_quality import eligible_waveforms
from qpm_waveform_reference import load_policy, scan_references


def analyze_scoped_components(target, parsed, waveform_scope, outcome_scope, workdir, *, baseline_manifest_sha256,
                              model_scope=None, diagnostic_scope=None, diagnostic_pins=None):
    """Run existing outcome and waveform components with development scopes."""
    from pathlib import Path
    project, outcome_manifest = assemble_outcome_project(outcome_scope, parsed, Path(workdir) / 'outcome-project',
                                           baseline_manifest_sha256=baseline_manifest_sha256)
    policy = load_policy(project)
    config = load_config(project / 'case_config.json')
    qualification, qualification_metadata = load_runtime_qualification(project, config)
    fleet = outcome_manifest.get('qualification_contract') == 'sealed-fleet-base-qualification-v1'
    extra = {}
    if fleet:
        import pandas as pd
        sealed = pd.read_csv(project / 'csa_reference_qualification.csv', dtype={'observation_id': str, 'physical_run_id': str, 'archive_id': str})
        historical = pd.read_parquet(project / 'csa_ml_dataset.parquet', columns=['observation_id', 'physical_run_id', 'archive_id'])
        historical = historical[historical.observation_id.ne(parsed['row']['observation_id'])]
        if (sealed.observation_id.duplicated().any() or
                len(historical.merge(sealed[['observation_id', 'physical_run_id', 'archive_id']],
                                     on=['observation_id', 'physical_run_id', 'archive_id'], how='inner', validate='one_to_one')) != len(historical)):
            raise ValueError('sealed outcome qualification does not cover historical observations')
        extra['reference_qualification'] = sealed
    outcome = build_outcome_benchmark(project, parsed['row']['observation_id'],
                                      config.get('outcome_reference_policy_overrides'),
                                      reference_qualification_overrides=qualification_overrides(config), **extra)
    print('Development outcome comparison completed: {} outcome rows, {} peer audit rows'.format(
          len(outcome[0]), len(outcome[1])), flush=True)
    # Apply the same outcome-only barcode screen as the complete pipeline.
    # This does not supply positional mapping or same-run waveform evidence.
    barcode_calls = (classify_barcode_outcomes(parsed["barcodes"], config)
                     if parsed.get("barcodes") is not None else None)
    volume_proxies, volume_metadata = None, None
    if model_scope is not None:
        import json
        registry = validate_model_scope(model_scope, target, baseline_manifest_sha256=baseline_manifest_sha256)
        (project / 'qpm_nominal_volume_model.json').write_text(json.dumps(registry, sort_keys=True))
        volume_proxies, volume_metadata = add_volume_proxies(project, eligible_waveforms(target),
                                                              parsed['row']['observation_id'], config)
        print('Development nominal-volume component completed: {} recognitions'.format(
            volume_metadata.get('predicted_operations', 0)), flush=True)
    profiles, manifest = assemble_waveform_profiles(waveform_scope, target, policy,
                                                    baseline_manifest_sha256=baseline_manifest_sha256)
    print('Waveform artifact verified and profiles assembled', flush=True)
    target_id = manifest['target_observation_id']
    cache = {'parser_sha256': 'development_scope_not_report_validated', 'archives': []}
    if fleet:
        if manifest.get('qualification_contract') != 'sealed-fleet-waveform-qualification-v1':
            raise ValueError('fleet analysis requires sealed waveform qualification')
        cache['reference_qualification'] = {'qualification_source': 'sealed_fleet_waveform_scope',
                                            'qualification_sha256': manifest['qualification_sha256']}
    else:
        if manifest.get('qualification_contract') is not None:
            raise ValueError('unexpected waveform qualification contract')
        profiles, cache = apply_runtime_qualification((profiles, cache), qualification, qualification_metadata)
    calibrated, families, calibration_members, calibration_manifest = attach_component_calibration(
        (profiles, cache), target_id, policy, config.get('waveform_deviation_weights'))
    print('Waveform component calibration completed', flush=True)
    same_scores, same_coverage, same_members, same_metadata = scan_references(project, target_id, config, calibrated)
    target_ops = eligible_waveforms(target)
    cross_scores, cross_coverage, cross_members, cross_metadata = scan_cross_instrument_fallback(
        project, target_id, set(target_ops.operation_id), config, calibrated, same_coverage, independent=True)
    print('Waveform scoring completed: {} same-instrument and {} pooled results'.format(
        len(same_scores), len(cross_scores)), flush=True)
    # Use the pipeline's single full-family adjustment before ranking either
    # view. The two reference populations overlap and must not be adjusted or
    # shortlisted independently.
    same_scores, cross_scores, background_manifest = finalize_historical_tests(
        same_scores, cross_scores, alpha=config.get('historical_fdr_alpha', .05),
        family_id=target_id,
        pooled_sensor_comparability_policy=config.get('pooled_sensor_comparability_policy', 'verified_only'))
    same_run = build_scoped_same_run(parsed, barcode_calls, calibrated, same_scores, same_coverage, config)
    trigger = None
    if barcode_calls is not None and not barcode_calls.empty:
        target_qualification = qualification.loc[qualification.observation_id.eq(target_id)]
        criterion = target_qualification.iloc[0].to_dict() if len(target_qualification) == 1 else None
        trigger = diagnostic_trigger(barcode_calls, outcome[0], config, criterion,
                                     run_mode=parsed['row'].get('planned_run.object_run_type'))
    metric_result = None
    image_gallery = None
    diagnostic_status = 'not_requested_by_screen'
    if trigger and (trigger.get('below_chip_lane_read_criterion') or trigger.get('low_outcomes')):
        if diagnostic_scope is None:
            diagnostic_status = 'unavailable_missing_diagnostic_scope'
        else:
            from qpm_scoped_diagnostics import analyze_scoped_diagnostics
            try:
                metric_result, image_gallery = analyze_scoped_diagnostics(
                    project, diagnostic_scope, parsed, qualification, workdir,
                    baseline_hash=baseline_manifest_sha256, **(diagnostic_pins or {}))
                diagnostic_status = 'development_unvalidated'
            except (OSError, ValueError, KeyError, TypeError) as exc:
                diagnostic_status = 'unavailable_' + type(exc).__name__
                print('Scoped diagnostic metrics unavailable: {}'.format(type(exc).__name__), flush=True)
    row = parsed['row']
    from qpm_run_metadata import clean_text
    run_metadata = {'observation_id': target_id, 'physical_run_id': row.get('physical_run_id'),
                    'instrument': clean_text(parsed.get('metadata', {}).get('hostname')),
                    'run_date': clean_text(row.get('run_start_time'))[:10],
                    'chip_type': clean_text(row.get('ion_params_00.chip_info_chip_type')),
                    'chip_lane': clean_text(row.get('chip_lane')),
                    'assay_type': clean_text(row.get('global.analysis_application_type')),
                    'run_mode': clean_text(row.get('planned_run.object_run_type')),
                    'run_name': clean_text(parsed.get('inventory', {}).get('run_name'))}
    return {'status': 'development_unvalidated', 'observation_id': target_id,
            'same_run_evidence': same_run, 'qpm_trigger': trigger, 'run_metadata': run_metadata,
            'diagnostic_metrics': metric_result, 'original_images': image_gallery, 'diagnostic_status': diagnostic_status,
            'historical_background_manifest': background_manifest,
            'baseline_manifest_sha256': baseline_manifest_sha256, 'target_operations': len(target_ops),
            'target_waveform_context': target_ops.copy(),
            'target_excluded_traces': target.loc[~target.index.isin(target_ops.index)].copy(),
            'qualification': qualification, 'outcome': outcome, 'barcode_calls': barcode_calls, 'calibration_families': families,
            'volume_proxies': volume_proxies, 'volume_metadata': volume_metadata,
            'calibration_members': calibration_members, 'calibration_manifest': calibration_manifest,
            'same_scores': same_scores, 'same_coverage': same_coverage, 'same_members': same_members,
            'same_metadata': same_metadata, 'pooled_scores': cross_scores, 'pooled_coverage': cross_coverage,
            'pooled_members': cross_members, 'pooled_metadata': cross_metadata}
