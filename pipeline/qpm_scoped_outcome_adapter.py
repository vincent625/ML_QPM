"""Development-only reconstruction of a target's outcome-cohort project.

The retained historical cohort permits the existing qualification and outcome
benchmark code to run, but this is not a complete diagnostic reference bank.
"""
import hashlib
import json
from pathlib import Path
import re
import shutil

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from outcome_reference import PANEL_COLUMNS, SOURCES, normalize
from run_manual_csa_plugin import manual_target_physical_runs

FILES = (
    'csa_ml_dataset.parquet',
    'qpm_failure_examples/dna_rna_barcode_counts.csv',
    'qpm_failure_examples/dna_rna_balance_by_run.csv',
    'outcome_reference_policy.json',
    'reference_qualification_policy.json',
    'qpm_waveform_reference_policy.json',
    'qpm_dropout_plugin_config.json',
    'known_low_performance_runs.csv',
    'known_low_performance_runs_manifest.json',
)


def _digest(path):
    result = hashlib.sha256()
    with path.open('rb') as source:
        for block in iter(lambda: source.read(1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


def assemble_outcome_project(scope, parsed, output, *, baseline_manifest_sha256):
    """Create an isolated project; the target must come from the local parser."""
    if not re.fullmatch(r'[0-9a-f]{64}', baseline_manifest_sha256):
        raise ValueError('invalid expected baseline manifest hash')
    scope = Path(scope).resolve(strict=True)
    manifest_path = scope / 'outcome_scope_manifest.json'
    if manifest_path.is_symlink() or not manifest_path.is_file() or manifest_path.stat().st_size > 1024 * 1024:
        raise ValueError('invalid outcome scope manifest')
    manifest = json.loads(manifest_path.read_text())
    fleet = manifest.get('qualification_contract') == 'sealed-fleet-base-qualification-v1'
    names = FILES + (('csa_reference_qualification.csv',) if fleet else ())
    metric_contract = manifest.get('metric_peer_contract')
    if metric_contract in ('sealed-fleet-source-metrics-v1', 'sealed-fleet-source-metrics-v2') and fleet:
        names += ('metric_peer_registry.json', 'metric_peer_records.jsonl')
        if metric_contract.endswith('-v2'):
            names += ('waveform_reference_qualification.csv',)
    elif metric_contract is not None:
        raise ValueError('unsupported metric peer scope contract')
    if (manifest.get('schema') != 'qpm-outcome-cohort-scope-v1'
            or manifest.get('status') != 'development_unvalidated'
            or manifest.get('baseline_manifest_sha256') != baseline_manifest_sha256
            or set(manifest.get('files', {})) != set(names)
            or (manifest.get('qualification_contract') is not None and not fleet)):
        raise ValueError('outcome scope provenance mismatch')
    for name in names:
        path = scope / name
        resolved = path.resolve(strict=True)
        record = manifest['files'][name]
        if (path.is_symlink() or not resolved.is_relative_to(scope) or not resolved.is_file()
                or resolved.stat().st_size != record.get('size_bytes') or _digest(resolved) != record.get('sha256')):
            raise ValueError('outcome scope artifact integrity failure')
    target = dict(parsed['row'])
    if any(not target.get(name) for name in ['observation_id', 'physical_run_id', 'instrument_id', 'archive_id']):
        raise ValueError('target identity is incomplete')
    fields = ['observation_id', 'physical_run_id', 'instrument_id', 'archive_id', 'chip_lane', 'run_start_time',
              'total_reads', 'mean_read_length_bp', 'raw_read_accuracy_pct', *SOURCES.values(), *PANEL_COLUMNS]
    schema_names = pq.read_schema(scope / 'csa_ml_dataset.parquet').names
    if metric_contract and 'archive_sha256' in schema_names:
        fields.append('archive_sha256')
    if 'analysis_lane_scope' in schema_names:
        fields.append('analysis_lane_scope')
    core = pd.read_parquet(scope / 'csa_ml_dataset.parquet', columns=fields)
    if 'analysis_lane_scope' not in core:
        core['analysis_lane_scope'] = 'single_lane'
    excluded = manual_target_physical_runs(core, [parsed])
    bars = pd.read_csv(scope / 'qpm_failure_examples/dna_rna_barcode_counts.csv')
    balance = pd.read_csv(scope / 'qpm_failure_examples/dna_rna_balance_by_run.csv')
    removed_observations = set(core.loc[core.physical_run_id.isin(excluded), 'observation_id'])
    core = core[~core.physical_run_id.isin(excluded)].copy()
    bars = bars[~bars.physical_run_id.isin(excluded)].copy()
    balance = balance[~balance.observation_id.isin(removed_observations)].copy()
    for name in [*SOURCES.values(), *PANEL_COLUMNS]:
        if isinstance(target.get(name), (bool, np.bool_)):
            target[name] = str(bool(target[name]))
    core = pd.concat([core, pd.DataFrame([target])], ignore_index=True)
    for name in [*SOURCES.values(), *PANEL_COLUMNS]:
        core[name] = core[name].map(normalize)
    output = Path(output)
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    (output / 'qpm_failure_examples').mkdir(mode=0o700)
    core.to_parquet(output / 'csa_ml_dataset.parquet', index=False)
    pd.concat([bars, parsed['barcodes']], ignore_index=True).to_csv(output / 'qpm_failure_examples/dna_rna_barcode_counts.csv', index=False)
    pd.concat([balance, pd.DataFrame([parsed['balance']])], ignore_index=True).to_csv(output / 'qpm_failure_examples/dna_rna_balance_by_run.csv', index=False)
    for name in FILES[3:]:
        shutil.copyfile(scope / name, output / name)
    config = json.loads((output / 'qpm_dropout_plugin_config.json').read_text())
    fleet_flag = config.pop('combined_fleet_release', False)
    if not isinstance(fleet_flag, bool) or fleet_flag != fleet:
        raise ValueError('fleet configuration and qualification contract disagree')
    if fleet:
        shutil.copyfile(scope / 'csa_reference_qualification.csv', output / 'csa_reference_qualification.csv')
    if metric_contract:
        for name in set(names) & {'metric_peer_registry.json', 'metric_peer_records.jsonl', 'waveform_reference_qualification.csv'}:
            shutil.copyfile(scope / name, output / name)
    config['reference_low_performance_exclusions'] = str((output / 'known_low_performance_runs.csv').resolve())
    if target.get('analysis_lane_scope') == 'combined_multilane':
        config.setdefault('outcome_reference_policy_overrides', {})['extra_match_columns'] = ['analysis_lane_scope']
    (output / 'case_config.json').write_text(json.dumps(config, indent=2))
    return output, manifest
