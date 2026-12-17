"""Validate a development subset of a trusted nominal-volume study.

Model deserialization is permitted only for explicitly trusted, hash-pinned
artifacts. This helper does not authenticate a server or authorize reports.
"""
import hashlib
import json
from pathlib import Path
import re
from qpm_trace_quality import eligible_waveforms

METADATA = {'analysis_run_log.json', 'artifact_validation.json', 'training_run_membership.parquet',
            'inference_context_scope.parquet', 'model_performance.csv'}


def _digest(path):
    result = hashlib.sha256()
    with path.open('rb') as source:
        for block in iter(lambda: source.read(1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


def validate_model_scope(scope, target, *, baseline_manifest_sha256):
    if not re.fullmatch(r'[0-9a-f]{64}', baseline_manifest_sha256):
        raise ValueError('invalid expected baseline manifest hash')
    scope = Path(scope).resolve(strict=True)
    path = scope / 'model_scope_manifest.json'
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 1024 * 1024:
        raise ValueError('invalid model scope manifest')
    manifest = json.loads(path.read_text())
    if (manifest.get('schema') != 'qpm-nominal-model-scope-v1'
            or manifest.get('status') != 'development_unvalidated'
            or manifest.get('baseline_manifest_sha256') != baseline_manifest_sha256):
        raise ValueError('model scope provenance mismatch')
    if (target.empty or target.observation_id.nunique(dropna=False) != 1
            or target.physical_run_id.nunique(dropna=False) != 1
            or target.observation_id.iloc[0] != manifest.get('target_observation_id')
            or target.physical_run_id.iloc[0] != manifest.get('target_physical_run_id')):
        raise ValueError('model scope target mismatch')
    files = manifest.get('files')
    if not isinstance(files, dict) or not METADATA <= set(files):
        raise ValueError('model scope metadata missing')
    for name, record in files.items():
        relative = Path(name)
        if relative.is_absolute() or '..' in relative.parts:
            raise ValueError('invalid model scope path')
        file = scope / relative
        resolved = file.resolve(strict=True)
        if (file.is_symlink() or not resolved.is_relative_to(scope) or not resolved.is_file()
                or resolved.stat().st_size != record.get('size_bytes') or _digest(resolved) != record.get('sha256')):
            raise ValueError('model scope artifact integrity failure')
    if (_digest(scope / 'analysis_run_log.json') != manifest.get('study_log_sha256')
            or _digest(scope / 'artifact_validation.json') != manifest.get('study_validation_sha256')):
        raise ValueError('model study seal mismatch')
    log = json.loads((scope / 'analysis_run_log.json').read_text())
    seal = json.loads((scope / 'artifact_validation.json').read_text())
    if log.get('format_version') != 'all-operations-nominal-v1' or seal.get('status') != 'passed':
        raise ValueError('model study is not validated')
    matching = eligible_waveforms(target)
    matching = matching[matching.command_context_status.eq('command_verified')]
    keys = set(matching[['liquid_class_fingerprint', 'pipette', 'operation', 'pressure_unit']].itertuples(index=False, name=None))
    selected = [r for r in log['models'] if r.get('deployment_eligible') is True and
                tuple(r.get(k) for k in ('liquid_class_fingerprint', 'pipette', 'operation', 'pressure_unit')) in keys]
    names = [r['path'] for r in selected]
    if len(set(names)) != len(names) or set(files) != METADATA | set(names) or len(names) != manifest.get('selected_model_count'):
        raise ValueError('model scope does not match target tasks')
    for name in METADATA - {'artifact_validation.json'}:
        if seal.get('artifact_sha256', {}).get(name) != files[name]['sha256']:
            raise ValueError('model study metadata is not sealed')
    for record in selected:
        name = record['path']
        if seal.get('artifact_sha256', {}).get(name) != record['sha256'] or files[name]['sha256'] != record['sha256']:
            raise ValueError('model artifact is not sealed')
    return {'study_path': str(scope), 'analysis_run_log_sha256': manifest['study_log_sha256'],
            'artifact_validation_sha256': manifest['study_validation_sha256'],
            'label_basis': 'nominal_command_not_measured_delivery', 'actual_volume_prediction_validated': False}
