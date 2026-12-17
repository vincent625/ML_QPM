"""Diagnostic metrics and target-original images using pinned development scopes."""
import csv
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import re
import shutil

from qpm_native_image_bank import build_gallery
from qpm_v30_metrics import compare_metrics, load_metric_context


def _digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def analyze_scoped_diagnostics(project, scope, parsed, qualification, workdir, *, baseline_hash, validation_hash,
                               inventory_hash, guard_hash):
    """Evaluate the pipeline metrics without treating absent peer images as normal."""
    scope = Path(scope).resolve(strict=True)
    m = json.loads((scope / 'diagnostic_scope_manifest.json').read_text())
    pins = (validation_hash, inventory_hash, guard_hash, baseline_hash)
    if any(not isinstance(x, str) or not re.fullmatch(r'[0-9a-f]{64}', x) for x in pins):
        raise ValueError('independent diagnostic provenance pins are required')
    names = {'feature_rankings.csv', 'model_performance.csv', 'training_dataset.parquet', 'extraction_log.json',
             'validation.json', 'plugin_inventory.csv', 'rawtrace_guard.csv'}
    if (m.get('schema') != 'qpm-diagnostic-study-scope-v1' or m.get('status') != 'development_unvalidated'
            or m.get('baseline_manifest_sha256') != baseline_hash or m.get('study_validation_sha256') != validation_hash
            or m.get('image_resource_contract') != 'pinned-image-resources-v1' or set(m.get('files', {})) != names):
        raise ValueError('diagnostic scope provenance mismatch')
    for name in names:
        p = scope / name; rec = m['files'][name]
        if p.is_symlink() or not p.is_file() or p.stat().st_size != rec.get('size_bytes') or _digest(p) != rec.get('sha256'):
            raise ValueError('diagnostic scope artifact integrity failure')
    if (_digest(scope/'validation.json') != validation_hash or _digest(scope/'plugin_inventory.csv') != inventory_hash
            or _digest(scope/'rawtrace_guard.csv') != guard_hash):
        raise ValueError('diagnostic resource pin mismatch')
    validation = json.loads((scope/'validation.json').read_text())
    registry = json.loads((Path(project)/'metric_peer_registry.json').read_text())
    if (validation.get('passed') is not True or registry.get('bank_id') != m.get('bank_id')
            or registry.get('rankings_sha256') != _digest(scope/'feature_rankings.csv')
            or validation.get('artifact_sha256', {}).get('training_dataset.parquet') != m.get('source_training_sha256')
            or any(validation.get('artifact_sha256', {}).get(name) != _digest(scope/name) for name in
                   ('feature_rankings.csv', 'model_performance.csv', 'extraction_log.json'))):
        raise ValueError('diagnostic study does not match baseline registry')
    bank_id = m.get('bank_id')
    if not isinstance(bank_id, str) or not re.fullmatch(r'[A-Za-z0-9_-]{1,100}', bank_id):
        raise ValueError('invalid diagnostic bank identity')
    project = Path(project).resolve(strict=True)
    required = ['csa_ml_dataset.parquet', 'waveform_reference_qualification.csv', 'metric_peer_registry.json',
                'metric_peer_records.jsonl', 'known_low_performance_runs.csv',
                'qpm_failure_examples/dna_rna_balance_by_run.csv']
    parent = Path(workdir) / 'diagnostic-context'; parent.mkdir(mode=0o700)
    bank = parent / bank_id; bank.mkdir(mode=0o700)
    for name in required:
        src = project / name; dest = bank / name; dest.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        shutil.copyfile(src, dest)
    qualification.to_csv(bank / 'csa_reference_qualification.csv', index=False)
    manifest = parsed['manifest']; source = Path(manifest['local_path']).resolve(strict=True)
    if manifest.get('state') != 'already_present' or _digest(source) != manifest.get('sha256'):
        raise ValueError('target archive digest mismatch')
    with (bank / 'csa_transfer_manifest.csv').open('w', newline='') as out:
        w = csv.DictWriter(out, fieldnames=['archive_id', 'local_path', 'sha256', 'state']); w.writeheader()
        w.writerow({'archive_id': parsed['row']['archive_id'], 'local_path': str(source),
                    'sha256': manifest['sha256'], 'state': 'already_present'})
    ctx = load_metric_context(bank=bank, study=scope, inventory=scope/'plugin_inventory.csv',
                              rawtrace_guard=scope/'rawtrace_guard.csv')
    # The delivered qualification ledger contains only historical donors; its
    # target row cannot certify the current target's lane metadata. Force the
    # pipeline to read target metadata and decode its independently verified CSA.
    target_id = parsed['row']['observation_id']
    ctx = replace(ctx, rows={k: v for k, v in ctx.rows.items() if k != target_id})
    result = compare_metrics(ctx, target_id, target_project=bank, config={})
    gallery = build_gallery(result, report_dir=Path(workdir), target_project=bank, config={}, metric_context=ctx)
    return result, gallery
