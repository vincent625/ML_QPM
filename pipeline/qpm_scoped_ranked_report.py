"""Render the pipeline's historical ranking for an explicitly scoped preview.

This does not create barcode-path evidence or certify scoped report parity.
"""
from pathlib import Path
import html

from qpm_v30_ranking import H_FIELDS, rank_scope
from qpm_v30_visual import evidence_block


def prepare_scoped_ranking(analysis, output_dir, *, dropout, low):
    root = Path(output_dir) / 'ranked-historical-evidence'
    root.mkdir(mode=0o700, parents=True, exist_ok=False)
    target = analysis['target_waveform_context']
    for name, key, coverage_key in (
        ('same_instrument', 'same_scores', 'same_coverage'),
        ('cross_instrument', 'pooled_scores', 'pooled_coverage'),
    ):
        scores = analysis[key].copy()
        # The pooled scorer returns matching results, but omits some target
        # operation and quality fields required by the shared ranking engine.
        fields = [x for x in H_FIELDS if x in target.columns and x not in scores.columns]
        if fields and len(scores):
            scores = scores.merge(target[['operation_id', *fields]], on='operation_id', how='left', validate='one_to_one')
        scores.to_parquet(root / f'qpm_baseline_{name}_waveforms.parquet', index=False)
        analysis[coverage_key].to_csv(root / f'qpm_baseline_{name}_coverage.csv', index=False)
    excluded = analysis.get('target_excluded_traces')
    if excluded is None:
        raise ValueError('target trace exclusions are required for complete scoped ranking')
    excluded.to_csv(root / 'qpm_excluded_traces.csv', index=False)
    same_run = analysis.get('same_run_evidence') or {}
    if dropout and same_run.get('enabled') is not True:
        raise ValueError('barcode-path evidence has not been verified')
    if dropout:
        same_run['mapped'].to_parquet(root / 'qpm_operation_ledger.parquet', index=False)
        same_run['evidence'].to_csv(root / 'qpm_step_evidence.csv', index=False)
    result = rank_scope(root, dropout=dropout, low=low, audit_path=root / 'qpm_dual_rank_audit.csv.gz')
    return root, result


def render_scoped_historical_evidence(analysis, output_dir):
    same_run = analysis.get('same_run_evidence') or {}
    dropout = same_run.get('enabled') is True
    _, result = prepare_scoped_ranking(analysis, output_dir, dropout=dropout, low=True)
    same_markup = ('<h3>Barcode-path waveform evidence</h3>' + evidence_block(result['dropout']) if dropout else
                   '<p>Same-run barcode-path evidence: ' + html.escape(str(same_run.get('reason', 'unavailable'))) + '</p>')
    return same_markup + evidence_block(result['low'], low=True)
