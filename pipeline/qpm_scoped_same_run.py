"""Build pipeline same-run path evidence from the locally verified target CSA."""
from pathlib import Path

import pandas as pd

from plot_dropout_workflow_curves import positional_mapping
from qpm_dropout_plugin import map_operations_to_paths, summarize_step_evidence
from qpm_internal_comparison import internal_operation_frame
from qpm_run_mode_policy import barcode_qpm_policy


def build_scoped_same_run(parsed, barcode_calls, calibrated, same_scores, same_coverage, config):
    policy = barcode_qpm_policy(parsed['row'].get('planned_run.object_run_type'))
    result = {'status': policy['status'], 'reason': policy['reason'], 'enabled': False,
              'mapped': pd.DataFrame(), 'evidence': pd.DataFrame()}
    if not policy['enabled'] or barcode_calls is None or barcode_calls.empty:
        return result
    if not barcode_calls['path_status'].eq('failed').any():
        result.update(status='no_low_yield_candidate', reason='No low-yield barcode path was identified.')
        return result
    try:
        manifest = parsed['manifest']
        archive = Path(manifest['local_path']).resolve(strict=True)
        if manifest.get('state') != 'already_present':
            raise ValueError('Target archive provenance is unresolved')
        mapping = positional_mapping(parsed['row']['observation_id'], archive)
        lineage = barcode_calls.merge(mapping, on=['observation_id', 'planned_order'], how='left', validate='many_to_one')
        scores = internal_operation_frame(calibrated[0], parsed['row']['observation_id'], same_scores, same_coverage)
        mapped, evidence = [], []
        for material in ('DNA', 'RNA'):
            calls = lineage[lineage['material_type'].eq(material) & lineage['path_status'].eq('failed')]
            if calls.empty or scores.empty:
                continue
            paths, _ = map_operations_to_paths(scores, lineage, material, config)
            if not paths.empty:
                mapped.append(paths)
                evidence.append(summarize_step_evidence(paths, material, config))
        result.update(status='evaluated' if mapped else 'unresolved_no_verified_path_mapping',
                      reason='Same-run path evidence follows the pipeline mapping and replication rules.' if mapped
                             else 'No verified affected path could be mapped to target operations.',
                      enabled=bool(mapped), mapped=pd.concat(mapped, ignore_index=True) if mapped else pd.DataFrame(),
                      evidence=pd.concat(evidence, ignore_index=True) if evidence else pd.DataFrame())
    except (OSError, ValueError, KeyError, TypeError) as exc:
        result.update(status='unresolved_same_run_evidence', reason=type(exc).__name__)
    return result
