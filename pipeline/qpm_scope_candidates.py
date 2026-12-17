"""Conservative candidate selection for a target's physical QPM settings.

This selects a superset for both same- and cross-instrument waveform analysis.
It is not a complete reference package: outcome cohorts, calibration inputs,
model resources, archive provenance and report integration are separate.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from qpm_trace_quality import eligible_waveforms
from qpm_waveform_reference import PHYSICAL_KEYS, PROFILE_COLUMNS, prepare_reference_pool

TARGET_CONTEXT_FIELDS = [
    'observation_id', 'physical_run_id', 'instrument_id', 'run_start_time',
    'pipette', 'operation', 'programmed_volume_ul', 'pressure_unit',
    'liquid_class_fingerprint', 'container_geometry_fingerprint',
    'deck_geometry_fingerprint', 'command_settings_fingerprint',
    'command_context_status', 'container_model', 'location', 'chip_type',
    'qpm_waveform_eligible',
]


def export_target_scope_context(target_profiles: pd.DataFrame):
    """Create a minimal, untrusted matching request without waveform values.

    This is a development contract; it is not sufficient for report generation
    and does not authenticate the submitting instrument.
    """
    import json
    missing = set(TARGET_CONTEXT_FIELDS) - set(target_profiles.columns)
    if missing:
        raise ValueError('missing target context fields: ' + ', '.join(sorted(missing)))
    target = eligible_waveforms(target_profiles).copy()
    if (target.empty or target.observation_id.isna().any() or target.observation_id.nunique() != 1
            or target.physical_run_id.isna().any() or target.physical_run_id.nunique() != 1
            or target.instrument_id.isna().any() or target.instrument_id.nunique() != 1
            or target.run_start_time.isna().any() or target.run_start_time.nunique() != 1):
        raise ValueError('target context must identify one observation, physical run, instrument and run time')
    target = target[target.command_context_status.eq('command_verified')]
    if target.empty:
        raise ValueError('target has no verified command contexts')
    rows = json.loads(target[TARGET_CONTEXT_FIELDS].drop_duplicates().to_json(orient='records', date_format='iso'))
    payload = {'schema': 'qpm-target-waveform-context-v1', 'matching_contexts': rows}
    if len(json.dumps(payload, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()) > 1024 * 1024:
        raise ValueError('target context exceeds request limit')
    return payload


def import_target_scope_context(payload):
    """Validate the shape of a development matching request; caller authenticates it."""
    if not isinstance(payload, dict) or set(payload) != {'schema', 'matching_contexts'} or payload['schema'] != 'qpm-target-waveform-context-v1':
        raise ValueError('invalid target context schema')
    rows = payload['matching_contexts']
    if not isinstance(rows, list) or not rows or len(rows) > 10000:
        raise ValueError('invalid target context count')
    if any(not isinstance(row, dict) or set(row) != set(TARGET_CONTEXT_FIELDS) for row in rows):
        raise ValueError('invalid target context fields')
    frame = pd.DataFrame(rows, columns=TARGET_CONTEXT_FIELDS)
    text_fields = [name for name in TARGET_CONTEXT_FIELDS if name not in {'programmed_volume_ul', 'qpm_waveform_eligible'}]
    if any(value is not None and (not isinstance(value, str) or len(value) > 256)
           for name in text_fields for value in frame[name]):
        raise ValueError('invalid target context text')
    if any(frame[name].isna().any() or frame[name].nunique() != 1 for name in
           ['observation_id', 'physical_run_id', 'instrument_id', 'run_start_time']):
        raise ValueError('target context identity is ambiguous')
    if any(not frame[name].iloc[0] for name in ['observation_id', 'physical_run_id', 'instrument_id', 'run_start_time']):
        raise ValueError('target context identity is missing')
    if not frame.command_context_status.eq('command_verified').all() or any(value is not True for value in frame.qpm_waveform_eligible):
        raise ValueError('target context contains unverified operations')
    if any(isinstance(value, bool) or not isinstance(value, (int, float)) for value in frame.programmed_volume_ul):
        raise ValueError('target context contains invalid volumes')
    volume = pd.to_numeric(frame.programmed_volume_ul, errors='coerce')
    if not np.isfinite(volume).all() or not volume.gt(0).all():
        raise ValueError('target context contains invalid volumes')
    if pd.to_datetime(frame.run_start_time, utc=True, errors='coerce').isna().any():
        raise ValueError('target context contains an invalid run time')
    return frame


def select_waveform_candidates_for_target(profiles: pd.DataFrame, target_profiles: pd.DataFrame, policy: dict):
    """Select prior waveform candidates for a separately supplied target.

    Matching omits instrument identity to preserve the pooled cross-instrument
    population; the existing scorer later distinguishes reference scopes.
    All other physical settings are exact. The established parser and quality
    guard must have produced `profiles` before this function is called.
    """
    if policy.get('time_policy') != 'prior_only':
        raise ValueError('scoped delivery requires the prior-only time policy')
    needed = set(PHYSICAL_KEYS) - {'chip_fluidic_context'}
    needed.update({'observation_id', 'physical_run_id', 'run_start_time', 'command_context_status',
                   'container_model', 'location', 'chip_type'})
    def prepared(frame, *, historical):
        required = needed | ({'reference_eligible'} if historical else set())
        missing = required - set(frame.columns)
        if missing:
            raise ValueError('missing profile columns: ' + ', '.join(sorted(missing)))
        qpm = eligible_waveforms(frame).copy()
        coupler = qpm['container_model'].fillna('').str.contains('chipCoupler', case=False) | qpm['location'].fillna('').str.contains('chip_coupler', case=False)
        qpm['chip_fluidic_context'] = 'not_chip_contact'
        if policy.get('chip_context_for_coupler', True):
            qpm.loc[coupler, 'chip_fluidic_context'] = qpm.loc[coupler, 'chip_type'].fillna('missing_chip_context').astype(str)
        return qpm
    qpm = prepared(profiles, historical=True)
    target = prepared(target_profiles, historical=False)
    if (target.empty or target.observation_id.isna().any() or target.observation_id.nunique() != 1
            or target.physical_run_id.isna().any() or target.physical_run_id.nunique() != 1):
        raise ValueError('target must have one known physical run and at least one eligible waveform')
    if target.run_start_time.isna().any() or target.run_start_time.nunique() != 1:
        raise ValueError('target must have one known run time')
    target = target[target.command_context_status.eq('command_verified') & target.chip_fluidic_context.ne('missing_chip_context')]
    if target.empty:
        raise ValueError('no target operations have verified matching settings')
    pool = prepare_reference_pool(qpm, target.iloc[0], policy)
    keys = [k for k in PHYSICAL_KEYS if k != 'instrument_id']
    requested = target[keys].drop_duplicates()
    candidates = pool.merge(requested, on=keys, how='inner', validate='many_to_one')
    candidates.attrs['scope_contract'] = 'physical-settings-superset-v1'
    candidates.attrs['target_physical_run_id'] = target.iloc[0]['physical_run_id']
    return candidates


def select_waveform_candidates(profiles: pd.DataFrame, observation_id: str, policy: dict):
    """Select candidates when the target is already present in the input table."""
    # Keep the time-policy check before column access for consistent failures.
    if policy.get('time_policy') != 'prior_only':
        raise ValueError('scoped delivery requires the prior-only time policy')
    if 'observation_id' not in profiles:
        raise ValueError('missing profile columns: observation_id')
    return select_waveform_candidates_for_target(profiles, profiles[profiles.observation_id.eq(observation_id)], policy)


def write_waveform_scope(profiles: pd.DataFrame, observation_id: str, policy: dict,
                         output_dir, *, bank_manifest_sha256: str, target_profiles=None):
    """Write an experimental waveform-only scope with pinned provenance.

    The output is deliberately not marked validated and is not a complete
    QPM reference bank. It must not be used for instrument reporting until
    the full package format and parity checks are implemented.
    """
    import hashlib
    import json
    from pathlib import Path
    import re

    if not re.fullmatch(r'[0-9a-f]{64}', bank_manifest_sha256):
        raise ValueError('a baseline manifest SHA-256 is required')
    required = set(PROFILE_COLUMNS) | {'operation_id', 'operation_index', 'archive_id'}
    missing = required - set(profiles.columns)
    if missing:
        raise ValueError('scope source lacks scoring fields: ' + ', '.join(sorted(missing)))
    if target_profiles is None:
        selected = select_waveform_candidates(profiles, observation_id, policy)
    else:
        if 'observation_id' not in target_profiles or not target_profiles.observation_id.eq(observation_id).all():
            raise ValueError('target profiles do not match the requested observation')
        selected = select_waveform_candidates_for_target(profiles, target_profiles, policy)
    if not np.isfinite(selected[PROFILE_COLUMNS].to_numpy(dtype=float)).all():
        raise ValueError('scope contains nonfinite waveform scoring fields')
    output = Path(output_dir)
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    waveform = output / 'waveform_candidates.parquet'
    selected.to_parquet(waveform, index=False)
    digest = hashlib.sha256()
    with waveform.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            digest.update(block)
    metadata = {
        'schema': 'qpm-waveform-candidate-scope-v1',
        'status': 'development_unvalidated',
        'target_observation_id': observation_id,
        'target_physical_run_id': selected.attrs['target_physical_run_id'],
        'baseline_manifest_sha256': bank_manifest_sha256,
        'policy_sha256': hashlib.sha256(json.dumps(policy, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest(),
        'waveform_candidate_rows': len(selected),
        'candidate_physical_runs': int(selected.physical_run_id.nunique()),
        'command_elapsed_fields_present': 'command_elapsed_verified' in selected.columns,
        'files': {'waveform_candidates.parquet': {'sha256': digest.hexdigest(), 'size_bytes': waveform.stat().st_size}},
        'limitations': ['waveform candidates only', 'not a complete reference package', 'not validated for instrument reporting'],
    }
    (output / 'scope_manifest.json').write_text(json.dumps(metadata, indent=2, allow_nan=False))
    return metadata
