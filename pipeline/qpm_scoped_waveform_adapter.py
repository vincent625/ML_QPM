"""Development adapter for a verified waveform-candidate artifact.

This assembles inputs for the existing waveform scorers only. It does not
provide outcome cohorts, models, archive provenance or a complete report, and
must not be used as a production reference-bank replacement.
"""
import hashlib
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd

from qpm_scope_candidates import select_waveform_candidates_for_target
from qpm_waveform_reference import PROFILE_COLUMNS


def file_sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as source:
        for block in iter(lambda: source.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def assemble_waveform_profiles(scope_dir, target_profiles, policy, *, baseline_manifest_sha256):
    """Validate a target-bound scope and return profiles for waveform scoring.

    The supplied baseline hash must come from an authenticated, independently
    pinned source; a hash in the downloaded scope alone is not authentication.
    """
    if not re.fullmatch(r'[0-9a-f]{64}', baseline_manifest_sha256):
        raise ValueError('invalid expected baseline manifest hash')
    root = Path(scope_dir).resolve(strict=True)
    manifest_path = root / 'scope_manifest.json'
    if manifest_path.is_symlink() or not manifest_path.is_file() or manifest_path.stat().st_size > 1024 * 1024:
        raise ValueError('invalid waveform scope manifest')
    manifest = json.loads(manifest_path.read_text())
    if (manifest.get('schema') != 'qpm-waveform-candidate-scope-v1'
            or manifest.get('status') != 'development_unvalidated'
            or manifest.get('baseline_manifest_sha256') != baseline_manifest_sha256):
        raise ValueError('waveform scope provenance mismatch')
    policy_hash = hashlib.sha256(json.dumps(policy, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()
    if manifest.get('policy_sha256') != policy_hash:
        raise ValueError('waveform scope policy mismatch')
    if (target_profiles.empty or target_profiles.observation_id.nunique(dropna=False) != 1
            or target_profiles.physical_run_id.nunique(dropna=False) != 1
            or target_profiles.observation_id.iloc[0] != manifest.get('target_observation_id')
            or target_profiles.physical_run_id.iloc[0] != manifest.get('target_physical_run_id')):
        raise ValueError('waveform scope target mismatch')
    record = manifest.get('files', {}).get('waveform_candidates.parquet', {})
    source = root / 'waveform_candidates.parquet'
    if (source.is_symlink() or not source.is_file() or source.stat().st_size != record.get('size_bytes')
            or file_sha256(source) != record.get('sha256')):
        raise ValueError('waveform scope artifact integrity failure')
    candidates = pd.read_parquet(source)
    contract = manifest.get('qualification_contract')
    if contract is not None:
        if (contract != 'sealed-fleet-waveform-qualification-v1'
                or not re.fullmatch(r'[0-9a-f]{64}', str(manifest.get('qualification_sha256', '')))
                or 'reference_eligible' not in candidates
                or not candidates.reference_eligible.eq(True).all()):
            raise ValueError('invalid sealed fleet waveform qualification')
    if (len(candidates) != manifest.get('waveform_candidate_rows')
            or candidates.physical_run_id.nunique() != manifest.get('candidate_physical_runs')):
        raise ValueError('waveform scope counts do not match')
    if (not set(PROFILE_COLUMNS).issubset(candidates.columns)
            or not np.isfinite(candidates[PROFILE_COLUMNS].to_numpy(dtype=float)).all()):
        raise ValueError('waveform scope contains invalid profiles')
    selected = select_waveform_candidates_for_target(candidates, target_profiles, policy)
    if (len(selected) != len(candidates) or candidates.operation_id.duplicated().any()
            or set(selected.operation_id) != set(candidates.operation_id)):
        raise ValueError('waveform scope contains invalid or duplicate references')
    profiles = pd.concat([candidates, target_profiles], ignore_index=True)
    if profiles.operation_id.duplicated().any():
        raise ValueError('target and reference operation identities overlap')
    # The scorer derives chip contact for every row. A candidate-only column
    # would otherwise leave missing values on target rows after concatenation.
    return profiles.drop(columns=['chip_fluidic_context'], errors='ignore'), manifest
