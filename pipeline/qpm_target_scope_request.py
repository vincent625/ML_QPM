"""Extract a development waveform-matching request from one local CSA bundle.

No raw waveform values leave this step. The caller must independently establish
the canonical instrument hostname; this module does not authenticate it.
The resulting request alone is not sufficient to generate an analysis report.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import re

import joblib
import numpy as np
import pandas as pd

from qpm_scope_candidates import export_target_scope_context, import_target_scope_context
from qpm_command_elapsed import FIELDS as ELAPSED_FIELDS, extract_archive as extract_elapsed
from qpm_trace_quality import QUALITY_FIELDS, extract_quality
from qpm_waveform_reference import PROFILE_COLUMNS
from run_manual_csa_plugin import parse_target, unpack_inputs


def target_profiles(parsed, quality_rows, elapsed_rows=None):
    """Match the established quality/context rules before exporting settings."""
    waves = parsed['qpm'].copy()
    if waves.empty:
        raise ValueError('target has no QPM operations')
    waves = waves[waves.qpm_available.fillna(False) & waves.programmed_volume_ul.gt(0)
                  & waves.qpm_profile.map(lambda value: len(value) == 32)].copy()
    quality = pd.DataFrame(quality_rows)
    keys = ['archive_id', 'operation_index', 'pipette']
    if not set(keys + ['qpm_waveform_eligible']).issubset(quality.columns):
        raise ValueError('target trace-quality audit is incomplete')
    # The replay writes the waveform table without quality fields, then merges
    # the independently audited table. Do the same for freshly parsed rows.
    waves = waves.drop(columns=QUALITY_FIELDS, errors='ignore')
    waves = waves.merge(quality, on=keys, how='left', validate='one_to_one')
    waves['qpm_waveform_eligible'] = waves.qpm_waveform_eligible.fillna(False)
    context = parsed['context']
    waves = waves.merge(context, on=keys, how='left', validate='one_to_one')
    waves['legacy_liquid_class_index'] = waves['liquid_class_index']
    waves['liquid_class_index'] = waves['command_liquid_class_index']
    mismatch = waves.operation.ne(waves.command_operation) | ~np.isclose(
        waves.programmed_volume_ul, waves.command_volume_ul, equal_nan=False)
    waves.loc[mismatch, 'command_context_status'] = 'command_waveform_alignment_mismatch'
    matrix = np.vstack(waves.qpm_profile.to_numpy()) if not waves.empty else np.empty((0, 32))
    normalized = matrix - np.median(matrix[:, :3], axis=1, keepdims=True)
    waves[PROFILE_COLUMNS] = normalized
    waves = waves.loc[np.isfinite(normalized).all(axis=1)].copy()
    waves['chip_type'] = parsed['row'].get('ion_params_00.chip_info_chip_type')
    waves['location'] = waves['loc'].fillna('unknown')
    for name in ['workflow_stage', 'process_step']:
        waves[name] = waves[name].fillna('unknown')
    waves['programmed_volume_ul'] = waves['programmed_volume_ul'].round(3)
    if elapsed_rows is not None:
        elapsed = pd.DataFrame(elapsed_rows)
        if not set(keys + ELAPSED_FIELDS).issubset(elapsed.columns):
            raise ValueError('target command-elapsed audit is incomplete')
        waves = waves.drop(columns=ELAPSED_FIELDS, errors='ignore')
        waves = waves.merge(elapsed[keys + ELAPSED_FIELDS], on=keys, how='left', validate='one_to_one')
    return waves


def prepare_target(inputs, canonical_hostname, workdir, *, include_parsed=False):
    """Parse one local bundle into minimal request and local scoring profiles."""
    from qpm_instrument_identity import validate_instrument_hostname
    validate_instrument_hostname(canonical_hostname)
    workdir = Path(workdir)
    workdir.mkdir(mode=0o700, parents=True, exist_ok=False)
    baseline = workdir / 'identity'
    baseline.mkdir(mode=0o700)
    with (baseline / 'csa_inventory.csv').open('w', newline='', encoding='utf-8') as out:
        writer = csv.DictWriter(out, fieldnames=['hostname'])
        writer.writeheader()
        writer.writerow({'hostname': canonical_hostname.lower()})
    replay = workdir / 'replay'
    records = unpack_inputs(Path(inputs), replay)
    if len(records) != 1:
        raise ValueError('exactly one CSA input is required')
    record = records[0]
    aid = parse_target(record, baseline, replay)
    # This file is produced in the private work directory by our own parser;
    # never deserialize a joblib object supplied by an instrument or server.
    parsed = joblib.load(replay / (aid + '_parsed.joblib'))
    if parsed['metadata']['hostname'].lower() != canonical_hostname.lower():
        raise ValueError('CSA instrument identity does not match the canonical hostname')
    quality, source = extract_quality(parsed['manifest'])
    if source.get('status') != 'parsed':
        raise ValueError('target trace-quality audit did not complete')
    print('Target trace-quality audit completed', flush=True)
    elapsed, elapsed_source = extract_elapsed(parsed['manifest'])
    if elapsed_source.get('status') != 'parsed' or not elapsed_source.get('archive_hash_verified'):
        raise ValueError('target command-elapsed audit did not complete')
    print('Target command-elapsed audit completed', flush=True)
    profiles = target_profiles(parsed, quality, elapsed)
    payload = export_target_scope_context(profiles)
    import_target_scope_context(payload)
    if include_parsed:
        return payload, profiles, parsed
    return payload, profiles


def prepare_request(inputs, canonical_hostname, workdir):
    """Return the minimal context; target waveforms remain in the local workdir."""
    return prepare_target(inputs, canonical_hostname, workdir)[0]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', type=Path, required=True)
    parser.add_argument('--canonical-hostname', required=True)
    parser.add_argument('--workdir', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    data = prepare_request(args.inputs, args.canonical_hostname, args.workdir)
    fd = os.open(args.output, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    with os.fdopen(fd, 'w', encoding='utf-8') as out:
        json.dump(data, out, sort_keys=True, separators=(',', ':'), allow_nan=False)
