"""Verify and join the frozen flow-rate extraction to the December fleet.

The source job recorded archive IDs, not SHA-256 in each flow CSV row. Pin the
exact output, its direct-extraction ledger, and the bank against which it ran.
Verify every legacy value against its separate Parquet projection and original
archive-hash log. Never infer an absent value from a sibling or from lane labels.
"""
from collections import Counter
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import re

PROJECT = Path(__file__).resolve().parents[2]
BANK = '3bc0ad1c4e615114e3e8bdd4923ada733849d6b3c18a074590d4c52b2f69c78a'
STUDY = 'sequencing_flow_vs_reads_20261215'
CACHE = 'expanded_csa_outcomes_20261027'
PINNED = {
    STUDY + '/flow_numeric.csv': 'b2a143e9e272a5365560a05bd470d306fabb21e1e2ab580437db61db2a6e2855',
    STUDY + '/additional_observations.csv': '365234e7823b9b4ee96bda5ed5c53557591337df7a9c949c499448257fda13f6',
    STUDY + '/extract.py': 'd62aa80351c80e95a423862674b7b5151a9eb167865f9d4c431fa7991bfe089f',
    CACHE + '/extraction_log.json': 'c73caaac70e5ceb0d526c6b68a3607055ab9586535ce813ae3b53057f5584df4',
}
PREFIX = 'plugin.valkyrie_workflow.structured.results_flow_rate_'


def _need(cond, msg):
    if not cond:
        raise ValueError('Flow input: ' + msg)


def _bytes(path, digest=None):
    _need(path.is_file() and path.resolve() == path, 'missing or indirect ' + path.name)
    data = path.read_bytes()
    if digest is not None:
        _need(hashlib.sha256(data).hexdigest() == digest, 'digest mismatch: ' + path.name)
    return data


def _index(rows, field='observation_id'):
    result = {}
    for row in rows:
        key = row[field]
        _need(key and key not in result, 'missing or duplicate ' + field)
        result[key] = row
    return result


def _csv(data, field='observation_id'):
    return _index(csv.DictReader(io.StringIO(data.decode('utf-8'))), field)


def _legacy(path):
    import pyarrow.parquet as pq
    _need(path.is_file() and path.resolve() == path, 'missing or indirect numerical cache')
    fields = ['observation_id', 'archive_id', 'physical_run_id', PREFIX+'mean', PREFIX+'true_active']
    return _index(pq.ParquetFile(path).read(columns=fields).to_pylist(), 'archive_id')


def _number(raw):
    if raw in ('', None):
        return None
    _need(not isinstance(raw, bool) and math.isfinite(float(raw)), 'non-finite measurement')
    return float(raw)


def _lanes(raw):
    value = _number(raw)
    _need(value in (None, 1, 2, 3, 4), 'unexpected lane count')
    return None if value is None else int(value)


def _join(roster, qual, transfer, values, direct, cache, hashes):
    _need(roster.keys() == qual.keys() == values.keys() and direct.keys() <= roster.keys(),
          'incomplete or extraneous observations')
    output = {}
    for oid, row in roster.items():
        aid, sha, pid = row['archive_id'], row['archive_sha256'], row['physical_run_id']
        q, v = qual[oid], values[oid]
        _need(re.fullmatch('obs_[a-f0-9]{12}', oid) and re.fullmatch('[a-f0-9]{64}', sha)
              and pid and q['physical_run_id'] == pid and q['archive_id'] == v['archive_id'] == aid
              and transfer.get(aid, {}).get('sha256') == sha, 'invalid run/archive lineage')
        mean, active = _number(v['mean']), _lanes(v['true_active'])
        if oid in direct:  # Includes independent spot checks of cached rows.
            _need(direct[oid] == dict(v, origin='archive'), 'direct extraction disagreement')
        if v['origin'] == 'numeric_cache':
            old = cache.get(aid)
            _need(old and old['observation_id'] == oid and old['physical_run_id'] == pid
                  and hashes.get(aid) == sha, 'legacy archive lineage mismatch')
            _need(_number(old[PREFIX+'mean']) == mean and _lanes(old[PREFIX+'true_active']) == active,
                  'legacy numeric projection disagreement')
        else:
            _need(v['origin'] == 'archive' and oid in direct, 'direct extraction not verified')
        status = v['status']
        if status == 'ok':
            # The original CSV assigned status on outlier percentage, not mean.
            if mean is None:
                status = 'invalid_mean'
            elif active is None:
                status = 'invalid_active_lanes'
            else:
                avg = _number(v['avg_per_lane'])
                _need(avg is not None and math.isclose(mean/active, avg, rel_tol=1e-10),
                      'normalized mean disagrees with source')
        else:
            _need(status in ('no_cached_metric', 'no_workflow_results') and mean is None and active is None,
                  'inconsistent or unrecognized extraction status')
        analyzed = _lanes(q['evaluated_lane_count'])
        tokens = q['evaluated_lane_tokens'].split('_') if q['evaluated_lane_tokens'] else []
        _need(len(tokens) == len(set(tokens)) == (analyzed or 0) and set(tokens) <= set('1234'),
              'analyzed lane metadata mismatch')
        output[oid] = dict(archive_sha256=sha, physical_run_id=pid, mean=mean, active_lanes=active,
                           analyzed_lanes=analyzed, status=status)
    return output


def load_inputs():
    """One source-bound record per retained observation; run once per fleet job."""
    bank = PROJECT.parent/'reference_banks'/'20261201_fleet_combined'
    pointer = json.loads(_bytes(PROJECT/'active_reference_bank.json'))
    _need(pointer['bank_path'] == str(bank) and pointer['manifest_sha256'] == BANK,
          'active bank differs from extraction')
    manifest = json.loads(_bytes(bank/'reference_bank_manifest.json', BANK))
    _need(manifest['validation_status'] == 'passed' and manifest['bank_id'] == bank.name,
          'unvalidated bank')
    def table(name, key='observation_id'):
        return _csv(_bytes(bank/name, manifest['artifacts'][name]['sha256']), key)
    pinned = {name: _bytes(PROJECT/name, digest) for name, digest in PINNED.items()}
    records = _join(
        table('reference_observations.csv'), table('csa_reference_qualification.csv'),
        table('csa_transfer_manifest.csv', 'archive_id'),
        _csv(pinned[STUDY+'/flow_numeric.csv']), _csv(pinned[STUDY+'/additional_observations.csv']),
        _legacy(PROJECT/CACHE/'training_dataset.parquet'),
        json.loads(pinned[CACHE+'/extraction_log.json'])['archive_hashes'])
    _need(len(records) == manifest['observations'] and
          len({v['physical_run_id'] for v in records.values()}) == manifest['physical_runs'],
          'fleet coverage mismatch')
    return records


if __name__ == '__main__':
    print(Counter(row['status'] for row in load_inputs().values()))
