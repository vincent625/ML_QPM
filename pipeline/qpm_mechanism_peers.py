"""Read-only, prior-only comparison of reviewed post-run CSA measurements.

The analysis unit is an archive's evaluated scope. Lane summaries in the
reviewed table require every evaluated lane; drift, contrast and middle_g
are run-level descriptors, never attributed to a particular lane.
"""
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import pandas as pd

import qpm_extra_diagnostics as source
import qpm_extra_peers as policy
from qpm_extra_sources import lane_ids

REVIEW = source.ROOT / "all_csa_review_20261216"
REVIEW_SEAL = "49af5be1961c1fc0da03a812021235ee0ff24f00c75dc73efab674e15966e3c8"
EXTRA_SEAL = "27da99e3770860a2496c39449b18df5bcf951f6ab853e20de8d128aabdee51d6"
FIELDS = {
    "nikf": "NIKF_SignalHistograms.lane.summary_zeromer_g_stdv_data",
    "beads": "True_loading.lane.true_bead",
    "loading": "Lane_Diagnostics.lane.loading",
    "edge_center": "edgeEffects.lane.bead_center",
    "drift": "PixelDriftV2.run.w2_drift_prerun_0003_q2",
    "ref_lib": "ref_lib_pct",
    "ref_dimer": "ref_dimer_pct",
}
METRICS = (*FIELDS, *policy.LOW_READ_TAIL)
# Observed tails only. Dimer remains neutral context.
TAIL = {"nikf": "above range", "beads": "below range", "loading": "below range",
        "edge_center": "below range", "drift": "above range", "ref_lib": "below range"}


def input_hashes():
    """Fingerprint the inputs independently from the generated decisions."""
    code = ("qpm_mechanism_peers.py", "qpm_reference_bank.py", *source.CODE)
    paths = [source.ROOT / f for f in code] + [source.INPUT / f for f in source.INPUTS]
    paths += [REVIEW / "extract_validation.json", REVIEW / "plugin_metrics.parquet",
              source.BANK / "reference_bank_manifest.json"]
    return {path.name: source.digest(path) for path in paths}


def _verified(path, expected):
    data = path.read_bytes()
    if sha256(data).hexdigest() != expected:
        raise ValueError(f"Unverified reviewed peer input: {path.name}")
    return data


def build_index():
    """Require the reviewed table, extra signals and ledger from one sealed roster."""
    base = source.peer_index(expected=EXTRA_SEAL)
    seal = json.loads(_verified(REVIEW / "extract_validation.json", REVIEW_SEAL))
    if (seal["bank_sha256"] != source.PIN or seal["mode"] != "all"
            or seal["observations"] != len(base.rows)):
        raise ValueError("Reviewed extraction differs from the certified roster")
    name = "plugin_metrics.parquet"
    data = _verified(REVIEW / name, seal["artifacts"][name])
    frame = pd.read_parquet(BytesIO(data), columns=list(FIELDS.values()))
    if frame.index.name != "observation_id" or not frame.index.is_unique or set(frame.index) != set(base.rows):
        raise ValueError("Duplicate or missing reviewed scope")
    # This sealed ledger defines the lane sets used to extract the reviewed table.
    ledger = pd.read_csv(base.bank / "waveform_reference_qualification.csv", dtype=str,
                         keep_default_na=False, usecols=["observation_id", "archive_id",
                         "physical_run_id", "evaluated_lane_tokens"]).set_index("observation_id")
    if not ledger.index.is_unique or set(ledger.index) != set(base.rows):
        raise ValueError("Incomplete or duplicate evaluated scopes")
    for oid, rec in ledger.iterrows():
        row = base.rows[oid]
        lanes = policy.lane_tokens(row["chip_lane"])
        if (rec.archive_id != row["archive_id"] or rec.physical_run_id != row["physical_run_id"]
                or policy.lane_tokens(rec.evaluated_lane_tokens) != lanes
                or (lanes and policy.normalize(len(lanes)) != row["evaluated_lane_count"])):
            raise ValueError("Reviewed lane or archive identity mismatch")
    frame.columns = list(FIELDS)
    return MechanismIndex(base, frame.to_dict("index"))


def _compare(name, target, peers, complete):
    if name in policy.LOW_READ_TAIL:
        return policy._compare(name, target, peers, complete)
    # The released comparator has only three named inputs. Use its unguarded
    # numeric slot on private copies, keeping run votes and quantiles identical.
    # Never reuse the slot's direction or modify the original observations.
    row = policy._compare("int75", dict(target, int75=target.get(name)),
                          (dict(p, int75=p[name]) for p in peers), complete)
    row["direction_for_lower_reads"] = "none"
    if name in TAIL and row["flag"] in ("above range", "below range"):
        row["direction_for_lower_reads"] = "supports" if row["flag"] == TAIL[name] else "opposes"
    return row


class MechanismIndex:
    def __init__(self, base, reviewed):
        self.bank = base.bank
        self.rows = {oid: {**row, **{k: policy.finite(reviewed[oid].get(k)) for k in FIELDS}}
                     for oid, row in base.rows.items()}
        # Retain only groups admitted by the sealed qualification and sibling vetoes.
        self.groups = {key: [self.rows[r["observation_id"]] for r in group]
                       for key, group in base.groups.items()}

    def _resolve(self, target, allowed=None):
        key = policy._key(target)
        peers = [p for p in self.groups.get(key, ())
                 if p["physical_run_id"] != target["physical_run_id"]
                 and p["archive_sha256"] != target["archive_sha256"]
                 and p["latest_sibling"] < target["ts"]
                 and (allowed is None or p["observation_id"] in allowed)]
        return {k: _compare(k, target, peers, key is not None) for k in METRICS}

    def compare(self, observation_id):
        return self._resolve(self.rows[observation_id])

    def live_target(self, project, observation_id, measurements):
        """Return the verified target and the isolated donor IDs (None for direct bank)."""
        project = Path(project).resolve()
        bank, allowed = policy.combined_source(project, observation_id, verify_view_files=True)
        if bank != self.bank:
            raise ValueError("Peer index differs from active bank")
        if allowed is None:
            row = self.rows[observation_id]
        else:
            frame = policy._metadata(project)
            scope = frame[frame.observation_id.eq(observation_id)]
            if len(scope) != 1:
                raise ValueError("Manual target scope is not unique")
            row = scope.iloc[0].to_dict()
            lanes = policy.lane_tokens(row.get("chip_lane"))
            if lanes and not policy.normalize(row.get("evaluated_lane_count")):
                row["evaluated_lane_count"] = policy.normalize(len(lanes))
        target = policy._join(row, measurements)
        if "lanes" in measurements and lane_ids(measurements["lanes"]) != lane_ids(
                policy.lane_tokens(row.get("chip_lane"))):
            raise ValueError("Live measurements differ from the evaluated lane scope")
        target.update({k: measurements.get(k) for k in FIELDS})
        return target, allowed

    def compare_live(self, project, observation_id, measurements):
        """Use only the authorized view's historical donors and the target's measurements."""
        return self._resolve(*self.live_target(project, observation_id, measurements))
