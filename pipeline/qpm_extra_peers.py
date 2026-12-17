"""Descriptive, prior-only references for the three replicated CSA indicators.

Reuse the current plugin's exact protocol keys and qualification ledger. The
direction screens are observational; the two nucleotide indicators are not
independent votes for a defect. No cohort cutoffs are applied to a live run.
"""
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from outcome_reference import normalize
from qpm_reference_bank import combined_source, file_sha256
from qpm_reference_qualification import lane_tokens
from qpm_v30_metrics import MATCH, _metadata, finite

MIN_RUNS = 8
MODES = ("same instrument, same lane", "same instrument, all lanes", "other instruments")
LOW_READ_TAIL = {"int75": "above range", "contrast": "below range", "middle_g": "above range"}
BANK_INPUTS = ("csa_ml_dataset.parquet", "waveform_reference_qualification.csv", "peer_screen_by_observation.csv",
               "qpm_failure_examples/dna_rna_balance_by_run.csv", "known_low_performance_runs.csv")


def _key(row):
    values = tuple(row.get(field) for field in MATCH)
    lanes = lane_tokens(row.get("chip_lane"))
    if (not lanes or normalize(len(lanes)) != row.get("evaluated_lane_count")
            or pd.isna(row.get("ts")) or not normalize(row.get("instrument_id"))
            or not normalize(row.get("physical_run_id"))
            or any(normalize(v) is None for v in values)):
        return None
    return values


def _metric(record, name):
    value = finite(record.get(name))
    if name == "contrast":
        # An unverified rendered-image source cannot supply either side.
        sig = record.get("signature")
        if not isinstance(sig, str) or not sig.strip() or value is None or value < 0:
            return None
    return value


def _compare(name, target, peers, complete):
    """One physical run, one vote. Selecting an example never changes its vote."""
    value = _metric(target, name)
    row = dict(target=value, status="unresolved", flag="unresolved",
               q05=None, q25=None, median=None, q75=None, q95=None,
               peer_values=[], peer_run_ids=[], peer_observation_ids=[],
               peer_instrument_ids=[], peer_runs=0, peer_instruments=0,
               reference_mode="none", coverage={}, direction_for_lower_reads="none")
    if value is None:
        row["status"] = ("unverified image composition" if name == "contrast" and
                         target.get(name) is not None else "target not measured")
        return row
    if not complete:
        row["status"] = "incomplete matching metadata"
        return row

    votes = {mode: defaultdict(list) for mode in MODES}
    instruments = {mode: set() for mode in MODES}
    position = lane_tokens(target["chip_lane"])
    for peer in peers:
        val = _metric(peer, name)
        if val is None or (name == "contrast" and target["signature"] != peer["signature"]):
            continue
        if peer["instrument_id"] != target["instrument_id"]:
            modes = [MODES[2]]
        elif lane_tokens(peer["chip_lane"]) == position:
            modes = MODES[:2]
        else:
            modes = [MODES[1]]
        for mode in modes:
            votes[mode][peer["physical_run_id"]].append((val, peer["observation_id"]))
            instruments[mode].add(peer["instrument_id"])

    row["coverage"] = {m: {"runs": len(votes[m]), "instruments": len(instruments[m])}
                       for m in MODES}
    mode = next((m for m in MODES if len(votes[m]) >= MIN_RUNS and
                 (m != MODES[2] or len(instruments[m]) >= 2)), None)
    display = mode or max(MODES, key=lambda m: len(votes[m]))
    row.update(reference_mode=display if votes[display] else "none",
               peer_runs=len(votes[display]), peer_instruments=len(instruments[display]))
    if not mode:
        row["status"] = "insufficient compatible good runs"
        return row

    row["peer_instrument_ids"] = sorted(instruments[mode])
    for run, observations in sorted(votes[mode].items()):
        median = float(np.median([v for v, oid in observations]))
        # The representative is an actual archive, not a synthetic median image.
        _, oid = min(observations, key=lambda p: (abs(p[0] - median), p[1]))
        row["peer_observation_ids"].append(oid)
        row["peer_run_ids"].append(run)
        row["peer_values"].append(median)
    quantiles = np.quantile(row["peer_values"], [.05, .25, .50, .75, .95])
    for k, n in zip(("q05", "q25", "median", "q75", "q95"), quantiles):
        row[k] = float(n)
    lo, hi = row["q05"], row["q95"]
    tol = 16 * np.finfo(float).eps * max(1., abs(value), abs(lo), abs(hi))
    flag = ("below range" if value < lo - tol else
            "above range" if value > hi + tol else "within range")
    row.update(status="compared", flag=flag)
    if flag != "within range":
        row["direction_for_lower_reads"] = "supports" if flag == LOW_READ_TAIL[name] else "opposes"
    return row


def _join(row, measurement):
    if not row.get("archive_sha256") or measurement.get("archive_sha256") != row["archive_sha256"]:
        raise ValueError("Extra source archive digest does not match target")
    if measurement.get("observation_id", row["observation_id"]) != row["observation_id"]:
        raise ValueError("Extra source does not match target scope")
    # Avoid ever overriding scope, eligibility or timestamps with measurement fields.
    return {**row, **{k: measurement.get(k) for k in (*LOW_READ_TAIL, "signature")}}


class PeerIndex:
    """Build once per release and resolve donors afresh for each measurement."""

    def __init__(self, bank, metrics_path, *, expected_sha256=None):
        self.bank = Path(bank).resolve()
        metrics_path = Path(metrics_path)
        bank_file = self.bank / "reference_bank_manifest.json"
        manifest = json.loads(bank_file.read_bytes())
        if (manifest.get("validation_status") != "passed" or manifest.get("bank_id") != self.bank.name
                or any(file_sha256(self.bank / name) != manifest["artifacts"][name]["sha256"]
                       for name in BANK_INPUTS)):
            raise ValueError("Extra peer reference inputs failed validation")
        meta = json.loads(metrics_path.with_name("manifest.json").read_bytes())
        data = metrics_path.read_bytes()
        self.sha256 = hashlib.sha256(data).hexdigest()
        if (meta.get("schema") != "qpm-extra-sources-v1"
                or meta.get("bank_sha256") != file_sha256(bank_file)
                or meta.get("sha256") != self.sha256
                or (expected_sha256 is not None and self.sha256 != expected_sha256)):
            raise ValueError("Extra peer measurements failed seal verification")
        records = [json.loads(line) for line in data.splitlines()]
        self.measurements = {r["observation_id"]: r for r in records}
        if len(self.measurements) != len(records) or len(records) != meta.get("n"):
            raise ValueError("Duplicate or missing extra source measurement")
        frame = _metadata(self.bank, bank=True)
        veto = pd.read_csv(self.bank / "known_low_performance_runs.csv",
                           usecols=["physical_run_id", "exclude_from_waveform_reference"])
        self._index(frame, veto)
        screen = pd.read_csv(self.bank / "peer_screen_by_observation.csv", keep_default_na=False)
        if screen.observation_id.duplicated().any() or set(screen.observation_id) != set(self.rows):
            raise ValueError("Incomplete or duplicate outcome peer screens")
        self._low = {}
        for s in screen.itertuples():
            row = self.rows[s.observation_id]
            if (s.physical_run_id != row["physical_run_id"]
                    or s.total_read_criterion_status != row["total_read_criterion_status"]):
                raise ValueError("Inconsistent fixed read screen identity")
            self._low[s.observation_id] = (s.total_read_criterion_status == "below_threshold"
                                          or "total_reads" in s.low_outcomes.split(";"))

    def is_low_reads(self, observation_id):
        """A trigger, not a pass/fail verdict; unknowns and length alone do not trigger."""
        return self._low[observation_id]

    def _index(self, frame, veto):
        if (frame.observation_id.duplicated().any() or set(frame.observation_id) != set(self.measurements)
                or frame.physical_run_id.isna().any() or frame.archive_sha256.isna().any()
                or frame.archive_sha256.duplicated().any() or veto.physical_run_id.isna().any()
                or veto.physical_run_id.duplicated().any()):
            raise ValueError("Nonunique or incomplete peer roster")
        allowed = veto.exclude_from_waveform_reference.astype(str).str.lower().isin({"false", "0"})
        clean = frame.good.eq(True).fillna(False) & frame.ts.notna() & frame.instrument_id.notna()
        # Reject every sibling if even one outcome scope is flagged or its time is unknown.
        good = clean.groupby(frame.physical_run_id).transform("all")
        good &= frame.physical_run_id.isin(veto.loc[allowed, "physical_run_id"])
        good &= frame.groupby("physical_run_id").instrument_id.transform("nunique").eq(1)
        frame = frame.assign(latest_sibling=frame.groupby("physical_run_id").ts.transform("max"),
                             good=good)
        self.rows = {}
        self.groups = defaultdict(list)
        for r in frame.to_dict("records"):
            oid = r["observation_id"]
            row = self.rows[oid] = _join(r, self.measurements[oid])
            key = _key(row)
            if row["good"] and key:
                self.groups[key].append(row)

    def _resolve(self, target, allowed=None):
        key = _key(target)
        peers = [p for p in self.groups.get(key, ())
                 if p["physical_run_id"] != target["physical_run_id"]
                 and p["archive_sha256"] != target["archive_sha256"]
                 and p["latest_sibling"] < target["ts"]
                 and (allowed is None or p["observation_id"] in allowed)]
        return {name: _compare(name, target, peers, key is not None)
                for name in LOW_READ_TAIL}

    def compare(self, observation_id):
        return self._resolve(self.rows[observation_id])

    def compare_live(self, project, observation_id, measurements):
        """Never borrow from other manual targets or add them to the bank."""
        project = Path(project).resolve()
        source, allowed = combined_source(project, observation_id)
        if source != self.bank:
            raise ValueError("Extra peer index does not match active bank")
        if allowed is None:
            row = self.rows[observation_id]
        else:
            frame = _metadata(project)
            target = frame[frame.observation_id.eq(observation_id)]
            if len(target) != 1:
                raise ValueError("Live extra source target is not unique")
            row = target.iloc[0].to_dict()
            # A freshly isolated view may not have a materialized qualification CSV.
            if not normalize(row.get("evaluated_lane_count")):
                lanes = lane_tokens(row.get("chip_lane"))
                row["evaluated_lane_count"] = normalize(len(lanes)) if lanes else None
        return self._resolve(_join(row, measurements), allowed)
