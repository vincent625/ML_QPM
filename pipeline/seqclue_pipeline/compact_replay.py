"""Offline replay: complete target inputs, but only compact-bank historical donors."""
import numpy as np
import pandas as pd

import qpm_reference_bank as routing
from run_flagged_qpm_batch import CandidateIndex, CANDIDATE_KEYS, load_batch_profiles
from .qpm_bank import CORE_SHA256, MODEL_DIR


def full_target_profiles(root, config):
    # The full release is independently verified by open_banks. Access its sealed
    # QC/command sidecars only while parsing complete, unpruned target inputs.
    expected = routing.file_sha256(root / routing.MANIFEST)
    if expected != CORE_SHA256:
        raise ValueError("Unverified replay operations")
    token = routing._packaged.set((root, expected, root.parents[1] / MODEL_DIR))
    try:
        return load_batch_profiles(root, {**config,
            "reference_low_performance_exclusions": str(root / "known_low_performance_runs.csv")})
    finally:
        routing._packaged.reset(token)


class ReplayIndex:
    """Select only this target and its sibling lanes from the full archive.

    The history lookup is built exclusively on compact data. Keep the release
    row order because some downstream tests use seeded randomization.
    """
    def __init__(self, full, compact):
        self.rows, self.audit = full
        self.donors, _ = compact
        self.by_obs = self.rows.groupby("observation_id", sort=False).indices
        self.by_run = self.rows.groupby("physical_run_id", sort=False).indices
        self.lookup = CandidateIndex(compact, qualified_references_only=True)
        positions = np.flatnonzero(self.rows.reference_eligible.eq(True) &
                                   self.rows.command_context_status.eq("command_verified"))
        expected = self.rows.iloc[positions]
        if len(expected) != len(self.donors):
            coupler = (expected.container_model.fillna("").str.contains("chipCoupler", case=False)
                       | expected.location.fillna("").str.contains("chip_coupler", case=False))
            positions = positions[~(coupler & expected.chip_type.isna()).to_numpy()]
            expected = self.rows.iloc[positions]
        # Compare actual scoring inputs (including every profile point, timing,
        # keys and flags) rather than just the static catalog totals.
        if not self.donors.reference_eligible.all() or not self.donors.command_context_status.eq("command_verified").all():
            raise ValueError("Compact bank contains unqualified history")
        if not expected.reset_index(drop=True).equals(self.donors.reset_index(drop=True)):
            raise ValueError("Compact waveform inputs differ from full donor projection")
        self.order = positions

    def view(self, oid):
        target = self.rows.iloc[self.by_obs.get(oid, [])]
        if target.empty:
            return target.copy(), self.audit
        pid = target.physical_run_id.iat[0]
        current = self.by_run[pid]
        keys = pd.util.hash_pandas_object(target[CANDIDATE_KEYS], index=False).unique()
        idx = np.concatenate([self.lookup.candidates.get(k, np.empty(0, dtype=int)) for k in keys])
        idx = idx[self.donors.iloc[idx].physical_run_id.ne(pid).to_numpy()]
        events = self.rows.iloc[current]
        historical = self.donors.iloc[idx]
        order = np.r_[current, self.order[idx]].argsort()
        frame = pd.concat([events, historical], ignore_index=True).iloc[order]
        frame.index = self.rows.index.take(np.r_[current, self.order[idx]][order])
        return frame, {**self.audit, "batch_candidate_prefilter": dict(
            method="compact_history_with_complete_target", target_profile_rows=len(target),
            target_physical_run_profile_rows=len(events), candidate_profile_rows=len(frame),
            historical_profile_rows=len(historical), all_target_rows_preserved=True)}
