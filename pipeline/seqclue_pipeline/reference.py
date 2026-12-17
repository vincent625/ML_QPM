"""Bind each case to a verified bank, its primary archive and strictly prior donors."""
import csv
import json
import re
from pathlib import Path

import pandas as pd
from qpm_reference_bank import DEPLOYMENT, MANIFEST, file_sha256, resolve_reference_bank
from qpm_dropout_plugin import load_config
from run_flagged_qpm_batch import CandidateIndex, load_batch_profiles


def truth(value):
    return str(value).lower() in ("1", "true", "yes")


class Reference:
    def __init__(self, core=None):
        self.path = root = resolve_reference_bank(core or DEPLOYMENT)
        info = json.loads((root / MANIFEST).read_text())
        self.digest = file_sha256(root / MANIFEST)
        if (info.get("validation_status") != "passed" or
                json.loads((root / "combined_bank_receipt.json").read_text())["status"] != "passed"):
            raise ValueError("Expected the activated, validated combined bank")
        for name, record in info["artifacts"].items():
            path = (root / name).resolve()
            if not path.is_relative_to(root) or file_sha256(path) != record["sha256"]:
                raise ValueError(f"Changed bank artifact: {name}")
        self.config = load_config(root / "qpm_dropout_plugin_config.json")
        if core is not None:
            from .qpm_bank import bind_config
            self.config = bind_config(self.config)
        core = pd.read_parquet(root / "csa_ml_dataset.parquet")
        transfers = pd.read_csv(root / "csa_transfer_manifest.csv", dtype=str)
        paths = {}
        for row in transfers.itertuples(index=False):
            if pd.isna(row.archive_id):
                continue
            if paths.setdefault(row.archive_id, (row.local_path, row.sha256))[1] != row.sha256:
                raise ValueError("Conflicting archive hashes")
        self.tasks = {}
        for r in core.itertuples(index=False):
            oid = r.observation_id
            path, digest = paths[r.archive_id]
            if (not re.fullmatch("obs_[a-f0-9]{12,32}", oid) or oid in self.tasks or
                    digest != r.archive_sha256 or not re.fullmatch("[a-f0-9]{64}", digest)):
                raise ValueError("Invalid scope or archive binding")
            self.tasks[oid] = (r.physical_run_id, Path(path), digest)
        ts = pd.to_datetime(core.run_start_time, utc=True, format="mixed", errors="coerce")
        self.clock = dict(zip(core.observation_id, ts))
        self.times = ts.groupby(core.physical_run_id).max().where(ts.notna().groupby(core.physical_run_id).all())
        if len(self.tasks) != info["observations"] or len(self.times) != info["physical_runs"]:
            raise ValueError("Incomplete roster")
        self.base = self._eligible("csa")
        self.good = self._eligible("waveform")

    def _eligible(self, name):
        df = pd.read_csv(self.path / f"{name}_reference_qualification.csv")
        if set(df.observation_id) != self.tasks.keys():
            raise ValueError("Incomplete donor qualification")
        eligible = df.reference_eligible.map(truth).groupby(df.physical_run_id).all()
        return set(eligible[eligible].index)

    def profiles(self):
        import pyarrow
        pyarrow.set_cpu_count(1)
        pyarrow.set_io_thread_count(1)
        profiles = load_batch_profiles(self.path, self.config)
        if getattr(self, "replay_path", None) is not None:
            from .compact_replay import ReplayIndex, full_target_profiles
            return ReplayIndex(full_target_profiles(self.replay_path, self.config), profiles)
        return CandidateIndex(profiles, qualified_references_only=True)

    def validate(self, raw, log, metrics):
        meta = json.loads((raw / "run_metadata.json").read_text())
        oid, pid = meta["observation_id"], meta["physical_run_id"]
        target = self.clock.get(oid)
        if target is None:
            # New cases have no row in the bank. Use the isolated view's recorded start.
            target = pd.to_datetime(meta.get("run_start_time"), utc=True, errors="coerce")
        sources = {}
        for name in ("qpm_waveform_reference_members", "qpm_baseline_same_instrument_members",
                     "qpm_baseline_cross_instrument_members", "qpm_component_calibration_members",
                     "qpm_historical_calibration_blocks", "outcome_peer_audit", "barcode_outcome_history_peers"):
            path = raw / (name + ".csv")
            if name == "qpm_component_calibration_members" and not path.exists() and not log["waveform_component_calibration"]:
                continue
            selected = sources[name] = set()
            with path.open(newline="") as f:
                for row in csv.DictReader(f):
                    if name == "outcome_peer_audit" and not any(truth(v) for k,v in row.items() if k.startswith("selected_for_")):
                        continue
                    if name == "barcode_outcome_history_peers" and not truth(row.get("selected")):
                        continue
                    if truth(row.get("reference_includes_future")):
                        raise ValueError("Future reference reported")
                    selected.add(row.get("reference_physical_run_id") or row.get("physical_run_id"))
        if metrics:
            sources["plugin_metric_peers"] = {p for row in metrics["rows"] for p in row["peer_run_ids"]}
        for name, ids in sources.items():
            allowed = self.base if name == "outcome_peer_audit" else self.good
            if any(p == pid or p not in allowed or pd.isna(target) or not self.times[p] < target for p in ids):
                raise ValueError("Non-prior, sibling or unqualified donor: " + name)
        return {name: len(ids) for name, ids in sources.items()}
