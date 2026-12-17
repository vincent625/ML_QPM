"""Obtain measured data without generating intermediate reports."""
import json
from pathlib import Path

import pandas as pd

from qpm_baseline_comparison import comparison_histories
from qpm_dropout_plugin import run_plugin


def save_measurements(raw, lineage, evidence, mapped, target, same, same_cov, same_members,
                      pooled, pooled_cov, pooled_members, config):
    histories = comparison_histories(lineage, mapped, target, same, pooled, config)
    for key, cov, members in (("same_instrument", same_cov, same_members),
                              ("cross_instrument", pooled_cov, pooled_members)):
        histories[key].to_parquet(raw / f"qpm_baseline_{key}_waveforms.parquet", index=False)
        cov.to_csv(raw / f"qpm_baseline_{key}_coverage.csv", index=False)
        members.to_csv(raw / f"qpm_baseline_{key}_members.csv", index=False)
    lineage.to_csv(raw / "barcode_dropout_calls.csv", index=False)
    evidence.to_csv(raw / "qpm_step_evidence.csv", index=False)
    mapped.to_parquet(raw / "qpm_operation_ledger.parquet", index=False)


def analyze(project, oid, raw, config, index=None):
    log = run_plugin(project, oid, raw, config, measurements_only=True,
                     preloaded_profiles=index.view(oid) if index is not None else None)
    meta = json.loads((raw / "run_metadata.json").read_text())
    if meta["observation_id"] != oid or log["observation_id"] != oid:
        raise ValueError("Scoring returned an unexpected observation")
    waveform = log["waveform_reference"]
    if waveform.get("status") == "unresolved":
        audit = json.loads((raw / "qpm_command_elapsed_audit.json").read_text())
        if waveform.get("warnings") != ["No usable target QPM waveforms"] or audit["target_waveform_operations"]:
            raise ValueError("Unexpected waveform scoring error")
    if log["cross_reference"].get("error") or log["barcode_outcome_history"].get("status") == "unresolved_history_error":
        raise ValueError("Unexpected historical analysis error")
    return log
