"""Read-only qualification overlay for a live grouping policy and frozen bank.

Historical source artifacts remain immutable.  Both outcome peers and waveform
templates must use the *current* barcode screen, not stale eligibility attached
to a frozen waveform cache.  Target operations are never removed by this gate.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from qpm_reference_qualification import CLASSIFIER_KEYS, DEFAULT_POLICY, load_reference_qualification, qualification_summary
from qpm_reference_performance_gate import apply_performance_gate

VERSION = "qpm-live-grouping-qualification-1.2.0-good-run-performance-gate"


def qualification_overrides(config: dict) -> dict:
    """Use the same live classifier policy for target groups and references.

    A frozen bank can legitimately predate moderate separation.  Forward the
    complete current classifier defaults, then explicit overrides, rather than
    allowing an omitted setting in a minimal runtime config to inherit a stale
    frozen-bank value.  Non-classifier fields, including the chip read criteria,
    remain authoritative in the bank.  Explicit legacy replay is preserved.
    """
    overrides = {key: deepcopy(value) for key, value in config.items() if key in CLASSIFIER_KEYS}
    method = overrides.get("barcode_grouping_method", DEFAULT_POLICY["barcode_grouping_method"])
    if method == "allocation_gap":
        overrides = {**{key: deepcopy(DEFAULT_POLICY[key]) for key in CLASSIFIER_KEYS}, **overrides}
        overrides["policy_version"] = DEFAULT_POLICY["policy_version"]
    return overrides


def load_runtime_qualification(project: Path, config: dict):
    overrides = qualification_overrides(config)
    table, metadata = load_reference_qualification(Path(project), overrides)
    table, performance_gate = apply_performance_gate(
        table, project, config.get("reference_low_performance_exclusions"))
    metadata = {**metadata, "summary": qualification_summary(table),
                "recorded_low_performance_gate": performance_gate}
    effective = metadata.get("policy", overrides)
    policy_hash = hashlib.sha256(json.dumps(overrides, sort_keys=True, separators=(",", ":"),
                                          allow_nan=False).encode()).hexdigest()
    return table, {**metadata, "runtime_overlay_version": VERSION,
                   "runtime_classifier_overrides": deepcopy(overrides),
                   "runtime_classifier_overrides_sha256": policy_hash,
                   "moderate_separation_enabled": (effective.get("barcode_grouping_method") == "allocation_gap"
                                                     and effective.get("enable_moderate_separation") is True),
                   "frozen_bank_artifacts_modified": False,
                   "qualification_source": "current_policy_recomputed_from_retained_outcomes"}


def apply_runtime_qualification(profiles: tuple[pd.DataFrame, dict],
                                qualification: pd.DataFrame, metadata: dict):
    """Replace reference eligibility without dropping any target waveform.

    Returns a separate frame.  Sibling-lane vetoes and all other qualification
    checks are already encoded in the one-row-per-observation input table.
    """
    frame, cache = profiles
    required = {"observation_id", "reference_eligible"}
    if not required <= set(qualification):
        raise ValueError("Live grouping qualification is missing required fields")
    if qualification.observation_id.isna().any() or qualification.observation_id.duplicated().any():
        raise ValueError("Live grouping qualification must have unique observation IDs")
    lookup = qualification.set_index("observation_id").reference_eligible
    # Missing or malformed eligibility fails closed rather than bool('False').
    eligible = lookup.map(lambda value: isinstance(value, (bool, np.bool_)) and bool(value))
    result = frame.copy(deep=False)
    result["reference_eligible"] = frame.observation_id.map(eligible).fillna(False).astype(bool)
    return result, {**cache, "reference_qualification": metadata,
                    "runtime_grouping_qualification_applied": True,
                    "all_target_operations_preserved": len(result) == len(frame)}
