"""Verified relative command elapsed summaries, not waveform-retrieval time.

Historical summaries give each physical run one vote, after an observation-level
median. Same-run summaries give each retry-collapsed comparison path one vote.
Elapsed intervals include controller/communication/programmed-wait overhead;
they are not measurements of liquid movement or delivered volume.
"""
from __future__ import annotations

import json
import numpy as np
import pandas as pd

VERSION = "qpm-relative-command-elapsed-comparison-1.0.0"
BASIS = "relative command elapsed time: matching reply minus command sent; excludes subsequent waveform retrieval; may include controller processing, programmed waits and communication overhead"
VERIFIED_STATUSES = {"matched_command_reply", "median_of_verified_command_replies"}
ELAPSED_FIELDS = [
    "command_elapsed_target_s", "command_elapsed_target_status",
    "command_elapsed_reference_median_s", "command_elapsed_reference_q05_s",
    "command_elapsed_reference_q95_s", "command_elapsed_reference_min_s",
    "command_elapsed_reference_max_s", "command_elapsed_duration_ratio",
    "command_elapsed_pct_difference", "command_elapsed_reference_physical_runs",
    "command_elapsed_reference_paths", "command_elapsed_reference_instruments",
    "command_elapsed_reference_operations", "command_elapsed_comparison_status",
    "command_elapsed_reference_range_status", "command_elapsed_basis",
    "command_elapsed_target_resolution_s", "command_elapsed_reference_resolution_s",
    "command_elapsed_target_lower_s", "command_elapsed_target_upper_s",
    "command_elapsed_precision_note",
]
MEMBER_ELAPSED_FIELDS = ["reference_command_elapsed_s", "reference_command_elapsed_operations",
                         "reference_command_elapsed_included", "reference_command_elapsed_resolution_s"]
SOURCE_ELAPSED_FIELDS = ["command_elapsed_s", "command_elapsed_verified", "command_elapsed_status",
    "command_sent_timestamp", "command_reply_timestamp", "command_sent_source_line", "command_reply_source_line",
    "command_elapsed_provenance_json", "command_elapsed_timestamp_resolution_s",
    "command_elapsed_lower_s", "command_elapsed_upper_s", "command_elapsed_source_file",
    "command_elapsed_clock_basis", "command_elapsed_motion_command", "command_elapsed_command_id",
    "command_elapsed_attempt_count", "command_elapsed_duplicate_reply_count",
    "command_elapsed_archive_sha256", "command_elapsed_member_sha256"]


def _truth(value):
    return str(value).lower() in {"true", "1", "1.0"}


def _positive(value):
    if isinstance(value, (bool, np.bool_)):
        return None
    try:
        value = float(value)
    except (ValueError, TypeError):
        return None
    return value if np.isfinite(value) and value > 0 else None


def paired_elapsed(row):
    """A uniquely paired positive interval, including descriptive coarse ones."""
    value = _positive(row.get("command_elapsed_s"))
    if (not _truth(row.get("command_elapsed_verified", False))
            or row.get("command_elapsed_status") not in VERIFIED_STATUSES
            or value is None):
        return None
    return value


def verified_elapsed(row):
    """Scoring requires a valid pair and an interval above known resolution."""
    value = paired_elapsed(row)
    resolution = _positive(row.get("command_elapsed_timestamp_resolution_s"))
    if value is not None and resolution is not None and value <= resolution:
        return None
    return value


def valid_elapsed_rows(frame, *, scoring=True):
    required = {"command_elapsed_s", "command_elapsed_verified", "command_elapsed_status"}
    if frame.empty or not required.issubset(frame):
        return frame.iloc[:0].copy()
    values = pd.to_numeric(frame.command_elapsed_s, errors="coerce")
    flag = frame.command_elapsed_verified.astype(str).str.lower().isin(["true", "1", "1.0"])
    valid = flag & frame.command_elapsed_status.isin(VERIFIED_STATUSES) & np.isfinite(values) & values.gt(0)
    # A matched pair is not sufficient when quantization can explain the entire interval.
    if scoring and "command_elapsed_timestamp_resolution_s" in frame:
        resolution = pd.to_numeric(frame.command_elapsed_timestamp_resolution_s, errors="coerce")
        valid &= ~(np.isfinite(resolution) & resolution.gt(0) & values.le(resolution))
    if frame.command_elapsed_s.dtype == bool:
        valid &= False
    selected = frame.loc[valid].copy()
    selected["command_elapsed_s"] = values.loc[valid].to_numpy()
    return selected


def physical_run_elapsed(reference):
    """One median per physical run, retaining only valid paired intervals."""
    valid = valid_elapsed_rows(reference)
    if valid.empty:
        return pd.Series(dtype=float, name="command_elapsed_s"), valid
    per_scope = valid.groupby(["physical_run_id", "observation_id"], sort=False).command_elapsed_s.median()
    return per_scope.groupby(level="physical_run_id", sort=False).median(), valid


def max_resolution(frame):
    values = pd.to_numeric(frame.get("command_elapsed_timestamp_resolution_s", pd.Series(dtype=float)), errors="coerce")
    values = values.loc[np.isfinite(values) & values.gt(0)]
    return float(values.max()) if len(values) else None


def _summary(values, *, physical_runs=0, paths=0, instruments=0, operations=0, resolution_s=None):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values) & (values > 0)]
    fields = {name: None for name in ELAPSED_FIELDS if name.startswith("command_elapsed_reference_")}
    fields.update(command_elapsed_reference_physical_runs=int(physical_runs),
        command_elapsed_reference_paths=int(paths), command_elapsed_reference_instruments=int(instruments),
        command_elapsed_reference_operations=int(operations), command_elapsed_basis=BASIS,
        command_elapsed_reference_resolution_s=resolution_s,
        command_elapsed_reference_range_status="unavailable_no_verified_comparator_intervals")
    if len(values):
        fields.update(command_elapsed_reference_median_s=float(np.median(values)),
            command_elapsed_reference_q05_s=float(np.quantile(values, .05)),
            command_elapsed_reference_q95_s=float(np.quantile(values, .95)),
            command_elapsed_reference_min_s=float(values.min()), command_elapsed_reference_max_s=float(values.max()),
            command_elapsed_reference_range_status=("single_comparator_no_population_variability" if len(values) == 1
                else "empirical_comparator_range_not_confidence_interval"))
    return fields


def historical_elapsed_summary(reference):
    per_run, valid = physical_run_elapsed(reference)
    return _summary(per_run.to_numpy(float), physical_runs=len(per_run),
        instruments=valid.instrument_id.nunique() if "instrument_id" in valid else 0, operations=len(valid),
        resolution_s=max_resolution(valid))


def same_run_elapsed_summary(paths):
    valid = valid_elapsed_rows(paths)
    return _summary(valid.command_elapsed_s.to_numpy(float) if len(valid) else [],
        paths=len(valid), instruments=1 if len(valid) else 0,
        resolution_s=max_resolution(valid),
        operations=int(pd.to_numeric(valid.get("command_elapsed_path_valid_operations", pd.Series(1, index=valid.index)),
                                     errors="coerce").fillna(0).sum()))


def elapsed_comparison(target, reference_summary):
    """Return display/audit fields and guarded weighted-engine arguments."""
    paired_duration = paired_elapsed(target)
    duration = verified_elapsed(target)
    reference = _positive(reference_summary.get("command_elapsed_reference_median_s"))
    resolution = _positive(target.get("command_elapsed_timestamp_resolution_s"))
    fields = {name: None for name in ELAPSED_FIELDS}
    fields.update(reference_summary)
    fields.update(command_elapsed_target_s=paired_duration,
        command_elapsed_target_status=str(target.get("command_elapsed_status", "unavailable_no_matched_command_reply")),
        command_elapsed_target_resolution_s=resolution,
        command_elapsed_target_lower_s=target.get("command_elapsed_lower_s"),
        command_elapsed_target_upper_s=target.get("command_elapsed_upper_s"),
        command_elapsed_basis=BASIS,
        command_elapsed_comparison_status="unavailable_target_command_reply" if duration is None else
            "unavailable_reference_command_reply")
    if paired_duration is not None and duration is None:
        fields["command_elapsed_comparison_status"] = "unavailable_target_interval_at_or_below_timestamp_resolution"
    precision = [v for v in (resolution, _positive(fields.get("command_elapsed_reference_resolution_s"))) if v is not None]
    fields["command_elapsed_precision_note"] = ("Source timestamp quantization up to " + f"{max(precision):g} s; "
        "intervals at or below source resolution excluded from timing scores; ranges are not confidence intervals"
        if precision else "Source timestamp precision unavailable; displayed precision is not independently verified")
    reference_resolution = _positive(fields.get("command_elapsed_reference_resolution_s"))
    if resolution is not None and reference_resolution is not None and resolution > reference_resolution:
        fields["command_elapsed_precision_note"] += "; target timestamps are coarser than reference timestamps; timing score is not calibrated significance"
    available = duration is not None and reference is not None
    if available:
        ratio = duration / reference
        fields.update(command_elapsed_duration_ratio=float(ratio), command_elapsed_pct_difference=float((ratio - 1) * 100),
                      command_elapsed_comparison_status="available_relative_command_elapsed")
    return fields, dict(target_duration_s=duration, reference_duration_s=reference, timing_verified=bool(available))


def collapse_path_elapsed(entries):
    """Collapse eligible repeated commands without retaining first-retry time."""
    valid = valid_elapsed_rows(entries)
    paired = valid_elapsed_rows(entries, scoring=False)
    # Retain paired sub-resolution intervals descriptively if no scored interval remains.
    selected = valid if len(valid) else paired
    values = selected.command_elapsed_s.to_numpy(float) if len(selected) else np.array([])
    operation_ids = selected.get("operation_id", pd.Series(dtype=str)).astype(str).tolist()
    provenance = []
    for _, row in selected.iterrows():
        provenance.append(dict(operation_id=str(row.get("operation_id", "")), elapsed_s=float(row.command_elapsed_s),
            timestamp_resolution_s=row.get("command_elapsed_timestamp_resolution_s"),
            elapsed_lower_s=row.get("command_elapsed_lower_s"), elapsed_upper_s=row.get("command_elapsed_upper_s"),
            source_provenance=row.get("command_elapsed_provenance_json")))
    lower = pd.to_numeric(selected.get("command_elapsed_lower_s", pd.Series(dtype=float)), errors="coerce").dropna()
    upper = pd.to_numeric(selected.get("command_elapsed_upper_s", pd.Series(dtype=float)), errors="coerce").dropna()
    # A path median must not inherit an arbitrary first retry's command identity.
    single_command = {key: selected.iloc[0].get(key) if len(selected) == 1 else None for key in (
        "command_elapsed_command_id", "command_elapsed_attempt_count", "command_elapsed_duplicate_reply_count")}
    common_source = {}
    for key in ("command_elapsed_source_file", "command_elapsed_clock_basis", "command_elapsed_motion_command",
                "command_elapsed_archive_sha256", "command_elapsed_member_sha256"):
        values_unique = selected[key].dropna().unique() if key in selected else []
        common_source[key] = values_unique[0] if len(values_unique) == 1 else None
    return dict(command_elapsed_s=float(np.median(values)) if len(values) else np.nan,
        command_elapsed_verified=bool(len(values)),
        command_elapsed_status="median_of_verified_command_replies" if len(values) else "unavailable_path_command_replies",
        command_elapsed_path_total_operations=len(entries), command_elapsed_path_valid_operations=len(valid),
        command_elapsed_path_paired_operations=len(paired),
        command_elapsed_path_operation_ids_json=json.dumps(operation_ids),
        command_elapsed_provenance_json=json.dumps(provenance, default=str, sort_keys=True),
        command_elapsed_timestamp_resolution_s=max_resolution(selected),
        command_elapsed_lower_s=float(lower.median()) if len(lower) == len(selected) and len(selected) else None,
        command_elapsed_upper_s=float(upper.median()) if len(upper) == len(selected) and len(selected) else None,
        command_sent_timestamp=None, command_reply_timestamp=None,
        command_sent_source_line=None, command_reply_source_line=None, **single_command, **common_source)
