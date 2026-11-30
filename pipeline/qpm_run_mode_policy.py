"""Separate barcode outcome screening from eligible QPM investigations.

Only recorded sample-to-report workflows support barcode-selective QPM
investigation. Imported-library runs retain their outcome calls, but those
calls cannot activate a barcode-path investigation. Low-performance QPM and
CSA diagnostics are a separate branch and are not disabled by this policy.
"""
from __future__ import annotations

from copy import deepcopy
from typing import Any


VERSION = "qpm-run-mode-policy-1.0.0-sample-to-report-only"
BARCODE_REASONS = frozenset({"barcode_dropout", "barcode_imbalance"})
_MISSING = frozenset({"", "none", "null", "nan", "nat", "n/a", "<na>",
                      "not recorded", "unknown", "unresolved"})


def barcode_qpm_policy(run_mode: Any) -> dict[str, Any]:
    """Use the recorded mode only; never infer it from a name or workflow.

    Case and surrounding whitespace are presentation differences. Unknown
    values are retained for audit but fail closed, rather than being treated
    as either sample-to-report or a passing/normal diagnostic result.
    """
    value = "" if run_mode is None else str(run_mode).strip()
    token = value.casefold()
    canonical = {"sampletoreport": "sampleToReport",
                 "librarytoreport": "libraryToReport"}.get(token)
    if canonical == "sampleToReport":
        status, enabled = "eligible_sample_to_report", True
        reason = ("Barcode dropout/imbalance QPM investigation is eligible for "
                  "the recorded sampleToReport workflow; physical path, trace "
                  "quality and statistical requirements still apply.")
    elif canonical == "libraryToReport":
        status, enabled = "not_applicable_library_to_report", False
        reason = ("Barcode dropout/imbalance QPM investigation is not applicable "
                  "to libraryToReport. Barcode outcome screening is retained; "
                  "low-performance shared-path QPM and CSA diagnostics remain separate.")
    else:
        status, enabled = "unresolved_run_mode", False
        reason = ("Barcode dropout/imbalance QPM investigation is withheld because "
                  "a sampleToReport run mode is not verified. No mode is inferred "
                  "from instrument identity, filenames, workflow names or barcode counts.")
    return dict(version=VERSION,
                run_mode=canonical if canonical else None if token in _MISSING else value,
                status=status, enabled=enabled, reason=reason)


def _true(value: Any) -> bool:
    """Handle nullable scalar flags without treating the string False as true."""
    return str(value).strip().casefold() in {"true", "1"}


def apply_run_mode_policy(trigger: dict[str, Any], run_mode: Any) -> dict[str, Any]:
    """Return an independent, idempotent routing copy; do not change calls.

    ``reasons`` means executable investigation triggers, while
    ``screening_reasons`` preserves the original outcome findings. Historical
    operation audits remain available for all eligible sample-to-report runs
    and for a separately triggered low-performance investigation in any mode.
    """
    result = deepcopy(trigger)
    policy = barcode_qpm_policy(run_mode)
    screening = result.get("screening_reasons", result.get("reasons", []))
    screening = list(screening) if isinstance(screening, (list, tuple)) else []
    screening = list(dict.fromkeys(str(item) for item in screening))
    barcode_issue = (_true(result.get("has_dropout"))
                     or _true(result.get("has_imbalance"))
                     or bool(BARCODE_REASONS.intersection(screening)))
    low_outcomes = result.get("low_outcomes")
    low = (_true(result.get("below_chip_lane_read_criterion"))
           or isinstance(low_outcomes, (list, tuple)) and bool(low_outcomes))
    result.update(
        barcode_qpm_applicability=policy,
        barcode_qpm_enabled=policy["enabled"],
        run_historical_qpm_audit=bool(policy["enabled"] or low),
        screening_reasons=screening,
        suppressed_barcode_qpm_reasons=([] if policy["enabled"] else
                                       [item for item in screening if item in BARCODE_REASONS]),
        reasons=([item for item in screening if policy["enabled"] or item not in BARCODE_REASONS]),
        run_qpm=bool(low or policy["enabled"] and barcode_issue),
    )
    return result
