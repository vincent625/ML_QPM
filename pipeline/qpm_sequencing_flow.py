"""Read-only run-wide sequencing flow diagnostic, independent of QPM and the ML top ten."""
import hashlib
import json
import lzma
import math
import os
import re
import stat
import struct
import tarfile
import zipfile
import zlib
from html import escape
from numbers import Real
from pathlib import Path, PurePosixPath

VERSION = "sequencing-flow-v1"
MAX_RESULT_BYTES = 20_000_000
MAX_MEMBERS = 100_000
REASONS = {
    "no_workflow_results": "The archive has no ValkyrieWorkflow results.",
    "no_cached_metric": "No verified flow measurement is available for this archive.",
    "no_metric": "The workflow did not report a sequencing flow measurement.",
    "invalid_mean": "The recorded mean is missing or invalid.",
    "invalid_active_lanes": "The active lane count is missing or invalid.",
    "invalid_analyzed_lanes": "The analyzed lane count is invalid.",
    "inconsistent_scope": "The analyzed lane count exceeds the active lane count.",
    "unverified_archive": "The source archive could not be verified.",
    "ambiguous_result": "The source contains more than one matching result.",
    "invalid_result": "The workflow result is unreadable or malformed.",
    "unavailable": "No verified sequencing flow measurement is available.",
}


def _number(value):
    # Accept the numeric cache's CSV strings as well as numbers; never coerce booleans.
    if isinstance(value, bool) or not isinstance(value, (Real, str)):
        return None
    if isinstance(value, str) and "_" in value:
        return None
    try:
        number = float(value)
    except (ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def _lanes(value):
    number = _number(value)
    return int(number) if number in (1, 2, 3, 4) else None


def classify_flow(mean, active_lanes, analyzed_lanes=None, *, status="ok"):
    """Use unrounded mean / true_active. Analyzed lanes are never a fallback divisor."""
    active, analyzed = _lanes(active_lanes), _lanes(analyzed_lanes)
    raw = _number(mean)
    normalized, severity = None, "unresolved"
    if status != "ok":
        status = status if isinstance(status, str) and status in REASONS else "unavailable"
        raw, active = None, None
    elif raw is None:
        status = "invalid_mean"
    elif active is None:
        status = "invalid_active_lanes"
    elif analyzed_lanes not in (None, "") and analyzed is None:
        status = "invalid_analyzed_lanes"
    elif analyzed is not None and analyzed > active:
        status = "inconsistent_scope"
    else:
        normalized = raw / active
        severity = ("high" if normalized < 25 else "medium" if normalized < 35
                    else "low" if normalized < 45 else "no_flag")
    return dict(version=VERSION, status=status, severity=severity, mean=raw, active_lanes=active,
                analyzed_lanes=analyzed, normalized_mean=normalized)


def _target(name):
    path = PurePosixPath(name.replace("\\", "/").casefold())
    if path.parts[-2:] != ("valkyrieworkflow", "results.json"):
        return False
    if path.is_absolute() or ".." in path.parts or ":" in path.parts[0]:
        raise ValueError("Unsafe path")
    return True


def _results(stream):
    """Yield only regular matching files; never follow links or extract to disk."""
    is_zip = zipfile.is_zipfile(stream)
    stream.seek(0)
    archive = zipfile.ZipFile(stream) if is_zip else tarfile.open(fileobj=stream, mode="r:*")
    with archive:
        for i, entry in enumerate(archive.infolist() if is_zip else archive):
            if i >= MAX_MEMBERS:
                raise ValueError("Archive member limit")
            if not _target(entry.filename if is_zip else entry.name):
                continue
            if is_zip:
                valid = (entry.orig_filename == entry.filename and not entry.is_dir()
                         and stat.S_IFMT(entry.external_attr >> 16) in (0, stat.S_IFREG))
                size, opener = entry.file_size, archive.open
            else:
                valid = entry.isfile() and not entry.issparse()
                size, opener = entry.size, archive.extractfile
            if not valid or not 0 < size <= MAX_RESULT_BYTES:
                raise ValueError("Invalid workflow result member")
            with opener(entry) as result:
                raw = result.read(MAX_RESULT_BYTES + 1)
            if len(raw) != size:
                raise ValueError("Workflow result length mismatch")
            yield raw


def _unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate JSON keys")
    return obj


def from_archive(path, expected_sha256, analyzed_lanes=None):
    """Verify the source on the same descriptor used for archive reads; fail closed."""
    def unavailable(reason):
        return classify_flow(None, None, analyzed_lanes, status=reason)

    if not isinstance(expected_sha256, str) or not re.fullmatch(r"[a-fA-F0-9]{64}", expected_sha256):
        return unavailable("unverified_archive")
    try:
        if not Path(path).is_file():
            return unavailable("unverified_archive")
        with Path(path).open("rb") as stream:
            before = os.fstat(stream.fileno())
            if not stat.S_ISREG(before.st_mode):
                return unavailable("unverified_archive")
            digest = hashlib.sha256()
            for block in iter(lambda: stream.read(1 << 20), b""):
                digest.update(block)
            if digest.hexdigest() != expected_sha256.lower():
                return unavailable("unverified_archive")
            stream.seek(0)
            raw = None
            for member in _results(stream):
                if raw is not None:
                    return unavailable("ambiguous_result")
                raw = member
            after = os.fstat(stream.fileno())
            if (before.st_size, before.st_mtime_ns, before.st_ctime_ns) != (
                    after.st_size, after.st_mtime_ns, after.st_ctime_ns):
                return unavailable("unverified_archive")
        if raw is None:
            return unavailable("no_workflow_results")
        obj = json.loads(raw, object_pairs_hook=_unique)
        if not isinstance(obj, dict) or not isinstance(obj.get("flow_rate"), dict):
            return unavailable("no_metric")
        data = obj["flow_rate"]
        return classify_flow(data.get("mean"), data.get("true_active"), analyzed_lanes)
    except (OSError, EOFError, TypeError, ValueError, OverflowError, RuntimeError,
            lzma.LZMAError, zlib.error, struct.error, tarfile.TarError, zipfile.BadZipFile):
        return unavailable("invalid_result")


# Text labels keep the result legible without color, including in printed reports.
_BADGES = {
    "high": ("High severity", "#922e1a", "#ffeae5", "Markedly low recorded flow. Review the source trace."),
    "medium": ("Medium severity", "#91440a", "#ffedd8", "Low recorded flow. Review alongside other run evidence."),
    "low": ("Low severity · informational", "#725300", "#fff4c9", "Below 45 alone is weak evidence; check for corroboration."),
    "no_flag": ("No low-flow flag", "#00665b", "#e4f3ed", "This check does not rule out other flow abnormalities."),
    "unresolved": ("Unresolved", "#405958", "#ebf0ee", ""),
}


def _display(number, divisor=1):
    rounded = f"{number:.2f}"
    # Do not round onto a threshold from below or hide a negative reading.
    if (number < 0 and float(rounded) == 0) or any(
            number < divisor * cutoff <= float(rounded) for cutoff in (25, 35, 45)):
        return str(number)
    return rounded


def render_flow(result):
    """One self-contained, noninteractive HTML section. No identifiers or raw source strings."""
    r = classify_flow(result.get("mean"), result.get("active_lanes"), result.get("analyzed_lanes"),
                      status=result.get("status", "unavailable"))
    severity = r["severity"]
    active, analyzed = r["active_lanes"], r["analyzed_lanes"]
    badge, ink, bg, message = _BADGES[severity]
    if severity == "unresolved":
        message = REASONS[r["status"]] + " Not assessed."
    elif r["mean"] < 0:
        message = "Negative recorded mean. Verify the sensor data; this does not establish reverse flow."
    scope = ""
    if severity != "unresolved" and analyzed is None:
        scope = " Run-wide measurement; analyzed lane count unknown."
    elif severity != "unresolved" and analyzed < active:
        scope = f" Run-wide measurement: this report covers only {analyzed} of {active} active lanes."
    equation = ""
    if severity != "unresolved":
        equation = (
            '<p style="margin:.5rem 0 .2rem;font-variant-numeric:tabular-nums">'
            f'Mean {_display(r["mean"], active)} ÷ {active} active {"lane" if active == 1 else "lanes"} = '
            f'<strong>{_display(r["normalized_mean"])} native units per lane</strong></p>'
        )
    return (
        f'<section id="csa-flow-rate" class="panel" data-flow-severity="{severity}" '
        'aria-labelledby="csa-flow-title" style="background:#fff;color:#173c3e;border:1px solid #cedbd2;'
        f'border-left:4px solid {ink};border-radius:10px;padding:1rem;margin:.7rem 0;overflow-wrap:anywhere">'
        '<div style="display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:.4rem">'
        '<h2 id="csa-flow-title" style="margin:0;font-size:1.08rem">CSA diagnostic metrics · Sequencing flow rate</h2>'
        f'<strong style="background:{bg};color:{ink};font-size:.85rem;padding:.2rem .6rem;border-radius:1rem">{badge}</strong>'
        f'</div>{equation}<p style="margin:.3rem 0;font-size:.91rem">{escape(message + scope)}</p>'
        '<p style="margin:0;color:#48635e;font-size:.8rem">Exploratory thresholds per active lane: '
        'high &lt;25 · medium 25–&lt;35 · low 35–&lt;45 · no low-flow flag ≥45. '
        'Source: ValkyrieWorkflow/results.json · flow_rate.mean ÷ flow_rate.true_active. '
        'Separate from the ranked metrics; not a cause or a pass/fail rule.</p></section>'
    )
