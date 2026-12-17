"""Stage exactly one local CSA as an isolated target of the activated bank.

Only the trusted manual-input reader creates intermediate tables here. No report
HTML or cached parse objects from the supplied folder are used. The caller owns
the private scratch directory and must keep it until scoring and rendering end.
"""
from __future__ import annotations

from contextlib import redirect_stdout
from dataclasses import dataclass
from io import StringIO
import json
from pathlib import Path
import re

import qpm_reference_bank as references
import run_manual_csa_plugin as manual


@dataclass(frozen=True)
class Target:
    project: Path
    observation_id: str
    config_path: Path
    sha256: str
    chip_lane: str
    archive: Path
    input_sha256: str


@dataclass(frozen=True)
class _OneFile:
    """Narrow the batch reader's directory interface to the selected file."""
    path: Path

    def iterdir(self):
        yield self.path


def _scope(record: dict) -> str:
    # A multi-lane export is one observed scope, not separate lane outcomes.
    names = [record["input_filename"]]
    if record.get("embedded_member"):
        names.append(Path(record["embedded_member"].replace("\\", "/")).name)
    lanes = {token for name in names for token in
             re.findall(r"ChipLane(\d+(?:_\d+)*)(?=[._-]|$)", name, re.I)}
    if len(lanes) != 1:
        raise ValueError("Missing or conflicting ChipLane scope in the CSA filenames")
    lane = lanes.pop()
    parts = lane.split("_")
    if not set(parts) <= {"1", "2", "3", "4"} or len(parts) != len(set(parts)):
        raise ValueError("Invalid or repeated Genexus lane")
    return lane


def _stage(archive: Path, work: Path) -> tuple[dict, str]:
    rows = manual.unpack_inputs(_OneFile(archive), work)
    if len(rows) != 1 or rows[0]["container"] != "tar":
        raise ValueError("Expected one CSA tar archive, directly or inside a ZIP bundle")
    record = rows[0]
    lane = _scope(record)
    if not re.search(r"ChipLane\d", archive.name, re.I):
        # Preserve the outer file and use the inner basename for lane parsing.
        record["input_filename"] = Path(record["embedded_member"].replace("\\", "/")).name
        manifest = work / "input_bundles.json"
        data = json.loads(manifest.read_text())
        data["archives"] = rows
        manifest.write_text(json.dumps(data, indent=2))
    return record, lane


def prepare_csa(archive: Path, work_dir: Path, bank: Path | None = None) -> Target:
    """Build a new donor-isolated view, never add this input to the fleet."""
    archive = Path(archive).resolve(strict=True)
    if not archive.is_file():
        raise ValueError("Choose one local CSA file")
    active = references.resolve_reference_bank(references.DEPLOYMENT)
    if (not (active / "combined_bank_receipt.json").is_file()
            or (bank is not None and references.resolve_reference_bank(bank) != active)):
        raise ValueError("New CSAs require the activated combined reference bank")
    work = Path(work_dir).resolve()
    if work.is_relative_to(active) or (work.exists() and (not work.is_dir() or any(work.iterdir()))):
        raise ValueError("Choose an empty scratch directory outside the reference bank")
    work.mkdir(mode=0o700, parents=True, exist_ok=True)
    # Avoid opening joblib files left by a prior attempt, even in a shared parent.
    stage = work / "input_view"
    stage.mkdir(mode=0o700)
    # The legacy batch helper prints filenames; do not include those in CLI output.
    with redirect_stdout(StringIO()):
        record, lane = _stage(archive, stage)
        manual.prepare_cases(active, stage)
    [case] = json.loads((stage / "cases.json").read_text())
    project = Path(case["project"]).resolve()
    config = Path(case["config"]).resolve()
    oid = case["observation_id"]
    if (not re.fullmatch(r"obs_[0-9a-f]+", oid) or project != stage / oid / "project"
            or config != stage / oid / "case_config.json" or not config.is_file()
            or case["chip_lane"] != lane or case["archive_sha256"] != record["archive_sha256"]
            or manual.digest(archive) != record["input_sha256"]):
        raise ValueError("Isolated CSA view does not match the selected input")
    source, donors = references.combined_source(project, oid, verify_view_files=True)
    if source != active or donors is None or oid in donors:
        raise ValueError("Isolated target verification failed")
    return Target(project, oid, config, record["archive_sha256"], lane,
                  Path(record["local_path"]), record["input_sha256"])
