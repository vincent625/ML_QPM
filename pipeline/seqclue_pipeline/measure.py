"""Fresh numeric stage. Store only checked, reusable data in a private case directory."""
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

from qpm_reference_bank import file_sha256
from .qpm_analysis import analyze
from .screening import classify

# Files consumed by ranking and the final report, never published wholesale.
INPUTS = ("run_metadata.json", "outcome_reference_summary.csv", "barcode_dropout_calls.csv",
          "qpm_command_elapsed_audit.json", "qpm_command_elapsed_target.csv", "qpm_excluded_traces.csv",
          "qpm_operation_ledger.parquet", "qpm_step_evidence.csv",
          "qpm_baseline_same_instrument_waveforms.parquet", "qpm_baseline_cross_instrument_waveforms.parquet",
          "qpm_baseline_same_instrument_coverage.csv", "qpm_baseline_cross_instrument_coverage.csv")


def measure(ref, oid, dest, *, index=None, incoming=None):
    from .qpm_bank import COMPACT_SHA256
    if incoming is None and ref.digest == COMPACT_SHA256:
        from .compact_replay import ReplayIndex
        if getattr(ref, "replay_path", None) is None or not isinstance(index, ReplayIndex):
            raise ValueError("The compact bank is history only; complete fleet target inputs are required")
    project = incoming.project if incoming else ref.path
    config = ref.config
    if incoming:
        from qpm_dropout_plugin import load_config
        from .qpm_bank import bind_config
        config = bind_config(load_config(incoming.config_path))
        archive, expected = incoming.archive, incoming.sha256
    else:
        pid, archive, expected = ref.tasks[oid]
    start = archive.stat()
    if file_sha256(archive) != expected:
        raise ValueError("Original CSA hash mismatch")
    if dest.exists():
        raise FileExistsError("Refusing to overwrite measurements")
    with tempfile.TemporaryDirectory(prefix="seqclue-scores-") as scratch:
        raw = Path(scratch)
        log = analyze(project, oid, raw, config, index=index)
        meta = json.loads((raw / "run_metadata.json").read_text())
        if (log["reference_bank"]["manifest_sha256"] != ref.digest or
                log["archive_sha256"] != expected or
                (not incoming and pid != meta["physical_run_id"])):
            raise ValueError("Bank or primary archive identity mismatch")
        status = classify(log["qpm_trigger"])
        # CSA comparisons are intentionally independent of this numerical checkpoint.
        # A new CSA release must never reuse old metric decisions or gallery files.
        donors = ref.validate(raw, log, None)
        end = archive.stat()
        if (start.st_ino, start.st_size, start.st_mtime_ns) != (end.st_ino, end.st_size, end.st_mtime_ns):
            raise ValueError("Archive changed during scoring")
        data = dict(observation_id=oid, physical_run_id=meta["physical_run_id"], archive_sha256=expected,
                    input_sha256=incoming.input_sha256 if incoming else expected,
                    bank_sha256=ref.digest, trigger=log["qpm_trigger"], donors=donors,
                    warning_count=len(log["warnings"]), generated=log["generated_utc"],
                    runtime=log["runtime_seconds"])
        with tempfile.TemporaryDirectory(prefix=".saving-", dir=dest.parent) as output:
            stage = Path(output) / "data"
            stage.mkdir(mode=0o700)
            for name in INPUTS:
                shutil.copyfile(raw / name, stage / name)
            data["files"] = {name: file_sha256(stage / name) for name in INPUTS}
            (stage / "case.json").write_text(json.dumps(data, allow_nan=False))
            stage.rename(dest)
    return status["classification"]
