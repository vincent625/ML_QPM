"""Regression tests for resubmitting a target to a donor-only bank."""
from concurrent.futures import ThreadPoolExecutor
import json
import zipfile

import pandas as pd
import pyarrow.parquet as pq
import pytest

import qpm_command_elapsed as timing
import qpm_reference_bank as refs
import qpm_trace_quality as quality
import run_manual_csa_plugin as manual


def _inputs(root):
    records, keys = [], []
    for aid, errors in (("prior", [0]), ("target", [0, 72, 0])):
        path = root / (aid + ".zip")
        lines = []
        for i, error in enumerate(errors, 1):
            lines.extend([
                f"Sep 15 10:0{i}:00.000 host in PIP.Aspirate id=2 vol=10",
                f"Sep 15 10:0{i}:01.000 host PipSndV1 id:2,pipCmd:GAid{i:04d}ai00100",
                f"Sep 15 10:0{i}:03.125 host pipette recv id = 2, ret = GAid{i:04d}er{error:02d}",
            ])
            keys.append(dict(archive_id=aid, operation_index=i, pipette="PIP2",
                             operation_id=timing.operation_id(aid, i)))
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr("CSA/debug", "\n".join(lines))
        records.append(dict(archive_id=aid, sha256=refs.file_sha256(path), local_path=str(path)))
    pd.DataFrame(records).to_csv(root / "csa_transfer_manifest.csv", index=False)
    waves = pd.DataFrame(keys)
    waves.to_parquet(root / "qpm_operation_waveforms.parquet", index=False)
    return waves


@pytest.fixture
def fake_workers(monkeypatch):
    for source in (quality, timing):
        monkeypatch.setattr(source, "ProcessPoolExecutor", lambda **kw: ThreadPoolExecutor(1))
    monkeypatch.setattr(refs, "_packaged", type(refs._packaged)("test_bank", default=None))


@pytest.mark.parametrize("retained", [True, False])
def test_prior_slice_never_masks_incoming_timing(tmp_path, fake_workers, retained):
    waves = _inputs(tmp_path)
    bank = tmp_path / "bank"
    bank.mkdir()
    timing.extract_projects([tmp_path], bank, workers=1)
    path = bank / timing.CACHE_NAME
    history = pq.read_table(path)
    # Target either donated one operation or has none despite a stale entry.
    pq.write_table(history.slice(0, 2 if retained else 1), path)
    manifest = bank / timing.MANIFEST_NAME
    doc = json.loads(manifest.read_bytes())
    doc["cache_sha256"] = refs.file_sha256(path)
    manifest.write_text(json.dumps(doc))
    before = {p: refs.file_sha256(p) for p in (path, manifest)}
    (tmp_path / "prior.zip").rename(tmp_path / "offline.zip")
    manual._stage_timing_history(bank, tmp_path, {"prior"}, compact=True)
    current = timing.ensure_target_command_elapsed_cache(tmp_path, {"target"})
    assert current["operations"] == len(waves)
    assert sorted(a["archive_id"] for a in current["archives"]) == ["prior", "target"]
    frame, _ = timing.attach_command_elapsed(waves, tmp_path)
    assert frame.command_elapsed_verified.tolist() == [True, True, False, True]
    assert frame.command_elapsed_s.iloc[3] == 2.125
    assert before == {p: refs.file_sha256(p) for p in before}
    with pytest.raises(FileExistsError):
        manual._stage_timing_history(bank, tmp_path, {"prior"}, compact=True)


def test_identical_archive_signature_still_restores_er72(tmp_path, monkeypatch, fake_workers):
    _inputs(tmp_path)
    table, audit = quality.ensure_trace_quality_cache(tmp_path)
    assert audit["er72_operations"] == 1
    bank = tmp_path / "bank"
    bank.mkdir()
    prior = table[table.operation_index == 1]
    prior.to_parquet(bank / "qpm_trace_quality.parquet", index=False)
    for row in audit["archives"]:
        row.update(operations=1, er72_operations=0)
    audit.update(operations=2, er72_operations=0)
    (bank / "qpm_trace_quality_manifest.json").write_text(json.dumps(audit))
    (tmp_path / "prior.zip").rename(tmp_path / "offline.zip")
    # All three parts of the identity signature match for this resubmission.
    monkeypatch.setattr(refs, "archive_signatures",
                        lambda *args: (audit["input_signatures"], {"prior"}, bank))
    refreshed, log = quality.ensure_trace_quality_cache(tmp_path)
    assert log["er72_operations"] == 1
    assert refreshed.loc[refreshed.archive_id == "target", "qpm_waveform_eligible"].tolist() == [True, False, True]
    assert len(pd.read_parquet(tmp_path / "qpm_trace_quality.parquet")) == 4
    assert len(pd.read_parquet(bank / "qpm_trace_quality.parquet")) == 2


def test_archive_hash_excludes_renamed_run_and_siblings():
    core = pd.DataFrame(dict(archive_id=["first", "other_lane", "other_run"],
                             physical_run_id=["same", "same", "different"],
                             archive_sha256=["a", "b", "c"], run_start_time=[None] * 3))
    target = {"row": {"archive_id": "new", "physical_run_id": "new_run"}, "manifest": {"sha256": "a"}}
    assert manual.manual_target_physical_runs(core, [target]) == {"new_run", "same"}
