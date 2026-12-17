"""Compact donor lookup must not truncate the target, its siblings or repeats."""
from types import SimpleNamespace
import json

import numpy as np
import pandas as pd
import pytest

from run_flagged_qpm_batch import CANDIDATE_KEYS, CandidateIndex
from seqclue_pipeline import batch, measure
from seqclue_pipeline.compact_replay import ReplayIndex
from seqclue_pipeline.qpm_bank import COMPACT_SHA256
from seqclue_pipeline.plan import compatible


def frames():
    def operation(oid, pid, volume, valid, position):
        fields = {key: "matched" for key in CANDIDATE_KEYS}
        fields["programmed_volume_ul"] = volume
        return dict(**fields, observation_id=oid, physical_run_id=pid, operation_index=position,
                    reference_eligible=valid, command_context_status="command_verified",
                    command_elapsed_s=position + .01, qpm_profile=np.arange(32) + position,
                    container_model="container", location="well", chip_type=None)
    full = pd.DataFrame([
        operation("a", 1, 20, True, 1),
        operation("b", 2, 20, False, 1),
        operation("a", 1, 20, True, 2),
        operation("c", 2, 90, False, 1),
        operation("d", 3, 25, True, 1),
        operation("e", 4, 20, False, 1),
        operation("b", 2, 10, False, 2),
        operation("a", 1, 15, True, 3),
    ], index=np.arange(8) + 30)
    full.loc[37, "command_context_status"] = "missing_command"
    history = full.loc[[30, 32, 34]].reset_index(drop=True)
    return (full, {"quality": "full"}), (history, {"quality": "compact"})


def test_views_are_exact_and_keep_target_quality():
    full, compact = frames()
    before = CandidateIndex(full, qualified_references_only=True)
    after = ReplayIndex(full, compact)
    for oid in ("a", "b", "c", "d", "e", "not_scored"):
        expected, _ = before.view(oid)
        actual, audit = after.view(oid)
        pd.testing.assert_frame_equal(expected, actual, check_exact=True)
        assert audit["quality"] == "full"
    assert after.view("b")[0].index.tolist() == [30, 31, 32, 33, 36]
    assert after.view("a")[0].index.tolist() == [30, 32, 37]


@pytest.mark.parametrize("change", ["time", "identity", "point", "unqualified", "missing"])
def test_refuse_any_donor_change(change):
    full, (donors, meta) = frames()
    if change == "time":
        donors.loc[0, "command_elapsed_s"] += .00001
    elif change == "identity":
        donors.loc[0, "observation_id"] = "other"
    elif change == "point":
        donors.at[0, "qpm_profile"] = donors.at[0, "qpm_profile"] + 1
    elif change == "unqualified":
        donors.loc[0, "reference_eligible"] = False
    else:
        donors = donors.iloc[:2]
    with pytest.raises(ValueError, match="Compact"):
        ReplayIndex(full, (donors, meta))


def test_standalone_history_is_not_a_fleet_target(tmp_path):
    ref = SimpleNamespace(digest=COMPACT_SHA256, replay_path=None)
    with pytest.raises(ValueError, match="full replay"):
        batch.run(tmp_path, reference=ref)
    with pytest.raises(ValueError, match="complete fleet"):
        measure.measure(ref, "a", tmp_path)
    ref.replay_path = tmp_path
    with pytest.raises(ValueError, match="complete fleet"):
        measure.measure(ref, "a", tmp_path, index=CandidateIndex(frames()[1]))


def test_exact_plan(tmp_path):
    path = tmp_path / "plan.json"
    plan = {"bank": COMPACT_SHA256, "code": {"compact_replay.py": "v1"}}
    path.write_text(json.dumps(plan))
    assert compatible(path, plan)
    assert not compatible(path, {**plan, "code": {}})
