"""Synthetic timing fixtures, not measured TB-07 observations."""
from io import BytesIO
import json
from pathlib import Path
import zipfile
import pandas as pd
import pytest
import qpm_command_elapsed as q

def op(t="Sep 15 10:00:00.000",p=1,m="Aspirate",v=20):
    return f"{t} host in PIP.{m} id = {p} vol = {v}"
def send(t="Sep 15 10:00:01.000",p=1,c="GA",i=41):
    return f"{t} host PipSndV1 id:{p},pipCmd:{c}id{i:04d}ai00200"
def reply(t="Sep 15 10:00:07.210",p=1,c="GA",i=41,e=0):
    return f"{t} host pipette recv id = {p}, ret = {c}id{i:04d}yl1111er{e:02d}"
def parse(lines):
    return q.parse_command_elapsed(BytesIO(("\n".join(lines)+"\n").encode()),"archive","sha")[0]

def test_fractional_duration_excludes_retrieval():
    row,=parse([op(),send(),reply(),send("Sep 15 10:00:10.000",c="RX",i=42),reply("Sep 15 10:00:11.000",c="RX",i=42)])
    assert row["command_elapsed_s"]==pytest.approx(6.210)
    assert row["command_elapsed_verified"]
    assert row["command_elapsed_timestamp_resolution_s"]==.001
    assert row["command_elapsed_lower_s"]==pytest.approx(6.209)
    assert row["command_elapsed_upper_s"]==pytest.approx(6.211)
    assert row["command_sent_source_line"]==2
    assert row["command_reply_source_line"]==3

def test_coarse_precision():
    row,=parse([op(),send("Sep 15 10:00:01"),reply("Sep 15 10:00:07")])
    assert [row[x] for x in ["command_elapsed_s","command_elapsed_lower_s","command_elapsed_upper_s","command_elapsed_timestamp_resolution_s"]]==[6,5,7,1]

def test_interleaved_channel_identity():
    rows=parse([op(p=1),op(p=2),send(p=1),send(p=2),reply("Sep 15 10:00:04.000",p=2),reply(p=1)])
    assert [r["command_elapsed_s"] for r in rows]==[6.21,3.]

def test_duplicate_reply_uses_first_endpoint():
    row,=parse([op(),send(),reply(),reply().replace("pipette recv","pipette response,").replace("ret =","ret=")])
    assert row["command_elapsed_s"]==6.21
    assert row["command_elapsed_duplicate_reply_count"]==1

@pytest.mark.parametrize("lines,status",[
    ([op()],"missing_motion_send"),([op(),send()],"missing_matching_motion_reply"),
    ([op(),send(),reply(i=99)],"missing_matching_motion_reply"),
    ([op(),send(),reply(e=72)],"motion_reply_error"),
    ([op(),send(),reply().replace("er00","")],"reply_success_status_unverified"),
    ([op(),send().removeprefix("Sep 15 10:00:01.000 "),reply()],"missing_command_or_reply_timestamp"),
    ([op(),send(),reply("Sep 15 10:00:01.000")],"nonpositive_elapsed_or_timestamp_quantization"),
    ([op(),send(c="GD"),reply(c="GD")],"operation_command_type_mismatch"),
    ([op(),send(),reply(),reply(e=72)],"conflicting_duplicate_reply"),
    ([op(),send(),reply(),send("Sep 15 10:00:08.000",i=42),reply("Sep 15 10:00:10.000",i=42)],"multiple_motion_commands_unresolved"),
    ([op(),send(),"Sep 15 09:59:59 host unrelated message",reply()],"clock_rollback_or_domain_change"),
])
def test_abstentions(lines,status):
    row,=parse(lines)
    assert row["command_elapsed_status"]==status
    assert row["command_elapsed_s"] is None and not row["command_elapsed_verified"]

def test_dated_year_rollover():
    row,=parse([op("Dec 31 23:59:58.000"),send("Dec 31 23:59:59.000"),reply("Jan 01 00:00:05.210")])
    assert row["command_elapsed_s"]==6.21

def test_time_only_rollover_not_assumed():
    row,=parse([op("23:59:58.000"),send("23:59:59.000"),reply("00:00:05.210")])
    assert row["command_elapsed_status"]=="clock_rollback_or_domain_change"

def test_zone_change_not_converted():
    row,=parse([op("2026-11-01T01:59:58.000-0700"),send("2026-11-01T01:59:59.000-0700"),reply("2026-11-01T01:00:05.210-0800")])
    assert row["command_elapsed_status"]=="clock_domain_mismatch"

def test_planning_headers_preserve_operation_identity():
    rows=parse([op(),op(),op(),send(),reply()])
    assert [r["operation_index"] for r in rows]==[1,2,3]
    assert rows[-1]["operation_id"]==q.operation_id("archive",3)

def cache(p):
    rows=parse([op(),send(),reply()])
    pd.DataFrame(rows).to_parquet(p/q.CACHE_NAME,index=False)
    pd.DataFrame([{"archive_id":"archive","sha256":"sha"}]).to_csv(p/"csa_transfer_manifest.csv",index=False)
    m={"version":q.VERSION,"status":"completed","cache_sha256":q.file_sha256(p/q.CACHE_NAME),"parser_code_sha256":q.file_sha256(Path(q.__file__))}
    (p/q.MANIFEST_NAME).write_text(json.dumps(m))
    return pd.DataFrame([{k:rows[0][k] for k in q.KEYS+["operation_id","operation","programmed_volume_ul"]}])

def test_join_scope_duplicates_and_order(tmp_path):
    f=cache(tmp_path); f=pd.concat([f,f],ignore_index=True); f["observation_id"]=["scope2","scope1"]
    a,m=q.attach_command_elapsed(f,tmp_path)
    assert a.observation_id.tolist()==["scope2","scope1"]
    assert a.command_elapsed_s.tolist()==[6.21,6.21]
    assert m["attached_verified_operations"]==2

@pytest.mark.parametrize("field,value",[("operation_id","wrong"),("operation","dispense"),("programmed_volume_ul",99)])
def test_join_identity_guards(tmp_path,field,value):
    f=cache(tmp_path); f[field]=value
    with pytest.raises(ValueError): q.attach_command_elapsed(f,tmp_path)

def test_missing_cache_abstains_without_extraction(tmp_path):
    a,m=q.attach_command_elapsed(pd.DataFrame({"x":[1]}),tmp_path)
    assert not a.command_elapsed_verified.iloc[0]
    assert a.command_elapsed_status.iloc[0]=="timing_sidecar_unavailable"
    assert m["status"]=="unavailable" and not list(tmp_path.iterdir())

@pytest.mark.parametrize("tamper",["cache","code","source"])
def test_hash_guards(tmp_path,tamper):
    f=cache(tmp_path)
    if tamper=="source": pd.DataFrame([{"archive_id":"archive","sha256":"wrong"}]).to_csv(tmp_path/"csa_transfer_manifest.csv",index=False)
    else:
        m=json.loads((tmp_path/q.MANIFEST_NAME).read_text()); m["cache_sha256" if tamper=="cache" else "parser_code_sha256"]="wrong"
        (tmp_path/q.MANIFEST_NAME).write_text(json.dumps(m))
    with pytest.raises(ValueError): q.attach_command_elapsed(f,tmp_path)

def test_archive_format_and_hash(tmp_path):
    p=tmp_path/"misnamed.CSA.txz"
    with zipfile.ZipFile(p,"w") as z: z.writestr("CSA/debug","\n".join([op(),send(),reply()]))
    rows,s=q.extract_archive({"archive_id":"archive","local_path":str(p),"sha256":q.file_sha256(p)})
    assert s["status"]=="parsed" and s["archive_hash_verified"]
    assert rows[0]["command_elapsed_s"]==6.21 and rows[0]["command_elapsed_member_sha256"]
    rows,s=q.extract_archive({"archive_id":"archive","local_path":str(p),"sha256":"wrong"})
    assert not rows and s["error"]=="archive_hash_mismatch"

def test_ambiguous_debug_members(tmp_path):
    p=tmp_path/"ambiguous.zip"
    with zipfile.ZipFile(p,"w") as z:
        z.writestr("x/CSA/debug",op()); z.writestr("y/CSA/debug",op())
    rows,s=q.extract_archive({"archive_id":"archive","local_path":str(p),"sha256":q.file_sha256(p)})
    assert not rows and s["status"]=="failed"

def test_target_hook_rejects_reference_bank(tmp_path):
    with pytest.raises(ValueError,match="reference bank"):
        q.ensure_target_command_elapsed_cache(tmp_path/"reference_banks"/"active",{"a"})

def test_corrupt_concatenated_volume_retains_later_operation_index():
    rows=parse([op(v="722026-03-25"),send(),reply(),op("Sep 15 10:00:08.000"),send("Sep 15 10:00:09.000",i=42),reply("Sep 15 10:00:15.210",i=42)])
    assert rows[0]["command_elapsed_status"]=="invalid_operation_header_volume"
    assert not rows[0]["command_elapsed_verified"]
    assert rows[1]["operation_index"]==2
    assert rows[1]["operation_id"]==q.operation_id("archive",2)
    assert rows[1]["command_elapsed_s"]==6.21

def test_target_append_preserves_baseline_and_filters_project(tmp_path,monkeypatch):
    old=cache(tmp_path)
    manifest=json.loads((tmp_path/q.MANIFEST_NAME).read_text())
    manifest["archives"]=[{"archive_id":"archive","status":"parsed"}]
    (tmp_path/q.MANIFEST_NAME).write_text(json.dumps(manifest))
    new=old.copy(); new["archive_id"]="target"; new["operation_id"]=q.operation_id("target",1)
    pd.concat([old,new]).to_parquet(tmp_path/"qpm_operation_waveforms.parquet",index=False)
    def fake_extract(projects,output,workers,archive_ids):
        rows=parse([op(),send(),reply()]); rows[0]["archive_id"]="target"; rows[0]["operation_id"]=q.operation_id("target",1)
        pd.DataFrame(rows).to_parquet(output/q.CACHE_NAME,index=False)
        return {"archives":[{"archive_id":"target","status":"parsed"}],"missing_archive_records":[]}
    monkeypatch.setattr(q,"extract_projects",fake_extract)
    out=q.ensure_target_command_elapsed_cache(tmp_path,{"target"})
    table=pd.read_parquet(tmp_path/q.CACHE_NAME)
    assert set(table.archive_id)=={"archive","target"}
    assert out["operations"]==2
    assert out["cache_sha256"]==q.file_sha256(tmp_path/q.CACHE_NAME)
    assert list(tmp_path.glob("*.previous.*"))
