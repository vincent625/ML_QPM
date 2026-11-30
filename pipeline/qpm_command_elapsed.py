"""Matched GA/GD command elapsed time, not liquid-movement or sample timing.

This module reads original CSA/debug streams without extracting archive members.
Only an explicit operation header, one motion send and its matching pipette /
command-ID reply establish a duration. RX waveform retrieval is never an endpoint.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from collections import Counter
from datetime import datetime, timezone
from functools import lru_cache
import hashlib
import json
import math
import multiprocessing
import os
from pathlib import Path
import re
import shutil
import tarfile
import tempfile
import zipfile

VERSION = "qpm-command-elapsed-1.0.0-matched-motion-reply"
CACHE_NAME = "qpm_command_elapsed.parquet"
MANIFEST_NAME = "qpm_command_elapsed_manifest.json"
KEYS = ["archive_id", "operation_index", "pipette"]
OP_RE = re.compile(r"\bin PIP\.(Aspirate|Dispense) id\s*=\s*(\d+) vol\s*=\s*([-+\d.]+)", re.I)
SEND_RE = re.compile(r"\bPipSndV1\s+id\s*:\s*(\d+)\s*,\s*pipCmd\s*:\s*(GA|GD|RX)id(\d+)", re.I)
REPLY_RE = re.compile(r"\bret\s*[=:]\s*(GA|GD|RX)id(\d+)([^\s,]*)", re.I)
CHANNEL_RE = re.compile(r"\bid\s*[=:]\s*(\d+)", re.I)
ERROR_RE = re.compile(r"er(\d+)", re.I)
ISO_RE = re.compile(r"^\s*(\d{4}-\d\d-\d\d[T ]\d\d:\d\d:\d\d(?:[.,]\d+)?)(Z|[+-]\d\d:?\d\d)?")
SYSLOG_RE = re.compile(r"^\s*([A-Z][a-z]{2})\s+(\d{1,2})\s+(\d\d:\d\d:\d\d(?:[.,]\d+)?)")
TIME_RE = re.compile(r"^\s*(\d\d:\d\d:\d\d(?:[.,]\d+)?)\s")
MONTHS = {name:index for index,name in enumerate(("Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"),1)}
FIELDS = ["command_elapsed_s", "command_elapsed_verified", "command_elapsed_status",
    "command_elapsed_lower_s", "command_elapsed_upper_s", "command_elapsed_timestamp_resolution_s",
    "command_sent_timestamp", "command_reply_timestamp", "command_sent_source_line",
    "command_reply_source_line", "command_elapsed_source_file", "command_elapsed_clock_basis",
    "command_elapsed_motion_command", "command_elapsed_command_id", "command_elapsed_attempt_count",
    "command_elapsed_duplicate_reply_count", "command_elapsed_archive_sha256",
    "command_elapsed_member_sha256", "command_elapsed_provenance_json"]


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def file_sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def operation_id(archive_id, index):
    return "qpmop_" + hashlib.sha256(f"{archive_id}|{index}".encode()).hexdigest()[:16]


def parse_timestamp(line):
    """Keep the logged clock domain; no timezone conversion or synchronization."""
    match = ISO_RE.match(line)
    if match:
        text, zone = match.groups()
        value = datetime.fromisoformat(text.replace(",", "."))
        basis = "logged_local_datetime:" + (zone or "unspecified_zone")
    else:
        match = SYSLOG_RE.match(line)
        if match:
            month, day, clock = match.groups()
            text = f"{month} {int(day):02d} {clock}"
            value = datetime.fromisoformat(f"2000-{MONTHS[month]:02d}-{int(day):02d}T{clock.replace(',', '.')}")
            basis = "logged_local_month_day_time_no_absolute_year"
        else:
            match = TIME_RE.match(line)
            if not match:
                return None
            text = match[1]
            value = datetime.strptime(text.replace(",", "."), "%H:%M:%S.%f" if "." in text or "," in text else "%H:%M:%S")
            basis = "logged_time_only_no_verified_day_rollover"
    fraction = re.search(r"[.,](\d+)$", text)
    resolution = 10. ** -len(fraction[1]) if fraction else 1.
    return dict(value=value, text=text, basis=basis, resolution_s=resolution)


class CommandElapsedTracker:
    """Conservative transaction matching with explicit unresolved states."""
    def __init__(self):
        self.rows, self.pending, self.sent = [], {}, {}
        self.line_number, self.clock_epoch = 0, 0
        self.last_clock = None
        self.year_offset = 0
        self.unmatched_motion_replies = 0

    def _clock(self, line):
        try:
            clock = parse_timestamp(line)
        except ValueError:
            clock = None
        if clock is None:
            return None
        if clock["basis"] == "logged_local_month_day_time_no_absolute_year":
            value = clock["value"].replace(year=2000 + self.year_offset)
            if self.last_clock and self.last_clock["basis"] == clock["basis"]:
                previous = self.last_clock["value"]
                if previous.month == 12 and previous.day == 31 and value.month == 1 and value.day == 1:
                    self.year_offset += 1
                    value = value.replace(year=2000 + self.year_offset)
            clock["value"] = value
        if self.last_clock and (clock["basis"] != self.last_clock["basis"] or clock["value"] < self.last_clock["value"]):
            self.clock_epoch += 1
        clock["epoch"] = self.clock_epoch
        self.last_clock = clock
        return clock

    def feed(self, line):
        self.line_number += 1
        # Clock changes on any timestamped log entry can invalidate an open
        # transaction, even if its endpoint timestamps look superficially valid.
        clock = self._clock(line)
        op = OP_RE.search(line)
        if op:
            channel = int(op[2])
            try: volume=float(op[3])
            except ValueError: volume=float("nan")
            row = dict(operation_index=len(self.rows) + 1, pipette=f"PIP{channel}",
                operation=op[1].lower(), programmed_volume_ul=volume,
                operation_source_line=self.line_number, attempts=[])
            self.rows.append(row)
            self.pending[channel] = row
        send = SEND_RE.search(line)
        if send:
            channel, command, cid = int(send[1]), send[2].upper(), int(send[3])
            if command == "RX":
                return
            row = self.pending.get(channel)
            if row is None:
                return
            expected = "aspirate" if command == "GA" else "dispense"
            attempt = dict(command=command, command_id=cid, send=clock, send_line=self.line_number,
                reply=None, reply_line=None, error_code=None, duplicate_replies=0,
                status="awaiting_matching_reply" if expected == row["operation"] else "operation_command_type_mismatch")
            if not math.isfinite(row["programmed_volume_ul"]) or row["programmed_volume_ul"]<0:
                attempt["status"]="invalid_operation_header_volume"
            row["attempts"].append(attempt)
            key = (channel, command, cid)
            prior = self.sent.get(key)
            if prior and prior["reply"] is None:
                prior["status"] = attempt["status"] = "ambiguous_repeated_command_id"
            self.sent[key] = attempt
        reply = REPLY_RE.search(line)
        if not reply or reply[1].upper() == "RX":
            return
        channel = CHANNEL_RE.search(line[:reply.start()])
        if not channel:
            self.unmatched_motion_replies += 1
            return
        key = (int(channel[1]), reply[1].upper(), int(reply[2]))
        attempt = self.sent.get(key)
        if attempt is None:
            self.unmatched_motion_replies += 1
            return
        payload_hash = hashlib.sha256(f"{reply[1].upper()}|{int(reply[2])}|{reply[3].lower()}".encode()).hexdigest()
        if attempt["reply_line"] is not None:
            if payload_hash == attempt.get("reply_payload_sha256"):
                attempt["duplicate_replies"] += 1
            else:
                attempt["status"] = "conflicting_duplicate_reply"
            return
        attempt.update(reply=clock, reply_line=self.line_number, reply_payload_sha256=payload_hash)
        error = ERROR_RE.search(reply[3])
        attempt["error_code"] = int(error[1]) if error else None
        if attempt["status"] != "awaiting_matching_reply":
            return
        if error is None:
            attempt["status"] = "reply_success_status_unverified"
        elif int(error[1]) != 0:
            attempt["status"] = "motion_reply_error"
        elif not clock or not attempt["send"]:
            attempt["status"] = "missing_command_or_reply_timestamp"
        elif clock["basis"] != attempt["send"]["basis"]:
            attempt["status"] = "clock_domain_mismatch"
        elif clock["epoch"] != attempt["send"]["epoch"]:
            attempt["status"] = "clock_rollback_or_domain_change"
        else:
            elapsed = (clock["value"] - attempt["send"]["value"]).total_seconds()
            if elapsed <= 0:
                attempt["status"] = "nonpositive_elapsed_or_timestamp_quantization"
            elif elapsed > 86400:
                attempt["status"] = "elapsed_exceeds_one_day_guard"
            else:
                attempt["elapsed_s"] = elapsed
                attempt["status"] = "matched_command_reply"

    def annotations(self, archive_id, archive_sha256="", member="CSA/debug", member_sha256=""):
        output = []
        for row in self.rows:
            attempts = row["attempts"]
            attempt = attempts[0] if len(attempts) == 1 else {}
            status = ("missing_motion_send" if not attempts else "multiple_motion_commands_unresolved" if len(attempts) > 1
                      else attempt["status"])
            if status == "awaiting_matching_reply": status = "missing_matching_motion_reply"
            if not math.isfinite(row["programmed_volume_ul"]) or row["programmed_volume_ul"]<0:
                status="invalid_operation_header_volume"
            verified = status == "matched_command_reply"
            sent, replied = attempt.get("send") or {}, attempt.get("reply") or {}
            elapsed = attempt.get("elapsed_s") if verified else None
            resolution = max(sent.get("resolution_s", 0), replied.get("resolution_s", 0)) or None
            provenance = []
            for item in attempts:
                provenance.append({k: item.get(k) for k in ("command", "command_id", "send_line", "reply_line", "status", "error_code", "duplicate_replies", "reply_payload_sha256")}
                    | {"sent_timestamp": (item.get("send") or {}).get("text"),
                       "reply_timestamp": (item.get("reply") or {}).get("text")})
            output.append(dict(archive_id=archive_id, operation_id=operation_id(archive_id,row["operation_index"]),
                **{k:row[k] for k in ("operation_index", "pipette", "operation", "programmed_volume_ul")},
                command_elapsed_s=elapsed, command_elapsed_verified=verified, command_elapsed_status=status,
                command_elapsed_lower_s=max(0., elapsed-sent["resolution_s"]) if verified else None,
                command_elapsed_upper_s=elapsed+replied["resolution_s"] if verified else None,
                command_elapsed_timestamp_resolution_s=resolution,
                command_sent_timestamp=sent.get("text"), command_reply_timestamp=replied.get("text"),
                command_sent_source_line=attempt.get("send_line"), command_reply_source_line=attempt.get("reply_line"),
                command_elapsed_source_file=member, command_elapsed_clock_basis=sent.get("basis"),
                command_elapsed_motion_command=attempt.get("command"), command_elapsed_command_id=attempt.get("command_id"),
                command_elapsed_attempt_count=len(attempts), command_elapsed_duplicate_reply_count=sum(a["duplicate_replies"] for a in attempts),
                command_elapsed_archive_sha256=archive_sha256, command_elapsed_member_sha256=member_sha256,
                command_elapsed_provenance_json=_json(provenance)))
        return output


def parse_command_elapsed(handle, archive_id, archive_sha256="", member="CSA/debug"):
    tracker, digest, size = CommandElapsedTracker(), hashlib.sha256(), 0
    for raw in handle:
        data = raw if isinstance(raw, bytes) else raw.encode("utf-8")
        digest.update(data); size += len(data)
        tracker.feed(data.decode("utf-8", "replace"))
    rows = tracker.annotations(archive_id, archive_sha256, member, digest.hexdigest())
    return rows, dict(source_member=member, source_member_sha256=digest.hexdigest(), source_member_bytes=size,
        unmatched_motion_replies=tracker.unmatched_motion_replies)


def extract_archive(record):
    path = Path(record["local_path"])
    source = dict(archive_id=str(record["archive_id"]), archive_sha256=str(record["sha256"]),
        local_path=str(path), status="failed", operations=0, verified_operations=0,archive_hash_verified=False)
    try:
        before = path.stat()
        actual_hash = file_sha256(path)
        if actual_hash != str(record["sha256"]):
            raise ValueError("archive_hash_mismatch")
        source["archive_hash_verified"]=True
        rows, members = [], []
        if zipfile.is_zipfile(path):
            with zipfile.ZipFile(path) as archive:
                entries = [x for x in archive.infolist() if not x.is_dir() and x.filename.rstrip("/").endswith("CSA/debug")]
                if len(entries) != 1: raise ValueError("expected_one_root_debug_member")
                with archive.open(entries[0]) as handle:
                    rows, info = parse_command_elapsed(handle, source["archive_id"], actual_hash, entries[0].filename)
                members.append(info)
        else:
            with tarfile.open(path,"r|*") as archive:
                for info in archive:
                    if info.isfile() and info.name.rstrip("/").endswith("CSA/debug"):
                        with archive.extractfile(info) as handle:
                            parsed, detail = parse_command_elapsed(handle, source["archive_id"], actual_hash, info.name)
                        rows.extend(parsed); members.append(detail)
                if len(members) != 1: raise ValueError("expected_one_root_debug_member")
        after = path.stat()
        if (before.st_size,before.st_mtime_ns) != (after.st_size,after.st_mtime_ns):
            raise ValueError("archive_changed_during_read")
        source.update(status="parsed", operations=len(rows), verified_operations=sum(row["command_elapsed_verified"] for row in rows),
            archive_hash_verified=True, source_members=members, size_bytes=before.st_size, mtime_ns=before.st_mtime_ns)
        return rows, source
    except Exception as exc:
        source.update(error_type=type(exc).__name__, error=str(exc)[:200])
        return [], source


@lru_cache(maxsize=16)
def _cache_hash(path, size, mtime_ns):
    return file_sha256(path)


def attach_command_elapsed(frame, project):
    """Read-only join; missing caches abstain and never trigger extraction."""
    import pandas as pd
    project = Path(project)
    result = frame.drop(columns=[name for name in FIELDS if name in frame], errors="ignore").copy()
    manifest_path, cache = project / MANIFEST_NAME, project / CACHE_NAME
    if not cache.is_file() or not manifest_path.is_file():
        for field in FIELDS: result[field] = None
        result["command_elapsed_verified"] = False
        result["command_elapsed_status"] = "timing_sidecar_unavailable"
        return result, dict(version=VERSION, status="unavailable", operations=len(result), verified_operations=0)
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("version") != VERSION or manifest.get("status") != "completed":
        raise ValueError("Command elapsed cache has not completed the current parser audit")
    info = cache.stat()
    if _cache_hash(str(cache.resolve()),info.st_size,info.st_mtime_ns) != manifest.get("cache_sha256"):
        raise ValueError("Command elapsed cache hash disagrees with its provenance manifest")
    code = Path(__file__); code_info = code.stat()
    if _cache_hash(str(code.resolve()),code_info.st_size,code_info.st_mtime_ns)!=manifest.get("parser_code_sha256"):
        raise ValueError("Command elapsed cache was generated by different parser code")
    if not set(KEYS) <= set(result):
        raise ValueError("Command elapsed join requires archive, operation index and pipette")
    table = pd.read_parquet(cache,filters=[("archive_id","in",list(set(result.archive_id)))])
    if table.duplicated(KEYS).any(): raise ValueError("Duplicate command elapsed operation identity")
    transfer = pd.read_csv(project/"csa_transfer_manifest.csv",usecols=["archive_id","sha256"],dtype=str)
    expected = transfer.drop_duplicates("archive_id").set_index("archive_id").sha256
    present_hashes = table[["archive_id","command_elapsed_archive_sha256"]].drop_duplicates()
    if present_hashes.command_elapsed_archive_sha256.ne(present_hashes.archive_id.map(expected)).any():
        raise ValueError("Command elapsed source hash disagrees with project transfer manifest")
    table = table.loc[:, KEYS + ["operation_id","operation","programmed_volume_ul"] + FIELDS].copy()
    table.rename(columns={"operation_id":"_elapsed_operation_id","operation":"_elapsed_operation","programmed_volume_ul":"_elapsed_volume"},inplace=True)
    result = result.merge(table,on=KEYS,how="left",validate="many_to_one",sort=False)
    if "operation_id" in result:
        mismatch = result._elapsed_operation_id.notna() & result.operation_id.ne(result._elapsed_operation_id)
        if mismatch.any(): raise ValueError("Elapsed timing operation ID disagrees with waveform identity")
    present = result._elapsed_operation_id.notna()
    if "operation" in result and (present & result.operation.ne(result._elapsed_operation)).any():
        raise ValueError("Elapsed command type disagrees with waveform operation")
    if "programmed_volume_ul" in result:
        mismatch = (pd.to_numeric(result.programmed_volume_ul,errors="coerce")-pd.to_numeric(result._elapsed_volume,errors="coerce")).abs()>1e-8
        if (present & mismatch).any(): raise ValueError("Elapsed command volume disagrees with waveform operation")
    result.drop(columns=["_elapsed_operation_id","_elapsed_operation","_elapsed_volume"],inplace=True)
    verified = result.command_elapsed_verified.map(lambda value:value is True or str(value).lower()=="true")
    verified &= result.command_elapsed_status.eq("matched_command_reply")
    values = pd.to_numeric(result.command_elapsed_s, errors="coerce")
    verified &= values.gt(0) & values.map(lambda value: math.isfinite(value) if pd.notna(value) else False)
    result["command_elapsed_verified"] = verified
    result.loc[~verified,"command_elapsed_s"] = float("nan")
    result["command_elapsed_status"] = result.command_elapsed_status.fillna("operation_timing_unavailable")
    compact = {key:manifest.get(key) for key in ("version","status","parser_code_sha256","cache_sha256","operations","verified_operations","operation_status_counts","label","warning")}
    compact.update(manifest_path=str(manifest_path.resolve()),cache_path=str(cache.resolve()),
        attached_operations=len(result),attached_verified_operations=int(verified.sum()))
    return result,compact


def extract_projects(projects, output, workers=8, archive_ids=None):
    """Build an independently written, archive-hash-verified timing sidecar."""
    import pandas as pd
    import pyarrow as pa
    import pyarrow.parquet as pq
    output = Path(output); output.mkdir(parents=True,exist_ok=True)
    cache, manifest_path = output/CACHE_NAME, output/MANIFEST_NAME
    if cache.exists() or manifest_path.exists(): raise ValueError("Preserve prior timing extraction; choose a new output directory")
    records, wanted = {}, set()
    for project in map(Path, projects):
        table = pq.read_table(project/"qpm_operation_waveforms.parquet",columns=["archive_id"],use_threads=False).to_pandas()
        wanted.update(table.archive_id.astype(str).unique())
        for record in pd.read_csv(project/"csa_transfer_manifest.csv",dtype={"archive_id":str}).to_dict("records"):
            aid = record["archive_id"]
            if aid in records and records[aid]["sha256"] != record["sha256"]:
                raise ValueError("Archive identity has conflicting hashes across projects")
            if aid not in records or not Path(records[aid]["local_path"]).exists(): records[aid] = record
    if archive_ids is not None: wanted &= set(archive_ids)
    selected = [records[aid] for aid in sorted(wanted) if aid in records]
    sources, part_paths = [], []
    float_fields = {"programmed_volume_ul","command_elapsed_s","command_elapsed_lower_s","command_elapsed_upper_s","command_elapsed_timestamp_resolution_s"}
    int_fields = {"operation_index","command_sent_source_line","command_reply_source_line","command_elapsed_command_id","command_elapsed_attempt_count","command_elapsed_duplicate_reply_count"}
    columns = KEYS + ["operation_id","operation","programmed_volume_ul"] + FIELDS
    schema = pa.schema([(name,pa.float64() if name in float_fields else pa.int64() if name in int_fields else pa.bool_() if name=="command_elapsed_verified" else pa.string()) for name in columns])
    parts = output/"archive_timing_parts"; parts.mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context("spawn")) as pool:
        pending = {pool.submit(extract_archive, record):record for record in selected}
        for index,future in enumerate(as_completed(pending),1):
            record = pending[future]
            try: rows, source = future.result()
            except Exception as exc:
                rows, source = [], dict(archive_id=record["archive_id"], archive_sha256=record["sha256"],
                    status="failed",operations=0,verified_operations=0,error_type=type(exc).__name__)
            if rows:
                frame = pd.DataFrame(rows)
                if frame.duplicated(KEYS).any(): raise ValueError("Ambiguous operation identity in command timing extraction")
                part_path = parts/(record["archive_id"]+".parquet")
                pq.write_table(pa.Table.from_pandas(frame,schema=schema,preserve_index=False),part_path)
                part_paths.append(part_path)
            sources.append(source)
            (parts/(record["archive_id"]+".json")).write_text(json.dumps(source,indent=2))
            if index % 20 == 0 or index == len(selected):
                print(_json(dict(completed_archives=index,total_archives=len(selected),
                    verified_operations=sum(s["verified_operations"] for s in sources),failed_archives=sum(s["status"]!="parsed" for s in sources))),flush=True)
    counts, total_operations, verified_operations = Counter(), 0, 0
    with pq.ParquetWriter(cache,schema) as writer:
        for path in sorted(part_paths):
            table = pq.read_table(path)
            writer.write_table(table)
            total_operations += len(table)
            verified_operations += sum(table.column("command_elapsed_verified").to_pylist())
            counts.update(table.column("command_elapsed_status").to_pylist())
    manifest = dict(version=VERSION,status="completed",generated_utc=datetime.now(timezone.utc).isoformat(),
        parser_code_sha256=file_sha256(Path(__file__)), cache_sha256=file_sha256(cache),
        projects=[str(Path(p).resolve()) for p in projects], archives=sorted(sources,key=lambda row:row["archive_id"]),
        missing_archive_records=sorted(wanted-set(records)), operations=total_operations,
        verified_operations=verified_operations, operation_status_counts=dict(counts),
        raw_debug_text_stored=False, absolute_clock_synchronization_required=False,
        label="relative command elapsed time", retrieval_delay_excluded=True,
        warning="Elapsed command time includes controller processing, programmed waits and communication overhead; it is not exclusively liquid movement. Timestamp quantization bounds are retained.")
    manifest_path.write_text(json.dumps(manifest,indent=2,sort_keys=True))
    return manifest


def ensure_target_command_elapsed_cache(project, archive_ids, workers=2):
    """Explicit ingestion hook: write only to a new isolated target project.

    A copied reference cache is extended only in this isolated project. Old
    cache files are retained by content hash; replacement is atomic and does
    not mutate the original reference-bank files or hardlinked originals.
    """
    project = Path(project)
    if "reference_banks" in project.resolve().parts:
        raise ValueError("Target ingestion cannot modify a reference bank")
    ids = set(map(str,archive_ids))
    if not ids: raise ValueError("Explicit target archive IDs are required")
    manifest_path = project/MANIFEST_NAME
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        covered = {row["archive_id"] for row in manifest.get("archives",[])}
        if manifest.get("version")!=VERSION or manifest.get("status")!="completed":
            raise ValueError("Existing target timing cache has incompatible parser provenance")
        cache = project/CACHE_NAME
        if not cache.is_file() or file_sha256(cache)!=manifest.get("cache_sha256") or file_sha256(Path(__file__))!=manifest.get("parser_code_sha256"):
            raise ValueError("Existing target timing cache failed its hash audit")
        if ids<=covered: return manifest
        import pyarrow as pa
        import pyarrow.compute as pc
        import pyarrow.parquet as pq
        stage=Path(tempfile.mkdtemp(prefix="command_elapsed_append_",dir=project))
        extra=extract_projects([project],stage,workers=workers,archive_ids=ids-covered)
        wanted=set(pq.read_table(project/"qpm_operation_waveforms.parquet",columns=["archive_id"]).column(0).to_pylist())
        merged=stage/"merged.parquet"
        counts,total,verified=Counter(),0,0
        with pq.ParquetWriter(merged,pq.read_schema(cache)) as writer:
            for source_path in (cache,stage/CACHE_NAME):
                for batch in pq.ParquetFile(source_path).iter_batches(batch_size=20000):
                    table=pa.Table.from_batches([batch])
                    table=table.filter(pc.is_in(table.column("archive_id"),value_set=pa.array(sorted(wanted))))
                    writer.write_table(table)
                    total+=len(table)
                    verified+=sum(table.column("command_elapsed_verified").to_pylist())
                    counts.update(table.column("command_elapsed_status").to_pylist())
        updated={**manifest,"generated_utc":datetime.now(timezone.utc).isoformat(),
            "cache_sha256":file_sha256(merged),"operations":total,"verified_operations":verified,
            "operation_status_counts":dict(counts),"projects":[str(project.resolve())],
            "archives":[r for r in manifest["archives"]+extra["archives"] if r["archive_id"] in wanted],
            "parent_cache_sha256":manifest["cache_sha256"],"target_append_archive_ids":sorted(ids-covered),
            "missing_archive_records":sorted(set(manifest.get("missing_archive_records",[])+extra.get("missing_archive_records",[]))&wanted)}
        staged_manifest=stage/"merged_manifest.json"
        staged_manifest.write_text(json.dumps(updated,indent=2,sort_keys=True))
        for old in (cache,manifest_path):
            preserved=old.with_name(old.name+".previous."+file_sha256(old)[:16])
            if not preserved.exists(): shutil.copy2(old,preserved)
        os.replace(merged,cache)
        os.replace(staged_manifest,manifest_path)
        return updated
    # No reference sidecar was supplied: cover this project's complete local
    # waveform population, not just its newest target.
    return extract_projects([project],project,workers=workers)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project",type=Path,action="append",required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--workers",type=int,default=8)
    parser.add_argument("--archive-id",action="append")
    args=parser.parse_args()
    if not 1 <= args.workers <= 32: parser.error("workers must be between1 and32")
    result=extract_projects(args.project,args.output,args.workers,args.archive_id)
    print(_json({key:result[key] for key in ("status","operations","verified_operations","missing_archive_records")}),flush=True)
