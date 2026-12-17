"""Descriptive history for retrospective diagnostic leads; never a fault classifier.

Optional sidecar (JSON array, one entry per observation), for example:

  [{"observation_id":"obs_example", "verified":true, "chip_lot":"lot_A",
    "reagent_lot":"lot_B", "service":{"issue_A":"confirmed"},
    "control":{"cf1":"pass", "inline":"unknown"}}]

Only import independently reviewed findings, not predictions or operation labels.
The upstream custodian attests verification and supplies stable pseudonyms only;
this code checks consistency, not provenance. Service values: confirmed, refuted,
unknown for a specific mechanism. Control values: pass, fail, unknown. Omitted
fields mean unknown. No identifiers besides the observation join key are emitted.
Service/control outcomes are separate retrospective annotations, never predictors,
matching criteria, or causal labels.
"""

from collections import defaultdict
from datetime import datetime, timezone
import json
import math
from pathlib import Path


_LOTS = ("chip_lot", "reagent_lot")
_MISSING = {"", "unknown", "missing", "na", "nan", "n/a", "null", "none", "nat",
            "<na>", "unavailable", "not available", "unspecified", "-"}


def _token(value):
    value = str(value).strip()
    return None if value.casefold() in _MISSING else value


def _time(value):
    """Numerical seconds, or ISO-8601; naive timestamps are assumed UTC."""
    if isinstance(value, bool) or _token(value) is None:
        return None
    try:
        try:
            seconds = float(value)
        except (ValueError, TypeError):
            dt = datetime.fromisoformat(str(value).strip().replace("Z", "+00:00"))
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            seconds = dt.timestamp()
        return seconds if math.isfinite(seconds) else None
    except (ValueError, OverflowError, OSError):
        return None


def load_support(path):
    """Read the optional JSON array for build_history; reject duplicate fields."""
    def unique(items):
        result = dict(items)
        if len(result) != len(items):
            raise ValueError("Duplicate key in support metadata")
        return result

    return json.loads(Path(path).read_text(encoding="utf-8"), object_pairs_hook=unique)


def _validated_support(rows):
    if not isinstance(rows, list):
        raise ValueError("Support must be a JSON array")
    by_id = {}
    allowed = {"observation_id", "verified", "service", "control", *_LOTS}
    for row in rows:
        if not isinstance(row, dict) or row.keys() - allowed or row.get("verified") is not True:
            raise ValueError("Only verified support with recognized fields is accepted")
        oid = row.get("observation_id")
        if not isinstance(oid, str) or not _token(oid) or oid in by_id:
            raise ValueError("Missing or duplicate support observation")
        for field in _LOTS:
            if row.get(field) is not None and not isinstance(row[field], str):
                raise ValueError("Lots must be pseudonymous string tokens")
        for field, statuses in (("service", ("confirmed", "refuted", "unknown")),
                                ("control", ("pass", "fail", "unknown"))):
            values = row.get(field, {})
            if not isinstance(values, dict) or any(
                    not _token(key) or value not in statuses for key, value in values.items()):
                raise ValueError(f"Invalid {field} annotation")
        if row.get("control", {}).keys() - {"cf1", "inline"}:
            raise ValueError("Unrecognized control type")
        by_id[oid] = row
    return by_id


def _lot(record, annotation, field):
    original = _token(record.get(field))
    supplied = _token(annotation.get(field))
    if original and supplied and original != supplied:
        raise ValueError("Conflicting lot metadata for one observation")
    return original or supplied


def _summarize(prior, current, issue, annotation):
    inst, lots = current["instrument_id"], current["lots"]
    groups = ["same_instrument", "other_instruments"]
    for lot in _LOTS:
        for relation in ("same", "different"):
            groups.extend((f"same_instrument_{relation}_{lot}",
                           f"{relation}_{lot}_other_instruments"))
    counters = {group: {"k": 0, "n": 0, "instruments": set()} for group in groups}

    def count(group, hit, prior_inst):
        counter = counters[group]
        counter["n"] += 1
        counter["k"] += int(hit)
        counter["instruments"].add(prior_inst)

    for previous in prior:
        if previous["ts"] >= current["ts"]:
            break
        if previous["physical_run_id"] == current["physical_run_id"]:
            continue
        prior_inst = previous["instrument_id"]
        hit = issue in previous["leads"]
        same = inst == prior_inst
        count("same_instrument" if same else "other_instruments", hit, prior_inst)
        for lot in _LOTS:
            old = previous["lots"][lot]
            if not old or not lots[lot]:
                continue
            rel = "same" if old == lots[lot] else "different"
            count(f"same_instrument_{rel}_{lot}" if same else f"{rel}_{lot}_other_instruments",
                  hit, prior_inst)
    for counter in counters.values():
        counter["instruments"] = len(counter["instruments"])

    notes = []
    if not current["eligible"]:
        notes.append("History unavailable: missing time or matching context.")
    elif not counters["same_instrument"]["n"]:
        notes.append("No earlier evaluated match on this instrument.")
    elif counters["same_instrument"]["k"]:
        notes.append("Earlier matched runs on this instrument also flagged; cause unresolved.")
    for lot in _LOTS:
        label = lot.replace("_", " ")
        if counters[f"same_instrument_different_{lot}"]["k"]:
            notes.append(f"Recurs on this instrument across {label}s.")
        if counters[f"same_{lot}_other_instruments"]["k"]:
            notes.append(f"Recurs on another instrument sharing this {label}.")
    controls = {key: annotation.get("control", {}).get(key, "unknown") for key in ("cf1", "inline")}
    control = "; ".join(f"{k}: {v}" for k, v in controls.items() if v != "unknown")
    return {**counters, "service": annotation.get("service", {}).get(issue, "unknown"),
            "control": control or "unknown", "controls": controls, "notes": notes,
            "lot_known": {field: bool(lots[field]) for field in _LOTS}}


def build_history(records, support=None):
    """Return {observation_id: {flagged_mechanism: history}}.

    Input records: observation_id, physical_run_id, instrument_id, ts, chip_type,
    workflow, evaluated and leads (lists of mechanism IDs; leads ⊆ evaluated).
    Optional chip_lot/reagent_lot must already be vetted pseudonyms. A prior
    physical run counts once per exact chip/workflow/issue if evaluated (n);
    any matched sibling flagged counts once (k). Never call unflagged runs good.
    Use latest sibling time for availability; never use tied or later runs.
    Unknown lot pairs contribute only to unstratified counts, not lot contrasts.
    """
    vetted = _validated_support([] if support is None else support)
    by_id, grouped = {}, defaultdict(list)
    for row in records:
        oid = row["observation_id"]
        if not _token(oid) or oid in by_id:
            raise ValueError("Missing or duplicate observation")
        if isinstance(row["leads"], str) or isinstance(row["evaluated"], str):
            raise ValueError("Expected lists of mechanism IDs")
        if not set(row["leads"]).issubset(row["evaluated"]):
            raise ValueError("A lead must also be evaluated")
        fields = ("physical_run_id", "instrument_id", "chip_type", "workflow")
        context = {key: _token(row.get(key)) for key in fields}
        ts = _time(row.get("ts"))
        lots = {key: _lot(row, vetted.get(oid, {}), key) for key in _LOTS}
        valid = ts is not None and all(context.values())
        by_id[oid] = {**row, **context, "ts": ts, "lots": lots, "eligible": valid}
        if valid:
            grouped[context["physical_run_id"], context["chip_type"], context["workflow"]].append(by_id[oid])
    if vetted.keys() - by_id.keys():
        raise ValueError("Support observation outside input cohort")

    index = defaultdict(list)
    for (_, chip, workflow), siblings in grouped.items():
        if len({s["instrument_id"] for s in siblings}) != 1:
            raise ValueError("Physical run has conflicting instruments")
        for issue in set().union(*(s["evaluated"] for s in siblings)):
            tested = [s for s in siblings if issue in s["evaluated"]]
            lots = {}
            for field in _LOTS:
                tokens = {s["lots"][field] for s in tested}
                lots[field] = tokens.pop() if len(tokens) == 1 else None
            index[chip, workflow, issue].append({
                **tested[0], "ts": max(s["ts"] for s in siblings), "lots": lots,
                "leads": set().union(*(s["leads"] for s in tested))})
    for runs in index.values():
        runs.sort(key=lambda run: run["ts"])

    result = {}
    for oid, row in by_id.items():
        result[oid] = {}
        for issue in row["leads"]:
            prior = index[row["chip_type"], row["workflow"], issue] if row["eligible"] else []
            result[oid][issue] = _summarize(prior, row, issue, vetted.get(oid, {}))
    return result
