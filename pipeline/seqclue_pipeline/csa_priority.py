"""Order existing case-summary findings. These are review priorities, not new screens."""
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class Finding:
    key: str
    link: str
    name: str
    level: str
    note: str
    row: dict | None = None
    excess: float | None = None
    value: str = ""
    reference: str = ""
    urgent: bool = False


def range_excess(row):
    """Distance past the nearer limit, in full peer-interval widths."""
    if not row or row["status"] != "compared" or row["peer_runs"] < 8:
        return None
    lo, hi, x = (row[k] for k in ("q05", "q95", "target"))
    if math.isclose(lo, hi, rel_tol=1e-9, abs_tol=1e-12):
        return None
    return max(lo - x, x - hi, 0.) / (hi - lo)


def _level(excess):
    if excess is None:
        return "Review"
    return "High" if excess >= 1 else "Medium" if excess >= .25 else "Mild"


def _process(process, flow, checks):
    if flow["severity"] in {"high", "medium", "low"}:
        level = {"high":"High", "medium":"Medium", "low":"Mild"}[flow["severity"]]
        value = flow["normalized_mean"]
        row = process.get("flow_per_lane", (None,))[-1]
        # Never draw the peer chart for a different lane denominator.
        if row and row["target"] != value:
            row = None
        note = "Verify nonpositive recording" if value <= 0 else "Fixed screen per active lane"
        yield Finding("flow_per_lane", "csa-flow-rate", "Recorded flow per active lane",
                      level, note, row, range_excess(row), f"{value:.6g}", "Fixed screen", value <= 0)

    vac = checks["vacuum"]
    if vac["flagged_lanes"]:
        lanes = ", ".join(vac["flagged_lanes"])
        stages = sorted({stage for lane in vac["flagged_lanes"]
                         for stage in vac["lane_records"][lane].get("stages", [])})
        note = "Flagged lanes: " + lanes + (" · " + ", ".join(stages) if stages else "")
        row = process.get("vacuum_per_lane", (None,))[-1]
        excess = range_excess(row)
        level = "High" if _level(excess) == "High" else "Medium"
        yield Finding("vacuum_per_lane", "vacuum-integrity", "Vacuum · events per evaluated lane",
                      level, note, row, excess, "Lane warning", "Incomplete lane counts")
    if vac["integrity"] in {"all_zero", "partial_zero"}:
        complete = vac["integrity"] == "all_zero"
        yield Finding("vacuum_log", "vacuum-integrity", "Vacuum · zero-pressure pattern",
                      "High" if complete else "Medium", "Check recording integrity",
                      value=f'{vac["zero_events"]} of {vac["events"]} events',
                      reference="Vacuum log", urgent=complete)

    prep = checks["preparation"]
    if prep["state"] != "warning":
        return
    errors = prep["script"].get("error_events")
    if errors:
        yield Finding("script", "library-preparation", "Library preparation · script",
                      "High", "Script error", value=f"{errors} error event(s)",
                      reference="Script log", urgent=True)
    temperature = prep.get("temperature", {})
    for channel in temperature.get("flagged", []):
        event = temperature["channels"][channel]["largest"]
        # This is a short excursion, not the run-median temperature in the peer table.
        yield Finding(channel, "library-preparation", "Library preparation · " + channel,
                      "Medium", "Brief temperature change", value=f'{event["value"]:g} recorded',
                      reference=f'Local median {event["local_median"]:g}')
    if prep["excluded"]:
        yield Finding("Er72", "library-preparation", "Library preparation · Er72",
                      "Review", "Excluded QPM traces", value=f'{prep["excluded"]} of {prep["operations"]}',
                      reference="Trace quality")


def ordered_findings(ranked, extended, process, flow, checks, low_reads):
    findings = list(_process(process, flow, checks))
    if low_reads:
        for key, name, _, row in [*ranked, *extended]:
            if row["state"] != "supports":
                continue
            excess = range_excess(row)
            findings.append(Finding(key, "sc-" + key, name, _level(excess),
                                    "Supports low reads", row, excess))
    # Stable ties preserve the source order (including the global ML rank).
    return sorted(findings, key=lambda f: (
        ("High", "Medium", "Mild", "Review").index(f.level),
        not f.urgent, -(f.excess if f.excess is not None else -1)))
