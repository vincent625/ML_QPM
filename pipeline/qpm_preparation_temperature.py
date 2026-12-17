"""Retrospective recording screen; no process setpoints or absolute thermal limits."""
from bisect import bisect_right
import csv
from datetime import datetime
from io import StringIO
from math import isfinite
from statistics import median

CHANNELS = ("PCRTemp1","PCRTemp2","PCRTemp3","ChipHeatTemp","MagSepTemp",
            "ReagentBayTemp1","ReagentBayTemp2")
FLANK = 6
MAX_WIDTH = 3
MIN_STEPS = 8
MIN_VALID = 30
VERSION = "prep-local-return-v1"


def _reading(text):
    try:
        x = float(text)
        return x if isfinite(x) and abs(x) < 1e12 else None
    except (TypeError,ValueError,OverflowError):
        return None


def _bursts(values, times, cuts, cadence, step):
    """Detect brief, reversible excursions; do not compare opposite sides of a stage change."""
    n = len(times)
    breaks = [0]
    for j in range(1,n):
        gap = times[j]-times[j-1] > 2*cadence or cuts[j] != cuts[j-1]
        breaks.append(breaks[-1]+int(gap))
    events, tested = [], 0
    for i in range(FLANK,n-FLANK):
        if breaks[i-FLANK] != breaks[i+FLANK] or not values[i]:
            continue
        before = values[i-FLANK:i]
        if not all(before) or max(before)-min(before) > 2.001*step:
            continue
        if not all(values[i+1:i+FLANK+1]):
            continue
        tested += 1
        if abs(values[i]-values[i-1]) < (MIN_STEPS-2.001)*step:
            continue
        for width in range(1,MAX_WIDTH+1):
            stop = i+width
            if stop+FLANK>n or breaks[stop+FLANK-1] != breaks[i-FLANK]:
                break
            window = values[i:stop+FLANK]
            if not all(window):
                break
            sides = before + window[width:]
            if max(sides)-min(sides) > 2.001*step:
                continue
            center = median(sides)
            delta = [x-center for x in window[:width]]
            if min(delta) < (MIN_STEPS-.001)*step and max(delta) > -(MIN_STEPS-.001)*step:
                continue
            peak = max(range(width),key=lambda k: abs(delta[k]))
            events.append(dict(elapsed_s=times[i+peak],value=values[i+peak],local_median=center,
                               delta=round(delta[peak],6),points=width))
            break
    return tested, events


def _channel(values, times, cuts, cadence):
    valid = [x for x in values if x]
    out = dict(valid=len(valid), zeros=values.count(0), invalid=values.count(None),
               median=median(valid) if valid else None,minimum=min(valid,default=None),
               maximum=max(valid,default=None),tested=0,events=0,state="unavailable")
    if len(valid)<MIN_VALID or not cadence:
        return out
    # Exported as tenths, but several sensors report only whole counts.
    step = 1.0 if all(x.is_integer() for x in valid) else .1
    tested, events = _bursts(values,times,cuts,cadence,step)
    out.update(step=step,tested=tested,events=len(events))
    if events:
        out.update(state="warning",largest=max(events,key=lambda e:abs(e["delta"])))
    elif tested >= FLANK:
        out["state"]="no_flag"
    return out


def analyze(data, first, last, boundaries):
    """Never export log content, absolute times, sample identifiers or arbitrary column names."""
    if not first or not last or first>=last:
        return None
    reader = csv.DictReader(StringIO(data.decode("utf-8-sig")),skipinitialspace=True,strict=True)
    headers = reader.fieldnames or []
    selected = [k for k in CHANNELS if k in headers]
    if "time" not in headers or not selected or len(set(headers))!=len(headers):
        return None
    times, cuts = [], []
    values = {key:[] for key in selected}
    previous = None
    for row in reader:
        if row.get("time")=="time" and all(row.get(k)==k for k in selected):
            continue
        timestamp = datetime.strptime((row.get("time") or "").strip(),"%Y-%m-%d %H:%M:%S")
        if not first<=timestamp<=last:
            continue
        elapsed = int((timestamp-first).total_seconds())
        point = tuple(_reading(row.get(k)) for k in selected)
        if times and elapsed<=times[-1]:
            if elapsed==times[-1] and point==previous:
                continue
            return None
        previous = point
        times.append(elapsed)
        cuts.append(bisect_right(boundaries,timestamp))
        for k,x in zip(selected,point):
            values[k].append(x)
    cadence = median(b-a for a,b in zip(times,times[1:])) if len(times)>1 else None
    channels = {k:_channel(v,times,cuts,cadence) for k,v in values.items()}
    flagged = [k for k,r in channels.items() if r["state"]=="warning"]
    tested = sum(r["state"]!="unavailable" for r in channels.values())
    full = bool(cadence and times[0]<=2*cadence and (last-first).total_seconds()-times[-1]<=2*cadence
                and all(b-a<=2*cadence for a,b in zip(times,times[1:])))
    state = "warning" if flagged else "no_flag" if tested==len(CHANNELS) and full else "incomplete"
    return dict(method=VERSION, state=state, channels=channels, flagged=flagged, samples=len(times),
                cadence_s=cadence, full_window=full, assessed=tested)
