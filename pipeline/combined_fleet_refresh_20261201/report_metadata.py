"""Publication-only formatting for recorded Genexus instrument and lane values.

These helpers never look for a plausible identity inside a filename, a path, or
free text. Callers are responsible for binding the source fields to the case.
"""
from itertools import combinations
import re


INSTRUMENT_UNKNOWN = "Instrument ID withheld"
LANE_UNKNOWN = "unknown"
# Site aliases and internal DNS suffixes stay in private deployment configuration.
_SPECIAL = set()
_SUFFIXES = ()
_SERIAL = re.compile(r"GNXS-?([0-9]{1,5})", re.ASCII)
_RIG = re.compile(r"(?:(GNXS)-?)?(VC|TB)-?([0-9]{1,4})", re.ASCII)
_LANES = tuple("_".join(c) for n in range(1, 5) for c in combinations("1234", n))

# Parsers of sealed older editions may also encounter the undashed forms that
# the previous static writer accepted. No DNS suffix is ever public output.
PUBLIC_INSTRUMENT_PATTERN = (r"(?:GNXS-?[0-9]{1,5}|(?:GNXS-)?(?:VC|TB)-?[0-9]{1,4}|"
                             + "|".join(re.escape(x) for x in sorted(_SPECIAL | {INSTRUMENT_UNKNOWN})) + ")")
PUBLIC_LANE_PATTERN = "(?:" + "|".join((*_LANES, LANE_UNKNOWN)) + ")"


def _ascii_text(value):
    if not isinstance(value, str) or not value.isascii():
        return ""
    return value.strip(" ").upper()


def public_instrument(value):
    """Return a short allowlisted ID, preserving recorded serial zero padding."""
    host = _ascii_text(value)
    for suffix in _SUFFIXES:
        if host.endswith(suffix):
            host = host[:-len(suffix)]
            break
    if host in _SPECIAL:
        return host
    serial = _SERIAL.fullmatch(host)
    if serial:
        return "GNXS-" + serial[1]
    rig = _RIG.fullmatch(host)
    if rig:
        return ("GNXS-" if rig[1] else "") + rig[2] + rig[3]
    return INSTRUMENT_UNKNOWN


def public_lane(value):
    """Return a verified lane set in the public underscore form; never guess."""
    lane = str(value) if type(value) is int else _ascii_text(value)
    if lane.startswith("CHIPLANE"):
        lane = lane[len("CHIPLANE"):]
    # Only ordered, non-repeating physical lanes 1–4. In particular, strings
    # containing a lane embedded in a filename or unresolved scope stay unknown.
    return lane if lane in _LANES else LANE_UNKNOWN
