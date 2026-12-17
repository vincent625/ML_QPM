"""Identify an instrument from a Genexus physical run name."""
import re

_ORIGIN = re.compile(r'(?i)_ion(?:service|admin)_((?:gnxs-(?:vc\d+|[a-z0-9]{4})|tb-\d+))(?=-\d+-)')
_CANONICAL = re.compile(r'(?i)(?:gnxs-(?:vc\d+|[a-z0-9]{4})|tb-\d+)(?:\.[a-z0-9-]+)*')


def instrument_from_run_name(name):
    matches = {match.lower() for match in _ORIGIN.findall(str(name))}
    if len(matches) != 1:
        raise ValueError('Instrument identity cannot be recovered safely')
    return matches.pop()


def validate_instrument_hostname(name):
    if not isinstance(name, str) or not _CANONICAL.fullmatch(name):
        raise ValueError('invalid canonical instrument hostname')
    return name.lower()
