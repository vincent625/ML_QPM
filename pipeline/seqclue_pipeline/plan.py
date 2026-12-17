"""Only resume a fleet run with the same roster, references and scoring code."""
import json


def compatible(path, requested):
    return json.loads(path.read_bytes()) == requested
