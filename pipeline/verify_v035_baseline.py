"""Verify a separately provisioned private Genexus bank against the receipt in this checkout.

This is a read-only local integrity check, not an installer, downloader, or scoring tool.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import stat
import sys


RECEIPT = Path(__file__).resolve().parents[1] / "configs" / "v035_baseline_receipt.json"
MANIFEST = "reference_bank_manifest.json"
CATALOGUE_RECEIPT = "combined_bank_receipt.json"
HEX = re.compile(r"[0-9a-f]{64}\Z")
PART = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]*\Z")
COUNTS = ("source_archives", "observations", "physical_runs", "instruments",
          "eligible_reference_physical_runs", "eligible_waveforms")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def safe_member(root, name):
    # In particular, reject Windows drive/UNC paths even when running on POSIX.
    require(isinstance(name, str) and all(PART.fullmatch(s) for s in name.split("/")),
            "An artifact is not a safe relative member name")
    path = root
    for part in name.split("/"):
        path = path / part
        require(not path.is_symlink(), "Links are not allowed in the private bank")
    require(stat.S_ISREG(path.stat().st_mode) and path.resolve().is_relative_to(root),
            "An artifact is missing or is not a local regular file")
    return path


def parse_json(blob):
    def no_duplicate(pairs):
        result = dict(pairs)
        require(len(result) == len(pairs), "Duplicate key in verification metadata")
        return result
    return json.loads(blob, object_pairs_hook=no_duplicate)


def read_small(path):
    with path.open("rb") as stream:
        blob = stream.read(2**20 + 1)
    require(len(blob) <= 2**20, "Verification metadata exceeded its size bound")
    return blob


def file_hash(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def verify(bank, receipt, *, manifest_only=False):
    """Use a trusted receipt (the CLI only accepts this checkout's fixed receipt).

    Mount/supply a stable, trusted directory. We do not extract archives, open
    serialized models, follow paths from the source inventory or change the bank.
    """
    bank = Path(bank)
    require(bank.is_dir() and not bank.is_symlink(), "Expected a local bank directory, not a link")
    root = bank.resolve(strict=True)
    require(receipt.get("schema") == "qpm-external-bank-receipt-1" and
            receipt.get("plugin_version") == "0.35.0" and
            HEX.fullmatch(receipt.get("manifest_sha256", "")), "Invalid distribution receipt")
    blob = read_small(safe_member(root, MANIFEST))
    require(hashlib.sha256(blob).hexdigest() == receipt["manifest_sha256"],
            "Bank manifest differs from the digest pinned in this checkout")
    m = parse_json(blob)
    require(isinstance(m, dict) and m.get("validation_status") == "passed" and
            m.get("bank_id") == receipt["bank_id"] and m.get("version") == receipt["bank_schema"] and
            m.get("outcome_qualified_reference") is True and m.get("source_collection_read_only") is True,
            "Wrong bank identity or missing qualification status")
    require(all(type(m.get(k)) is int and m[k] >= 0 and m[k] == receipt[k] for k in COUNTS),
            "Aggregate counts do not match the distribution receipt")
    members = m.get("artifacts")
    require(isinstance(members, dict) and CATALOGUE_RECEIPT in members and MANIFEST not in members and
            len(members) == receipt["sealed_artifacts"], "Unexpected bank artifact roster")
    require(all(isinstance(r, dict) and set(r) == {"sha256", "size_bytes"} and
                isinstance(r["sha256"], str) and HEX.fullmatch(r["sha256"]) and
                type(r["size_bytes"]) is int and r["size_bytes"] >= 0 for r in members.values()),
            "Invalid checksums or byte counts in manifest")
    require(all(isinstance(n, str) and all(PART.fullmatch(s) for s in n.split("/")) for n in members),
            "Unsafe member name in manifest")
    require(sum(r["size_bytes"] for r in members.values()) == receipt["sealed_artifact_bytes"],
            "Unexpected payload byte count")
    measured = 0
    if not manifest_only:
        for name, record in members.items():
            path = safe_member(root, name)
            require(path.stat().st_size == record["size_bytes"], "Artifact size differs from the sealed bank")
            if name == CATALOGUE_RECEIPT:
                data = read_small(path)
                digest = hashlib.sha256(data).hexdigest()
                require(digest == record["sha256"], "Catalogue receipt checksum mismatch")
                catalogue = parse_json(data)
                c = catalogue.get("catalogues", {})
                require(catalogue.get("status") == "passed" and
                        c.get("eligible_reference_instruments") == receipt["eligible_reference_instruments"] and
                        c.get("eligible_reference_physical_runs") == receipt["eligible_reference_physical_runs"] and
                        c.get("eligible_reference_waveforms") == receipt["eligible_waveforms"],
                        "Verified donor catalogue does not match the published aggregate")
            else:
                require(file_hash(path) == record["sha256"], "Artifact SHA-256 differs from the sealed bank")
            measured += 1
    return {"bank_id": receipt["bank_id"], "manifest_sha256": receipt["manifest_sha256"],
            "status": "manifest_only" if manifest_only else "verified", "artifacts_verified": measured,
            "artifacts_declared": len(members), "bytes_declared": receipt["sealed_artifact_bytes"]}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bank", required=True, type=Path, help="Local directory of the approved private bank")
    ap.add_argument("--manifest-only", action="store_true", help="Check manifest identity; skip artifact verification")
    args = ap.parse_args(argv)
    try:
        receipt = parse_json(read_small(RECEIPT))
        result = verify(args.bank, receipt, manifest_only=args.manifest_only)
    except OSError:
        print("Verification failed: a required local file is missing or unreadable.", file=sys.stderr)
        return 1
    except (ValueError, TypeError, KeyError, AttributeError) as exc:
        print("Verification failed: " + str(exc), file=sys.stderr)
        return 1
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
