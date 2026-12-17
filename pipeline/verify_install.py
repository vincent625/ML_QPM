"""Verify the standalone release without opening a customer archive or running a model."""
import argparse
import json
from pathlib import Path

from seqclue_pipeline import __version__
from seqclue_pipeline.banks import DEFAULT_BANKS, open_banks
from seqclue_pipeline.qpm_bank import COMPACT_SHA256


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--banks", type=Path, default=DEFAULT_BANKS)
    args = parser.parse_args(argv)
    if not all((args.banks / bank / "manifest.json").is_file()
               for bank in ("QPM_Bank", "CSA_Bank")):
        parser.error("Missing banks. Keep the approved SeqClue-v0.38.0-with-banks.zip outside the checkout. "
                     "After extraction specify --banks with the folder containing both banks.")
    ref = open_banks(args.banks)
    if ref.digest != COMPACT_SHA256:
        parser.error("Expected the compact v0.38.0 QPM bank.")
    info = json.loads((args.banks / "QPM_Bank" / "manifest.json").read_bytes())
    print(f"SeqClue {__version__}: both banks verified")
    print(f"QPM: {info['eligible_waveforms']:,} reference waveforms, "
          f"{info['waveform_reference_runs']} physical runs, {info['nominal_models']} volume models")
    print(f"CSA: {len(ref.good)} qualified physical runs in the common eligibility ledger")


if __name__ == "__main__":
    main()
