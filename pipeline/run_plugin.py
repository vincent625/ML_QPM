"""SeqClue: run one local CSA or the complete verified fleet, without prior HTML."""
import argparse
import os
from pathlib import Path
import tempfile

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--csa", type=Path)
    source.add_argument("--fleet", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, choices=range(1,13), default=8)
    parser.add_argument("--measurements", type=Path, help="Private fleet checkpoint folder")
    parser.add_argument("--follow", action="store_true", help="Publish cases from an already running numerical pass")
    args = parser.parse_args(argv)
    os.umask(0o077)
    output = args.output.resolve()
    from qpm_reference_bank import resolve_reference_bank, DEPLOYMENT
    bank = resolve_reference_bank(DEPLOYMENT)
    cache = (args.measurements or output.with_name(output.name + "_private")).resolve()
    if (output.is_relative_to(bank) or cache.is_relative_to(bank) or
            cache.is_relative_to(output) or output.is_relative_to(cache)):
        parser.error("Separate output, bank and private checkpoint directories are required")
    if args.fleet:
        from seqclue_pipeline import batch, fleet
        if not args.follow:
            batch.run(cache, args.workers)
        fleet.publish_fleet(cache, output, args.workers, watch=args.follow)
        print(output / "index.html")
        return
    if args.measurements or args.follow or output.exists():
        parser.error("For one CSA, use --csa FILE --output NEW_CASE_DIRECTORY")
    from seqclue_pipeline.reference import Reference
    from seqclue_pipeline.extract import prepare_csa
    from seqclue_pipeline.evidence_ranking import totals
    from seqclue_pipeline.measure import measure
    from seqclue_pipeline.report import render_case
    ref = Reference()
    with tempfile.TemporaryDirectory(prefix="seqclue-incoming-") as work:
        temp = Path(work)
        target = prepare_csa(args.csa, temp / "stage", ref.path)
        raw = temp / "data"
        measure(ref, target.observation_id, raw, incoming=target)
        total = totals(target.project).get(target.observation_id, 0)
        render_case(raw, output, ref, total, incoming=target)
    print(output / "report.html")


if __name__ == "__main__":
    main()
