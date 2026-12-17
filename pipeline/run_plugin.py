"""SeqClue: run one local CSA or the complete verified fleet, without prior HTML."""
import argparse
import os
from pathlib import Path
import tempfile

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"


def main(argv=None):
    from seqclue_pipeline import __version__
    from seqclue_pipeline.banks import DEFAULT_BANKS, DEFAULT_TARGETS, open_banks
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", action="version", version=f"SeqClue {__version__}")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--csa", type=Path)
    source.add_argument("--fleet", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, choices=range(1,13), default=8)
    parser.add_argument("--measurements", type=Path, help="Private fleet checkpoint folder")
    parser.add_argument("--follow", action="store_true", help="Publish cases from an already running numerical pass")
    parser.add_argument("--refresh-layout", action="store_true",
                        help="Rebuild existing fleet HTML only if the published files and results still match")
    parser.add_argument("--banks", type=Path, default=DEFAULT_BANKS,
                        help="Release directory containing QPM_Bank and CSA_Bank")
    parser.add_argument("--targets", type=Path, help="Private numerical target records for --fleet only")
    parser.add_argument("--replay-bank", type=Path,
                        help="Verified full v0.37 QPM_Bank for --fleet target inputs only")
    args = parser.parse_args(argv)
    if args.replay_bank and not args.fleet:
        parser.error("--replay-bank requires --fleet")
    if args.refresh_layout and not args.fleet:
        parser.error("--refresh-layout requires --fleet")
    os.umask(0o077)
    output = args.output.resolve()
    bank = args.banks.resolve()
    targets = (args.targets or DEFAULT_TARGETS).resolve() if args.fleet else None
    cache = (args.measurements or output.with_name(output.name + "_private")).resolve()
    folders = [output, bank, cache] + ([targets] if targets else [])
    if any(a.is_relative_to(b) for i,a in enumerate(folders) for j,b in enumerate(folders) if i != j):
        parser.error("Choose separate output, bank, target and private checkpoint directories")
    if args.fleet:
        from seqclue_pipeline import batch, fleet
        if args.follow and not (cache / "plan.json").is_file():
            parser.error("--follow requires an existing measurement plan")
        ref = open_banks(bank, targets=targets, replay=args.replay_bank)
        if ref.replay_path is not None:
            replay_root = ref.replay_path.parents[1]
            if any(p.is_relative_to(replay_root) or replay_root.is_relative_to(p)
                   for p in folders):
                parser.error("Keep the full replay source separate from the compact banks and outputs")
        if not args.follow:
            batch.run(cache, args.workers, reference=ref)
        fleet.publish_fleet(cache, output, args.workers, watch=args.follow, reference=ref,
                            refresh=args.refresh_layout)
        print(output / "index.html")
        return
    if args.measurements or args.follow or args.targets or output.exists():
        parser.error("For one CSA, use --csa FILE --output NEW_CASE_DIRECTORY")
    from seqclue_pipeline.extract import prepare_csa
    from seqclue_pipeline.evidence_ranking import totals
    from seqclue_pipeline.measure import measure
    from seqclue_pipeline.report import render_case
    ref = open_banks(bank)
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
