"""Bind the QPM release and numerical CSA references before opening any case."""
from pathlib import Path

from qpm_reference_bank import file_sha256
from .reference import Reference

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BANKS = ROOT.parent / "reference_banks" / "seqclue_037"
DEFAULT_TARGETS = ROOT / "seqclue_cache" / "targets_037"


def open_banks(directory=DEFAULT_BANKS, *, targets=None):
    from .csa_bank import CSABank
    from .qpm_bank import activate
    directory = Path(directory).resolve(strict=True)
    qpm, csa = directory / "QPM_Bank", directory / "CSA_Bank"
    ref = Reference(activate(qpm))
    ref.csa = CSABank(csa, targets_dir=targets)
    if ref.csa.source_digest != ref.digest or ref.csa.good != ref.good:
        raise ValueError("Banks must agree on the source roster and every qualified physical run")
    if targets is not None and set(ref.tasks) != set(ref.csa.targets):
        raise ValueError("Fleet target set does not match the QPM roster")
    if targets is not None:
        for oid, record in ref.csa.targets.items():
            pid, _, sha = ref.tasks[oid]
            if record["physical_run_id"] != pid or record["archive_sha256"] != sha:
                raise ValueError("Fleet target identity mismatch: " + oid)
    ref.qpm_digest = file_sha256(qpm / "manifest.json")
    ref.measurement_source = "new"
    return ref


def csa_case(ref, case, project=None):
    """Always compare fresh from numbers, including during QPM checkpoint replay."""
    oid = case["observation_id"]
    bundle = ref.csa.compare(oid, project=project, trigger=case["trigger"])
    metrics = bundle["metrics"]
    if (metrics["observation_id"] != oid or
            any(bundle["target"][k] != case[k] for k in ("observation_id","physical_run_id","archive_sha256"))):
        raise ValueError("Wrong CSA comparison target")
    peers = {p for r in metrics["rows"] for p in r["peer_run_ids"]}
    if not peers <= ref.good or case["physical_run_id"] in peers:
        raise ValueError("Ineligible historical metric donor")
    return bundle, len(peers)
