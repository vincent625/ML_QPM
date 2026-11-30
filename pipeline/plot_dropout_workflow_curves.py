"""Reusable QPM functions; historical individual-case illustrations are not included."""
from __future__ import annotations
import json
from pathlib import Path
import tarfile
import zipfile
import pandas as pd
from find_qpm_failure_examples import read_root_analysis_samples

def read_json_member(path: Path, wanted: str) -> dict:
    """Read one JSON member from a ZIP or compressed tar without extraction."""
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as archive:
            candidates = [
                name for name in archive.namelist() if name.lstrip("./") == wanted
            ]
            if not candidates:
                raise KeyError(f"{wanted} not found in {path}")
            return json.loads(archive.read(candidates[0]))
    with tarfile.open(path, "r:*") as archive:
        member = next(
            (item for item in archive.getmembers() if item.name.lstrip("./") == wanted),
            None,
        )
        if member is None:
            raise KeyError(f"{wanted} not found in {path}")
        handle = archive.extractfile(member)
        if handle is None:
            raise OSError(f"could not read {wanted} from {path}")
        return json.load(handle)


def positional_mapping(observation_id: str, path: Path) -> pd.DataFrame:
    """Build and validate the planned-order to physical-well mapping.

    Root ``analysisSamples.json`` and ``planned_run.json`` have aligned rows.
    The equality of analysisSamples.sampleExternalIds and
    planned_run.sampleBarcodeMapping.sampleId is checked at every position,
    but neither identifying field is retained.
    """
    analysis = read_root_analysis_samples(str(path))
    planned = read_json_member(path, "CSA/planned_run.json").get("object", {})
    rows = []
    flat_index = 0
    external_ids = analysis.get("sampleExternalIds") or []
    for block_index, deck in enumerate(planned.get("deckConfig") or [], start=1):
        for within_block_index, mapping in enumerate(
            deck.get("sampleBarcodeMapping") or [], start=1
        ):
            external = external_ids[flat_index] if flat_index < len(external_ids) else None
            planned_id = mapping.get("sampleId")
            rows.append(
                {
                    "observation_id": observation_id,
                    "planned_order": flat_index + 1,
                    "workflow_block": block_index,
                    "within_block_order": within_block_index,
                    "planned_material_type": str(mapping.get("sampleType") or "").upper(),
                    "barcode_plate_well": str(mapping.get("barcodePlatePosition") or "").upper(),
                    "sample_plate_well": str(mapping.get("samplePlatePosition") or "").upper(),
                    "primer_pool_position": str(deck.get("primerPoolPosition") or "").upper(),
                    "positional_join_validated": bool(
                        external is not None
                        and planned_id is not None
                        and str(external) == str(planned_id)
                    ),
                    "mapping_source": (
                        "CSA/analysisSamples.json sampleExternalIds row order validated against "
                        "CSA/planned_run.json deckConfig.sampleBarcodeMapping.sampleId; "
                        "identifiers not retained"
                    ),
                }
            )
            flat_index += 1
    mapping = pd.DataFrame(rows)
    if mapping.empty or not mapping["positional_join_validated"].all():
        raise ValueError(f"unvalidated planned barcode/well mapping for {observation_id}")
    return mapping
