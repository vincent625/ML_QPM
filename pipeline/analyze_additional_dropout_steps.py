"""Reusable QPM functions; historical individual-case illustrations are not included."""
from __future__ import annotations
import re

FAMILY_PATTERNS = [
    (r"udg_dispense_ffpe_dna_template", "DNA-template dispense into UDG reaction"),
    (r"udg_transfer_5u_l_from_udg_", "UDG transfer to DNA reaction well"),
    (r"rt_transfer_15ul_from_rt_reaction", "RT branch-split transfer"),
    (r"target_amp_transfer_21u_l_of_dna_at_mastermix", "DNA target-amplification mastermix transfer"),
    (r"target_amp_transfer_15u_l_of_rna_at_mastermix", "RNA target-amplification mastermix transfer"),
    (r"partial_digestion_transfer", "Partial-digestion reagent transfer"),
    (r"ligate_adapters_aspirate_all_digested_sample_and_oil", "Adapter-ligation reaction-well aspiration"),
    (r"ligate_adapters_dispense_digested_sample_to_barcode", "Adapter-ligation barcode-well dispense"),
    (r"ligate_adapters_aspirate_digested_sample_and_resuspended_barcode", "Adapter-ligation barcode-well recovery aspiration"),
    (r"ligate_adapters_dispense_all_digested_sample_with_resuspended_barcode", "Adapter-ligation return dispense to reaction well"),
    (r"ligate_adapters_transfer_9u_l_from_la_mastermix", "Ligation-mastermix addition"),
    (r"function_transfer_25u_l_of_oil", "Oil-overlay transfer"),
    (r"function_mixing_of_ampliseq_reaction", "Reaction-well mixing"),
    (r"ampure_transferring_.*from_at_reaction", "AMPure cleanup transfer out of reaction well"),
    (r"ampure_transferring_52ul_eluted_library", "AMPure eluted-library return to reaction well"),
    (r"pcrplate_rinse_out_serially_dispense", "PCR-well rinse dispense"),
    (r"pcrplate_rinse_out_aspirate", "PCR-well rinse aspiration"),
    (r"equalizer_transfer_12ul_eq_capture", "Equalizer-capture addition"),
    (r"equalizer_pool_27", "Equalizer pooling aspiration"),
]


def family_name(process_step: object) -> str:
    text = str(process_step).lower()
    for pattern, label in FAMILY_PATTERNS:
        if re.search(pattern, text):
            return label
    cleaned = re.sub(r"_[0-9a-f]{10,16}$", "", text)
    cleaned = re.sub(r"(?:well|position)_?\d+", "well_N", cleaned)
    cleaned = re.sub(r"(?:ctrl|oil|capture|switch|mastermix)_?\d+", r"\g<0>_N", cleaned)
    cleaned = re.sub(r"\d+", "N", cleaned)
    cleaned = re.sub(r"_+", " ", cleaned).strip()
    if cleaned in {"", "unnamed"}:
        return "Unresolved/unnamed operation"
    return "Other: " + cleaned[:82]
