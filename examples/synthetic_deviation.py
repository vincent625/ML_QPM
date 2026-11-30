"""Exercise Sentinel's D/E scoring on invented waveforms; no CSA or bank required.

From the repository root: python examples/synthetic_deviation.py
"""

import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from qpm_background_calibration import excess_score
from qpm_weighted_deviation import weighted_deviation


def run_demo():
    progress = np.linspace(0.0, 1.0, 32)
    template = -100.0 * np.sin(np.pi * progress) ** 2

    # One invented operation per mock background run, against the same fixed
    # template. No target is used in forming the template or the background.
    scales = (0.89, 0.94, 0.97, 1.01, 1.05, 1.08, 1.13, 1.16)
    background = [
        weighted_deviation(template * scale, template)["waveform_deviation_score"]
        for scale in scales
    ]
    examples = []
    for name, scale in (("matches_template", 1.0), ("increased_excursion", 1.7)):
        result = weighted_deviation(template * scale, template)
        d = result["waveform_deviation_score"]
        bg = excess_score(d, background)
        examples.append({
            "synthetic_trace": name,
            "weighted_deviation_D": d,
            "background_excess_E": bg["historical_excess_e"],
            "component_mask": result["waveform_component_mask"],
            "dominant_component": result["waveform_dominant_component"],
            "background_q95_D": bg["historical_background_q95"],
        })
    return {
        "data": "entirely synthetic; no measured volumes or real run identifiers",
        "scope": "waveform scoring only; not the full archive or reporting pipeline",
        "background_operations": len(background),
        "interpretation": "D measures waveform difference; E > 1 exceeds this synthetic background's 95th percentile. Neither is a p-value.",
        "timing": "no command/reply timestamps supplied; timing is omitted, not imputed",
        "examples": examples,
    }


if __name__ == "__main__":
    print(json.dumps(run_demo(), indent=2, allow_nan=False))
