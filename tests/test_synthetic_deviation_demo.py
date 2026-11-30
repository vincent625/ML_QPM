"""Data-free integration smoke test for the packaged example and real scorers."""

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
from synthetic_deviation import run_demo


class SyntheticDeviationDemoTest(unittest.TestCase):
    def test_template_and_changed_trace_use_the_same_background(self):
        result = run_demo()
        baseline, changed = result["examples"]
        self.assertEqual(result["background_operations"], 8)
        self.assertEqual(baseline["weighted_deviation_D"], 0.0)
        self.assertLess(baseline["background_excess_E"], 0.0)
        self.assertEqual(baseline["background_q95_D"], changed["background_q95_D"])
        self.assertGreater(changed["weighted_deviation_D"], changed["background_q95_D"])
        self.assertGreater(changed["background_excess_E"], 1.0)
        self.assertEqual(changed["dominant_component"], "amplitude")

    def test_missing_timing_is_not_used(self):
        for example in run_demo()["examples"]:
            self.assertEqual(example["component_mask"], "amplitude|shape|local")


if __name__ == "__main__":
    unittest.main()
