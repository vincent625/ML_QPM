"""Screening parity and publication safeguards for both SeqClue input routes."""
import csv
import tempfile
from pathlib import Path
import unittest

from seqclue_pipeline.screening import classify, headline, outcomes, screen_html


class ScreeningTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.raw = Path(tmp.name)
        self.trigger = dict(chip_lane_read_criterion=dict(
            barcode_screen_status="passed", total_read_criterion_status="passed",
            total_reads_value=26000000, total_reads_threshold=25000000),
            low_outcomes=[], performance_boundary="q05", barcode_qpm_enabled=True)

    def save(self, **fields):
        row = dict(outcome="mean_read_length_bp", status="available",
                   reference_physical_runs=13, reference_instruments=3, reference_q05=92,
                   reference_q95=118, reference_median=105, target_value=92,
                   match_level="cross_instrument_all_lanes", notes="<private>")
        row.update(fields)
        with (self.raw / "outcome_reference_summary.csv").open("w", newline="") as f:
            out = csv.DictWriter(f, fieldnames=row)
            out.writeheader()
            out.writerow(row)
        return outcomes(self.raw, self.trigger)

    def test_low_length_only(self):
        self.trigger.update(low_outcomes=["mean_read_length_bp"])
        status = classify(self.trigger)
        self.assertEqual(status["branches"], ["low"])
        self.assertFalse(status["read_trigger"])
        self.assertTrue(status["length_trigger"])
        self.assertNotIn("Low total reads", headline(status))
        rows = self.save(target_value=89)
        html = screen_html(status, rows)
        self.assertIn("Low vs. peers", html)
        self.assertIn("13 prior runs", html)
        self.assertIn("25,000,000", html)
        self.assertNotIn("private", repr(rows) + html)

    def test_cutoff_is_exclusive(self):
        self.assertEqual(classify(self.trigger)["classification"], "no_flag")
        self.assertFalse(self.save()[0]["low"])
        self.trigger.update(performance_boundary="median", low_outcomes=["mean_read_length_bp"])
        self.assertEqual(self.save()[0]["cutoff"], 105)
        with self.assertRaises(ValueError):
            self.save(target_value=106)

    def test_absolute_and_peer_low_reads(self):
        status = classify(dict(self.trigger, low_outcomes=["total_reads"]))
        self.assertTrue(status["read_trigger"])
        self.trigger.update(below_chip_lane_read_criterion=True, has_dropout=True)
        self.trigger["chip_lane_read_criterion"].update(total_read_criterion_status="below_threshold",
                                                         total_reads_value=405, barcode_screen_status="failed")
        status = classify(self.trigger)
        self.assertTrue(status["read_trigger"])
        self.assertEqual(status["classification"], "low_and_dropout")
        self.assertEqual(status["branches"], ["dropout", "low"])
        self.assertIn("Near-zero yield candidate", screen_html(status, []))

    def test_no_barcode_path_for_imported_library(self):
        self.trigger.update(barcode_qpm_enabled=False, has_overrepresented_candidates=True,
                            has_imbalance=True)
        status = classify(self.trigger)
        self.assertEqual(status["classification"], "other_barcode_flag")
        self.assertEqual(status["branches"], [])
        self.assertEqual(status["barcode_flags"], ["Overrepresentation"])
        self.assertIn("requires sampleToReport", screen_html(status, []))

    def test_incomplete_screen(self):
        status = classify({})
        self.assertEqual(status["classification"], "unresolved")
        rows = self.save(status="insufficient_peers", reference_physical_runs=0,
                         match_level="<private>", reference_q05="NaN", reference_q95="")
        self.assertIsNone(rows[0]["cutoff"])
        self.assertNotIn("private", repr(rows))
        self.assertIn("Insufficient prior runs", screen_html(status, rows))
        self.assertNotIn("Passed", screen_html(status, rows))
