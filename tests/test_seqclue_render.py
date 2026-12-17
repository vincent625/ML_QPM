"""Offline regression tests for the new pipeline boundaries."""
import unittest

from seqclue_pipeline.evidence_ranking import coverage, tier
from seqclue_pipeline.report import _lead_cards, _coverage, page


class Evidence(unittest.TestCase):
    def test_distinct_command_denominator(self):
        r = dict(op=20, d=2., e=2., p=.01, q=.1, tier="exploratory")
        rows = [r, r.copy(), dict(r, op=21, q=.03), dict(r, op=22, d=None, e=None, p=None, q=None, tier="not_scoreable")]
        c = coverage(rows, 10)
        self.assertEqual((c["outside"], c["nominal"], c["adjusted"]), (2, 2, 1))
        self.assertEqual(c["total"], 10)

    def test_ranking_and_rate_boundaries_differ(self):
        r = dict(op=1, d=1., e=2., p=.05, q=.05, tier="supported")
        self.assertEqual(tier(r), 0)
        c = coverage([r], 5)
        self.assertEqual((c["qualifying"],c["outside"]), (1,0))

    def test_missing_background_is_not_no_lead(self):
        html, selected = _lead_cards(None, "low", {"same_instrument":{"op":{"d":5,"e":None,"tier":"background_unavailable"}}}, {})
        self.assertFalse(selected)
        self.assertIn("usable background", html)

    def test_both_pages_without_a_case_html_input(self):
        detail = page("Details","GX9",_coverage(dict(operations=20,waveforms=0,views={})),True)
        brief = page("Summary", "A & B", "Results")
        self.assertIn('href="report.html"', detail)
        self.assertIn("No waveform investigation triggered", detail)
        self.assertIn('href="detail.html"', brief)
        self.assertIn("A &amp; B", brief)
        for text in [detail, brief]:
            self.assertNotIn("QPM Sentinel", text)
            self.assertNotIn("@@", text)
            self.assertIn("results.json", text)
