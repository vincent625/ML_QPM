"""Synthetic, offline checks on the within-recording temperature screen."""
from datetime import datetime, timedelta
import json
import unittest

import qpm_preparation_temperature as thermal
import qpm_process_checks as checks
import qpm_csa_unified as panel
import qpm_mechanisms as mech


START = datetime(2000, 1, 1)
END = START + timedelta(seconds=119)
CHANNELS = ("PCRTemp1", "PCRTemp2", "PCRTemp3", "ChipHeatTemp", "MagSepTemp",
            "ReagentBayTemp1", "ReagentBayTemp2")
SCRIPT = (b"module,time,status\nLibPrep,2000_01_01-00:00:00,started\n"
          b"LibPrep,2000_01_01-00:01:59,completed\n")


def recording(changes=None, *, seconds=range(120), channels=CHANNELS):
    """Map (second, zero-based channel) to a reading in an otherwise flat trace."""
    changes = changes or {}
    header = ",".join(("time", *channels, "unrelated"))
    lines = [header]
    for t in seconds:
        if t == 60:
            lines.append(header)
        dt = START + timedelta(seconds=t)
        values = [str(changes.get((t, j), 100)) for j in range(len(channels))]
        lines.append(",".join([str(dt), *values, "private text"]))
    return ("\n".join(lines)+"\n").encode()


def screen(changes=None, *, boundaries=(), **options):
    return thermal.analyze(recording(changes, **options), START, END, boundaries)


class TemperatureScreen(unittest.TestCase):
    def test_window_only_repeated_headers_and_no_free_text(self):
        result = screen({(-1, 0): 900, (120, 0): 900}, seconds=range(-1, 121))
        self.assertEqual(result["state"], "no_flag")
        self.assertEqual((result["samples"], result["assessed"]), (120, 7))
        self.assertEqual(set(result["channels"]), set(CHANNELS))
        for row in result["channels"].values():
            self.assertEqual((row["minimum"], row["median"], row["maximum"]), (100, 100, 100))
            self.assertEqual(row["events"], 0)
        summary = json.dumps(result, allow_nan=False)
        for token in ("private text", "2000-01-01", "unrelated"):
            self.assertNotIn(token, summary)

    def test_positive_negative_events_and_largest_per_channel(self):
        result = screen({(20, 0): 115, (45, 0): 84, (46, 0): 80, (47, 0): 83,
                         (70, 6): 130, (71, 6): 130})
        self.assertEqual(result["state"], "warning")
        self.assertEqual(result["flagged"], [CHANNELS[0], CHANNELS[6]])
        channel = result["channels"][CHANNELS[0]]
        self.assertEqual(channel["events"], 2)
        self.assertEqual(channel["largest"], dict(elapsed_s=46, value=80,
                         local_median=100, delta=-20, points=3))
        self.assertEqual(result["channels"][CHANNELS[6]]["largest"]["points"], 2)

    def test_ramps_level_shifts_and_small_variation_are_not_bursts(self):
        changes = {(t, 0): 100 + min(t - 25, 30) for t in range(25, 120)}
        changes.update({(t, 1): 150 for t in range(50, 120)})
        changes.update({(50, 2): 101, (50, 3): 100.1})
        self.assertEqual(screen(changes)["flagged"], [])

    def test_gap_zero_and_stage_change_prevent_bridging(self):
        excursion = {(40, 1): 120}
        self.assertEqual(screen(excursion)["flagged"], [CHANNELS[1]])
        result = screen(excursion, seconds=[t for t in range(120) if not 42 <= t <= 45])
        self.assertFalse(result["full_window"])
        self.assertEqual(result["state"], "incomplete")
        self.assertFalse(screen(excursion, boundaries=[START + timedelta(seconds=42)])["flagged"])
        self.assertFalse(screen({**excursion, (38, 1): 0})["flagged"])

    def test_invalid_or_missing_samples_are_not_noise_or_clear_evidence(self):
        changes = {(i, 0): 0 for i in range(120)}
        changes.update({(30, 2): "nan", (31, 2): "", (32, 2): "inf"})
        result = screen(changes)
        self.assertEqual(result["state"], "incomplete")
        zero = result["channels"][CHANNELS[0]]
        self.assertEqual((zero["valid"], zero["zeros"], zero["median"]), (0, 120, None))
        self.assertEqual(result["channels"][CHANNELS[2]]["invalid"], 3)
        self.assertFalse(result["flagged"])
        json.dumps(result, allow_nan=False)
        self.assertEqual(screen(channels=CHANNELS[1:])["state"], "incomplete")
        self.assertEqual(screen(seconds=range(10))["assessed"], 0)
        self.assertIsNone(screen(channels=()))
        self.assertIsNone(screen(channels=(CHANNELS[0], CHANNELS[0])))

    def test_timestamp_duplicates_and_disorder(self):
        data = recording()
        self.assertEqual(screen(seconds=[0, *range(120)])["samples"], 120)
        conflict = data.replace(b"00:00:01,100,", b"00:00:00,121,")
        self.assertIsNone(thermal.analyze(conflict, START, END, []))
        self.assertIsNone(screen(seconds=[0, 2, 1, *range(3, 120)]))
        self.assertIsNone(thermal.analyze(data, None, END, []))

    def test_temperature_can_flag_without_other_warnings_but_only_for_eligible_scope(self):
        def prep(data, mode="sampleToReport", sha="verified"):
            raw = checks.decode(dict(script=SCRIPT, telemetry=data), ["1"])
            raw["archive_sha256"] = sha
            quality = dict(archive_sha256="verified", operations=5, excluded=0, unresolved=0)
            return checks.combine(raw, mode=mode, quality=quality, vacuum={}, sha="verified")["preparation"]

        abnormal = recording({(60, 5): 115})
        self.assertEqual(prep(abnormal)["state"], "warning")
        self.assertEqual(prep(recording())["state"], "clear")
        self.assertEqual(prep(abnormal, sha="different")["state"], "unavailable")
        self.assertEqual(prep(abnormal, mode="libraryToReport")["state"], "not_applicable")
        self.assertEqual(prep(abnormal, mode="unknown")["state"], "unavailable")
        for missing in (b"", b"time,PCRTemp1\ninvalid,70\n", recording(seconds=range(10))):
            self.assertEqual(prep(missing)["state"], "unavailable")

    def test_filtered_report_order_and_detail(self):
        diagnosis = mech.assessment(mech.interpret({},{}),True,False,[])
        ranked = [dict(rank=1,family="RawTrace",label="ML flag",html="<b>Flag</b>")]
        for flagged in [False,True]:
            temp = screen({(45,0):130} if flagged else {})
            state = "warning" if flagged else "clear"
            diagnosis["process_checks"] = dict(
                vacuum=dict(state=state,integrity="all_zero" if flagged else "no_pattern"),
                preparation=dict(state=state,temperature=temp))
            page = panel.render(diagnosis,ranked=ranked,signals_html="",flow_html="",detail_href="detail.html")
            for key in ("vacuum","preparation"):
                marker = f'data-category="{key}"'
                self.assertEqual(marker in page,flagged)
                if flagged:
                    self.assertLess(page.index('data-best-ml-rank="1"'),page.index(marker))
            self.assertEqual("Temperature excursion: PCRTemp1" in page,flagged)
            self.assertNotIn("PCRTemp2",page)
            self.assertNotIn("Er72 warning",page)
            self.assertIn("PCRTemp2",panel.audit(diagnosis))
