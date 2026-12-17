"""Regression checks for data-only SeqClue panel assembly."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from seqclue_pipeline import csa_diagnostics as csa


class TestCSA(unittest.TestCase):
    def test_new_input_does_not_lookup_fleet_target(self):
        from qpm_sequencing_flow import classify_flow
        row = classify_flow(44, 1)
        meta, trigger = {"observation_id": "fresh"}, {}
        with patch.object(csa, "fleet_inputs", side_effect=AssertionError), \
                patch.object(csa, "_live", return_value=({}, "signals", {}, row, "")) as run:
            fragments = csa.diagnose(meta, trigger, [], False, project=Path("target"))
        run.assert_called_once_with(meta, trigger, [], False, Path("target"))
        self.assertEqual(fragments["sequencing_flow"], row)
        self.assertIn('id="csa-flow-rate"', fragments["flow"])
        self.assertEqual(fragments["signals"], "signals")

    def test_fleet_scope_and_trigger_must_match(self):
        target = dict(observation_id="obs", physical_run_id="run", archive_sha256="digest")
        index = SimpleNamespace(rows={"obs": target}, is_low_reads=lambda oid: False)
        with patch.object(csa, "fleet_inputs", return_value=SimpleNamespace(outcomes=index)):
            for key in ("physical_run_id", "archive_sha256"):
                with self.assertRaisesRegex(ValueError, "does not match"):
                    csa.diagnose({**target, key:"other"}, {}, [], False)
            with self.assertRaisesRegex(ValueError, "trigger mismatch"):
                csa.diagnose(target, {"low_outcomes":["total_reads"]}, [], False)

    def test_process_cache_confirms_contents_and_scope(self):
        tasks = [("obs", "unused", "digest", ["4"])]
        records = {"obs": dict(archive_sha256="digest", lanes=["4"])}
        with TemporaryDirectory() as folder, patch.object(csa, "PROCESS_CACHE", Path(folder)):
            self.assertEqual(csa._cached_process(tasks, None), {})
            signature = csa._process_signature()
            key = csa.sha256(csa._encoded([csa.extra.PIN, signature])).hexdigest()
            dest = Path(folder, key + ".json")
            saved = dict(records=records, sha256=csa.sha256(csa._encoded(records)).hexdigest())
            dest.write_text(json.dumps(saved))
            self.assertEqual(csa._cached_process(tasks, None), records)
            with self.assertRaisesRegex(ValueError, "lineage"):
                csa._cached_process([("obs", "unused", "digest", ["1"])], None)
            saved["records"]["obs"]["lanes"] = ["2"]
            dest.write_text(json.dumps(saved))
            with self.assertRaisesRegex(ValueError, "digest"):
                csa._cached_process(tasks, None)


if __name__ == "__main__":
    unittest.main()
