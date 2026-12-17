"""Synthetic regression checks for the offline v0.38 donor projection."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from seqclue_pipeline import compact_build as compact


class ProjectionTest(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.root = Path(d.name)
        self.input = self.root / "in"
        self.output = self.root / "out"
        self.input.mkdir()

    def test_preserves_source_order_and_precision_even_with_repeats(self):
        # As in the source Parquet schema, the nested field is named 'element'.
        profiles = pa.array([[0., 1./3.], [], [0., 1./3.], None],
                            type=pa.list_(pa.field("element", pa.float64())))
        table = pa.table({"operation_index": [3, 2, 1, 1], "archive_id": ["a", "a", "a", "b"],
                          "pipette": ["p"] * 4, "profile": profiles})
        keys = pd.MultiIndex.from_tuples([("a", 1, "p"), ("a", 3, "p")])
        compact._write_selected(table, keys, self.output)
        self.assertTrue(pq.read_table(self.output).equals(table.take([0, 2])))

    def test_missing_or_ambiguous_operations_stop_build(self):
        table = pa.table({"operation_index": [1], "archive_id": ["a"], "pipette": ["p"]})
        for src, ids in [(table, [2]), (table, [1, 1]), (pa.concat_tables([table, table]), [1])]:
            with self.subTest(ids=ids), self.assertRaises(ValueError):
                compact._write_selected(src, pd.MultiIndex.from_tuples([("a", i, "p") for i in ids]),
                                        self.output)
        self.assertFalse(self.output.exists())

    def test_row_filters_keep_unavailable_timing_but_never_invalid_waveforms(self):
        pd.DataFrame({"observation_id": ["obs"], "ion_params_00.chip_info_chip_type": [None]}).to_parquet(
            self.input / "csa_ml_dataset.parquet")
        n = 9
        keys = dict(archive_id=["a"]*n, operation_index=list(range(n)), pipette=["PIP1"]*n)
        profiles = [[1.0]*32 for _ in range(n)]
        profiles[3] = [np.nan]*32
        profiles[4] = [4.0]*31
        tables = {
            compact.WAVE: pa.table(dict(keys, observation_id=["obs"]*n, physical_run_id=["run"]*n,
                                      instrument_id=["i"]*n, operation_id=[str(k) for k in range(n)],
                                      operation=["aspirate"]*n, programmed_volume_ul=[20.]*n,
                                      qpm_available=[True]*n, qpm_profile=profiles, loc=["well"]*n,
                                      pressure_unit=["count"]*n)),
            compact.QUALITY: pa.table(dict(keys, qpm_has_er72=[k==1 for k in range(n)],
                                         qpm_trace_quality_status=["checked_no_er72"]*n,
                                         qpm_waveform_eligible=[k!=2 for k in range(n)],
                                         qpm_exclusion_reason=[""]*n)),
            compact.TIME: pa.table(dict(keys, command_elapsed_s=[1.0]*8+[None],
                                       command_elapsed_verified=[True]*8+[False],
                                       command_elapsed_status=["matched_command_reply"]*8+["clock_rollback"])),
            compact.CONTEXT: pa.table(dict(keys, command_operation=["aspirate"]*n,
                                          command_volume_ul=[19. if k==5 else 20. for k in range(n)],
                                          command_context_status=["invalid" if k==6 else "command_verified"
                                                                  for k in range(n)],
                                          container_model=["chipCoupler" if k==7 else "well" for k in range(n)],
                                          **{f:["config"]*n for f in compact.PHYSICAL_KEYS
                                             if f.endswith("_fingerprint")})),
        }
        rows = compact._eligible(tables, self.input)
        self.assertEqual(list(rows.operation_index), [0, 8])
        self.assertEqual(list(rows.timed), [True, False])

    def test_sidecars_have_only_retained_archive_ids_and_counts(self):
        self.output.mkdir()
        rows = pd.DataFrame(dict(archive_id=["a","a"], timed=[True,False],
                                 command_elapsed_status=["matched_command_reply","clock_rollback"]))
        for key in [compact.CONTEXT, compact.TIME, compact.QUALITY]:
            name = key + "_manifest.json"
            data = dict(archives=[dict(archive_id=k, operations=10) for k in ["a","b"]], operations=20,
                        input_signatures={"a": ["first"], "b": ["second"]})
            (self.input / name).write_text(json.dumps(data))
            if key == compact.TIME:
                (self.output / (key + ".parquet")).write_bytes(b"timing")
            compact._audit(self.input, self.output, key, rows)
            audit = json.loads((self.output / name).read_text())
            self.assertEqual(audit["operations"], 2)
            self.assertEqual(audit["input_signatures"], {"a": ["first"]})
            self.assertEqual(len(audit["archives"]), 1)
            self.assertEqual(audit["archives"][0]["operations"], 2)
            if key == compact.TIME:
                self.assertEqual(audit["verified_operations"], 1)
                self.assertEqual(audit["operation_status_counts"]["clock_rollback"], 1)
            self.assertEqual(json.loads((self.input / name).read_text()), data)

    def test_build_is_new_destination_only_and_cleans_failed_stage(self):
        with self.assertRaises(FileExistsError):
            compact.build(self.input, self.input)
        with self.assertRaises(ValueError):
            compact.build(self.input, self.input / "nested")
        with patch.object(compact, "_build", side_effect=ValueError("schema mismatch")):
            with self.assertRaisesRegex(ValueError, "schema mismatch"):
                compact.build(self.input, self.output)
        self.assertEqual(list(self.root.iterdir()), [self.input])

    def test_unpinned_source_rejected_before_compaction(self):
        (self.input / compact.MANIFEST).write_text("{}")
        with patch.object(compact.qpm_bank, "validate", return_value=self.input):
            with self.assertRaisesRegex(ValueError, "full v0.37"):
                compact.build(self.input, self.output)
        self.assertFalse(self.output.exists())
