"""Synthetic tests for the v0.35 route; no company bank or CSA required."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import pandas as pd
import qpm_reference_bank as bank
from qpm_dropout_plugin import COMBINED_VERSION, load_config, resolve_observation


class CombinedRuntimeTest(unittest.TestCase):
    def test_combined_policy_examples_and_legacy_compatibility(self):
        configs = Path(__file__).resolve().parents[1] / "configs"
        self.assertIn("0.35.0", COMBINED_VERSION)
        self.assertFalse(load_config(configs / "qpm_dropout_plugin_config.json")["combined_fleet_release"])
        opts = load_config(configs / "v0.35.0" / "qpm_dropout_plugin_config.json")
        self.assertTrue(opts["combined_fleet_release"])
        self.assertFalse(Path(opts["reference_low_performance_exclusions"]).is_absolute())
        self.assertEqual(opts["pooled_sensor_comparability_policy"], "assume_comparable")
        for filename in ("outcome_reference_policy.json", "qpm_waveform_reference_policy.json"):
            p = json.loads((configs / "v0.35.0" / filename).read_text())
            self.assertIs(p["require_outcome_qualified_reference"], True)
            self.assertEqual(p["time_policy"], "prior_only")

    def test_only_validated_combined_receipt_is_accepted(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.assertFalse(bank.combined_project(root))
            receipt = root / "combined_bank_receipt.json"
            receipt.write_text(json.dumps({"status": "passed"}))
            self.assertTrue(bank.combined_project(root))
            with self.assertRaisesRegex(ValueError, "validated source bank"):
                bank.combined_source(root, "illustration")
            (root / bank.MANIFEST).write_text(json.dumps({
                "validation_status": "passed", "bank_id": root.name,
                "artifacts": {receipt.name: {"sha256": bank.file_sha256(receipt)}},
            }))
            self.assertEqual(bank.combined_source(root, "illustration"), (root.resolve(), None))
            receipt.write_text(json.dumps({"status": "failed"}))
            with self.assertRaisesRegex(ValueError, "not sealed"):
                bank.combined_source(root, "illustration")

    def test_manual_view_cannot_authorize_itself(self):
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            private = directory / "untrusted-view"
            deploy = directory / "deployment"
            private.mkdir(); deploy.mkdir()
            (private / "reference_bank_origin.json").write_text(json.dumps({"path": str(private)}))
            (private / "qpm_dropout_plugin_config.json").write_text('{"combined_fleet_release":true}')
            with patch.object(bank, "DEPLOYMENT", deploy):
                self.assertTrue(bank.combined_project(private))
                with self.assertRaisesRegex(ValueError, "validated source bank"):
                    bank.combined_source(private, "illustration")

    def test_retained_scope_without_barcodes_resolves(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            pd.DataFrame([{"archive_id": "archive-a", "observation_id": "demo-a"}]).to_parquet(
                root / "csa_ml_dataset.parquet", index=False)
            pd.DataFrame([{"archive_id": "archive-a", "run_name": "Example run"}]).to_csv(
                root / "csa_inventory.csv", index=False)
            for selector in (("demo-a", None, None), (None, "archive-a", None),
                             (None, None, "Example run")):
                self.assertEqual(resolve_observation(root, *selector), "demo-a")
