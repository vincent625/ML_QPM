import unittest

import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal

from outcome_reference import SOURCES
from qpm_barcode_outcome_history import _allocation, annotate_history_table, prepare_history_table
from qpm_reference_qualification import classify_barcode_outcomes


class BarcodeOutcomeHistoryTests(unittest.TestCase):
    def fixture(self, same=8, other=8):
        raw = pd.DataFrame(dict(observation_id="target", material_type="DNA", is_control=False,
            read_count=[1000., 1000., 100000., 100000.], planned_order=[1,2,3,4]))
        classified = classify_barcode_outcomes(raw)
        rows = []
        for index, instrument in enumerate(["same"] * same + ["other"] * other):
            row = {field:"value" for field in SOURCES}
            row.update(observation_id=f"peer{index}", physical_run_id=f"run{index}", instrument_id=instrument,
                run_start_time="2026-01-01T00:00:00Z", material_type="DNA", panel_signature="panel", dna_barcode_count="4",
                rna_barcode_count="0", evaluated_lane_count="1", allocation_signature="equal_assumed:n=4",
                reference_eligible=True, expected_allocation_normalized_reads=400000.)
            rows.append(row)
        target = {field:"value" for field in SOURCES}
        target.update(observation_id="target", physical_run_id="target_run", instrument_id="same",
            run_start_time="2026-02-01T00:00:00Z", material_type="DNA", panel_signature="panel", dna_barcode_count="4",
            rna_barcode_count="0", evaluated_lane_count="1", allocation_signature="equal_assumed:n=4",
            reference_eligible=False, expected_allocation_normalized_reads=202000.)
        return classified, pd.DataFrame([*rows,target])

    def test_prefers_same_instrument_and_freezes_groups(self):
        classified, table = self.fixture()
        original = classified[["outcome_class","path_status","grouping_label"]].copy()
        out,audit,metadata = annotate_history_table(classified,table)
        self.assertTrue(out.history_reference_tier.eq("same_instrument").all())
        self.assertEqual(out.history_reference_physical_runs.iloc[0],8)
        self.assertEqual(out.history_confirmation_status.iloc[0],"supported_relative_low_yield")
        self.assertEqual(out.history_reference_median.iloc[0],400000.)
        assert_frame_equal(original,out[original.columns])
        self.assertTrue(audit.loc[audit.selected,"same_instrument"].all())
        self.assertFalse(metadata["confirmed_unintended_dropout"])

    def test_other_instrument_fallback_not_pooling_sparse_same(self):
        bars,table = self.fixture(same=7,other=8)
        out,audit,_ = annotate_history_table(bars,table)
        self.assertTrue(out.history_reference_tier.eq("other_instruments").all())
        self.assertEqual(out.history_reference_physical_runs.iloc[0],8)
        self.assertFalse(audit.loc[audit.selected,"same_instrument"].any())

    def test_two_sparse_instrument_tiers_not_pooled(self):
        bars,table = self.fixture(same=7,other=7)
        out,audit,_ = annotate_history_table(bars,table)
        self.assertTrue(out.history_confirmation_status.eq("insufficient_peers").all())
        self.assertFalse(audit.selected.any())

    def test_future_and_target_siblings_excluded(self):
        bars,table = self.fixture(same=8,other=0)
        table.loc[table.observation_id.eq("peer0"),"run_start_time"]="2026-03-01T00:00:00Z"
        table.loc[table.observation_id.eq("peer1"),"physical_run_id"]="target_run"
        out,audit,_ = annotate_history_table(bars,table)
        self.assertTrue(out.history_confirmation_status.eq("insufficient_peers").all())
        self.assertNotIn("target_run",set(audit.physical_run_id))
        self.assertFalse(audit.loc[audit.observation_id.eq("peer0"),"time_eligible"].iloc[0])

    def test_failed_outcome_peers_not_used(self):
        bars,table = self.fixture(same=8,other=0)
        table.loc[table.observation_id.eq("peer0"),"reference_eligible"]=False
        out,audit,_ = annotate_history_table(bars,table)
        self.assertEqual(out.history_same_instrument_available_runs.iloc[0],7)
        self.assertFalse(audit.loc[audit.observation_id.eq("peer0"),"eligible_peer"].iloc[0])

    def test_all_required_metadata_exact(self):
        bars,table = self.fixture(same=8,other=0)
        table.loc[table.observation_id.eq("peer0"),"chip_type"]="different_chip"
        out,audit,_ = annotate_history_table(bars,table)
        self.assertTrue(out.history_confirmation_status.eq("insufficient_peers").all())
        self.assertIn("chip_type",audit.loc[audit.observation_id.eq("peer0"),"mismatched_fields"].iloc[0])

    def test_missing_assay_not_equated_to_unknown_peer_assay(self):
        bars,table = self.fixture()
        table["assay_type"]=None
        out,_,_ = annotate_history_table(bars,table)
        self.assertTrue(out.history_confirmation_status.eq("missing_required_metadata").all())
        self.assertTrue(out.history_reference_median.isna().all())

    def test_sibling_scopes_do_not_increase_replication(self):
        bars,table = self.fixture(same=7,other=0)
        extra=table.iloc[[0]].copy();extra["observation_id"]="peer0_lane2"
        out,_,_ = annotate_history_table(bars,pd.concat([table,extra],ignore_index=True))
        self.assertTrue(out.history_confirmation_status.eq("insufficient_peers").all())
        self.assertEqual(out.history_same_instrument_available_runs.iloc[0],7)

    def test_classifier_expected_read_share_used_not_equalized(self):
        rows=pd.DataFrame(dict(expected_read_share=[.1,.9],allocation_basis="validated_expected_allocation"))
        fractions,signature,basis = _allocation(rows)
        np.testing.assert_allclose(fractions,[.1,.9])
        self.assertTrue(signature.startswith("validated:"))
        self.assertEqual(basis,"validated_expected_allocation")

    def test_unverified_allocation_does_not_default_equal(self):
        rows=pd.DataFrame(dict(expected_read_share=[.1,.9],allocation_basis="unverified_allocation"))
        fractions,signature,_ = _allocation(rows)
        self.assertTrue(fractions.isna().all())
        self.assertIsNone(signature)

    def test_mixed_comparison_strata_abstain(self):
        rows=pd.DataFrame(dict(expected_read_share=[.5,.5],allocation_basis="equal_assumed",assay_name=["a","b"]))
        fractions,signature,_ = _allocation(rows)
        self.assertIsNone(signature)

    def test_unknown_target_instrument_is_not_cross_instrument(self):
        bars,table=self.fixture()
        table.loc[table.observation_id.eq("target"),"instrument_id"]=None
        out,_,_=annotate_history_table(bars,table)
        self.assertTrue(out.history_confirmation_status.eq("missing_required_metadata").all())

    def test_unplanned_samples_never_change_history_comparison(self):
        bars,table=self.fixture()
        extra=bars.iloc[[0]].copy();extra["read_count"]=1e12;extra["is_planned"]=False
        bars["is_planned"]=True
        appended=pd.concat([bars,extra],ignore_index=True)
        out,_,_=annotate_history_table(appended,table)
        self.assertEqual(out.iloc[-1].history_confirmation_status,"not_applicable")
        self.assertTrue(out.iloc[:-1].history_reference_tier.eq("same_instrument").all())

    def test_nonfinite_peers_not_eligible(self):
        bars,table=self.fixture(same=8,other=0)
        table.loc[table.observation_id.eq("peer0"),"expected_allocation_normalized_reads"]=np.inf
        out,_,_=annotate_history_table(bars,table)
        self.assertTrue(out.history_confirmation_status.eq("insufficient_peers").all())

    def test_nonfinite_validated_allocation_never_normalized(self):
        rows=pd.DataFrame(dict(expected_read_share=[.1,np.inf],allocation_basis="validated_expected_allocation"))
        fractions,signature,_=_allocation(rows)
        self.assertIsNone(signature)


if __name__ == "__main__":
    unittest.main()
