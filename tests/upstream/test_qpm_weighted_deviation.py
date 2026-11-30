"""Weighted scoring and leakage-safe shared calibration behavior checks."""
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
import pandas as pd
from qpm_waveform_deviation import waveform_deviation, DEVIATION_FIELDS
from qpm_weighted_deviation import COMPONENTS, calibration_settings
from qpm_deviation_calibration import leave_one_out_medians, fit_family_calibration, attach_component_calibration
from qpm_waveform_reference import PROFILE_COLUMNS, load_policy
from test_qpm_available_history import complete_fixture

class WeightedComponentsTests(unittest.TestCase):
    def setUp(self): self.curve=-100*np.linspace(0,1,32)

    def test_identical_and_offset_curves_are_zero(self):
        for offset in (0,73):
            s=waveform_deviation(self.curve+offset,self.curve)
            self.assertAlmostEqual(s['waveform_deviation_score'],0)
            self.assertEqual(s['waveform_component_coverage'],'3/4')
            self.assertTrue(set(DEVIATION_FIELDS)<=set(s))

    def test_amplitude_and_local_changes_are_retained(self):
        s=waveform_deviation(self.curve*2,self.curve)
        self.assertGreater(s['waveform_amplitude_component'],0)
        self.assertAlmostEqual(s['waveform_shape_component'],0)
        self.assertAlmostEqual(s['waveform_local_component'],0)
        altered=self.curve.copy(); altered[18]+=60
        s=waveform_deviation(altered,self.curve)
        self.assertGreater(s['waveform_shape_component'],0)
        self.assertGreater(s['waveform_local_component'],0)

    def test_all_four_weighted_formula_not_max(self):
        altered=self.curve*1.4; altered[15]-=20
        s=waveform_deviation(altered,self.curve,target_duration_s=12,reference_duration_s=8,timing_verified=True)
        z=np.array([s[f'waveform_{k}_component'] for k in COMPONENTS])
        self.assertAlmostEqual(s['waveform_deviation_score'],np.sqrt(np.mean(z*z)))
        self.assertNotAlmostEqual(s['waveform_deviation_score'],np.max(z))
        self.assertAlmostEqual(sum(json.loads(s['waveform_component_contributions_json']).values()),s['waveform_deviation_score']**2)
        self.assertEqual(s['waveform_component_coverage'],'4/4')

    def test_unverified_timing_not_zero(self):
        s=waveform_deviation(self.curve,self.curve,target_duration_s=12,reference_duration_s=1)
        self.assertIsNone(s['waveform_timing_component'])
        weights=json.loads(s['waveform_effective_weights_json'])
        self.assertEqual(weights['timing'],0)
        self.assertAlmostEqual(weights['amplitude'],1/3)
        for duration in (0,-1,None,float('nan')):
            s=waveform_deviation(self.curve,self.curve,target_duration_s=duration,reference_duration_s=1,timing_verified=True)
            self.assertIsNone(s['waveform_timing_component'])

    def test_invalid_weights_scales_rejected(self):
        for key in ('weights','scales'):
            for val in (0,-1,float('nan'),True):
                with self.assertRaises(ValueError): calibration_settings({key:{'shape':val}})
        with self.assertRaises(ValueError): calibration_settings({'weights':{'unknown':1}})

    def test_flat_curves_no_invented_shape(self):
        s=waveform_deviation(np.zeros(32),self.curve)
        self.assertEqual(s['waveform_component_mask'],'amplitude|local')
        self.assertGreater(s['waveform_deviation_score'],0)
        self.assertIsNone(s['waveform_shape_component'])
        self.assertGreater(s['waveform_local_component'],0)

    def test_isolated_spike_on_flat_reference_never_scores_zero(self):
        target=np.zeros(32); target[16]=1000
        s=waveform_deviation(target,np.zeros(32))
        self.assertGreater(s['waveform_deviation_score'],0)
        self.assertGreater(s['waveform_local_component'],0)
        self.assertEqual(s['waveform_component_coverage'],'2/4')
        self.assertIsNone(s['waveform_shape_component'])
        self.assertTrue(s['waveform_local_dynamic_range_limited'])
        self.assertEqual(s['waveform_dominant_component'],'local')
        self.assertEqual(waveform_deviation(np.zeros(32),np.zeros(32))['waveform_deviation_score'],0)

class CalibrationTests(unittest.TestCase):
    def test_fast_loo_matches_brute_force_with_ties(self):
        rng=np.random.default_rng(1729)
        for n in range(2,18):
            for a in [rng.normal(size=(n,32)),rng.integers(0,4,size=(n,32))]:
                expected=np.vstack([np.median(np.delete(a,i,axis=0),axis=0) for i in range(n)])
                np.testing.assert_allclose(leave_one_out_medians(a),expected)

    def test_sparse_scales_explicit(self):
        s=fit_family_calibration(np.array([np.linspace(0,100,32)]),family_id='x')
        self.assertEqual(s['status'],'engineering_scales_sparse_history')
        self.assertFalse(s['empirical_components'])

    def test_target_future_bad_units_excluded(self):
        frame,_=complete_fixture(same_runs=5,other_runs=5)
        frame.loc[1,'reference_eligible']=False
        frame.loc[2,'run_start_time']='2027-01-01'
        frame.loc[3,'pressure_unit']='kPa'
        frame.loc[4,'physical_run_id']='target_physical'
        with tempfile.TemporaryDirectory() as tmp: policy=load_policy(Path(tmp))
        output,families,members,manifest=attach_component_calibration((frame,{}),'target',policy)
        self.assertEqual(families.iloc[0].calibration_physical_runs,6)
        self.assertEqual(len(members),6)
        self.assertNotIn('target_physical',members.reference_physical_run_id.tolist())
        original=output[0].loc[0,'waveform_component_calibration_json']
        frame.loc[0,PROFILE_COLUMNS]=np.linspace(0,1e8,32)
        repeated=attach_component_calibration((frame,{}),'target',policy)[0][0]
        self.assertEqual(original,repeated.loc[0,'waveform_component_calibration_json'])
        self.assertFalse(manifest['target_waveforms_used_for_scale_fitting'])

    def test_repeated_operations_one_vote(self):
        frame,_=complete_fixture(same_runs=3)
        with tempfile.TemporaryDirectory() as tmp: policy=load_policy(Path(tmp))
        a=attach_component_calibration((frame,{}),'target',policy)
        copies=pd.concat([frame.iloc[[1]]]*5,ignore_index=True)
        copies['operation_id']=[f'retry_{i}' for i in range(5)]
        b=attach_component_calibration((pd.concat([frame,copies],ignore_index=True),{}),'target',policy)
        self.assertEqual(a[1].iloc[0].calibration_json,b[1].iloc[0].calibration_json)

if __name__=='__main__': unittest.main()
