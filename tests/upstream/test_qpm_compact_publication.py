import csv,json,tempfile,unittest
import xml.etree.ElementTree as ET
from pathlib import Path
from qpm_compact_fleet_report import waveform_index,combined_svg,export_csv

class Numbering(unittest.TestCase):
    meta={"observation_id":"O","physical_run_id":"R"}
    def write_scope(self,p,values,n=None):
        (p/"qpm_command_elapsed_audit.json").write_text(json.dumps({
          "target_waveform_operations":len(values) if n is None else n,"status":"audited_loaded_waveforms",
          "counts_apply_to_loaded_quality_eligible_waveforms_only":True}))
        fields="operation_index operation_id observation_id physical_run_id archive_id operation pipette programmed_volume_ul process_step command_sent_timestamp".split()
        with (p/"qpm_command_elapsed_target.csv").open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
            for idx,oid,*overrides in values:
                r=dict(operation_index=idx,operation_id=oid,archive_id="A",**self.meta,
                       operation="aspirate",pipette="PIP1",programmed_volume_ul="3",process_step="transfer")
                if overrides:r.update(overrides[0])
                w.writerow(r)
    def test_order_includes_missing_timing_and_archive_local_ids(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);self.write_scope(p,[(6429,"c"),(6375,"a"),(6390,"b")])
            index,sig,_=waveform_index(p,self.meta)
            self.assertEqual(index,{"a":(1,3),"b":(2,3),"c":(3,3)})
            self.write_scope(p,[(6375,"other-a"),(6390,"other-b"),(6429,"other-c")])
            self.assertEqual(waveform_index(p,self.meta)[1],sig)
    def test_refuses_incomplete_duplicate_or_cross_scope_index(self):
        cases=[([(1,"a"),(1,"b")],2), ([(1,"a"),(2,"a")],2), ([(1,"a")],2),
               ([(1,"a",{"physical_run_id":"other"})],1), ([(1,"a"),(2,"b",{"archive_id":"B"})],2)]
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)
            for vals,n in cases:
                with self.subTest(vals=vals):
                    self.write_scope(p,vals,n)
                    with self.assertRaises(ValueError):waveform_index(p,self.meta)
    def test_empty_no_invented_chart_or_records(self):
        fields=export_csv([]).splitlines()
        self.assertEqual(len(fields),1)
        self.assertIn("waveform_number",fields[0])
        self.assertIn("No active","".join(ET.fromstring(combined_svg([],"No active branch")).itertext()))

if __name__=="__main__":unittest.main()
