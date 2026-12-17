"""Privacy-safe sensor fixtures; no production archives required."""
from pathlib import Path
import io
import json
import unittest
import zipfile

from PIL import Image
import qpm_extra_sources as src


def read(lanes, entries):
    payload = io.BytesIO()
    with zipfile.ZipFile(payload, mode="w") as writer:
        for name, data in entries:
            writer.writestr(name, data)
    record = src._read(payload.getvalue(), lanes)
    json.dumps(record, allow_nan=False)
    return record


class DiagnosticSources(unittest.TestCase):
    def test_lane_aggregate_and_pooled_profile(self):
        base = 'CSA/outputs/SigProcActor-00/block_X{}_Y1/NucStep/NucStep_middle_step.txt'
        data = json.dumps({f'lane_{i}': {'C_norm_max_diff_spa': {'Int75': x}}
                           for i, x in [(1, 5), (2, 9), (3, 99)]})
        entries = [('NucStepSpatialV2/results.json', data),
                   (base.format(1), "0 C 100\n4 G 9\n2 G 3"),
                   (base.format(2), "2 G 11\n4 G 6"),
                   (base.replace('-00', '-01').format(3), "0 G 999")]
        a = read([1, 2], entries)
        self.assertEqual(a['int75'], 7.0)
        self.assertEqual(a['middle_g'], 7.0)
        for scope in ([1, 4], [1, 1], [], [0], None):
            b = read(scope, entries)
            self.assertIsNone(b['int75'])
            self.assertEqual(b['middle_g'], 7.0)

    def test_vacuum_exact_lane(self):
        zero = "Lane,1,Comment,Loading AB wash,MeanPressure,0,PumpDutyCycle,100,TimeToTarget,-1\n"
        valid = zero.replace('MeanPressure,0', 'MeanPressure,-1')
        sample = zero + valid.replace("Lane,1", "Lane,2") + valid.replace("Lane,1", "Lane,5")
        entries = [("CSA/vacuum_log.csv", sample + valid.replace('AB wash', 'Other')),
                   ("CSA/reseq/vacuum_log.csv", valid)]
        a = read([1], entries)
        self.assertEqual((a['events'], a['zero_events'], a['vacuum_state']), (1, 1, 'all_zero'))
        self.assertEqual(read([1, 2], entries)['vacuum_state'], 'partial_zero')
        self.assertEqual(read([2], entries)['vacuum_state'], 'no_pattern')
        self.assertEqual(read([1, 3], entries)['vacuum_state'], 'unavailable')
        self.assertEqual(read([1], [('CSA/vacuum_log.csv', zero + zero.replace('-1', 'NaN'))])['vacuum_state'], 'unavailable')
        self.assertEqual(read([1], [('CSA/vacuum_log.csv', zero.replace('-1', '0'))])['vacuum_state'], 'no_pattern')

    def test_verified_original_image_set(self):
        def png(center):
            im = Image.new('L', (32, 32))
            im.paste(center, (8, 8, 24, 24))
            out = io.BytesIO()
            im.save(out, format='PNG')
            return out.getvalue()
        data = [('RawTrace/a.png', png(0)), ('RawTrace/b.png', png(255))]
        a = read([1], data)
        self.assertEqual(a['contrast'], .5)
        self.assertEqual(a['signature'], src.signature([('.png', 2)], [1, 0, 1, 1, 0, 1]))
        for entries in (data[:1], data + [('RawTrace_reseq/c.png', png(127))],
                        data + [('RawTrace/c.png', b'bad image')]):
            b = read([1], entries)
            self.assertIsNone(b['contrast'])
            self.assertIsNone(b['signature'])

    def test_reject_ambiguous_members_and_malformed_data(self):
        member = 'NucStepSpatialV2/results.json'
        valid = '{"lane_1":{"C_norm_max_diff_spa":{"Int75":99}}}'
        for entries in ([(member, valid), (member.lower(), valid)],
                        [("../" + member, valid)], [(member, valid.replace("99", "false"))],
                        [(member, valid.replace("99", '1,"Int75":2'))]):
            self.assertIsNone(read([1], entries)['int75'])

    def test_wrong_archive_identity(self):
        with self.assertRaisesRegex(ValueError, 'digest mismatch'):
            src.extract(Path(src.__file__), '0' * 64, [1])
