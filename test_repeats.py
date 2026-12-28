import unittest,tempfile,csv
from pathlib import Path
from repeat_fusion import summarize,RUNS,METRICS
class TestRepeatSummary(unittest.TestCase):
 def test_paired_differences(self):
    mock={(s,k):{m:(.4+(.01*(s-42) if k==RUNS[2] else 0)) for m in METRICS}
           for s in (42,43,44) for k in RUNS}
    with tempfile.TemporaryDirectory() as tmp:
        summarize(mock,Path(tmp))
        with open(Path(tmp)/'paired_validation.csv') as f:rows=list(csv.DictReader(f))
        self.assertEqual(len(rows),12)
        for row in rows:
            if row['model']=='cbam_minus_plain_pp':
                self.assertAlmostEqual(float(row['mean']),1)
                self.assertAlmostEqual(float(row['sample_sd']),1)
        mock.pop((43,RUNS[0]))
        with self.assertRaises(ValueError):summarize(mock,Path(tmp))
if __name__=='__main__':unittest.main()
