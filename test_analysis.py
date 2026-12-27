import unittest
import pandas as pd
import numpy as np
from benchmark import border,paired
class TestAnalysis(unittest.TestCase):
 def test_pairs(self):
    a=pd.DataFrame(dict(path=list('abcdefgh'),true_label=[0]*8,pred_label=[0]*6+[1,1],group_id=list('abcdefgh')))
    b=a.copy()
    b.pred_label=[1]*6+[0,1]
    result=paired(a,b.iloc[::-1])
    self.assertEqual(result['cbam_only'],6)
    self.assertEqual(result['plain_only'],1)
    self.assertEqual(result['exact_mcnemar_p'],.125)
    self.assertEqual(paired(a,a)['exact_mcnemar_p'],1.)
    with self.assertRaises(ValueError):paired(a,b.iloc[:-1])
 def test_mask(self):
    a=np.ones((224,224,3))
    a[0:32,120]=0
    a[1,90]=0
    a[0,91]=0
    mask=border(a)
    self.assertEqual(mask.sum(),17)
    self.assertFalse(mask[1,90])
    self.assertFalse(mask[16,120])
if __name__=='__main__':unittest.main()
