"""Regression coverage for roundoff versus real errors in the two new routes."""
import copy
import math
from pathlib import Path
import sys
import unittest

import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'models_test'))
import pqa_training_routes_utils as contracts


def rows(conditions):
    return [dict(Category=category,Condition=condition,**{field:80. for field in contracts.FIELDS})
        for category in ('example','Mean') for condition in conditions]


class NumericalChecks(unittest.TestCase):
    def test_percentage_bounds_allow_roundoff_without_clipping(self):
        for value in (100.00000000000003,-1e-12,100.+5e-7):
            self.assertTrue(contracts.valid_metric(value))
        for value in (100.01,-.01,math.nan,math.inf,-math.inf,'invalid',None):
            self.assertFalse(contracts.valid_metric(value))
        current=rows(contracts.CONDITIONS)
        current[0]['I-AP']=100.00000000000003
        lookup=contracts._metric_index(current,contracts.CONDITIONS,('example',))
        self.assertEqual(lookup['example','K_dual']['I-AP'],100.00000000000003)
        current[0]['I-AP']=100.01
        with self.assertRaisesRegex(ValueError,'Invalid six-metric'):
            contracts._metric_index(current,contracts.CONDITIONS,('example',))

    def test_source_selection_accepts_roundoff_and_rejects_nonfinite(self):
        current=[dict(Category='Mean',Condition='candidate',Shot=shot,
                     **{field:100.00000000000003 for field in contracts.FIELDS}) for shot in (1,2,4)]
        self.assertGreaterEqual(contracts.select_source(current),100.)
        for value in (math.nan,math.inf,100.01,-.01):
            invalid=copy.deepcopy(current);invalid[0]['P-AP']=value
            with self.assertRaisesRegex(ValueError,'Invalid source pixel'):
                contracts.select_source(invalid)

    def test_shared_metric_comparison_tolerates_rounding_and_rejects_real_change(self):
        current=rows(contracts.CONDITIONS)
        old=dict(o=rows(('K_dual','K_original_local','O_dual','O_full')),
                 dual=rows(('K_dual','O_full','O_fresh_dual')))
        baseline=rows(('baseline',))
        for row in current:
            if row['Condition']=='route_dual':
                row['I-AP']+=1e-10;row['P-AP']+=1e-10
        checks,deltas=contracts.compare_testing(current,old,baseline,('example',),'historical')
        self.assertTrue(all(row['Passed'] for row in checks))
        self.assertTrue(deltas)
        for field in ('I-AP','P-AP'):
            invalid=copy.deepcopy(current)
            next(row for row in invalid if row['Condition']=='route_dual')[field]+=.01
            with self.assertRaisesRegex(ValueError,'Candidate full/dual|Candidate dual localization'):
                contracts.compare_testing(invalid,old,baseline,('example',),'historical')

    def test_scalar_prediction_tolerance_never_accepts_nan_inf_or_real_change(self):
        self.assertTrue(contracts.prediction_close(.4+2e-7,.4))
        self.assertFalse(contracts.prediction_close(.41,.4))
        for value in (math.nan,math.inf,-math.inf,None,'invalid'):
            self.assertFalse(contracts.prediction_close(value,value))

    def test_tensor_predictions_require_finite_equal_shapes_and_dtypes(self):
        value=torch.tensor([.2,.8],dtype=torch.float32)
        self.assertTrue(contracts.prediction_tensors_close(value+1e-7,value))
        self.assertFalse(contracts.prediction_tensors_close(value+.01,value))
        self.assertFalse(contracts.prediction_tensors_close(value[:,None],value))
        self.assertFalse(contracts.prediction_tensors_close(value.double(),value))
        for invalid in (torch.full_like(value,float('nan')),torch.full_like(value,float('inf'))):
            self.assertFalse(contracts.prediction_tensors_close(invalid,invalid))


if __name__=='__main__':
    unittest.main()
