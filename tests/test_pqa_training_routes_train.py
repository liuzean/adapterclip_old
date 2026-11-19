"""CPU checkpoint-transaction and source-evaluation tests for the new routes."""
import copy
import json
import random
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'models_test'))

import torch

from fusion_ablation_utils import read_csv, write_csv
from pqa_training_routes_train import _restore_last, validate_source
from pqa_training_routes_utils import FORMAT, SETTINGS
from rma_utils import FIELDS, digest


class ToyEngine:
    def __init__(self):
        self.parameter = torch.nn.Parameter(torch.tensor([0.]))
        self.initialization_metadata = dict(kind='cpu-toy')
        self.restored = False

    def load_candidate(self, state):
        with torch.no_grad():
            self.parameter.copy_(state['value'])
        self.restored = True

    def check_integrity(self, optimizer=None):
        return True

    def set_training(self, value):
        self.training = value


class TrainingRouteTransactionTests(unittest.TestCase):
    def setUp(self):
        parent = ROOT/'results/pqa_training_routes_development/20261118/train_unit_temp'
        parent.mkdir(parents=True, exist_ok=True)
        self.temporary = tempfile.TemporaryDirectory(dir=parent)
        self.addCleanup(self.temporary.cleanup)
        self.output = Path(self.temporary.name)
        self.plan = dict(route='head_control', initialization=dict(heads='H14',cra='disabled'))
        self.engine = ToyEngine()
        self.optimizer = torch.optim.AdamW([self.engine.parameter], lr=.001)
        self.rng = random.Random(10)

    def prepare_committed_epoch(self):
        history = [dict(epoch=0, validation_score=80.), dict(epoch=1, validation_score=79.)]
        baseline = self.output/'source_epoch0_metrics.csv'
        write_csv(baseline, ['Shot','Condition','Category'],
                  [dict(Shot=1,Condition='candidate',Category='Mean')])
        best_file = self.output/'epoch_000.pth'
        best = dict(format=FORMAT,route='head_control',epoch=0,validation_score=80.,campaign_sha256='campaign')
        torch.save(best,best_file)
        payload = dict(format=FORMAT,route='head_control',epoch=1,settings=SETTINGS,
            campaign_sha256='campaign',initial_state_sha256='initial',
            initialization=self.plan['initialization'],engine_initialization=self.engine.initialization_metadata,
            complete_epoch=True,history=history,best_file=str(best_file),best_epoch=0,best_score=80.,
            best_file_sha256=digest(best_file),source_baseline_sha256=digest(baseline),
            candidate=dict(value=torch.tensor([2.])),optimizer=self.optimizer.state_dict(),
            resume_rng=dict(saved='rng'),gradient_checks_passed=True)
        torch.save(payload,self.output/'last.pth')
        # A partial later epoch may have published a newer best/history first.
        torch.save(dict(epoch=2,validation_score=99.),self.output/'best.pth')
        write_csv(self.output/'training_history.csv',list(history[0]),
                  history+[dict(epoch=2,validation_score=99.)])
        return payload

    def restore(self):
        return _restore_last(self.output,self.plan,self.engine,self.optimizer,'initial',self.rng,'campaign')

    def test_complete_epoch_is_authoritative_after_partial_new_epoch(self):
        self.prepare_committed_epoch()
        with patch('rma_control_resume.restore_rng') as restore_rng:
            result=self.restore()
        self.assertEqual(result[-2:],(2,True))
        self.assertTrue(self.engine.restored)
        self.assertEqual(float(self.engine.parameter),2.)
        self.assertEqual([row['epoch'] for row in read_csv(self.output/'training_history.csv')],['0','1'])
        best=torch.load(self.output/'best.pth',map_location='cpu',weights_only=True)
        self.assertEqual(best['epoch'],0)
        restore_rng.assert_called_once_with(dict(saved='rng'),self.rng)

    def test_cross_route_resume_is_rejected(self):
        self.prepare_committed_epoch()
        self.plan['route']='five_scratch'
        with self.assertRaisesRegex(ValueError,'route, source campaign or initialization'):
            self.restore()
        self.assertFalse(self.engine.restored)

    def test_changed_selected_weight_is_rejected(self):
        saved=self.prepare_committed_epoch()
        torch.save(dict(epoch=0,validation_score=0.),Path(saved['best_file']))
        with self.assertRaisesRegex(ValueError,'Committed source best'):
            self.restore()
        self.assertFalse(self.engine.restored)

    def test_nonconsecutive_committed_history_is_rejected(self):
        payload=self.prepare_committed_epoch()
        payload['history'][1]['epoch']=2
        torch.save(payload,self.output/'last.pth')
        with self.assertRaisesRegex(ValueError,'history is incomplete'):
            self.restore()

    def test_source_validation_uses_historical_candidate_and_all_reference_counts(self):
        supports=[dict(cls_name=category,img_path=f'{category}/{index}.png',anomaly=0)
                  for category in ('a','b') for index in range(4)]
        queries=[dict(cls_name=category,img_path=f'{category}/query.png',anomaly=1)
                 for category in ('a','b')]
        split=dict(classes=['a','b'],validation_queries=queries,validation_supports=supports)
        memory=({category:torch.zeros(4,3) for category in ('a','b')},
                {category:[torch.zeros(4,2,3) for _ in range(4)] for category in ('a','b')})
        state=SimpleNamespace(config=SimpleNamespace(test_data_path=str(self.output/'data')),memory=memory)
        observed=[]

        def evaluate(current,engine,loader,output,expected,progress,common_evaluation,epoch0):
            shot=current.memory[0]['a'].shape[0]
            observed.append((shot,common_evaluation,epoch0))
            self.assertEqual(len(expected),2)
            self.assertEqual(engine,self.engine)
            self.assertEqual(len(json.loads((output/'references.json').read_text())),2*shot)
            self.assertEqual([value.shape[0] for value in current.memory[1]['b']],[shot]*4)
            progress(1,2)
            return [dict(Category=category,Condition='candidate',**{field:80. for field in FIELDS})
                    for category in ('a','b','Mean')]

        updates=[]
        with patch('pqa_training_routes_test.evaluate_candidate',side_effect=evaluate):
            score,directory=validate_source(state,self.engine,object(),split,self.output,0,
                                             lambda **row:updates.append(row))
        self.assertEqual(score,80.)
        self.assertIs(state.memory,memory)
        self.assertEqual(observed,[(1,False,True),(2,False,True),(4,False,True)])
        self.assertEqual({row['validation_shot'] for row in updates},{1,2,4})
        self.assertTrue((self.output/'source_epoch0_metrics.csv').is_file())
        self.assertTrue((Path(directory)/'metrics.csv').is_file())


if __name__=='__main__':
    torch.set_num_threads(1)
    unittest.main()
