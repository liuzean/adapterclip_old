"""CPU-only checks for the matched-weight CARD comparison."""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'models_test'), str(ROOT)]
import eval_card_image035 as run
import paper_validation_models as models


class PairedTest(unittest.TestCase):
    def test_fusion_and_control(self):
        items = [dict(img_path=str(i), anomaly=i) for i in (0,1)]
        px = dict.fromkeys(run.SIX[3:],100.)
        saved = {'x':[.24,.76]}
        cache = {(10,'CARD'):(saved,{}), (10,run.LITE):({'x':[.12,.52]}, {'x':px})}
        records = ({'x':items},{s:{'x':['ref']} for s in run.SEEDS},cache)
        t, d = torch.tensor([.2,.8]), torch.tensor([.4,.6])
        maps = torch.tensor([0.,1.])[:,None,None].expand(2,518,518)
        fake = [((1,10),'midhigh4',maps,t,None,maps,d)]
        with patch.object(run,'baseline',return_value=records), patch('tools.setup_seed'), \
                patch('tools.get_transform',return_value=(None,None)), \
                patch.object(models.v,'ExperimentVBundle'), patch.object(run,'masks',return_value=maps.numpy()), \
                patch.object(models,'predict_category',return_value=fake), patch('torch.cuda.empty_cache'):
            _,_,rows,pixel = list(run.infer(ROOT,'Visa',[1]))[0]
            self.assertAlmostEqual(rows[0][run.FULL], .27)
            self.assertEqual(rows[0][run.LITE], .12)
            self.assertEqual(pixel,(100.,)*3)
            saved['x'][0] = .48
            with self.assertRaises(AssertionError):
                list(run.infer(ROOT,'Visa',[1]))

    def test_paired_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            cfg = dict(offline_six=False,seeds=run.SEEDS,datasets=run.DATASETS)
            for ds in run.DATASETS:
                for k in run.SHOTS:
                    rows = [dict(dataset=ds,shot=k,seed=s,algorithm=n,
                                 **{m:s+k+int(n==run.FULL and ds=='Power_box' and m in run.SIX[:3])
                                    for m in run.REPORT})
                            for n in (run.FULL,run.LITE) for s in run.SEEDS]
                    run.save(folder/ds/f'{k}shot/completed.json',dict(rows=rows))
            run.summarize(folder,cfg)
            delta = run.read(folder/'paired_deltas.csv')
            self.assertEqual(len(delta),30)
            for row in delta:
                self.assertEqual(float(row['P-AP']),0.)
                if row['dataset'].startswith('AVG'):
                    self.assertEqual(float(row['image_mean']),.125 if row['dataset']=='AVG_8' else 0.)


if __name__ == '__main__':
    unittest.main()
