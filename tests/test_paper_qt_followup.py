"""CPU-only regressions for shared Q/T inference, matched metrics and queued recovery."""
import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'models_test'), str(ROOT)]
import eval_card_module_ablation as ab
import eval_paper_qt as qt
import eval_milestone_ladder_qt as legacy
import paper_validation_models as models
import wait_for_card_ab as wait


class FollowupTests(unittest.TestCase):
    def test_campaign_roundtrip(self):
        for runner in (ab, qt):
            cfg = runner.plan_config(True)
            self.assertEqual(json.loads(json.dumps(cfg)),cfg)

    def test_shared_worker(self):
        items = [dict(img_path=str(i), anomaly=i) for i in (0,1)]
        draws = {k:{s:{'x':['0']*k} for s in qt.SEEDS} for k in qt.SHOTS}
        def setup(self, **kwargs):
            self.device = 'cpu'
            self.sigma = 4
        def clip(self, imgs):
            return imgs[:,0,0,:], [imgs.flatten(2).transpose(1,2)]*4
        def predict(model, f, p, memory, paths, lite, cache):
            count = len(memory[0])
            self.assertIn(count, [1,2,4,8,16,32])
            return p[0][:,:,0].reshape(-1,2,2), f[:,0] + count*.001, None
        gt = torch.tensor([0.,1.])[:,None,None].expand(2,2,2).numpy()
        with tempfile.TemporaryDirectory() as tmp, patch.object(qt,'Z',Path(tmp)/'Z'), \
                patch.object(qt,'checked_inputs',side_effect=lambda ds,k:({'x':items},draws[k])), \
                patch.object(legacy.DualCLIPBundle,'__init__',setup), \
                patch.object(legacy.DualCLIPBundle,'encode_clip',clip) as _, \
                patch.object(models,'predict_clip',side_effect=predict) as call, \
                patch.object(models.v,'_load_rgb',side_effect=lambda p:torch.full((3,2,2),float(Path(p).name))), \
                patch('tools.get_transform',return_value=(lambda x:x,None)),patch('tools.setup_seed'), \
                patch.object(qt,'masks',return_value=gt), \
                patch.object(qt,'pixel_metrics',return_value=(100.,100.,100.,100.)):
            session = Path(tmp)/'run'
            qt.save(session/'campaign_config.json',qt.plan_config(True))
            for k in qt.SHOTS:
                folder = qt.Z/'01_unified'/'CARD_pair'/'mvtec'/f'{k}shot'
                folder.mkdir(parents=True)
                for s in qt.SEEDS:
                    (folder/f'prompts_seed{s}.txt').write_text('x\t0\n'*k)
            qt.worker(session,'mvtec',list(qt.SHOTS))
            self.assertEqual(call.call_count,27)
            for k in qt.SHOTS:
                out = session/'mvtec'/f'{k}shot'
                qt.receipt(out,'mvtec',k)
                for stage, mult in [('Q',1),('T',8)]:
                    with (out/stage/'scores_seed10.csv').open(encoding='utf-8-sig') as f:
                        self.assertAlmostEqual(float(next(csv.DictReader(f))['Score']), mult*k*.001)
                    for metric in ['I-AP','P-AP','FPR@W0.2','FNR@W0.2']:
                        self.assertIn(metric,qt.load(out/stage/'metrics.json'))

    def test_five_stage_pairing(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(qt,'checked_inputs'), \
                patch.object(qt,'receipt'), patch.object(qt,'Z',Path(tmp)/'z'):
            out = Path(tmp)/'test'
            for i,name in enumerate(qt.STEPS):
                src = out if name in ('Q','T') else qt.Z/'01_unified'/('AdaptCLIP' if i==0 else 'CARD_pair')
                for k in qt.SHOTS:
                    for s in qt.SEEDS:
                        for ds in qt.DATASETS:
                            val = s+i+(8 if ds=='Power_box' else 0)
                            qt.save(src/ds/f'{k}shot'/name/f'metrics_seed{s}.json',
                                    {'mean':dict.fromkeys(qt.FIELDS,val)})
            qt.summarize(out)
            with (out/'summary_metrics.csv').open(encoding='utf-8-sig') as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows),150)
            for scope,val in [('AVG_7',21.),('AVG_8',22.)]:
                q = next(x for x in rows if x['algorithm']=='Q' and x['dataset']==scope)
                self.assertEqual(float(q['six_mean']),val)
                self.assertEqual(float(q['I-AP_std']),10.)
            with (out/'paired_deltas.csv').open(encoding='utf-8-sig') as f:
                self.assertEqual([float(r['six_mean']) for r in csv.DictReader(f)],[1.]*120)

    def test_queue_failure_recovery(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(wait,'wait_until_idle'):
            session = Path(tmp)
            calls = []
            def child(cmd, **kw):
                self.assertIn('--share_shots',cmd)
                record = Path(cmd[cmd.index('--_receipt')+1])
                stage = record.stem
                calls.append(stage)
                dst = session/stage
                wait.save(record,dict(session=str(dst)))
                if len(calls) in (1,3):
                    wait.save(dst/'run_status.json',dict(status='stopped',stage='inference',
                                                        dataset='Visa', shots=[2,4]))
                    wait.save(dst/'worker_progress.json',dict(category='candle'))
                    raise subprocess.CalledProcessError(1,cmd)
                self.assertIn('--resume_from',cmd)
                wait.save(dst/'run_status.json',dict(status='completed',total=24,completed=24))
                for name in ['paired_deltas','summary_metrics']:
                    (dst/f'{name}.csv').write_text('ok')
            with patch.object(wait.subprocess,'run',side_effect=child):
                for stage in ('AB','QT'):
                    with self.assertRaises(subprocess.CalledProcessError):
                        wait.run_sequence(session)
                    state = wait.load(session/'run_status.json')
                    self.assertEqual(state['stage'],stage)
                    self.assertEqual(state['child']['worker']['category'],'candle')
                    self.assertEqual(state['child']['progress']['shots'],[2,4])
                wait.run_sequence(session)
                wait.run_sequence(session)
                self.assertEqual(calls,['AB','AB','QT','QT'])
                self.assertEqual(wait.load(session/'run_status.json')['status'],'completed')

    def test_polling(self):
        with patch.object(wait,'other_python',side_effect=[[1],[],[2],[],[]]),patch.object(wait.time,'sleep') as pause:
            wait.wait_until_idle()
            self.assertEqual([c.args[0] for c in pause.call_args_list],[600,5,600,5])


if __name__ == '__main__':
    unittest.main()
