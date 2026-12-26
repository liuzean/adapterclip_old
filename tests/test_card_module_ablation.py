"""CPU checks for AB. No checkpoint, real images, or GPU required."""
import csv
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'models_test'), str(ROOT)]
import eval_card_module_ablation as ab
import paper_validation_models as models
from cra_model import PQAResidualHook


class FakePQ:
    context = True

    def __init__(self):
        self.sharebn = [torch.nn.BatchNorm2d(2).eval() for _ in range(4)]

    def __call__(self, features, patches, pf, pp):
        maps = [bn(patches[0]) for bn in self.sharebn]
        return [m.mean((2, 3)) for m in maps], maps, [torch.full_like(maps[0], .65)]*4


class FakeCRA:
    spec = dict(dim=2, layers=4)

    def __call__(self, x, layer):
        return x + torch.tensor([0., .3]).view(1, 2, 1, 1)


class Bundle(ab.FourArms, models.v.ExperimentVBundle):
    def __init__(self):
        self.config = SimpleNamespace(sigma=1)
        for prefix in ('o_', 'p_'):
            pq = FakePQ()
            setattr(self, prefix+'pq', pq)
            setattr(self, prefix+'hook', PQAResidualHook(pq, FakeCRA()))
            setattr(self, prefix+'visual', lambda f, p, t: (f, p[0]))
            setattr(self, prefix+'textual', SimpleNamespace(static_text_features=None,
                    compute_global_local_score=lambda f, p, t: (f, p[0])))
            setattr(self, prefix+'text', None)
            setattr(self, prefix+'rma', lambda p, pp: (None, pp[0]))


class ControlTests(unittest.TestCase):
    def test_full_path_and_switches(self):
        bundle = Bundle()
        self.addCleanup(bundle.close)
        f = torch.tensor([[.1, .2], [.2, .3]])
        patch = f[:, :, None, None].expand(-1, -1, 5, 5)
        logits = torch.tensor([0., 2.]).view(1, 2, 1, 1).expand_as(patch)
        args = f, [patch], None, [logits], ['a', 'b']
        with torch.no_grad():
            active = models.query_adapters(bundle, f, [patch])
            im = active.predict_o_score_encoded(*args)
            pix = active.predict_p_map_encoded(*args)
            self.assertEqual(im.shape, (2, 4))
            self.assertEqual(pix.shape, (2, 4, 5, 5))
            torch.testing.assert_close(im[:, 3], models.v.ExperimentVBundle.predict_o_score_encoded(bundle, *args))
            torch.testing.assert_close(pix[:, 3], models.v.ExperimentVBundle.predict_p_map_encoded(bundle, *args))
            # Independent 3-branch pixel average, no dilution by a dummy fourth branch.
            expected = (2*patch[:, 1]+bundle.p_pq.sharebn[0].forward(patch)[:, 1])/3
            torch.testing.assert_close(pix[:, 0], 2 / (1 / expected + 1 / .65))
            for x in [im, pix]:
                self.assertTrue((x[:, 1] > x[:, 0]).all())
                self.assertTrue((x[:, 2] > x[:, 0]).all())
            for route in ['o','p']:
                setattr(active, route+'_rma', lambda p, pp: (None, -pp[0]))
            alt = active.predict_p_map_encoded(*args)
            torch.testing.assert_close(alt[:, [0, 2]], pix[:, [0, 2]])
            self.assertFalse(torch.equal(alt[:, 1], pix[:, 1]))

    def test_measure_and_identity(self):
        gt = torch.tensor([0., 1.])[:, None, None].expand(2, 518, 518)
        pixels = gt[:, None].expand(-1, 4, -1, -1)
        images = torch.tensor([.1, .9])[:, None].expand(-1, 4)
        items = [dict(img_path=str(i), anomaly=i) for i in (0, 1)]
        ref = ({'x':[.1, .9]}, {'x':dict.fromkeys(ab.SIX, 100.)})
        metrics, scores = ab.measure(items, 'x', gt.numpy(), images, pixels, ref)
        self.assertEqual([m['algorithm'] for m in metrics], list(ab.ARMS))
        self.assertEqual(len(scores), 2)
        self.assertIn('FNR@W0.2', metrics[0])
        with self.assertRaises(AssertionError):
            ab.measure(items, 'x', gt.numpy(), 1-images, pixels, ref)

    def test_worker_shared_views_and_publication(self):
        """Drive shared 3×3 combinations with synthetic features, no weights or real images."""
        items = [dict(img_path=str(i), anomaly=i) for i in (0, 1)]
        gt = torch.tensor([0., 1.])[:, None, None].expand(2, 518, 518)
        metric_ref = {'x': dict.fromkeys(ab.SIX, 100.)}
        def jobs(ds, k):
            return ({'x':items}, {s:{'x':['ref']*k} for s in ab.SEEDS},
                    {s:({'x':[.24, .76]}, metric_ref) for s in ab.SEEDS})
        bank = object()
        def stream(model, data, rows, refs, presets, transform, lite, *, encoded_refs):
            self.assertIs(encoded_refs, bank)
            for key in refs:
                yield (key, 'midhigh4', gt[:,None].expand(-1,4,-1,-1),
                       torch.tensor([.2,.8])[:,None].expand(-1,4), None, gt, torch.tensor([.4,.6]))
        with tempfile.TemporaryDirectory() as tmp, patch.object(ab, 'P1', Path(tmp)), \
                patch.object(ab,'inputs',side_effect=jobs), patch.object(ab,'masks',return_value=gt.numpy()), \
                patch.object(models,'encode_category_refs',return_value=bank) as encode, \
                patch.object(models,'predict_category',side_effect=stream), patch('tools.setup_seed'), \
                patch('tools.get_transform',return_value=(None,None)), \
                patch.object(models.v.ExperimentVBundle,'__init__',return_value=None), \
                patch.object(ab,'pixel_metrics',return_value=(100.,100.,100.,100.)):
            for k in ab.SHOTS:
                p = Path(tmp)/'01_unified'/'CARD_pair'/'mvtec'/f'{k}shot'
                p.mkdir(parents=True)
                for s in ab.SEEDS:
                    (p/f'prompts_seed{s}.txt').write_text('ref')
            ab.worker(Path(tmp),'mvtec',list(ab.SHOTS))
            encode.assert_called_once()
            for k in ab.SHOTS:
                self.assertEqual(len(ab.receipt(Path(tmp)/'mvtec'/f'{k}shot','mvtec',k)),12)
            with patch.object(ab, 'measure', side_effect=[([],[]), AssertionError('Z mismatch')]):
                with self.assertRaisesRegex(RuntimeError, '4-shot seed=20'):
                    ab.worker(Path(tmp), 'mvtec', [4])
                self.assertEqual(list(encode.call_args.args[2]), [(k,s) for k in ab.SHOTS for s in ab.SEEDS])
                info = ab.load(Path(tmp)/'worker_progress.json')
                self.assertEqual((info['shot'],info['seed'],info['error']), (4,20,'Z mismatch'))

    def test_cable_split_keeps_z_reference_batches(self):
        """Simulate a batch-size-sensitive encoder on cable's 11 distinct supports."""
        draws = [['a','d','g','h'], ['b','e','h','i'], ['c','f','j','k']]
        refs = {(k,s): paths[:k] for k in ab.SHOTS for s,paths in zip(ab.SEEDS,draws)}
        groups = list(ab.ref_groups(refs, 150))
        self.assertEqual(list(map(len,groups)), [7,2])
        def encode(x):
            return torch.full((len(x),2),float(len(x))), [torch.ones(len(x),5,2)]*4
        bundle = SimpleNamespace(config=SimpleNamespace(features_list=range(4)), device='cpu',
                                 dino_layers=models.DINO_LAYER_PRESETS['midhigh4'],
                                 encode_clip=encode, encode_dino=lambda x:[torch.ones(len(x),4,2)]*4,
                                 predict_o_score_encoded=lambda f,p,pf,pp,paths: pf[:,3,0],
                                 predict_p_map_encoded=lambda f,*args: torch.ones(len(f),2,2))
        transform = lambda im: torch.ones(3,2,2)
        with patch.object(models.v, '_load_rgb', return_value=None) as read:
            bank = models.encode_category_refs(bundle, ROOT, refs, transform)
            self.assertEqual(read.call_count, 11)
            self.assertEqual(bank[0]['i'][0][0,0].item(), 3)
            with patch.object(models,'query_adapters',return_value=bundle), \
                    patch.object(models,'grid_to_map_and_score',return_value=(None,None)), \
                    patch.object(models.v, 'assemble_combo_memories',
                              wraps=models.v.assemble_combo_memories) as assemble:
                scores = {}
                for group in groups:
                    rows = [dict(img_path='query',cls_name='cable')]
                    for key,_,_,score,_,_,_ in models.predict_category(
                            bundle, ROOT, rows, group, ['midhigh4'], transform, False, encoded_refs=bank):
                        scores[key] = score.item()
                self.assertEqual(scores[4,20], 3)
                self.assertEqual(assemble.call_count, 2)
                self.assertIs(assemble.call_args.args[1], bank[0])
                self.assertIs(assemble.call_args.args[2], bank[1])
                self.assertEqual(read.call_count, 11 + len(groups))
            split_bank = models.encode_category_refs(bundle, ROOT, groups[1], transform)
            self.assertEqual(split_bank[0]['i'][0][0,0].item(), 8)

    def test_aggregation_and_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            session = root/'run'
            with patch.object(ab, 'P1', root):
                for ds in ab.DATASETS:
                    for k in ab.SHOTS:
                        src = root/'01_unified'/'CARD_pair'/ds/f'{k}shot'
                        src.mkdir(parents=True)
                        rows, scores = {}, {}
                        for seed in ab.SEEDS:
                            (src/f'prompts_seed{seed}.txt').write_text('refs')
                            rows[k,seed] = [dict(algorithm=a,category='x',**dict.fromkeys(ab.FIELDS, n))
                                            for a,n in zip(ab.ARMS,[10.,12.,14.,17.])]
                            scores[k,seed] = [dict(Label=0, **dict.fromkeys(ab.ARMS,.3))]
                        ab.publish(session,ds,k,rows,scores,{'x':[1]})
                with patch('paper_followup_runner.subprocess.run') as run:
                    ab.execute(session, True)
                    run.assert_not_called()
                with (session/'paired_deltas.csv').open(encoding='utf-8-sig') as f:
                    deltas = list(csv.DictReader(f))
                vals = {x['comparison']:float(x['six_mean']) for x in deltas if x['dataset']=='AVG_7'}
                self.assertEqual(vals['RMA_with_CRA'],3)
                self.assertEqual(vals['CRA_with_RMA'],5)
                self.assertEqual(vals['interaction'],1)
                self.assertEqual(ab.load(session/'run_status.json')['completed'],24)

    def test_interruption_and_grouping(self):
        with tempfile.TemporaryDirectory() as tmp, patch('paper_followup_runner.subprocess.run',side_effect=KeyboardInterrupt):
            root = Path(tmp)
            with self.assertRaises(KeyboardInterrupt):
                ab.execute(root,True)
            state = ab.load(root/'run_status.json')
            self.assertEqual((state['status'],state['dataset'],state['shots']),('stopped','mvtec',[1,2,4]))
        refs = {(k,s): [s]*k for k in ab.SHOTS for s in ab.SEEDS}
        for size in [30, 500, 1200]:
            self.assertEqual([k for g in ab.ref_groups(refs,size) for k in g],list(refs))


if __name__ == '__main__':
    unittest.main()
