"""CPU-only checks for paper reevaluation. No checkpoints, CUDA jobs or historical writes."""
import csv
import sys
import tempfile
import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import torch
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'models_test'), str(ROOT)]
import paper_validation as schedule
import paper_validation_worker as worker
import paper_validation_models as models
from paper_validation_metrics import binary, checked, load, pixel_metrics, save, aggregate
from metrics.aupr import AUPR


class EvaluationTests(unittest.TestCase):
    def test_nine_conditions_match_individual_views(self):
        """Compare shared A+geometry+DINO with the old per-reference, per-view calculation."""
        b = object.__new__(models.OriginalA)
        b.device, b.dino_layers = 'cpu', models.DINO_LAYER_PRESETS['midhigh4']
        b.encode_clip = Mock(side_effect=lambda x: (x[:, :2, 0, 0], [x]*4))
        b.encode_dino = Mock(side_effect=lambda x: [x[:, :2, :2, :2].flatten(2).transpose(1,2)]*4)
        b.va = Mock(side_effect=lambda f, p, _: (f, p[0][:,:2]))
        b.ta = SimpleNamespace(static_text_features=None,
                               compute_global_local_score=lambda f, p, _: (f*.5, p[0][:,:2]*.7))
        b.text = None
        b.pq = Mock(side_effect=lambda f, p, pf, pp: (pf.mean(1), [pp[0].mean(1).reshape(-1,2,20,20)]*4,
                                                      [p[0][:,:2]]*4))
        combos = [(k,s) for k in schedule.SHOTS for s in schedule.SEEDS]
        gen = torch.Generator().manual_seed(71)
        def rand(*shape):
            return torch.rand(*shape, generator=gen)*.4 + .1
        cm = {c:(rand(8*c[0],2), [rand(8*c[0],2,400)]) for c in combos}
        dm = {c:[rand(8*c[0],2) for _ in range(4)] for c in combos}
        paths, batch = ['a','b','c'], rand(3,3,20,20)
        parts = {c:dict(clip=[], score=[], midhigh4=[]) for c in combos}
        models.predict_batch(b, batch, paths, cm, dm, ['midhigh4'], False, parts)
        self.assertEqual((b.encode_clip.call_count,b.encode_dino.call_count), (2,2))
        self.assertLess(b.va.call_count, b.pq.call_count)
        for c in combos:
            expected = []
            for view in models.v.resolve_query_views('hflip'):
                x = models.v.apply_view(batch, view)
                pixel, score, _ = models.predict_clip(b, *b.encode_clip(x), cm[c], paths, False)
                grids = [models.knn1_cosine_distance_grid(q, r) for q,r in zip(b.encode_dino(x),dm[c])]
                expected.append((models.v.invert_view(pixel,view), score,
                                 models.v.invert_view(torch.stack(grids).mean(0),view)))
            for k, (a, z) in zip(parts[c], zip(*expected)):
                self.assertTrue(torch.equal(parts[c][k][0], (a+z)*.5), (c,k))

    def test_adapter_cache(self):
        """The real O/P scoring functions see distinct reference banks and unchanged maps."""
        b = object.__new__(models.v.ExperimentVBundle)
        b.config = SimpleNamespace(sigma=1)

        def adapter(x, *args):
            return x, x[:, :, None, None].expand(-1, -1, 4, 4)

        def pqa(hook):
            def forward(f, p, pf, pp):
                hook.calls += 4
                g, m = adapter(f + pf.mean(1))
                return g, [m]*4, [m]*4
            return forward

        for branch in ('o_', 'p_'):
            hook = SimpleNamespace(calls=0, active=lambda _: nullcontext())
            setattr(b, branch+'hook', hook)
            setattr(b, branch+'visual', Mock(side_effect=adapter))
            setattr(b, branch+'textual', SimpleNamespace(static_text_features=None,
                                                        compute_global_local_score=Mock(side_effect=adapter)))
            setattr(b, branch+'text', None)
            setattr(b, branch+'pq', pqa(hook))
            setattr(b, branch+'rma', lambda sp, pp: adapter(sp[0]))
        f = torch.arange(10).reshape(5, 2).float() / 20 + .1
        cache = {}
        for i in range(3):
            memory = (torch.ones(16, 2) * (i+1)/10, [torch.ones(16, 3, 2)])
            args = (b, f, [f], memory, ['q']*5, True)
            expected = models.predict_clip(*args)
            actual = models.predict_clip(*args, cache)
            for x, y in zip(expected, actual):
                self.assertTrue(torch.equal(x, y))
        # 3 microbatches x (3 uncached passes + 1 cached pass), PQA still runs every time.
        for branch in ('o_', 'p_'):
            self.assertEqual(getattr(b, branch+'visual').call_count, 12)
            self.assertEqual(getattr(b, branch+'textual').compute_global_local_score.call_count, 12)
            self.assertEqual(getattr(b, branch+'hook').calls, 72)

    def test_paired_views_and_gallery_shapes(self):
        from PIL import Image
        layers = (5, 11, 15, 17, 19, 23)
        def encode(x):
            return torch.ones(len(x), 2), [torch.ones(len(x), 5, 2)] * 4
        def score(f, p, pf, pp, paths):
            self.assertEqual(pp[0].shape, (len(f), 16, 5, 2))
            return torch.ones(len(f))
        bundle = SimpleNamespace(
            device='cpu', config=SimpleNamespace(features_list=[6, 12, 18, 24]), dino_layers=layers,
            encode_clip=Mock(side_effect=encode), encode_dino=lambda x: [torch.ones(len(x), 4, 2)*.5]*6,
            predict_o_score_encoded=score,
            predict_p_map_encoded=lambda f, *args: torch.ones(len(f), 518, 518))
        refs = {10:['a','a'], 20:['a','b']}
        items = [dict(img_path='q', cls_name='fake')]*3
        with patch.object(models.v, '_load_rgb', return_value=Image.new('RGB', (2,2))), \
                patch.object(models, 'query_adapters', return_value=bundle):
            result = list(models.predict_category(bundle, ROOT, items, refs, ['uniform4','midhigh4'],
                                                  lambda im: torch.ones(3,2,2), False))
        self.assertEqual(len(result), 4)
        self.assertEqual(bundle.encode_clip.call_count, 8 + 2)
        for seed, preset, pixel, scalar, lite, dm, ds in result:
            self.assertEqual(pixel.shape, (3,518,518))
            self.assertEqual(dm.shape, pixel.shape)
            self.assertEqual(ds.shape, scalar.shape)
            self.assertTrue(torch.allclose(ds, torch.full_like(ds, .5)))

    def test_scores_and_ties(self):
        rng = np.random.default_rng(10)
        for n in (12, 73, 1007):
            for bins in (1, 4, 101):
                y = rng.integers(0, 2, n)
                y[:2] = (0, 1)
                s = rng.integers(0, bins, n).astype('float32') / bins
                auroc, ap, f1, pr = binary(y, s)
                p, r, _ = precision_recall_curve(y, s)
                self.assertAlmostEqual(auroc, roc_auc_score(y, s)*100)
                self.assertAlmostEqual(ap, average_precision_score(y, s)*100)
                self.assertAlmostEqual(f1, np.max(2*r*p/np.maximum(p+r, 1e-12))*100)
                legacy = AUPR()(torch.tensor(s), torch.tensor(y)).item()
                self.assertAlmostEqual(pr, legacy*100, delta=.0001)

    def test_masks_and_bounds(self):
        gt = np.zeros((2, 518, 518), bool)
        gt[1] = True
        for size in (240, 448, 518):
            values = pixel_metrics(gt, np.array([np.zeros((size, size)), np.ones((size, size))]))
            self.assertEqual(values[:3], (100., 100., 100.))
            legacy = AUPR()(torch.tensor([0., 1.]), torch.tensor([0, 1]))
            self.assertAlmostEqual(values[3], legacy.item()*100, delta=.0001)
        self.assertEqual(checked(100.00000000000003), 100.)
        for v in (101., np.nan, np.inf):
            with self.assertRaises(ValueError):
                checked(v)

    def test_plan(self):
        jobs = schedule.plan((1, 2, 3), schedule.DATASETS)
        self.assertEqual(len(jobs), 148)
        grouped = schedule.batches(jobs, True)
        self.assertEqual(len(grouped), 50)
        self.assertEqual([k for group in grouped for k in group], jobs)
        self.assertEqual([g for g in grouped if len(g) == 1], [[(2,'select','Visa',1)]])
        self.assertEqual(len(schedule.batches(jobs, False)), 148)
        self.assertEqual(jobs[120:124], [(2, 'select', 'Visa', 1)] +
                         [(2, 'CARD_selected', 'mvtec', k) for k in (1, 2, 4)])
        self.assertEqual(len(worker.candidates()), 20)
        self.assertEqual(jobs[-1], (3, 'A_geo_dino', 'Power_box', 4))
        self.assertEqual(len(schedule.plan((1, 2, 3), schedule.PAPER_SEVEN)), 130)

    def test_default_cli_and_power_box(self):
        for flags, total in (([], 148), (['--include_power_box'], 148), (['--exclude_power_box'], 130)):
            with patch.object(sys, 'argv', ['run_paper_validation.py', '--check', *flags]), \
                    patch.object(schedule, 'preflight') as check:
                schedule.main((1, 2, 3))
                jobs = check.call_args.args[0]
                self.assertEqual(len(jobs), total)
                self.assertEqual(sum(ds == 'Power_box' for _, _, ds, _ in jobs), 18 if total == 148 else 0)

    def test_all_eight_dataset_tables(self):
        """Run the actual aggregator on a complete synthetic 6×8×3×3 campaign."""
        keys = schedule.plan((1,), schedule.DATASETS)
        with tempfile.TemporaryDirectory() as tmp:
            session = Path(tmp)
            for key in keys:
                _, method, ds, shot = key
                out = schedule.destination(session, key)
                rows = []
                for name in schedule.job_spec(session, key)['outputs']:
                    per_seed = []
                    for seed in schedule.SEEDS:
                        offset = 8 if ds == 'Power_box' and name != 'AdaptCLIP' else 0
                        values = {m: seed + i + offset for i,m in enumerate(schedule.FIELDS)}
                        per_seed.append(values)
                        save(out/name/f'metrics_seed{seed}.json', dict(mean=values))
                    rows.append(dict(algorithm=name, dataset=ds, shot=shot, **aggregate(per_seed), six_mean=22.5+offset))
                save(out/'completed.json', dict(rows=rows))
            schedule.summarize(session, 1, keys)
            def read(name):
                with (session/schedule.STAGES[1]/name).open(encoding='utf-8-sig') as f:
                    return list(csv.DictReader(f))
            results = read('six_metrics_by_dataset.csv')
            self.assertEqual(len({(r['algorithm'],r['dataset'],r['shot']) for r in results}), 144)
            self.assertEqual(len(read('six_metrics_by_seed.csv')), 432)
            for row in results:
                for i, m in enumerate(schedule.SIX):
                    offset = 8 if row['dataset']=='Power_box' and row['algorithm']!='AdaptCLIP' else 0
                    self.assertEqual(float(row[m]), 20 + i + offset)
                    self.assertEqual(float(row[m+'_std']), 10)
            for filename, field, value, base in [('summary_metrics.csv','algorithm','CARD',20),
                                                  ('paired_deltas.csv','comparison','CARD minus AdaptCLIP',0)]:
                vals = {r['dataset']:float(r['I-AUROC']) for r in read(filename) if r[field]==value}
                self.assertEqual(vals['AVG_7'], base)
                self.assertEqual(vals['AVG_8'], base + 1)

    def test_end_to_end_fake_predictions(self):
        groups = {'product': [dict(img_path=str(i), anomaly=i) for i in (0, 1)]}
        refs = {s: {'product': ['ref']} for s in schedule.SEEDS}
        gt = np.array([np.zeros((518, 518)), np.ones((518, 518))], dtype=bool)

        def predict(job, data, items, supports, configs, collect):
            for c in configs:
                for s in supports:
                    x = np.array([.1, .9]) if c['weight'] == .35 else np.array([.7, .3])
                    px = collect(c['name'], 'product', s, x, gt)
                    if job['method'] == 'CARD_pair':
                        collect('CARD-Lite', 'product', s, x, None, px)
            return dict(mock=True)

        keys = [(1, 'CARD_pair', 'mvtec', 1), (2, 'select', 'Visa', 1),
                (2, 'CARD_selected', 'mvtec', 1), (3, 'A_geo_dino', 'mvtec', 1)]
        with tempfile.TemporaryDirectory() as tmp, patch.object(worker, 'source_data', return_value=(groups, {10: refs[10]})), \
             patch.object(worker, 'target_data', return_value=(groups, refs)), patch.object(worker, 'masks', return_value=gt), \
             patch.object(models, 'run_models', side_effect=predict), patch.object(torch.cuda, 'is_available', return_value=True):
            session = Path(tmp)
            for key in keys:
                out = schedule.destination(session, key)
                job = schedule.job_spec(session, key)
                worker.execute(job, out)
                result = schedule.run_one(out, job)
                self.assertTrue(result)
            self.assertEqual(job['configs'][1]['weight'], .35)
            for stage in (2, 3):
                schedule.summarize(session, stage, keys)
            with (session/schedule.STAGES[3]/'paired_deltas.csv').open(encoding='utf-8-sig') as f:
                comparisons = list(csv.DictReader(f))
            self.assertEqual(len(comparisons), 4)
            self.assertTrue(all(float(r['six_mean']) == 0 for r in comparisons))
            (out/'A_geo_dino/metrics_seed20.json').unlink()
            with self.assertRaises(FileNotFoundError):
                schedule.run_one(out, job)

    def test_shared_native_roundtrip(self):
        """Run callback, per-shot publishing and partial resume without a GPU or model."""
        import io
        groups = {'x': [dict(img_path=str(i), anomaly=i) for i in (0, 1)]}
        def target(ds, k):
            return groups, {s: {'x': [f'ref{s}']*k} for s in schedule.SEEDS}

        def native(method, ds, shots, root):
            mod = SimpleNamespace()
            def main():
                for k in shots:
                    dest = root/f'{k}shot'
                    dest.mkdir(parents=True)
                    for s in schedule.SEEDS:
                        (dest/f'prompts_seed{s}.txt').write_text(f'x\tref{s}\n'*k)
                        mod.compute_binary_metrics_exact([0, 1], np.array([k*100+s, 999.]))
                        mod.compute_binary_metrics_exact(None, np.stack([np.zeros((240,240)),np.ones((240,240))]))
            mod.main = main
            return ROOT, [], mod

        def launch(cmd, **kwargs):
            start = cmd.index(str(schedule.WORKER)) + 1
            todo = [(load(Path(p)/'job.json'), Path(p)) for p in cmd[start:]]
            worker.execute(*todo[0], others=todo[1:])
            return SimpleNamespace(stdout=io.StringIO('test'), wait=lambda: 0)

        with tempfile.TemporaryDirectory() as tmp, patch.object(worker, 'target_data', side_effect=target), \
                patch.object(torch.cuda, 'is_available', return_value=True), \
                patch.object(worker, 'native_module', side_effect=native) as calls, \
                patch.object(worker, 'masks', return_value=np.array([np.zeros((518,518)),np.ones((518,518))], bool)), \
                patch.object(schedule.subprocess, 'Popen', side_effect=launch):
            session = Path(tmp)
            tasks = [(session/f'{k}shot', schedule.job_spec(session, (1,'WinCLIP+','Visa',k)))
                     for k in (1,2,4)]
            schedule.run_one(*tasks[0])
            schedule.run_batch(tasks)
            schedule.run_batch(tasks)
            self.assertEqual([c.args[2] for c in calls.call_args_list], [(1,), (2,4)])
            for folder, job in tasks:
                k = job['shot']
                self.assertTrue((folder/'native'/folder.name/'prompts_seed10.txt').exists())
                for s in schedule.SEEDS:
                    with (folder/'WinCLIP+'/f'scores_seed{s}.csv').open(encoding='utf-8-sig') as stream:
                        self.assertEqual(float(next(csv.DictReader(stream))['Score']), k*100+s)

    def test_interrupted_child(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(schedule, 'OUTPUT', Path(tmp)), \
             patch.object(schedule, 'preflight'), patch.object(schedule, 'run_one', side_effect=KeyboardInterrupt), \
             patch.object(sys, 'argv', ['eval_card_visa_selection.py']):
            with self.assertRaises(KeyboardInterrupt):
                schedule.main((2,))
            s = load(Path(tmp)/'run_001/run_status.json')
            self.assertEqual((s['status'], s['dataset'], s['shot'], s['completed']), ('stopped', 'Visa', 1, 0))


if __name__ == '__main__':
    unittest.main()
