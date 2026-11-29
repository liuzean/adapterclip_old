"""CPU unit tests for single-weight P14 RefAug + Query TTA ablation."""
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'models_test'))

import p14_single_refaug_tta as entry
import p14_single_refaug_tta_model as model_mod
import p14_single_refaug_tta_utils as utils_mod
from fusion_ablation_utils import read_csv, read_json


class TestSingleP14Model(unittest.TestCase):
    def test_single_p14_predictor_tta_and_micro_batch(self):
        class FakeCLIP:
            def encode_image(self, image, features_list, DPAM_layer=20):
                feat = image.mean(dim=(2, 3))
                patches = [image[:, 0] for _ in features_list]
                return feat, patches

        class FakeP14Engine:
            def predict(self, features, patches, pf, pp, paths):
                bias = pf.mean(dim=(1, 2))[:, None, None]
                pmap = patches[0] + bias
                pscore = pmap.mean(dim=(1, 2))
                return pmap, pscore

        img_mem = {'cls': torch.ones(4, 3)}
        patch_mem = {'cls': [torch.ones(4, 6, 6) for _ in range(4)]}
        cache = model_mod.CategoryMemoryCache(img_mem, patch_mem, torch.device('cpu'))
        state = SimpleNamespace(
            model=FakeCLIP(),
            device=torch.device('cpu'),
            config=SimpleNamespace(features_list=[6, 12, 18, 24]),
        )
        images = torch.randn(4, 3, 6, 6)
        classes = ['cls'] * 4
        paths = [f'img_{i}.png' for i in range(4)]

        pred_full = model_mod.P14SingleRefAugTTAPredictor(
            state, FakeP14Engine(), cache, ('id', 'hflip'), ('id', 'hflip'), max_gallery_batch=32,
        )
        pred_micro = model_mod.P14SingleRefAugTTAPredictor(
            state, FakeP14Engine(), cache, ('id', 'hflip'), ('id', 'hflip'), max_gallery_batch=4,
        )
        maps_a, scores_a = pred_full.predict_batch(images, classes, paths)
        maps_b, scores_b = pred_micro.predict_batch(images, classes, paths)

        for cond in ('P14_refaug', 'P14_refaug_tta'):
            self.assertTrue(torch.allclose(maps_a[cond], maps_b[cond], atol=1e-6))
            self.assertTrue(torch.allclose(scores_a[cond], scores_b[cond], atol=1e-6))
        self.assertTrue(torch.allclose(maps_a['P14_refaug'], maps_a['P14_refaug_tta'], atol=1e-6))


class TestSingleP14Utils(unittest.TestCase):
    def test_compare_metrics_pixel_parity_and_retention(self):
        categories = ('c1', 'c2')

        def make_rows(img_v, pix_v, cond):
            rows = []
            for cat in (*categories, 'Mean'):
                row = dict(Category=cat)
                for idx, f in enumerate(utils_mod.FIELDS):
                    row[f] = img_v if idx < 3 else pix_v
                if cond is not None:
                    row['Condition'] = cond
                rows.append(row)
            return rows

        current = make_rows(85.0, 70.0, 'P14_refaug') + make_rows(86.0, 71.0, 'P14_refaug_tta')
        t_rows = make_rows(84.0, 70.0, 'Q_refaug') + make_rows(85.5, 71.0, 'Q_refaug_tta')
        a_rows = make_rows(80.0, 65.0, 'original_A')
        p_rows = make_rows(82.0, 68.0, 'route_full')
        q_rows = make_rows(83.0, 68.0, 'Q')

        deltas = utils_mod.compare_round_metrics(
            current, t_rows, a_rows, p_rows, q_rows, categories,
            ('P14_refaug', 'P14_refaug_tta'), 'common',
        )
        row_t = [
            r for r in deltas
            if r['Category'] == 'Mean' and r['Condition'] == 'P14_refaug_tta' and r['Comparator'] == 'T'
        ][0]
        self.assertAlmostEqual(row_t['I-AUROC'], 0.5)
        self.assertAlmostEqual(row_t['P-AP'], 0.0)
        self.assertAlmostEqual(row_t['Net'], 1.5)

        checks = utils_mod.check_pixel_parity(
            current, t_rows, p_rows, categories,
            ('P14_refaug', 'P14_refaug_tta'), 'd4', 'hflip', 'common',
        )
        self.assertEqual(len(checks), 2 * 3 * 3)
        self.assertTrue(all(c['Passed'] for c in checks))

        with tempfile.TemporaryDirectory() as tmp:
            session = Path(tmp)
            all_deltas = [
                dict(Dataset=ds, Shot=shot, **r)
                for ds in utils_mod.DATASETS for shot in (1, 2, 4) for r in deltas
            ]
            utils_mod._write_retention(
                all_deltas, ('P14_refaug', 'P14_refaug_tta'),
                utils_mod.DATASETS, (1, 2, 4), session, 'common_',
            )
            ret = read_json(session / 'common_retention_summary.json')
            by_pair = {(r['Condition'], r['Comparator']): r['Retain'] for r in ret['results']}
            self.assertTrue(all(by_pair['P14_refaug_tta', comp] for comp in utils_mod.COMPARATORS))
            self.assertFalse(by_pair['P14_refaug', 'T'])
            self.assertTrue(by_pair['P14_refaug', 'original_A'])
            self.assertEqual(len(read_csv(session / 'common_retention_by_shot.csv')), 24)

    def test_resume_rejects_extra_args(self):
        with self.assertRaises(SystemExit):
            entry.parse_args(['--resume_from', 'results/p14_single_refaug_tta/x', '--ref_aug', 'hv180'])


if __name__ == '__main__':
    unittest.main()
