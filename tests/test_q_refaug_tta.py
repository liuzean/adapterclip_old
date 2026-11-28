"""CPU unit tests for q_refaug_tta_model, q_refaug_tta_utils, and q_refaug_tta."""
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'models_test'))

import q_refaug_tta as entry
import q_refaug_tta_model as model_mod
import q_refaug_tta_utils as utils_mod
from fusion_ablation_utils import read_csv, read_json, write_csv
from rma_control_io import write_json


class TestSpatialViewsAndMemory(unittest.TestCase):
    def test_all_d4_views_exact_inverse_image_and_map(self):
        img = torch.arange(2 * 3 * 6 * 6, dtype=torch.float32).reshape(2, 3, 6, 6)
        amap = torch.arange(2 * 6 * 6, dtype=torch.float32).reshape(2, 6, 6)
        seen_img = set()
        for view in model_mod.REF_AUG_PRESETS['d4']:
            fwd_img = model_mod.apply_view(img, view)
            inv_img = model_mod.invert_view(fwd_img, view)
            self.assertTrue(torch.equal(inv_img, img), f'Image inverse failed for {view}')
            fwd_map = model_mod.apply_view(amap, view)
            inv_map = model_mod.invert_view(fwd_map, view)
            self.assertTrue(torch.equal(inv_map, amap), f'Map inverse failed for {view}')
            seen_img.add(fwd_img.numpy().tobytes())
        # All 8 D4 symmetries of an asymmetric grid must be distinct.
        self.assertEqual(len(seen_img), 8)

    def test_build_augmented_memory_and_cache(self):
        class FakeCLIP:
            def encode_image(self, image, features_list, DPAM_layer=20):
                b = image.shape[0]
                feat = image.mean(dim=(2, 3))
                patches = [
                    image[:, :1].reshape(b, -1, 1).repeat(1, 1, 4)
                    for _ in features_list
                ]
                return feat, patches

        batch = {
            'img': torch.randn(2, 3, 4, 4),
            'cls_name': ['catA', 'catB'],
            'view_id': ['0', '0'],
        }
        img_mem, patch_mem = model_mod.build_augmented_prompt_memory(
            FakeCLIP(), [batch], torch.device('cpu'),
            ['catA', 'catB'], ['0'], [6, 12, 18, 24], 20,
            model_mod.resolve_ref_views('hv180'),
        )
        self.assertEqual(img_mem['catA'].shape, (4, 3))
        self.assertEqual(len(patch_mem['catA']), 4)
        self.assertEqual(patch_mem['catA'][0].shape, (4, 16, 4))

        cache = model_mod.CategoryMemoryCache(img_mem, patch_mem, torch.device('cpu'))
        pf, pp = cache.associate(['catA', 'catA'])
        self.assertEqual(pf.shape, (2, 4, 3))
        self.assertEqual(pp[0].shape, (2, 4, 16, 4))
        pf_mix, pp_mix = cache.associate(['catA', 'catB'])
        self.assertTrue(torch.equal(pf_mix[0], img_mem['catA']))
        self.assertTrue(torch.equal(pf_mix[1], img_mem['catB']))
        self.assertEqual(pp_mix[0].shape, (2, 4, 16, 4))

    def test_predictor_tta_and_micro_batch_invariance(self):
        class FakeCLIP:
            def encode_image(self, image, features_list, DPAM_layer=20):
                b = image.shape[0]
                feat = image.mean(dim=(2, 3))
                # Encode full spatial grid into patch tensor so map tracks orientation
                patches = [image[:, 0] for _ in features_list]
                return feat, patches

        class FakeEngine:
            def predict(self, features, patches, pf, pp, paths):
                # Map equals first layer patch grid + ref mean; score is mean
                ref_bias = pf.mean(dim=(1, 2))[:, None, None]
                pmap = patches[0] + ref_bias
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

        def fake_o15(donor, features, patches, pf, pp, sub_paths):
            return features.mean(dim=1) + pf.mean(dim=(1, 2))

        with patch.object(model_mod, 'predict_o15_score_only', side_effect=fake_o15):
            pred_full = model_mod.QRefAugTTAPredictor(
                state, FakeEngine(), object(), cache, ('id', 'hflip'), ('id', 'hflip'),
                max_gallery_batch=32,
            )
            pred_micro = model_mod.QRefAugTTAPredictor(
                state, FakeEngine(), object(), cache, ('id', 'hflip'), ('id', 'hflip'),
                max_gallery_batch=4,  # forces micro_bs=1 with s_aug=4
            )
            maps_a, scores_a = pred_full.predict_batch(images, classes, paths)
            maps_b, scores_b = pred_micro.predict_batch(images, classes, paths)

        for cond in ('Q_refaug', 'Q_refaug_tta'):
            self.assertTrue(torch.allclose(maps_a[cond], maps_b[cond], atol=1e-6))
            self.assertTrue(torch.allclose(scores_a[cond], scores_b[cond], atol=1e-6))
        # Because FakeCLIP+FakeEngine is strictly equivariant to hflip, unflipped map equals view 0!
        self.assertTrue(torch.allclose(maps_a['Q_refaug'], maps_a['Q_refaug_tta'], atol=1e-6))


class TestMetricsAndRetention(unittest.TestCase):
    def test_compare_round_metrics_and_retention(self):
        categories = ('c1', 'c2')

        def make_rows(val, cond):
            rows = []
            for cat in (*categories, 'Mean'):
                row = dict(Category=cat, **{f: val for f in utils_mod.FIELDS})
                if cond is not None:
                    row['Condition'] = cond
                rows.append(row)
            return rows

        current = make_rows(82.0, 'Q_refaug') + make_rows(83.0, 'Q_refaug_tta')
        q_rows = make_rows(81.0, 'Q')
        a_hist = make_rows(80.0, None)
        a_common = make_rows(80.0, 'original_A')

        d_hist = utils_mod.compare_round_metrics(
            current, q_rows, a_hist, categories, ('Q_refaug', 'Q_refaug_tta'), 'historical',
        )
        d_comm = utils_mod.compare_round_metrics(
            current, q_rows, a_common, categories, ('Q_refaug', 'Q_refaug_tta'), 'common',
        )
        for deltas in (d_hist, d_comm):
            mean_tta_a = [
                r for r in deltas
                if r['Category'] == 'Mean' and r['Condition'] == 'Q_refaug_tta' and r['Comparator'] == 'original_A'
            ][0]
            self.assertAlmostEqual(mean_tta_a['I-AUROC'], 3.0)
            self.assertAlmostEqual(mean_tta_a['Net'], 18.0)

        with tempfile.TemporaryDirectory() as tmp:
            session = Path(tmp)
            all_deltas = []
            for ds in utils_mod.DATASETS:
                for shot in (1, 2, 4):
                    for row in d_comm:
                        all_deltas.append(dict(Dataset=ds, Shot=shot, **row))
            utils_mod._write_retention(
                all_deltas, ('Q_refaug', 'Q_refaug_tta'), utils_mod.DATASETS, (1, 2, 4), session, 'common_',
            )
            ret = read_json(session / 'common_retention_summary.json')
            self.assertTrue(all(r['Retain'] for r in ret['results']))
            self.assertEqual(len(read_csv(session / 'common_retention_by_shot.csv')), 12)

    def test_parse_args_rejects_extra_flags_on_resume(self):
        with self.assertRaises(SystemExit):
            entry.parse_args(['--resume_from', 'results/q_refaug_tta/x', '--ref_aug', 'hv180'])


if __name__ == '__main__':
    unittest.main()
