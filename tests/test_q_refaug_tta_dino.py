"""CPU unit tests for Experiment V (DINOv2 DINO-ALIGN + Experiment T fusion)."""
from pathlib import Path
import sys
import tempfile
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'models_test'))

import dino_align_model as dino_mod
import q_refaug_tta_dino as entry
import q_refaug_tta_dino_utils as utils_mod
from adaptcliplib.constants import OPENAI_DATASET_MEAN, OPENAI_DATASET_STD
from fusion_ablation_utils import read_csv, read_json


class TestDinoAlignModel(unittest.TestCase):
    def test_clip_to_imagenet_exact_affine_conversion(self):
        raw_01 = torch.rand(2, 3, 8, 8)
        c_mean = torch.tensor(OPENAI_DATASET_MEAN).view(1, 3, 1, 1)
        c_std = torch.tensor(OPENAI_DATASET_STD).view(1, 3, 1, 1)
        d_mean = torch.tensor(dino_mod.IMAGENET_MEAN).view(1, 3, 1, 1)
        d_std = torch.tensor(dino_mod.IMAGENET_STD).view(1, 3, 1, 1)

        clip_norm = (raw_01 - c_mean) / c_std
        expected_dino = (raw_01 - d_mean) / d_std
        actual_dino = dino_mod.clip_to_imagenet(clip_norm)
        self.assertTrue(torch.allclose(actual_dino, expected_dino, atol=1e-6))

    def test_knn1_chunk_invariance_and_exact_zero_on_self_match(self):
        torch.manual_seed(0)
        q = torch.nn.functional.normalize(torch.randn(2, 16, 32), dim=-1)
        gallery = q[0].clone()  # exact match for batch item 0
        grid_full = dino_mod.knn1_cosine_distance_grid(q, gallery, chunk_size=64)
        grid_chunk = dino_mod.knn1_cosine_distance_grid(q, gallery, chunk_size=5)
        self.assertEqual(grid_full.shape, (2, 4, 4))
        self.assertTrue(torch.allclose(grid_full, grid_chunk, atol=1e-6))
        self.assertLess(float(grid_full[0].max()), 1e-5)
        self.assertGreater(float(grid_full[1].mean()), 0.1)

    def test_fusion_modes_bounds_and_endpoints(self):
        t = torch.tensor([0.2, 0.8])
        d = torch.tensor([0.6, 0.4])
        for mode in dino_mod.FUSION_MODES:
            self.assertTrue(torch.equal(dino_mod.fuse_values(t, d, 0.0, mode=mode), t))
            self.assertTrue(torch.equal(dino_mod.fuse_values(t, d, 1.0, mode=mode), d))
            mid = dino_mod.fuse_values(t, d, 0.5, mode=mode)
            self.assertTrue(torch.isfinite(mid).all())
            self.assertTrue(((mid >= 0.0) & (mid <= 1.0)).all())

    def test_dino_predictor_end_to_end_cpu(self):
        class FakeDino:
            def forward_intermediates(self, x, indices, return_prefix_tokens=False,
                                      output_fmt='NLC', norm=True, intermediates_only=True):
                b = x.shape[0]
                # 4x4 grid = 16 patches, dim=8
                grid = torch.nn.functional.adaptive_avg_pool2d(x, (4, 4))
                tok = grid.flatten(2).transpose(1, 2)  # [B, 16, 3]
                tok = torch.cat([tok, tok, tok[:, :, :2]], dim=-1)  # [B, 16, 8]
                return [tok + 0.01 * i for i in indices]

        batch = {'img': torch.randn(2, 3, 16, 16), 'cls_name': ['c1', 'c2'], 'view_id': ['0', '0']}
        layers = (5, 11, 17, 23)
        mem = dino_mod.build_dino_augmented_memory(
            FakeDino(), [batch], torch.device('cpu'), ['c1', 'c2'], ['0'],
            layers, dino_mod.resolve_ref_views('hv180'), use_fp16=False,
        )
        self.assertEqual(mem['c1'][0].shape, (4 * 16, 8))
        cache = dino_mod.DinoCategoryMemoryCache(mem, torch.device('cpu'))
        pred = dino_mod.DinoAlignPredictor(
            FakeDino(), cache, layers, dino_mod.resolve_query_views('hflip'),
            image_size=16, sigma=1.0, top_ratio=0.1, chunk_size=7, use_fp16=False,
        )
        dmap, dscore = pred.predict_batch(batch['img'], ['c1', 'c2'])
        self.assertEqual(dmap.shape, (2, 16, 16))
        self.assertEqual(dscore.shape, (2,))
        self.assertTrue(torch.isfinite(dmap).all() and torch.isfinite(dscore).all())


class TestExperimentVUtils(unittest.TestCase):
    def test_compare_metrics_and_retention(self):
        categories = ('c1', 'c2')

        def make_rows(val, cond):
            rows = []
            for cat in (*categories, 'Mean'):
                row = dict(Category=cat, **{f: val for f in utils_mod.FIELDS})
                if cond is not None:
                    row['Condition'] = cond
                rows.append(row)
            return rows

        current = make_rows(81.0, 'DINO_only') + make_rows(86.0, 'T_dino')
        t_rows = make_rows(84.0, 'Q_refaug_tta')
        a_rows = make_rows(80.0, 'original_A')
        q_rows = make_rows(82.0, 'Q')
        u_rows = make_rows(83.0, 'P14_refaug_tta')

        deltas = utils_mod.compare_round_metrics(current, t_rows, a_rows, q_rows, u_rows, categories, 'common')
        row_t = [r for r in deltas if r['Category'] == 'Mean' and r['Condition'] == 'T_dino' and r['Comparator'] == 'T'][0]
        self.assertAlmostEqual(row_t['I-AUROC'], 2.0)
        self.assertAlmostEqual(row_t['Net'], 12.0)

        with tempfile.TemporaryDirectory() as tmp:
            session = Path(tmp)
            all_deltas = [
                dict(Dataset=ds, Shot=shot, **r)
                for ds in utils_mod.DATASETS for shot in (1, 2, 4) for r in deltas
            ]
            utils_mod._write_retention(all_deltas, utils_mod.DATASETS, (1, 2, 4), session, 'common_')
            ret = read_json(session / 'common_retention_summary.json')
            by_pair = {(r['Condition'], r['Comparator']): r['Retain'] for r in ret['results']}
            self.assertTrue(all(by_pair['T_dino', comp] for comp in utils_mod.COMPARATORS))
            self.assertFalse(by_pair['DINO_only', 'T'])
            self.assertEqual(len(read_csv(session / 'common_retention_by_shot.csv')), 24)

    def test_resume_rejects_extra_args(self):
        with self.assertRaises(SystemExit):
            entry.parse_args(['--resume_from', 'results/q_refaug_tta_dino/x', '--w_image', '0.5'])


if __name__ == '__main__':
    unittest.main()
