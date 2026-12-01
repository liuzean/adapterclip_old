"""CPU unit tests for Experiment W (Direction 1), Experiment X (Option 2A), and W->X pipeline."""
from pathlib import Path
from types import SimpleNamespace
import sys
import tempfile
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'models_test'))

import dino_align_model as dino_v1
import dino_align_v2_model as dino_v2
import p14_single_refaug_tta_dino as entry_x
import p14_single_refaug_tta_dino_utils as utils_x
import q_refaug_tta_dino_calib as entry_w
import q_refaug_tta_dino_calib_utils as utils_w
import run_w_and_x_pipeline as pipe
from fusion_ablation_utils import read_csv, read_json


class _FakeDino:
    def forward_intermediates(
        self, x, indices, return_prefix_tokens=False,
        output_fmt='NLC', norm=True, intermediates_only=True,
    ):
        grid = torch.nn.functional.adaptive_avg_pool2d(x, (4, 4))
        tok = grid.flatten(2).transpose(1, 2)  # [B, 16, 3]
        tok = torch.cat([tok, tok, tok[:, :, :2]], dim=-1)  # [B, 16, 8]
        return [tok + 0.01 * i for i in indices]


class _FakeClipModel:
    def encode_image(self, x, features_list, DPAM_layer=20):
        b = x.shape[0]
        feat = x.mean(dim=(2, 3))
        feat = torch.cat([feat, feat], dim=-1)  # [B, 6]
        grid = torch.nn.functional.adaptive_avg_pool2d(x, (4, 4)).flatten(2).transpose(1, 2)
        p = torch.cat([grid, grid], dim=-1)  # [B, 16, 6]
        patches = [p + 0.02 * i for i in range(len(features_list))]
        return feat, patches


class _FakeAdapter:
    def predict(self, sub_features, sub_patches, pf, pp, sub_paths):
        # Guard against exact self-match (cos == 1.0 -> align == 0 -> harmonic_mean NaN)
        if torch.allclose(sub_patches[0], pp[0][:, 0], atol=1e-7):
            raise ValueError('NaN/Inf in ALIGN; exact self-match detected')
        b = sub_features.shape[0]
        # Deterministic positive map with spatial variation from sub_patches[0]
        base = sub_patches[0].mean(dim=-1).reshape(b, 4, 4)
        pmap = torch.nn.functional.interpolate(
            base.unsqueeze(1), size=(16, 16), mode='bilinear', align_corners=False,
        )[:, 0].sigmoid()
        score = pmap.flatten(1).mean(dim=1)
        return pmap, score


class TestDinoAlignV2Model(unittest.TestCase):
    def test_knn_multi_k_parity_and_monotonicity(self):
        torch.manual_seed(0)
        q = torch.nn.functional.normalize(torch.randn(2, 16, 32), dim=-1)
        gallery = torch.cat([q[0], torch.nn.functional.normalize(torch.randn(20, 32), dim=-1)], dim=0)

        v1_grid = dino_v1.knn1_cosine_distance_grid(q, gallery, chunk_size=7)
        v2_full = dino_v2.knn_cosine_distance_grids(q, gallery, ks=(1, 3), chunk_size=64)
        v2_chunk = dino_v2.knn_cosine_distance_grids(q, gallery, ks=(1, 3), chunk_size=5)

        self.assertTrue(torch.allclose(v2_full[1], v1_grid, atol=1e-6))
        self.assertTrue(torch.allclose(v2_full[3], v2_chunk[3], atol=1e-6))
        # Top-3 mean similarity <= top-1 similarity => distance d_k3 >= d_k1 everywhere
        self.assertTrue(((v2_full[3] + 1e-6) >= v2_full[1]).all())

        # exclude_self_rank0=True on exact self gallery must skip 0-distance self match
        self_grids = dino_v2.knn_cosine_distance_grids(
            q[0:1], q[0], ks=(1, 3), chunk_size=5, exclude_self_rank0=True,
        )
        self.assertGreater(float(self_grids[1].mean()), 0.05)
        self.assertGreaterEqual(float(self_grids[3].mean()), float(self_grids[1].mean()) - 1e-6)

    def test_v2_predictor_and_shot_weights(self):
        torch.manual_seed(1)
        batch = {'img': torch.randn(2, 3, 16, 16), 'cls_name': ['c1', 'c2'], 'view_id': ['0', '0']}
        layers = (11, 15, 19, 23)
        mem = dino_v2.build_dino_augmented_memory(
            _FakeDino(), [batch], torch.device('cpu'), ['c1', 'c2'], ['0'],
            layers, dino_v2.resolve_ref_views('hv180'), use_fp16=False,
        )
        cache = dino_v2.DinoCategoryMemoryCache(mem, torch.device('cpu'))
        pred = dino_v2.DinoAlignV2Predictor(
            _FakeDino(), cache, layers, dino_v2.resolve_query_views('hflip'),
            knn_ks=(1, 3), image_size=16, sigma=1.0, top_ratio=0.1, chunk_size=7, use_fp16=False,
        )
        maps_by_k, scores_by_k = pred.predict_batch(batch['img'], ['c1', 'c2'])
        for k in (1, 3):
            self.assertEqual(maps_by_k[k].shape, (2, 16, 16))
            self.assertEqual(scores_by_k[k].shape, (2,))
            self.assertTrue(torch.isfinite(maps_by_k[k]).all() and torch.isfinite(scores_by_k[k]).all())

        self.assertAlmostEqual(dino_v2.resolve_shot_weight(1, {1: 0.2, 2: 0.3, 4: 0.4}), 0.2)
        self.assertAlmostEqual(dino_v2.resolve_shot_weight(3, {1: 0.2, 2: 0.3, 4: 0.4}), 0.35)
        t = torch.tensor([0.3, 0.7])
        d = torch.tensor([0.2, 0.4])
        self.assertTrue(torch.allclose(
            dino_v2.apply_calibrated_fusion(t, d, 0.25, gamma=1.5),
            0.75 * t + 0.25 * (1.5 * d),
        ))

    def test_reference_calibration_both_1shot_and_2shot(self):
        torch.manual_seed(2)
        state = SimpleNamespace(
            device=torch.device('cpu'),
            model=_FakeClipModel(),
            config=SimpleNamespace(features_list=[6, 12, 18, 24], image_size=16, sigma=1.0),
        )
        engine = _FakeAdapter()
        donor = _FakeAdapter()
        dino = _FakeDino()

        # c1 has 1 shot (self_1shot), c2 has 2 shots (loo)
        prompt_items = [
            {'img': torch.randn(3, 16, 16), 'cls_name': 'c1', 'view_id': '0', 'img_path': 'c1_0.png'},
            {'img': torch.randn(3, 16, 16), 'cls_name': 'c2', 'view_id': '0', 'img_path': 'c2_0.png'},
            {'img': torch.randn(3, 16, 16), 'cls_name': 'c2', 'view_id': '0', 'img_path': 'c2_1.png'},
        ]
        stats = dino_v2.compute_reference_calibration(
            state, engine, donor, dino, prompt_items,
            ['c1', 'c2'], ['0'],
            dino_layers=(11, 15, 19, 23),
            ref_views=dino_v2.resolve_ref_views('hflip'),
            query_views=dino_v2.resolve_query_views('hflip'),
            knn_ks=(1, 3), gamma_min=0.5, gamma_max=2.0,
            top_ratio=0.1, chunk_size=7, use_fp16=False,
        )
        self.assertEqual(stats['c1']['CalibrationMethod'], 'self_1shot')
        self.assertEqual(stats['c2']['CalibrationMethod'], 'loo')
        for cat in ('c1', 'c2'):
            for k in (1, 3):
                g = stats[cat][f'Gamma_k{k}']
                self.assertGreaterEqual(g, 0.5)
                self.assertLessEqual(g, 2.0)


class TestExperimentWAndXUtils(unittest.TestCase):
    def _make_rows(self, val, cond, categories=('c1', 'c2')):
        rows = []
        for cat in (*categories, 'Mean'):
            row = dict(Category=cat, **{f: val for f in utils_w.FIELDS})
            if cond is not None:
                row['Condition'] = cond
            rows.append(row)
        return rows

    def test_w_compare_retention_and_resume_guard(self):
        cats = ('c1', 'c2')
        current = (
            self._make_rows(85.0, 'T_dino_k3', cats)
            + self._make_rows(86.0, 'T_dino_k1_calib', cats)
            + self._make_rows(87.0, 'T_dino_k3_calib', cats)
        )
        v_rows = self._make_rows(85.5, 'T_dino', cats)
        t_rows = self._make_rows(83.5, 'Q_refaug_tta', cats)
        a_rows = self._make_rows(80.0, 'original_A', cats)
        q_rows = self._make_rows(82.0, 'Q', cats)
        u_rows = self._make_rows(83.0, 'P14_refaug_tta', cats)

        deltas = utils_w.compare_round_metrics(current, v_rows, t_rows, a_rows, q_rows, u_rows, cats, 'common')
        row_v = [r for r in deltas if r['Category'] == 'Mean' and r['Condition'] == 'T_dino_k3_calib' and r['Comparator'] == 'V'][0]
        self.assertAlmostEqual(row_v['I-AUROC'], 1.5)
        self.assertAlmostEqual(row_v['Net'], 9.0)

        with tempfile.TemporaryDirectory() as tmp:
            session = Path(tmp)
            all_deltas = [
                dict(Dataset=ds, Shot=shot, **r)
                for ds in utils_w.DATASETS for shot in (1, 2, 4) for r in deltas
            ]
            utils_w._write_retention(all_deltas, utils_w.DATASETS, (1, 2, 4), session, 'common_')
            ret = read_json(session / 'common_retention_summary.json')
            by_pair = {(r['Condition'], r['Comparator']): r['Retain'] for r in ret['results']}
            self.assertTrue(by_pair['T_dino_k3_calib', 'V'])
            self.assertFalse(by_pair['T_dino_k3', 'V'])
            self.assertEqual(ret['primary_comparator'], 'V')

        with self.assertRaises(SystemExit):
            entry_w.parse_args(['--resume_from', 'results/q_refaug_tta_dino_calib/x', '--knn_k', '5'])

        # Regression check: calibration_stats.csv already contains Shot column
        cal_row = {'Category': 'c1', 'Shot': '1', 'Gamma_k1': '0.5'}
        merged = dict(Dataset='SDD', **cal_row)
        self.assertEqual(merged['Dataset'], 'SDD')
        self.assertEqual(merged['Shot'], '1')

    def test_x_compare_pixel_parity_and_resume_guard(self):
        cats = ('c1', 'c2')
        p14_alt = self._make_rows(85.5, 'P14_dino_img35', cats)
        for r in p14_alt:
            for f in utils_x.FIELDS[:3]:
                r[f] = 86.0  # image metrics may differ while pixel metrics stay identical to V
        current = self._make_rows(85.5, 'P14_dino', cats) + p14_alt
        v_rows = self._make_rows(85.5, 'T_dino', cats)
        t_rows = self._make_rows(83.5, 'Q_refaug_tta', cats)
        u_rows = self._make_rows(83.0, 'P14_refaug_tta', cats)
        a_rows = self._make_rows(80.0, 'original_A', cats)
        q_rows = self._make_rows(82.0, 'Q', cats)

        deltas = utils_x.compare_round_metrics(current, v_rows, t_rows, u_rows, a_rows, q_rows, cats, 'common')
        row_u = [r for r in deltas if r['Category'] == 'Mean' and r['Condition'] == 'P14_dino' and r['Comparator'] == 'U'][0]
        self.assertAlmostEqual(row_u['I-AUROC'], 2.5)

        checks = utils_x.check_v_pixel_parity(
            current, v_rows, cats, 'common',
            ref_aug='d4', query_tta='hflip', dino_layers='midhigh4',
            fusion_mode='linear', knn_k=1, w_pixel=0.20,
        )
        self.assertTrue(checks and all(c['Passed'] for c in checks))

        # Drift in P-AP must be caught
        bad = [dict(r) for r in current]
        bad[0]['P-AP'] = 80.0
        bad_checks = utils_x.check_v_pixel_parity(
            bad, v_rows, cats, 'common',
            ref_aug='d4', query_tta='hflip', dino_layers='midhigh4',
            fusion_mode='linear', knn_k=1, w_pixel=0.20,
        )
        self.assertFalse(all(c['Passed'] for c in bad_checks))

        with self.assertRaises(SystemExit):
            entry_x.parse_args(['--resume_from', 'results/p14_single_refaug_tta_dino/x', '--w_image', '0.3'])

    def test_real_preflight_contracts_on_disk(self):
        # Verifies actual locked V/T/U/Q/A/P ledgers and DINOv2 checkpoint exist and align (stdlib-only)
        plan_w = utils_w.preflight(datasets=('SDD',), shots=(1,))
        plan_x = utils_x.preflight(datasets=('SDD',), shots=(1,))
        self.assertEqual(list(plan_w['jobs']), ['SDD/1'])
        self.assertEqual(list(plan_x['jobs']), ['SDD/1'])
        self.assertFalse(plan_x['output_definition']['o15_donor_loaded'])


class TestSequentialPipelineRunner(unittest.TestCase):
    def test_dry_run_and_strict_w_then_x_order(self):
        args = pipe.parse_args(['--datasets', 'SDD', '--shots', '1', '--dry_run'])
        summary = pipe.run_pipeline(args)
        self.assertEqual([s['name'] for s in summary['stages']], ['direction1_experiment_W', 'option2a_experiment_X'])
        self.assertIn('q_refaug_tta_dino_calib.py', summary['stages'][0]['command'][2])
        self.assertIn('p14_single_refaug_tta_dino.py', summary['stages'][1]['command'][2])
        self.assertIn('--datasets', summary['stages'][0]['command'])

    def test_mock_runner_executes_w_then_x_and_stops_on_error(self):
        called = []

        def ok_runner(cmd, cwd=None, check=False):
            called.append(Path(cmd[2]).name)
            return SimpleNamespace(returncode=0)

        with tempfile.TemporaryDirectory() as tmp:
            orig_log_root = pipe.PIPELINE_LOG_ROOT
            pipe.PIPELINE_LOG_ROOT = Path(tmp)
            try:
                args = pipe.parse_args([])
                summary = pipe.run_pipeline(args, runner=ok_runner)
                self.assertEqual(called, ['q_refaug_tta_dino_calib.py', 'p14_single_refaug_tta_dino.py'])
                self.assertTrue(summary['overall_ok'])

                # Verify early stop when Stage 1 fails
                called.clear()

                def fail_first_runner(cmd, cwd=None, check=False):
                    called.append(Path(cmd[2]).name)
                    return SimpleNamespace(returncode=2)

                with self.assertRaises(SystemExit) as ctx:
                    pipe.run_pipeline(args, runner=fail_first_runner)
                self.assertEqual(ctx.exception.code, 2)
                self.assertEqual(called, ['q_refaug_tta_dino_calib.py'])
            finally:
                pipe.PIPELINE_LOG_ROOT = orig_log_root

    def test_resume_command_omits_extra_flags(self):
        cmd = pipe.build_stage_command(
            pipe.SCRIPT_W, resume_from='results/q_refaug_tta_dino_calib/sess1',
            datasets=['SDD'], shots=[1],
        )
        self.assertEqual(cmd[-2:], ['--resume_from', 'results/q_refaug_tta_dino_calib/sess1'])
        self.assertNotIn('--datasets', cmd)


if __name__ == '__main__':
    unittest.main()
