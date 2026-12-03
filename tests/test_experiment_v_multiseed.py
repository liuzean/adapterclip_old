"""CPU unit tests for Experiment V VisA training, Scheme-B multi-seed eval, and orchestrator integration."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
MODELS_TEST = ROOT / "models_test"
for _p in (str(ROOT), str(MODELS_TEST)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import eval_comparison_adaptclip as adapt_eval
import eval_comparison_experiment_v as expv_eval
import run_comparison_baselines as orch
import train_experiment_v_visa as visa_train
from dino_align_model import fuse_values, grid_to_map_and_score, knn1_cosine_distance_grid
from q_refaug_tta_model import apply_view, invert_view, resolve_query_views, resolve_ref_views


class _MockExperimentVBundle:
    """Deterministic lightweight CPU mock of ExperimentVBundle for exact feature-reuse parity."""

    def __init__(self, image_size: int = 28, grid_side: int = 4, clip_dim: int = 16, dino_dim: int = 12):
        self.device = "cpu"
        self.image_size = image_size
        self.sigma = 1.0
        self.dino_layers = (11, 15, 19, 23)
        self.config = SimpleNamespace(features_list=[6, 12, 18, 24], image_size=image_size, sigma=1)
        self.grid_side = grid_side
        self.clip_dim = clip_dim
        self.dino_dim = dino_dim
        g = torch.Generator().manual_seed(1234)
        self._clip_proj = torch.randn(3, clip_dim, generator=g)
        self._dino_proj = [torch.randn(3, dino_dim, generator=g) for _ in self.dino_layers]

    def encode_clip(self, images: torch.Tensor):
        b = images.shape[0]
        # Deterministic spatial-sensitive features [B, D] and 4*[B, 1+L, D]
        mean_rgb = images.mean(dim=(-2, -1))  # [B, 3]
        img_f = torch.tanh(mean_rgb @ self._clip_proj)
        pooled = torch.nn.functional.adaptive_avg_pool2d(images, (self.grid_side, self.grid_side))
        tokens = pooled.flatten(2).transpose(1, 2)  # [B, L, 3]
        cls_tok = mean_rgb.unsqueeze(1)
        seq = torch.cat([cls_tok, tokens], dim=1)  # [B, 1+L, 3]
        patches = [torch.tanh(seq @ (self._clip_proj * (0.8 + 0.1 * i))) for i in range(4)]
        return img_f, patches

    def encode_dino(self, images: torch.Tensor, use_fp16: bool = True):
        pooled = torch.nn.functional.adaptive_avg_pool2d(images, (self.grid_side, self.grid_side))
        tokens = pooled.flatten(2).transpose(1, 2)  # [B, L, 3]
        outs = []
        for proj in self._dino_proj:
            f = tokens @ proj
            outs.append(torch.nn.functional.normalize(f.float(), dim=-1))
        return outs

    def predict_o_score_encoded(self, features, patches, pf, pp, paths) -> torch.Tensor:
        # Distance between query feature and nearest reference feature in [0, 1]
        sim = torch.einsum("bd,bsd->bs", torch.nn.functional.normalize(features, dim=-1),
                           torch.nn.functional.normalize(pf, dim=-1))
        return (0.5 * (1.0 - sim.amax(dim=-1))).clamp(0.0, 1.0)

    def predict_p_map_encoded(self, features, patches, pf, pp, paths) -> torch.Tensor:
        # Spatial map from patch similarity to reference patches, upsampled to image_size
        q_p = torch.nn.functional.normalize(patches[-1][:, 1:, :], dim=-1)  # [B, L, D]
        r_p = torch.nn.functional.normalize(pp[-1][:, :, 1:, :].flatten(1, 2), dim=-1)  # [B, S*L, D]
        sim = torch.bmm(q_p, r_p.transpose(1, 2)).amax(dim=-1)  # [B, L]
        dist = (0.5 * (1.0 - sim)).clamp(0.0, 1.0).reshape(-1, 1, self.grid_side, self.grid_side)
        return torch.nn.functional.interpolate(
            dist, size=(self.image_size, self.image_size), mode="bilinear", align_corners=False
        )[:, 0]


class TestExperimentVMultiSeed(unittest.TestCase):
    def test_scheme_b_feature_reuse_exact_parity(self):
        """Verify Scheme-B feature reuse matches independent per-(k, seed) evaluation identically."""
        bundle = _MockExperimentVBundle(image_size=28, grid_side=4, clip_dim=16, dino_dim=12)
        ref_views = resolve_ref_views("d4")
        query_views = resolve_query_views("hflip")
        combos = [(k, s) for k in (1, 2, 4) for s in (10, 20, 30)]

        g = torch.Generator().manual_seed(42)
        pool_size = 8
        pool_imgs = {f"ref_{i}.png": torch.randn(3, 28, 28, generator=g) for i in range(pool_size)}
        query_imgs = torch.randn(5, 3, 28, 28, generator=g)
        query_paths = [f"q_{i}.png" for i in range(5)]

        # Build combo selections & unique refs
        combo_rel_paths = {}
        unique_paths = []
        seen = set()
        for k, s in combos:
            idxs = expv_eval.sample_indices_official(pool_size, k, s)
            rps = [f"ref_{i}.png" for i in idxs]
            combo_rel_paths[(k, s)] = rps
            for rp in rps:
                if rp not in seen:
                    seen.add(rp)
                    unique_paths.append(rp)

        # Build ref maps matching encode_unique_refs_dual
        ref_clip_map = {}
        ref_dino_map = {}
        for rp in unique_paths:
            base = pool_imgs[rp].unsqueeze(0)
            c_imgs, c_patches, d_layers = [], [[] for _ in range(4)], [[] for _ in range(4)]
            for v in ref_views:
                aug = apply_view(base, v)
                cf, cp = bundle.encode_clip(aug)
                c_imgs.append(cf[0])
                for l_i in range(4):
                    c_patches[l_i].append(cp[l_i][0])
                df = bundle.encode_dino(aug)
                for l_i in range(4):
                    d_layers[l_i].append(df[l_i][0].to(dtype=torch.float16))
            ref_clip_map[rp] = (torch.stack(c_imgs, dim=0), [torch.stack(c_patches[l_i], dim=0) for l_i in range(4)])
            ref_dino_map[rp] = [torch.stack(d_layers[l_i], dim=0) for l_i in range(4)]

        clip_mems, dino_mems = expv_eval.assemble_combo_memories(
            combo_rel_paths, ref_clip_map, ref_dino_map, len(ref_views), 4, 4
        )

        reused = expv_eval.predict_chunk_with_feature_reuse(
            bundle,
            query_imgs,
            query_paths,
            combos,
            clip_mems,
            dino_mems,
            query_views,
            encode_batch_size=2,
            max_gallery_batch=16,
            fusion_mode="linear",
            w_image=0.20,
            w_pixel=0.20,
        )

        # Independent brute-force pass per combo (zero feature reuse)
        for combo in combos:
            rps = combo_rel_paths[combo]
            # Build independent ref memory in view-major order
            c_img_list, c_patch_lists, d_lists = [], [[] for _ in range(4)], [[] for _ in range(4)]
            ref_batch = torch.stack([pool_imgs[rp] for rp in rps], dim=0)
            for v in ref_views:
                aug = apply_view(ref_batch, v)
                cf, cp = bundle.encode_clip(aug)
                c_img_list.append(cf)
                for l_i in range(4):
                    c_patch_lists[l_i].append(cp[l_i])
                df = bundle.encode_dino(aug)
                for l_i in range(4):
                    d_lists[l_i].append(df[l_i].to(dtype=torch.float16))
            ind_img_mem = torch.cat(c_img_list, dim=0)
            ind_patch_mems = [torch.cat(c_patch_lists[l_i], dim=0) for l_i in range(4)]
            ind_dino_mems = [torch.cat(d_lists[l_i], dim=0).reshape(-1, bundle.dino_dim).float() for l_i in range(4)]

            t_maps, t_scores, d_grids = [], [], []
            b = query_imgs.shape[0]
            pf = ind_img_mem.unsqueeze(0).expand(b, *ind_img_mem.shape).contiguous()
            pp = [p.unsqueeze(0).expand(b, *p.shape).contiguous() for p in ind_patch_mems]
            for v in query_views:
                qv = apply_view(query_imgs, v)
                qf, qp = bundle.encode_clip(qv)
                t_scores.append(bundle.predict_o_score_encoded(qf, qp, pf, pp, query_paths))
                t_maps.append(invert_view(bundle.predict_p_map_encoded(qf, qp, pf, pp, query_paths), v))
                qd = bundle.encode_dino(qv)
                grids = [knn1_cosine_distance_grid(qd[l_i], ind_dino_mems[l_i]) for l_i in range(4)]
                d_grids.append(invert_view(torch.stack(grids, dim=0).mean(dim=0), v))

            ind_t_map = torch.stack(t_maps, dim=0).mean(dim=0)
            ind_t_score = torch.stack(t_scores, dim=0).mean(dim=0)
            ind_d_map, ind_d_score = grid_to_map_and_score(
                torch.stack(d_grids, dim=0).mean(dim=0), image_size=bundle.image_size, sigma=bundle.sigma
            )
            exp_map = fuse_values(ind_t_map, ind_d_map, 0.20, mode="linear")
            exp_score = fuse_values(ind_t_score, ind_d_score, 0.20, mode="linear")

            act_map, act_score = reused[combo]
            self.assertTrue(
                torch.allclose(act_map, exp_map, atol=1e-6, rtol=1e-6),
                f"Map parity mismatch for combo={combo}: max_diff={(act_map - exp_map).abs().max().item()}",
            )
            self.assertTrue(
                torch.allclose(act_score, exp_score, atol=1e-6, rtol=1e-6),
                f"Score parity mismatch for combo={combo}: max_diff={(act_score - exp_score).abs().max().item()}",
            )

    def test_official_sampling_parity_with_adaptclip(self):
        for pool_len in (20, 60, 450):
            for k in (1, 2, 4):
                for s in (10, 20, 30):
                    self.assertEqual(
                        expv_eval.sample_indices_official(pool_len, k, s),
                        adapt_eval.sample_indices_official(pool_len, k, s),
                    )

    def test_visa_stage_paths_and_completion_sentinel(self):
        self.assertEqual(
            visa_train.stage_output_dir("H", 10),
            ROOT / "results" / "train_rma_scratch_new" / "visa_seed10",
        )
        self.assertEqual(
            visa_train.stage_output_dir("O", 10),
            ROOT / "results" / "train_pqa_cra_fresh" / "visa_seed10",
        )
        self.assertEqual(
            visa_train.stage_output_dir("P", 10),
            ROOT / "results" / "train_five_adapters_scratch" / "visa_seed10",
        )
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            # Partial crashed run: best.pth exists but train_complete.flag does NOT
            (out / "best.pth").write_bytes(b"partial")
            (out / "run_status.json").write_text(json.dumps({"complete": False}), encoding="utf-8")
            self.assertFalse(visa_train.stage_is_complete(out))
            # Completed run: run_status complete=True + train_complete.flag written
            (out / "run_status.json").write_text(json.dumps({"complete": True}), encoding="utf-8")
            visa_train.write_complete_flag(out, "H", best_epoch=14, best_score=88.5)
            self.assertTrue(visa_train.stage_is_complete(out))

    def test_orchestrator_experiment_v_plan_order_and_paths(self):
        self.assertIn("ExperimentV", orch.ALL_ALGORITHMS)
        plan = orch.build_algorithm_plan(
            "ExperimentV",
            orch.ALL_DATASETS,
            [1, 2, 4],
            [10, 20, 30],
            train_seed=10,
            inctrl_epochs=10,
            inctrl_steps=100,
        )
        # 3 VisA train steps (H, O, P) + 8 test steps (mvtec first, then 7 others)
        self.assertEqual(len(plan), 11)
        self.assertEqual([s["stage"] for s in plan[:3]], ["train", "train", "train"])
        self.assertEqual([s["shots_label"] for s in plan[:3]], ["stage_H", "stage_O", "stage_P"])
        self.assertEqual([s["dataset"] for s in plan[3:]], orch.ALL_DATASETS)
        self.assertEqual(plan[3]["dataset"], "mvtec")
        self.assertEqual(len(plan[3].get("required_runtime_ckpts", [])), 3)
        # Verify mvtec uses visa weights and other 7 datasets use existing mvtec weights
        mvtec_cmd = " ".join(plan[3]["cmd"])
        self.assertIn("visa_seed10", mvtec_cmd)
        for step in plan[4:]:
            cmd_str = " ".join(step["cmd"])
            self.assertIn("mvtec_seed10", cmd_str)
            for req in step["required_files"]:
                self.assertTrue(Path(req).is_file(), f"Missing required file for {step['dataset']}: {req}")
            for art in step["output_artifacts"]:
                self.assertIn(
                    str(orch.RESULTS_ROOT / "ExperimentV" / step["dataset"]),
                    str(art),
                )

    def test_evaluator_isolation_zero_contamination(self):
        """Verify AdaptCLIP & ExperimentV Evaluators do not leak state between I/P or repeated calls."""
        cls_names = np.array(["c0", "c0", "c0", "c0"])
        gt_anoms = torch.tensor([0, 0, 1, 1], dtype=torch.int32)
        gt_masks = torch.zeros((4, 8, 8), dtype=torch.int32)
        gt_masks[2:, 2:6, 2:6] = 1

        # Case 1: Perfect image scores (I-AUROC=1.0) + inverted pixel maps (P-AUROC=0.0)
        res_1 = {
            "cls_names": cls_names,
            "gt_anomalys": gt_anoms,
            "pr_anomalys": torch.tensor([0.1, 0.2, 0.8, 0.9], dtype=torch.float32),
            "gt_masks": gt_masks,
            "pr_masks": (1.0 - gt_masks.float()),
        }
        # Case 2: Inverted image scores (I-AUROC=0.0) + perfect pixel maps (P-AUROC=1.0)
        res_2 = {
            "cls_names": cls_names,
            "gt_anomalys": gt_anoms,
            "pr_anomalys": torch.tensor([0.9, 0.8, 0.2, 0.1], dtype=torch.float32),
            "gt_masks": gt_masks,
            "pr_masks": gt_masks.float(),
        }

        for fn in (adapt_eval.evaluate_six_metrics_isolated, expv_eval.evaluate_six_metrics_isolated):
            out1 = fn(res_1, "c0", "cpu")
            out2 = fn(res_2, "c0", "cpu")
            out3 = fn(res_1, "c0", "cpu")
            self.assertAlmostEqual(out1["I-AUROC"], 1.0, places=5)
            self.assertAlmostEqual(out1["P-AUROC"], 0.0, places=5)
            self.assertAlmostEqual(out2["I-AUROC"], 0.0, places=5)
            self.assertAlmostEqual(out2["P-AUROC"], 1.0, places=5)
            self.assertAlmostEqual(out3["I-AUROC"], 1.0, places=5)
            self.assertAlmostEqual(out3["P-AUROC"], 0.0, places=5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
