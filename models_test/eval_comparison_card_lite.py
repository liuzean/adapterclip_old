r"""Scheme-B 7-dataset x 3-seed (10/20/30) evaluation script for CARD-Lite.

Evaluates CARD-Lite (single-weight P14 five_scratch ONLY — NO O15 loaded! —
with D4 RefAug + HFlip Query TTA + frozen DINOv2 ViT-L/14 reg4 midhigh4 linear
fusion w_image=0.35, w_pixel=0.20) across all 7 target datasets:
  mvtec, Visa, BTAD, MPDD, SDD, DTD, part_glass
under 1 / 2 / 4-shot x seeds 10 / 20 / 30 (mean ± std, ddof=1).

Cross-dataset source weight rule (strictly matching CARD & AdaptCLIP):
  - mvtec       -> P14 trained on VisA  (results/train_five_adapters_scratch/visa_seed10/best.pth)
  - other 6 ds  -> P14 trained on MVTec (results/train_five_adapters_scratch/mvtec_seed10/best.pth)

Mathematical efficiency (100% exact Scheme-B feature reuse):
  Encodes each category's query images ONCE per TTA view ('id', 'hflip') across
  CLIP + DINOv2, then evaluates all 9 (k_shot, seed) combos reusing those encodings
  in a single isolated subprocess per dataset.

Outputs saved to:
  E:\projects\FSAD\AdaptCLIP_old\Reference\comparison-algorithm_results\CARD-Lite\
    - <dataset>/<k>shot/{metrics.json, metrics_seed10/20/30.json, log.txt}
    - card_lite_7ds_summary.csv / .md (with side-by-side delta vs CARD)

Usage:
  python models_test/eval_comparison_card_lite.py
  python models_test/eval_comparison_card_lite.py --datasets BTAD part_glass --shots 1 2 4 --seeds 10 20 30
"""
from __future__ import annotations

import argparse
import csv
import datetime
import gc
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

WORKSPACE_ROOT = Path(r"E:\projects\FSAD\AdaptCLIP_old")
DATASETS_ROOT = Path(r"E:\projects\datasets")
RESULTS_ROOT = WORKSPACE_ROOT / "Reference" / "comparison-algorithm_results"
OUT_ROOT = RESULTS_ROOT / "CARD-Lite"

ADAPTCLIP_PYTHON = Path(r"E:\env\miniconda\Hold_temporarily\envs\Adaptclip\python.exe")

SEVEN_DATASETS = ["mvtec", "Visa", "BTAD", "MPDD", "SDD", "DTD", "part_glass"]
METRICS_ORDER = ["I-AUROC", "I-AP", "I-F1max", "P-AUROC", "P-AP", "P-F1max"]

WEIGHTS = {
    "pretrained_backbone": Path(r"E:\projects\FSAD\AdaptCLIP\checkpoint\train_base\ViT-L-14-336px.pt"),
    "dino_checkpoint": Path(r"E:\projects\FSAD\AdaptCLIP_old\checkpoint\DINOV2\dinov2_vitl14_reg4_pretrain.pth"),
    "train_on_mvtec": {
        "H_spec_fallback": Path(r"E:\projects\FSAD\AdaptCLIP_old\results\train_rma_scratch_new\mvtec_seed10\best.pth"),
        "P": Path(r"E:\projects\FSAD\AdaptCLIP_old\results\train_five_adapters_scratch\mvtec_seed10\best.pth"),
    },
    "train_on_visa": {
        "H_spec_fallback": Path(r"E:\projects\FSAD\AdaptCLIP_old\results\train_rma_scratch_new\visa_seed10\best.pth"),
        "P": Path(r"E:\projects\FSAD\AdaptCLIP_old\results\train_five_adapters_scratch\visa_seed10\best.pth"),
    },
}


def build_conda_env(python_exe: Path) -> dict[str, str]:
    env = os.environ.copy()
    env_root = python_exe.parent
    prepend = [
        str(env_root),
        str(env_root / "Scripts"),
        str(env_root / "Library" / "bin"),
        str(env_root / "Library" / "usr" / "bin"),
    ]
    env["PATH"] = os.pathsep.join(prepend + [env.get("PATH", "")])
    env["CONDA_PREFIX"] = str(env_root)
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    return env


def metrics_complete(ds_dir: Path, shots: list[int], seeds: list[int]) -> bool:
    for k in shots:
        mp = ds_dir / f"{k}shot" / "metrics.json"
        if not mp.is_file():
            return False
        try:
            data = json.loads(mp.read_text(encoding="utf-8"))
            if not set(int(s) for s in seeds).issubset(set(int(s) for s in data.get("seeds", []))):
                return False
        except Exception:
            return False
    return True


class CARDLiteBundle:
    """Single-weight P14 (NO O15 loaded!) + frozen DINOv2 ViT-L/14-reg4 predictor."""

    def __init__(
        self,
        *,
        p_checkpoint: Path,
        h_spec_fallback: Path,
        pretrained_model: Path,
        dino_checkpoint: Path,
        dino_layers: tuple[int, ...],
        image_size: int = 518,
        sigma: int = 4,
        features_list=(6, 12, 18, 24),
        dpam_layer: int = 20,
        device: str = "cuda",
    ):
        import torch
        import adaptcliplib
        from adaptcliplib import PQAdapter, TextualAdapter, VisualAdapter
        from cra_model import ContextResidualAggregation, PQAResidualHook
        from dino_align_model import load_frozen_dinov2
        from rma_model import ReferenceMatchingAdapter

        self.device = device
        self.dpam_layer = int(dpam_layer)
        self.dino_layers = tuple(dino_layers)
        self.image_size = int(image_size)
        self.sigma = float(sigma)
        self.config = SimpleNamespace(
            features_list=list(features_list),
            image_size=int(image_size),
            n_ctx=12,
            vl_reduction=4,
            pq_mid_dim=128,
            pq_context=True,
            sigma=int(sigma),
        )

        self.clip_model, _ = adaptcliplib.load(str(pretrained_model), device=device)
        self.clip_model.visual.DAPM_replace(DPAM_layer=self.dpam_layer)
        self.clip_model.to(device).eval().requires_grad_(False)

        p_payload = torch.load(p_checkpoint, map_location="cpu", weights_only=True)
        self.p_epoch = p_payload.get("epoch")
        p_cand = p_payload["candidate"]
        p_spec = p_payload.get("model_spec")
        if p_spec is None:
            h_meta = torch.load(h_spec_fallback, map_location="cpu", weights_only=True)
            p_spec = h_meta["model_spec"]
            del h_meta

        def _make_proxy():
            model_ref = self.clip_model

            def token_embedding(tokens):
                with torch.no_grad():
                    return model_ref.token_embedding(tokens.to(model_ref.token_embedding.weight.device)).detach().cpu()

            return SimpleNamespace(
                transformer=model_ref.transformer,
                ln_final=model_ref.ln_final,
                token_embedding=token_embedding,
            )

        self.p_textual = TextualAdapter(_make_proxy(), self.config.image_size, self.config.n_ctx)
        self.p_visual = VisualAdapter(self.config.image_size, 14, input_dim=768, reduction=self.config.vl_reduction)
        self.p_pq = PQAdapter(
            self.config.image_size, 14, context=self.config.pq_context,
            input_dim=768, mid_dim=self.config.pq_mid_dim, layers_num=len(self.config.features_list),
        )
        self.p_rma = ReferenceMatchingAdapter(**p_spec)
        self.p_cra = ContextResidualAggregation(dim=768, layers=4, kernel=3)

        self.p_textual.load_state_dict(p_cand["textual_learner"], strict=True)
        self.p_visual.load_state_dict(p_cand["visual_learner"], strict=True)
        self.p_pq.load_state_dict(p_cand["pq_learner"], strict=True)
        self.p_rma.load_state_dict(p_cand["rma"], strict=True)
        self.p_cra.load_state_dict(p_cand["cra"], strict=True)
        del p_payload, p_cand

        for m in (self.p_textual, self.p_visual, self.p_pq, self.p_rma, self.p_cra):
            m.to(device).eval().requires_grad_(False)

        self.p_textual.prepare_static_text_feature(self.clip_model)
        with torch.no_grad():
            ctx, tok = self.p_textual()
            self.p_text = self.clip_model.encode_text_learn(ctx, tok).float()
        self.p_hook = PQAResidualHook(self.p_pq, self.p_cra)

        self.dino_model = load_frozen_dinov2(dino_checkpoint, device=device, image_size=self.image_size)

    def encode_clip(self, images):
        import torch
        with torch.no_grad():
            return self.clip_model.encode_image(
                images.to(self.device), self.config.features_list, DPAM_layer=self.dpam_layer
            )

    def encode_dino(self, images, use_fp16: bool = True):
        import torch
        from dino_align_model import encode_dino_patches
        with torch.no_grad():
            return encode_dino_patches(self.dino_model, images, self.dino_layers, self.device, use_fp16=use_fp16)

    def predict_p_map_and_score_encoded(self, features, patches, pf, pp):
        """Single-pass P14 producing BOTH localization map (12.5% RMA) and image score (25% RMA H-formula)."""
        import torch
        from adaptcliplib import fusion_fun
        from branch_diagnostics_utils import smooth_maps
        from eval_comparison_experiment_v import _safe_harmonic_mean
        from h_inference import select_score

        with torch.no_grad():
            before = self.p_hook.calls
            with self.p_hook.active(True):
                va_g, va_p = self.p_visual(features, patches, self.p_textual.static_text_features)
                ta_g, ta_p = self.p_textual.compute_global_local_score(features, patches, self.p_text)
                pq_g, pq_p, align_local = self.p_pq(features, patches, pf, pp)
            if self.p_hook.calls - before != 4:
                raise RuntimeError("Incorrect CRA layer coverage in CARD-Lite P14 prediction.")

            _, local_logits = self.p_rma(patches, pp)
            pqa = torch.concat([v[:, 1].detach().unsqueeze(1) for v in pq_p], dim=1).mean(dim=1).detach()
            no_align = fusion_fun([va_p[:, 1].detach(), ta_p[:, 1].detach(), pqa], fusion_type="average_mean")
            align = _safe_harmonic_mean(align_local)[:, 0]
            local_rma = local_logits.softmax(1)[:, 1]

            # 1) Pixel localization map (12.5% RMA local + ALIGN + sigma=4)
            raw_125 = _safe_harmonic_mean([(1.0 - 0.125) * no_align + 0.125 * local_rma, align])
            p_map = smooth_maps(raw_125, self.config.sigma).cpu()

            # 2) Native P14 image anomaly score (25% RMA local + H-formula 0.75*SE + 0.25*G0)
            if isinstance(pq_g, list):
                pq_score = torch.concat([v.softmax(-1).unsqueeze(-1) for v in pq_g], dim=-1).mean(dim=-1).detach()[:, 1]
            else:
                pq_score = pq_g.softmax(-1)[:, 1].detach()
            fixed_global = fusion_fun(
                [va_g.softmax(-1)[:, 1].detach(), ta_g.softmax(-1)[:, 1].detach(), pq_score],
                fusion_type="average_mean",
            )
            raw_25 = _safe_harmonic_mean([(3.0 * no_align + local_rma) / 4.0, align])
            map_25 = smooth_maps(raw_25, self.config.sigma).cpu()
            max_25 = map_25.flatten(1).max(1).values.to(fixed_global.device)
            se25 = _safe_harmonic_mean([fixed_global, max_25]).cpu()
            p_score = select_score(se25, fixed_global.detach().cpu(), "H")
            return p_map, p_score

    def close(self):
        if getattr(self, "p_hook", None) is not None:
            self.p_hook.close()
            self.p_hook = None


def run_dataset_worker(dataset: str, shots: list[int], seeds: list[int], w_image: float, w_pixel: float, save_root: Path):
    import numpy as np
    import torch
    import torch.utils.data as data
    from tabulate import tabulate
    from tqdm import tqdm

    sys.path.insert(0, str(WORKSPACE_ROOT))
    sys.path.insert(0, str(WORKSPACE_ROOT / "models_test"))

    from dino_align_model import (
        fuse_values,
        grid_to_map_and_score,
        knn1_cosine_distance_grid,
        resolve_dino_layers,
    )
    from eval_comparison_experiment_v import (
        SingleClassTestDataset,
        assemble_combo_memories,
        build_logger,
        compute_mean_std,
        encode_unique_refs_dual,
        evaluate_six_metrics_isolated,
        sample_indices_official,
    )
    from q_refaug_tta_model import apply_view, invert_view, resolve_query_views, resolve_ref_views
    from tools import get_transform, setup_seed

    t0 = time.time()
    save_root.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    setup_seed(seeds[0])

    ref_views = resolve_ref_views("d4")
    query_views = resolve_query_views("hflip")
    dino_layers = resolve_dino_layers("midhigh4")
    src = WEIGHTS["train_on_visa"] if dataset.lower() == "mvtec" else WEIGHTS["train_on_mvtec"]
    combos = [(k, s) for k in shots for s in seeds]

    bundle = CARDLiteBundle(
        p_checkpoint=src["P"],
        h_spec_fallback=src["H_spec_fallback"],
        pretrained_model=WEIGHTS["pretrained_backbone"],
        dino_checkpoint=WEIGHTS["dino_checkpoint"],
        dino_layers=dino_layers,
        image_size=518,
        sigma=4,
        features_list=(6, 12, 18, 24),
        device=device,
    )
    preprocess, target_transform = get_transform(image_size=518)
    ds_dir = DATASETS_ROOT / dataset
    with open(ds_dir / "meta.json", "r", encoding="utf-8") as f:
        meta = json.load(f)
    meta_test = meta["test"]
    meta_train = meta.get("train") or meta_test
    obj_list = list(meta_test.keys())

    per_combo_cls_metrics = {c: {} for c in combos}
    per_combo_prompts = {c: [] for c in combos}

    print(
        f"[CARD-Lite Scheme-B] dataset={dataset} | classes={len(obj_list)} | "
        f"shots={shots} | seeds={seeds} | P={src['P'].name} | wi={w_image}, wp={w_pixel}"
    )

    try:
        for cls_name in obj_list:
            train_pool = [
                x for x in meta_train.get(cls_name, []) if int(x.get("anomaly", 0)) == 0
            ] or meta_train.get(cls_name, [])

            combo_rel_paths = {}
            unique_rps = []
            seen = set()
            for k, s in combos:
                idxs = sample_indices_official(len(train_pool), k, s)
                rps = [train_pool[i]["img_path"] for i in idxs]
                combo_rel_paths[(k, s)] = rps
                for rp in rps:
                    per_combo_prompts[(k, s)].append(f"{cls_name}\t{rp}")
                    if rp not in seen:
                        seen.add(rp)
                        unique_rps.append(rp)

            ref_clip_map, ref_dino_map = encode_unique_refs_dual(
                bundle, str(ds_dir), unique_rps, preprocess, ref_views, batch_size=8
            )
            clip_mems, dino_mems = assemble_combo_memories(
                combo_rel_paths, ref_clip_map, ref_dino_map, len(ref_views), 4, len(dino_layers)
            )
            del ref_clip_map, ref_dino_map

            cls_ds = SingleClassTestDataset(str(ds_dir), meta_test[cls_name], preprocess, target_transform)
            cls_loader = data.DataLoader(cls_ds, batch_size=16, shuffle=False, num_workers=0)

            gt_masks_cls, gt_anoms_cls = [], []
            pr_masks_by_c = {c: [] for c in combos}
            pr_anoms_by_c = {c: [] for c in combos}

            for items in tqdm(cls_loader, desc=f"CARD-Lite {dataset}/{cls_name}", leave=False):
                chunk_images = items["img"]
                n_q = chunk_images.shape[0]
                gt_masks_cls.append((items["img_mask"][:, 0] > 0.5).int())
                gt_anoms_cls.append(items["anomaly"].int())

                # 1) Encode CLIP + DINOv2 ONCE per query view
                encoded_views = {}
                for view in query_views:
                    transformed = apply_view(chunk_images, view)
                    c_img_p, c_pat_p, d_p = [], [[] for _ in range(4)], [[] for _ in range(len(dino_layers))]
                    for start in range(0, n_q, 8):
                        sub = transformed[start : start + 8]
                        cf, cp = bundle.encode_clip(sub)
                        c_img_p.append(cf.detach().cpu())
                        for li in range(4):
                            c_pat_p[li].append(cp[li].detach().cpu())
                        df = bundle.encode_dino(sub)
                        for li in range(len(dino_layers)):
                            d_p[li].append(df[li].detach().cpu())
                        del sub, cf, cp, df
                    encoded_views[view] = (
                        torch.cat(c_img_p, dim=0),
                        [torch.cat(p, dim=0) for p in c_pat_p],
                        [torch.cat(p, dim=0) for p in d_p],
                    )
                    del transformed

                # 2) Evaluate all 9 (k_shot, seed) combos reusing shared encodings
                for combo in combos:
                    img_mem_dev = clip_mems[combo][0].to(device)
                    pat_mems_dev = [p.to(device) for p in clip_mems[combo][1]]
                    dino_mems_dev = [d.to(device, dtype=torch.float32) for d in dino_mems[combo]]
                    s_aug = img_mem_dev.shape[0]
                    micro_bs = max(1, min(n_q, 32 // max(1, s_aug)))

                    pv_maps, pv_scores, dv_grids = [], [], []
                    for view in query_views:
                        qf_all, qp_all, qd_all = encoded_views[view]
                        pm_parts, ps_parts = [], []
                        for start in range(0, n_q, micro_bs):
                            end = min(start + micro_bs, n_q)
                            b_sub = end - start
                            sf = qf_all[start:end].to(device)
                            sp = [p[start:end].to(device) for p in qp_all]
                            pf = img_mem_dev.unsqueeze(0).expand(b_sub, *img_mem_dev.shape).contiguous()
                            pp = [p.unsqueeze(0).expand(b_sub, *p.shape).contiguous() for p in pat_mems_dev]
                            pm, ps = bundle.predict_p_map_and_score_encoded(sf, sp, pf, pp)
                            pm_parts.append(pm.detach().cpu())
                            ps_parts.append(ps.detach().cpu())
                            del sf, sp, pf, pp, pm, ps

                        pv_maps.append(invert_view(torch.cat(pm_parts, dim=0), view).contiguous())
                        pv_scores.append(torch.cat(ps_parts, dim=0))

                        grids = [
                            knn1_cosine_distance_grid(qd_all[li].to(device), dino_mems_dev[li], chunk_size=512)
                            for li in range(len(dino_layers))
                        ]
                        avg_g = torch.stack(grids, dim=0).mean(dim=0).detach().cpu()
                        dv_grids.append(invert_view(avg_g, view).contiguous())
                        del grids, avg_g

                    p_map = torch.stack(pv_maps, dim=0).mean(dim=0)
                    p_score = torch.stack(pv_scores, dim=0).mean(dim=0)
                    d_grid = torch.stack(dv_grids, dim=0).mean(dim=0)
                    d_map, d_score = grid_to_map_and_score(d_grid, image_size=518, sigma=4.0, top_ratio=0.01)

                    fused_map = torch.nan_to_num(fuse_values(p_map, d_map, w_pixel, mode="linear"), nan=0.0, posinf=0.0, neginf=0.0)
                    fused_score = torch.nan_to_num(fuse_values(p_score, d_score, w_image, mode="linear"), nan=0.0, posinf=0.0, neginf=0.0)
                    pr_masks_by_c[combo].append(fused_map)
                    pr_anoms_by_c[combo].append(fused_score)
                    del img_mem_dev, pat_mems_dev, dino_mems_dev, pv_maps, pv_scores, dv_grids

                del encoded_views

            # 3) Evaluate metrics immediately per category and release memory
            gt_masks_cat = torch.cat(gt_masks_cls, dim=0).to(device)
            gt_anoms_cat = torch.cat(gt_anoms_cls, dim=0).to(device)
            cls_arr = np.array([cls_name] * gt_anoms_cat.shape[0])

            for combo in combos:
                pm_cat = torch.cat(pr_masks_by_c[combo], dim=0).to(device)
                pa_cat = torch.cat(pr_anoms_by_c[combo], dim=0).to(device)
                res_dict = {
                    "cls_names": cls_arr,
                    "gt_masks": gt_masks_cat,
                    "pr_masks": pm_cat,
                    "gt_anomalys": gt_anoms_cat,
                    "pr_anomalys": pa_cat,
                }
                m_res = evaluate_six_metrics_isolated(res_dict, cls_name, device)
                per_combo_cls_metrics[combo][cls_name] = {
                    m: round(float(m_res[m] * 100.0), 4) for m in METRICS_ORDER
                }
                del pm_cat, pa_cat, res_dict
                pr_masks_by_c[combo].clear()
                pr_anoms_by_c[combo].clear()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            del gt_masks_cat, gt_anoms_cat, gt_masks_cls, gt_anoms_cls, clip_mems, dino_mems
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    finally:
        bundle.close()

    elapsed_sec = round(time.time() - t0, 2)

    for k in shots:
        shot_dir = save_root / f"{k}shot"
        shot_dir.mkdir(parents=True, exist_ok=True)
        logger = build_logger(str(shot_dir), "log.txt")

        per_seed_mean = {}
        for s in seeds:
            (shot_dir / f"prompts_seed{s}.txt").write_text(
                "\n".join(per_combo_prompts[(k, s)]) + "\n", encoding="utf-8"
            )
            cls_map = per_combo_cls_metrics[(k, s)]
            seed_mean = {
                m: round(float(np.nanmean([cls_map[c][m] for c in obj_list])), 4) for m in METRICS_ORDER
            }
            per_seed_mean[str(s)] = seed_mean
            seed_payload = {
                "algorithm": "CARD-Lite",
                "dataset": dataset,
                "test_data_path": str(ds_dir),
                "k_shots": k,
                "seed": s,
                "p_checkpoint": str(src["P"]),
                "dino_checkpoint": str(WEIGHTS["dino_checkpoint"]),
                "p_epoch": bundle.p_epoch,
                "o15_donor_loaded": False,
                "ref_aug": "d4",
                "query_tta": "hflip",
                "dino_layers": "midhigh4",
                "fusion_mode": "linear",
                "w_image": w_image,
                "w_pixel": w_pixel,
                "image_size": 518,
                "metrics_order": METRICS_ORDER,
                "mean": seed_mean,
                "per_class": cls_map,
            }
            (shot_dir / f"metrics_seed{s}.json").write_text(
                json.dumps(seed_payload, indent=2, ensure_ascii=False), encoding="utf-8"
            )

        agg_mean, agg_std, agg_fmt = {}, {}, {}
        for m in METRICS_ORDER:
            mv, sv = compute_mean_std([per_seed_mean[str(s)][m] for s in seeds])
            agg_mean[m] = round(mv, 4)
            agg_std[m] = round(sv, 4)
            agg_fmt[m] = f"{mv:.1f} ± {sv:.1f}"

        table_rows = []
        per_class_agg = {}
        for cls_name in obj_list:
            per_class_agg[cls_name] = {}
            row = [cls_name]
            for m in METRICS_ORDER:
                mv, sv = compute_mean_std([per_combo_cls_metrics[(k, s)][cls_name][m] for s in seeds])
                per_class_agg[cls_name][m] = {"mean": round(mv, 4), "std": round(sv, 4), "fmt": f"{mv:.1f} ± {sv:.1f}"}
                row.append(f"{mv:.1f} ± {sv:.1f}")
            table_rows.append(row)
        table_rows.append(["Avg"] + [agg_fmt[m] for m in METRICS_ORDER])

        agg_payload = {
            "algorithm": "CARD-Lite",
            "dataset": dataset,
            "k_shots": k,
            "seeds": seeds,
            "o15_donor_loaded": False,
            "w_image": w_image,
            "w_pixel": w_pixel,
            "elapsed_sec": elapsed_sec,
            "metrics_order": METRICS_ORDER,
            "mean": agg_mean,
            "std": agg_std,
            "mean_std": agg_fmt,
            "per_seed_mean": per_seed_mean,
            "per_class": per_class_agg,
        }
        (shot_dir / "metrics.json").write_text(
            json.dumps(agg_payload, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        logger.info(f"CARD-Lite | dataset={dataset} | {k}-shot | seeds={seeds} | total_ds_time={elapsed_sec:.2f}s")
        logger.info("\n" + tabulate(table_rows, headers=["Name"] + METRICS_ORDER, tablefmt="pipe"))


def write_7ds_summary(datasets: list[str], shots: list[int], out_root: Path):
    import numpy as np

    rows = []
    macro_by_shot = {}
    for k in shots:
        ds_means = []
        for ds in datasets:
            mp = out_root / ds / f"{k}shot" / "metrics.json"
            if not mp.is_file():
                continue
            data = json.loads(mp.read_text(encoding="utf-8"))
            m_dict = data["mean"]
            s_dict = data["std"]
            rec = {"shot": k, "dataset": ds}
            for m in METRICS_ORDER:
                rec[m] = f"{m_dict[m]:.1f} ± {s_dict[m]:.1f}"
                rec[f"{m}_mean"] = m_dict[m]
            rec["6-Mean"] = round(float(np.mean([m_dict[m] for m in METRICS_ORDER])), 2)
            rows.append(rec)
            ds_means.append(m_dict)
        if ds_means:
            avg_m = {m: round(float(np.mean([d[m] for d in ds_means])), 2) for m in METRICS_ORDER}
            avg_m["6-Mean"] = round(float(np.mean([avg_m[m] for m in METRICS_ORDER])), 2)
            macro_by_shot[k] = avg_m

    # Compare with existing CARD (ExperimentV) 7-dataset macro average
    card_macro = {}
    for k in shots:
        ds_means = []
        for ds in datasets:
            mp = RESULTS_ROOT / "ExperimentV" / ds / f"{k}shot" / "metrics.json"
            if mp.is_file():
                ds_means.append(json.loads(mp.read_text(encoding="utf-8"))["mean"])
        if ds_means:
            avg_m = {m: round(float(np.mean([d[m] for d in ds_means])), 2) for m in METRICS_ORDER}
            avg_m["6-Mean"] = round(float(np.mean([avg_m[m] for m in METRICS_ORDER])), 2)
            card_macro[k] = avg_m

    is_full_7ds = list(datasets) == SEVEN_DATASETS
    stem = "card_lite_7ds_summary" if is_full_7ds else f"card_lite_{'_'.join(datasets)}_summary"
    csv_path = out_root / f"{stem}.csv"
    md_path = out_root / f"{stem}.md"

    fields = ["shot", "dataset"] + METRICS_ORDER + ["6-Mean"]
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    title_scope = "七数据集" if is_full_7ds else f"自定义数据集（{', '.join(datasets)}）"
    md = [
        f"# CARD-Lite {title_scope} × 三随机种子（seed = 10/20/30）完整对比汇总",
        "",
        f"- 更新时间：`{ts}`",
        r"- 配置：单权重 `P14`（无 `O15`）+ 冻结 `DINOv2 ViT-L/14-reg4` + `D4` + `HFlip`（$w_{i,\text{Lite}}=0.35, w_p=0.20$）",
        "",
        f"## 一、{title_scope}宏平均对比（CARD-Lite vs CARD）",
        "",
        "| Shot | 方法 | I-AUROC | I-AP | I-F1max | P-AUROC | P-AP | P-F1max | 六项均值 |",
        "| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for k in shots:
        if k in card_macro:
            c = card_macro[k]
            md.append(
                f"| {k}-shot | CARD (完整双权重) | {c['I-AUROC']:.1f} | {c['I-AP']:.1f} | {c['I-F1max']:.1f} | "
                f"{c['P-AUROC']:.1f} | {c['P-AP']:.1f} | {c['P-F1max']:.1f} | **{c['6-Mean']:.2f}** |"
            )
        if k in macro_by_shot:
            l = macro_by_shot[k]
            md.append(
                f"| {k}-shot | **CARD-Lite (单权重)** | {l['I-AUROC']:.1f} | {l['I-AP']:.1f} | {l['I-F1max']:.1f} | "
                f"{l['P-AUROC']:.1f} | {l['P-AP']:.1f} | {l['P-F1max']:.1f} | **{l['6-Mean']:.2f}** |"
            )
    md += [
        "",
        "## 二、逐数据集明细（3-seed mean ± std, %）",
        "",
        "| Shot | Dataset | I-AUROC | I-AP | I-F1max | P-AUROC | P-AP | P-F1max | 六项均值 |",
        "| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in rows:
        md.append(
            f"| {r['shot']}-shot | {r['dataset']} | {r['I-AUROC']} | {r['I-AP']} | {r['I-F1max']} | "
            f"{r['P-AUROC']} | {r['P-AP']} | {r['P-F1max']} | {r['6-Mean']:.2f} |"
        )
    md_path.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"\nSaved CARD-Lite summary:\n  - {csv_path}\n  - {md_path}")


def run_orchestrator(args):
    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    script_path = Path(__file__).resolve()
    py_exe = ADAPTCLIP_PYTHON if ADAPTCLIP_PYTHON.is_file() else Path(sys.executable)

    for ds in args.datasets:
        ds_save = out_root / ds
        if args.resume and metrics_complete(ds_save, args.shots, args.seeds):
            print(f"[SKIP-RESUME] CARD-Lite {ds} already completed -> {ds_save}")
            continue
        cmd = [
            str(py_exe),
            str(script_path),
            "--worker_dataset",
            ds,
            "--save_root",
            str(ds_save),
            "--shots",
            *[str(k) for k in args.shots],
            "--seeds",
            *[str(s) for s in args.seeds],
            "--w_image",
            str(args.w_image),
            "--w_pixel",
            str(args.w_pixel),
        ]
        print(f"\n>>> Evaluating CARD-Lite on {ds} (shots={args.shots}, seeds={args.seeds}) ...")
        proc = subprocess.run(
            cmd,
            cwd=str(WORKSPACE_ROOT),
            env=build_conda_env(py_exe),
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if proc.returncode != 0:
            raise RuntimeError(f"CARD-Lite evaluation failed on {ds} (rc={proc.returncode})")
        gc.collect()

    write_7ds_summary(args.datasets, args.shots, out_root)


def main():
    parser = argparse.ArgumentParser("Evaluate CARD-Lite across 7 datasets x 1/2/4-shot x 3 seeds")
    parser.add_argument("--datasets", nargs="+", default=SEVEN_DATASETS)
    parser.add_argument("--shots", type=int, nargs="+", default=[1, 2, 4])
    parser.add_argument("--seeds", type=int, nargs="+", default=[10, 20, 30])
    parser.add_argument("--w_image", type=float, default=0.35)
    parser.add_argument("--w_pixel", type=float, default=0.20)
    parser.add_argument("--out_root", type=str, default=str(OUT_ROOT))
    parser.add_argument("--resume", action="store_true", default=True)
    parser.add_argument("--no_resume", dest="resume", action="store_false")
    parser.add_argument("--worker_dataset", type=str, default=None)
    parser.add_argument("--save_root", type=str, default=None)
    args = parser.parse_args()

    if args.worker_dataset is not None:
        run_dataset_worker(
            args.worker_dataset, args.shots, args.seeds, args.w_image, args.w_pixel, Path(args.save_root)
        )
    else:
        run_orchestrator(args)


if __name__ == "__main__":
    main()
