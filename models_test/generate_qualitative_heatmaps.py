r"""Targeted qualitative pixel-localization heatmap generator across 5 FSAD algorithms.

Compares all 5 thesis algorithms side-by-side on 7 flagship representative categories
(1 per dataset across the 7 target datasets, covering ALL test images — both abnormal
and normal — for each selected category):
  1. WinCLIP+    (CVPR 2023)
  2. AdaptCLIP   (2025)
  3. AnomalyDINO (WACV 2025)
  4. FoundAD     (ICLR 2026)
  5. CARD        (Ours)

Storage-friendly design:
  - Runs each algorithm in its isolated Conda subprocess for one (dataset, class)
    at a time, writing compact temporary float16 maps (256x256) to _tmp_maps/.
  - Immediately stitches publication-ready 7-column PNG panels:
      [Input | GT | WinCLIP+ | AdaptCLIP | AnomalyDINO | FoundAD | CARD (Ours)]
    using category-consistent normalization (fair comparison between normal &
    abnormal samples without per-image noise inflation).
  - Ranks abnormal samples by per-image pixel AP margin (CARD - best baseline),
    saves top_contrast_index.csv + per-class summary_top6.png + cross-dataset
    all_7ds_showcase.png, and IMMEDIATELY deletes _tmp_maps/ for that class so
    0 MB of raw anomaly matrices remain on disk — ONLY PNGs!

Default output root:
  E:\projects\FSAD\AdaptCLIP_old\Reference\comparison-algorithm_results\qualitative_heatmaps

Usage:
  python models_test/generate_qualitative_heatmaps.py
  python models_test/generate_qualitative_heatmaps.py --k_shot 4 --seed 10
  python models_test/generate_qualitative_heatmaps.py --targets mvtec/screw part_glass/2.5D-glass_part
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

WORKSPACE_ROOT = Path(r"E:\projects\FSAD\AdaptCLIP_old")
DATASETS_ROOT = Path(r"E:\projects\datasets")
RESULTS_ROOT = WORKSPACE_ROOT / "Reference" / "comparison-algorithm_results"
DEFAULT_OUT_ROOT = RESULTS_ROOT / "qualitative_heatmaps"

ALGORITHMS = ["WinCLIP+", "AdaptCLIP", "AnomalyDINO", "FoundAD", "CARD"]

# 7 flagship categories (1 per dataset, chosen by highest CARD P-AP contrast & diverse defect types)
DEFAULT_TARGETS = [
    "mvtec/screw",
    "Visa/pcb4",
    "BTAD/01",
    "MPDD/bracket_black",
    "SDD/electrical_commutators",
    "DTD/Woven_104",
    "part_glass/2.5D-glass_part",
]

ENV_PYTHON = {
    "WinCLIP+": Path(r"E:\env\miniconda\envs\winclip+\python.exe"),
    "AdaptCLIP": Path(r"E:\env\miniconda\Hold_temporarily\envs\Adaptclip\python.exe"),
    "AnomalyDINO": Path(
        r"E:\env\miniconda\Hold_temporarily\envs\DictAS_SubspaceAD_AnomalyDINO\python.exe"
    ),
    "FoundAD": Path(
        r"E:\env\miniconda\Hold_temporarily\envs\DictAS_SubspaceAD_AnomalyDINO\python.exe"
    ),
    "CARD": Path(r"E:\env\miniconda\Hold_temporarily\envs\Adaptclip\python.exe"),
}

REPO_DIR = {
    "WinCLIP+": Path(r"E:\projects\FSAD\WinCLIP+"),
    "AdaptCLIP": WORKSPACE_ROOT,
    "AnomalyDINO": Path(r"E:\projects\FSAD\AnomalyDINO"),
    "FoundAD": Path(r"E:\projects\FSAD\FoundAD"),
    "CARD": WORKSPACE_ROOT,
}

WEIGHTS = {
    "WinCLIP+": {
        "pretrained": Path(
            r"E:\projects\FSAD\WinCLIP+\weights\vit_b_16_plus_240-laion400m_e31-8fb26589.pt"
        ),
    },
    "AdaptCLIP": {
        "pretrained_backbone": Path(
            r"E:\projects\FSAD\AdaptCLIP\checkpoint\train_base\ViT-L-14-336px.pt"
        ),
        "train_on_mvtec": Path(
            r"E:\projects\FSAD\AdaptCLIP_old\checkpoint\mvtec_three_adapters_ctx_seed10\epoch_15.pth"
        ),
        "train_on_visa": Path(
            r"E:\projects\FSAD\AdaptCLIP\checkpoint\Visa\epoch_15.pth"
        ),
    },
    "AnomalyDINO": {
        "checkpoint": Path(
            r"E:\projects\FSAD\AnomalyDINO\checkpoints\dinov2_vits14_pretrain.pth"
        ),
    },
    "FoundAD": {
        "backbone": Path(
            r"E:\projects\FSAD\FoundAD\checkpoints\dinov2_vitl14_pretrain.pth"
        ),
        "predictor_root": Path(
            r"E:\projects\FSAD\FoundAD\checkpoints\comparison_predictors"
        ),
    },
    "CARD": {
        "pretrained_backbone": Path(
            r"E:\projects\FSAD\AdaptCLIP\checkpoint\train_base\ViT-L-14-336px.pt"
        ),
        "dino_checkpoint": Path(
            r"E:\projects\FSAD\AdaptCLIP_old\checkpoint\DINOV2\dinov2_vitl14_reg4_pretrain.pth"
        ),
        "train_on_mvtec": {
            "H": Path(r"E:\projects\FSAD\AdaptCLIP_old\results\train_rma_scratch_new\mvtec_seed10\best.pth"),
            "O": Path(r"E:\projects\FSAD\AdaptCLIP_old\results\train_pqa_cra_fresh\mvtec_seed10\best.pth"),
            "P": Path(r"E:\projects\FSAD\AdaptCLIP_old\results\train_five_adapters_scratch\mvtec_seed10\best.pth"),
        },
        "train_on_visa": {
            "H": Path(r"E:\projects\FSAD\AdaptCLIP_old\results\train_rma_scratch_new\visa_seed10\best.pth"),
            "O": Path(r"E:\projects\FSAD\AdaptCLIP_old\results\train_pqa_cra_fresh\visa_seed10\best.pth"),
            "P": Path(r"E:\projects\FSAD\AdaptCLIP_old\results\train_five_adapters_scratch\visa_seed10\best.pth"),
        },
    },
}


def build_conda_subprocess_env(python_exe: Path) -> dict[str, str]:
    env = os.environ.copy()
    env_root = python_exe.parent
    prepend_dirs = [
        str(env_root),
        str(env_root / "Scripts"),
        str(env_root / "Library" / "bin"),
        str(env_root / "Library" / "usr" / "bin"),
        str(env_root / "Library" / "mingw-w64" / "bin"),
    ]
    env["PATH"] = os.pathsep.join(prepend_dirs + [env.get("PATH", "")])
    env["CONDA_PREFIX"] = str(env_root)
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    return env


def load_class_meta(dataset: str, cls_name: str, k_shot: int, seed: int):
    import torch

    ds_dir = DATASETS_ROOT / dataset
    with open(ds_dir / "meta.json", "r", encoding="utf-8") as f:
        meta = json.load(f)
    test_items = meta["test"][cls_name]
    train_meta = meta.get("train") or meta["test"]
    pool = [x for x in train_meta.get(cls_name, []) if int(x.get("anomaly", 0)) == 0] or train_meta.get(cls_name, [])
    torch.manual_seed(seed)
    ref_idxs = torch.randint(0, len(pool), (k_shot,)).tolist()
    ref_rel_paths = [pool[i]["img_path"] for i in ref_idxs]
    return ds_dir, ref_rel_paths, test_items


def resize_maps_np(maps_arr, tile_size: int):
    import numpy as np
    import torch
    import torch.nn.functional as F

    t = torch.from_numpy(np.asarray(maps_arr, dtype=np.float32))
    if t.ndim == 2:
        t = t.unsqueeze(0)
    if t.shape[-2:] != (tile_size, tile_size):
        t = F.interpolate(t.unsqueeze(1), size=(tile_size, tile_size), mode="bilinear", align_corners=False).squeeze(1)
    t = torch.nan_to_num(t, nan=0.0, posinf=0.0, neginf=0.0)
    return t.numpy().astype(np.float32)


# =============================================================================
# Per-Algorithm Inference Workers (extract compact float16 maps for 1 class)
# =============================================================================

def infer_winclip(dataset: str, cls_name: str, k_shot: int, seed: int, tile_size: int):
    import numpy as np
    import torch
    import torch.nn.functional as F
    import torchvision.transforms as transforms
    from PIL import Image

    sys.path.insert(0, str(REPO_DIR["WinCLIP+"]))
    from eval_comparison_winclip import harmonic_aggregation_fast
    from reproduce_WinCLIP import CLIP_AD, compute_score, compute_sim, few_shot, prepare_text_future

    ds_dir, ref_rps, test_items = load_class_meta(dataset, cls_name, k_shot, seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    img_size = 240
    patch_size = 16

    model = CLIP_AD("ViT-B-16-plus-240", pretrained=str(WEIGHTS["WinCLIP+"]["pretrained"]))
    model.to(device).eval()
    preprocess = model.preprocess
    preprocess.transforms[0] = transforms.Resize(
        size=(img_size, img_size), interpolation=transforms.InterpolationMode.BICUBIC, max_size=None, antialias=None
    )
    preprocess.transforms[1] = transforms.CenterCrop(size=(img_size, img_size))

    with torch.no_grad():
        norm_txt, anom_txt = prepare_text_future(model, [cls_name])
        txt_cat_single = torch.cat((norm_txt, anom_txt), dim=1).permute(0, 2, 1)

        l_l, m_l, p_l = [], [], []
        for rp in ref_rps:
            rt = preprocess(Image.open(ds_dir / rp).convert("RGB")).unsqueeze(0).to(device)
            lt, mt, pt, _, _, _ = model.encode_image(rt, patch_size)
            l_l.append(lt[0])
            m_l.append(mt[0])
            p_l.append(pt[0])
        large_mem = {cls_name: torch.cat(l_l, dim=0)}
        mid_mem = {cls_name: torch.cat(m_l, dim=0)}
        patch_mem = {cls_name: torch.cat(p_l, dim=0)}

        all_maps, all_scores = [], []
        bs = 16
        for start in range(0, len(test_items), bs):
            chunk = test_items[start : start + bs]
            imgs = torch.stack(
                [preprocess(Image.open(ds_dir / x["img_path"]).convert("RGB")) for x in chunk], dim=0
            ).to(device)
            b, _, h, w = imgs.shape
            cls_b = [cls_name] * b
            lt, mt, pt, ct, l_scale, m_scale = model.encode_image(imgs, patch_size)
            z0 = compute_score(ct.clone(), txt_cat_single.expand(b, -1, -1).clone())[:, 0, 1]
            lsim = compute_sim(lt.clone(), txt_cat_single.expand(b, -1, -1).clone())[:, :, 1]
            msim = compute_sim(mt.clone(), txt_cat_single.expand(b, -1, -1).clone())[:, :, 1]
            lsc = harmonic_aggregation_fast((b, h // patch_size, w // patch_size), lsim, l_scale).to(device)
            msc = harmonic_aggregation_fast((b, h // patch_size, w // patch_size), msim, m_scale).to(device)
            zs_map = torch.nan_to_num(
                3.0 / (1.0 / lsc + 1.0 / msc + 1.0 / z0.unsqueeze(1).unsqueeze(1)), nan=0.0, posinf=0.0, neginf=0.0
            ).unsqueeze(1)
            ml = harmonic_aggregation_fast((b, h // patch_size, w // patch_size), few_shot(large_mem, lt, cls_b), l_scale).to(device)
            mm = harmonic_aggregation_fast((b, h // patch_size, w // patch_size), few_shot(mid_mem, mt, cls_b), m_scale).to(device)
            mp = few_shot(patch_mem, pt, cls_b).reshape((b, h // patch_size, w // patch_size)).to(device)
            fs_sc = torch.nan_to_num((ml + mm + mp) / 3.0, nan=0.0, posinf=0.0, neginf=0.0)
            cmap = F.interpolate((zs_map + fs_sc.unsqueeze(1)).float(), size=(tile_size, tile_size), mode="bilinear", align_corners=False).squeeze(1)
            cscore = (z0 + fs_sc.amax(dim=(1, 2))) / 2.0
            all_maps.append(cmap.cpu().numpy())
            all_scores.append(cscore.cpu().numpy())

    return resize_maps_np(np.concatenate(all_maps, axis=0), tile_size), np.concatenate(all_scores, axis=0).astype(np.float32)


def infer_adaptclip(dataset: str, cls_name: str, k_shot: int, seed: int, tile_size: int):
    import numpy as np
    import torch
    from PIL import Image

    sys.path.insert(0, str(WORKSPACE_ROOT))
    import adaptcliplib
    from adaptcliplib import PQAdapter, TextualAdapter, VisualAdapter, fusion_fun
    from eval_comparison_adaptclip import _load_rgb, gpu_gaussian_filter
    from tools import get_transform

    ds_dir, ref_rps, test_items = load_class_meta(dataset, cls_name, k_shot, seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    image_size = 518
    features_list = [6, 12, 18, 24]
    dpam_layer = 20

    ckpt_path = WEIGHTS["AdaptCLIP"]["train_on_visa"] if dataset.lower() == "mvtec" else WEIGHTS["AdaptCLIP"]["train_on_mvtec"]
    model, _ = adaptcliplib.load(str(WEIGHTS["AdaptCLIP"]["pretrained_backbone"]), device=device)
    model.visual.DAPM_replace(DPAM_layer=dpam_layer)
    textual = TextualAdapter(model.to("cpu"), image_size, 12)
    visual = VisualAdapter(image_size, 14, input_dim=768, reduction=4)
    pq = PQAdapter(image_size, 14, context=True, input_dim=768, mid_dim=128, layers_num=4)
    ckpt = torch.load(str(ckpt_path), map_location="cpu")
    textual.load_state_dict(ckpt["textual_learner"])
    visual.load_state_dict(ckpt["visual_learner"])
    pq.load_state_dict(ckpt["pq_learner"])
    del ckpt

    model.to(device).eval()
    textual.to(device).eval()
    visual.to(device).eval()
    pq.to(device).eval()
    preprocess, _ = get_transform(image_size=image_size)

    with torch.no_grad():
        textual.prepare_static_text_feature(model)
        static_txt = textual.static_text_features
        lp, tp = textual()
        learned_txt = model.encode_text_learn(lp, tp).float()

        ref_batch = torch.stack([preprocess(_load_rgb(str(ds_dir / rp))) for rp in ref_rps], dim=0).to(device)
        img_mem, patch_mems = model.encode_image(ref_batch, features_list, DPAM_layer=dpam_layer)

        all_maps, all_scores = [], []
        bs = 8
        for start in range(0, len(test_items), bs):
            chunk = test_items[start : start + bs]
            q_imgs = torch.stack([preprocess(_load_rgb(str(ds_dir / x["img_path"]))) for x in chunk], dim=0).to(device)
            b = q_imgs.shape[0]
            qf, qpf = model.encode_image(q_imgs, features_list, DPAM_layer=dpam_layer)
            g_vl, l_vl = visual(qf, qpf, static_txt)
            g_tl, l_tl = textual.compute_global_local_score(qf, qpf, learned_txt)
            pf = img_mem.unsqueeze(0).expand(b, -1, -1).contiguous()
            pp = [pm.unsqueeze(0).expand(b, -1, -1, -1).contiguous() for pm in patch_mems]
            g_pq, l_pq_list, align_list = pq(qf, qpf, pf, pp)
            l_pq = torch.concat([x[:, 1].unsqueeze(1) for x in l_pq_list], dim=1).mean(dim=1)
            align = fusion_fun(align_list, fusion_type="harmonic_mean")[:, 0]
            if isinstance(g_pq, list):
                g_pq_s = torch.concat([x.softmax(-1).unsqueeze(-1) for x in g_pq], dim=-1).mean(dim=-1)[:, 1]
            else:
                g_pq_s = g_pq.softmax(-1)[:, 1]
            pmap = fusion_fun([l_vl[:, 1], l_tl[:, 1], l_pq], fusion_type="average_mean")
            pmap = fusion_fun([pmap, align], fusion_type="harmonic_mean")
            pmap = gpu_gaussian_filter(pmap.float(), sigma=4.0)
            pmap = torch.nan_to_num(pmap, nan=0.0, posinf=0.0, neginf=0.0)
            imax = pmap.view(b, -1).max(dim=1).values
            ipred = fusion_fun([g_vl.softmax(-1)[:, 1], g_tl.softmax(-1)[:, 1], g_pq_s], fusion_type="average_mean")
            ipred = fusion_fun([ipred, imax], fusion_type="harmonic_mean")
            ipred = torch.nan_to_num(ipred, nan=0.0, posinf=0.0, neginf=0.0)
            all_maps.append(resize_maps_np(pmap.cpu().numpy(), tile_size))
            all_scores.append(ipred.cpu().numpy())

    return np.concatenate(all_maps, axis=0), np.concatenate(all_scores, axis=0).astype(np.float32)


def infer_anomalydino(dataset: str, cls_name: str, k_shot: int, seed: int, tile_size: int):
    import numpy as np
    import torch
    import torch.nn.functional as F

    sys.path.insert(0, str(REPO_DIR["AnomalyDINO"]))
    from eval_comparison_anomalydino import (
        OfflineDINOv2Wrapper,
        _load_rgb_np,
        cosine_1nn_distance_gpu,
        get_preprocess_flags,
    )
    from src.post_eval import mean_top1p
    from src.utils import augment_image, dists2map

    ds_dir, ref_rps, test_items = load_class_meta(dataset, cls_name, k_shot, seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = OfflineDINOv2Wrapper(
        model_name="dinov2_vits14",
        checkpoint_path=str(WEIGHTS["AnomalyDINO"]["checkpoint"]),
        device=device,
        smaller_edge_size=448,
    )
    masking_map, rotation_map = get_preprocess_flags(dataset, [cls_name], "agnostic")
    use_masking, use_rotation = masking_map[cls_name], rotation_map[cls_name]

    with torch.inference_mode():
        bank_parts = []
        for rp in ref_rps:
            img_ref = _load_rgb_np(str(ds_dir / rp))
            aug_imgs = augment_image(img_ref) if use_rotation else [img_ref]
            prepared = [model.prepare_image(a) for a in aug_imgs]
            feats_list = model.extract_features_batch([p[0] for p in prepared])
            cat_f = np.concatenate(feats_list, axis=0).astype(np.float32)
            bank_parts.append(F.normalize(torch.from_numpy(cat_f).to(device), dim=-1))
        bank = torch.cat(bank_parts, dim=0)

        all_maps, all_scores = [], []
        for item in test_items:
            img_test = _load_rgb_np(str(ds_dir / item["img_path"]))
            t_img, grid_sz = model.prepare_image(img_test)
            feats = model.extract_features(t_img)
            if use_masking:
                mask2 = model.compute_background_mask(feats, grid_sz, threshold=10, masking_type=True)
            else:
                mask2 = np.ones(feats.shape[0], dtype=bool)
            out_d = np.zeros(mask2.shape[0], dtype=np.float32)
            valid = feats[mask2].astype(np.float32)
            if valid.shape[0] > 0:
                q_norm = F.normalize(torch.from_numpy(valid).to(device), dim=-1)
                out_d[mask2] = cosine_1nn_distance_gpu(q_norm, bank).cpu().numpy()
            iscore = float(mean_top1p(out_d))
            amap = np.nan_to_num(
                dists2map(out_d.reshape(grid_sz), (tile_size, tile_size)).astype(np.float32),
                nan=0.0, posinf=0.0, neginf=0.0,
            )
            all_maps.append(amap)
            all_scores.append(iscore)

    return np.stack(all_maps, axis=0), np.asarray(all_scores, dtype=np.float32)


def infer_foundad(dataset: str, cls_name: str, k_shot: int, seed: int, tile_size: int):
    import numpy as np
    import torch
    import torch.nn.functional as F
    import torchvision.transforms as transforms
    from PIL import Image

    repo = REPO_DIR["FoundAD"]
    sys.path.insert(0, str(repo))
    sys.path.insert(0, str(repo / "foundad"))
    from eval_comparison_foundad import get_k_top, load_trained_predictor
    from src.datasets.dataset import build_base_transform
    from train_comparison_foundad import extract_dinov2_intermediate, load_offline_dinov2_vitl14

    ds_dir, _, test_items = load_class_meta(dataset, cls_name, k_shot, seed)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    pred_ckpt = WEIGHTS["FoundAD"]["predictor_root"] / dataset / f"{k_shot}shot_seed{seed}" / "predictor_step2000.pth"
    predictor, meta = load_trained_predictor(pred_ckpt, device)
    enc = load_offline_dinov2_vitl14(str(WEIGHTS["FoundAD"]["backbone"]), device)
    crop_size = int(meta["crop_size"])
    n_layer = int(meta["n_layer"])
    feat_normed = bool(meta.get("feat_normed", False))
    k_top = get_k_top(dataset, 10, 6)
    test_tf = transforms.Compose(build_base_transform(crop_size))

    all_maps, all_scores = [], []
    bs = 16
    with torch.inference_mode():
        for start in range(0, len(test_items), bs):
            chunk = test_items[start : start + bs]
            t_imgs = torch.stack(
                [test_tf(Image.open(ds_dir / x["img_path"]).convert("RGB")) for x in chunk], dim=0
            ).to(device)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                h = extract_dinov2_intermediate(enc, t_imgs, n_layer=n_layer, feat_normed=feat_normed)
                p = predictor(h)
            patch_err = F.mse_loss(h.float(), p.float(), reduction="none").mean(dim=2)
            h_grid = int(math.isqrt(patch_err.shape[1]))
            iscore = torch.topk(patch_err, min(k_top, patch_err.shape[1]), dim=1).values.mean(dim=1)
            pmap = F.interpolate(
                patch_err.view(-1, 1, h_grid, h_grid), size=(tile_size, tile_size), mode="bilinear", align_corners=False
            ).squeeze(1)
            pmap = torch.nan_to_num(pmap, nan=0.0, posinf=0.0, neginf=0.0)
            all_maps.append(pmap.cpu().numpy().astype(np.float32))
            all_scores.append(iscore.cpu().numpy())

    return np.concatenate(all_maps, axis=0), np.concatenate(all_scores, axis=0).astype(np.float32)


def infer_card(dataset: str, cls_name: str, k_shot: int, seed: int, tile_size: int):
    import numpy as np
    import torch

    sys.path.insert(0, str(WORKSPACE_ROOT))
    sys.path.insert(0, str(WORKSPACE_ROOT / "models_test"))
    from dino_align_model import resolve_dino_layers
    from eval_comparison_experiment_v import (
        ExperimentVBundle,
        _load_rgb,
        assemble_combo_memories,
        encode_unique_refs_dual,
        predict_chunk_with_feature_reuse,
    )
    from q_refaug_tta_model import resolve_query_views, resolve_ref_views
    from tools import get_transform

    ds_dir, ref_rps, test_items = load_class_meta(dataset, cls_name, k_shot, seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    w_cfg = WEIGHTS["CARD"]
    src = w_cfg["train_on_visa"] if dataset.lower() == "mvtec" else w_cfg["train_on_mvtec"]
    ref_views = resolve_ref_views("d4")
    query_views = resolve_query_views("hflip")
    dino_layers = resolve_dino_layers("midhigh4")

    bundle = ExperimentVBundle(
        h_checkpoint=src["H"],
        o_checkpoint=src["O"],
        p_checkpoint=src["P"],
        pretrained_model=w_cfg["pretrained_backbone"],
        dino_checkpoint=w_cfg["dino_checkpoint"],
        dino_layers=dino_layers,
        image_size=518,
        sigma=4,
        features_list=[6, 12, 18, 24],
        device=device,
    )
    preprocess, _ = get_transform(image_size=518)
    combo = (k_shot, seed)
    try:
        unique_rps = list(dict.fromkeys(ref_rps))
        ref_clip_map, ref_dino_map = encode_unique_refs_dual(
            bundle, str(ds_dir), unique_rps, preprocess, ref_views, batch_size=8
        )
        clip_mems, dino_mems = assemble_combo_memories(
            {combo: ref_rps}, ref_clip_map, ref_dino_map, len(ref_views), 4, len(dino_layers)
        )
        del ref_clip_map, ref_dino_map

        all_maps, all_scores = [], []
        chunk_sz = 16
        for start in range(0, len(test_items), chunk_sz):
            chunk = test_items[start : start + chunk_sz]
            q_imgs = torch.stack([preprocess(_load_rgb(str(ds_dir / x["img_path"]))) for x in chunk], dim=0)
            q_paths = [str(ds_dir / x["img_path"]) for x in chunk]
            res = predict_chunk_with_feature_reuse(
                bundle, q_imgs, q_paths, [combo], clip_mems, dino_mems, query_views,
                encode_batch_size=8, max_gallery_batch=32, w_image=0.20, w_pixel=0.20,
            )
            pmap, pscore = res[combo]
            all_maps.append(resize_maps_np(pmap.numpy(), tile_size))
            all_scores.append(pscore.numpy())
    finally:
        bundle.close()

    return np.concatenate(all_maps, axis=0), np.concatenate(all_scores, axis=0).astype(np.float32)


def run_worker(args):
    import numpy as np

    algo = args.worker
    if algo == "WinCLIP+":
        maps, scores = infer_winclip(args.dataset, args.cls, args.k_shot, args.seed, args.tile_size)
    elif algo == "AdaptCLIP":
        maps, scores = infer_adaptclip(args.dataset, args.cls, args.k_shot, args.seed, args.tile_size)
    elif algo == "AnomalyDINO":
        maps, scores = infer_anomalydino(args.dataset, args.cls, args.k_shot, args.seed, args.tile_size)
    elif algo == "FoundAD":
        maps, scores = infer_foundad(args.dataset, args.cls, args.k_shot, args.seed, args.tile_size)
    elif algo == "CARD":
        maps, scores = infer_card(args.dataset, args.cls, args.k_shot, args.seed, args.tile_size)
    else:
        raise ValueError(f"Unknown algorithm: {algo}")

    out_npz = Path(args.worker_out)
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_npz, maps=maps, scores=scores)
    print(f"  [worker OK] {algo:12s} | {args.dataset}/{args.cls} | maps={maps.shape} ({out_npz.stat().st_size/1024:.1f} KB)")


# =============================================================================
# Panel Rendering & Contrast Ranking (runs in orchestrator; deletes temp npz)
# =============================================================================

def render_category_panels(dataset: str, cls_name: str, tmp_dir: Path, out_dir: Path, tile_size: int) -> dict | None:
    import cv2
    import numpy as np
    from PIL import Image, ImageDraw
    from sklearn.metrics import average_precision_score

    ds_dir = DATASETS_ROOT / dataset
    with open(ds_dir / "meta.json", "r", encoding="utf-8") as f:
        test_items = json.load(f)["test"][cls_name]

    algo_maps = {}
    algo_scores = {}
    algo_norm_bounds = {}
    for algo in ALGORITHMS:
        npz_path = tmp_dir / f"{algo.replace('+', 'plus')}.npz"
        if not npz_path.is_file():
            raise FileNotFoundError(f"Missing temporary map file: {npz_path}")
        d = np.load(npz_path)
        m = np.nan_to_num(d["maps"].astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        s = np.nan_to_num(d["scores"].astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        algo_maps[algo] = m
        algo_scores[algo] = s
        # Category-wide robust bounds [0.5%, 99.8%] for fair normal vs abnormal color scale
        lo = float(np.percentile(m, 0.5))
        hi = float(np.percentile(m, 99.8))
        if not (math.isfinite(lo) and math.isfinite(hi)) or hi <= lo + 1e-8:
            lo, hi = float(np.min(m)), float(np.max(m)) + 1e-6
        algo_norm_bounds[algo] = (lo, hi)

    cls_out = out_dir / dataset / cls_name
    abn_dir = cls_out / "abnormal"
    nor_dir = cls_out / "normal"
    abn_dir.mkdir(parents=True, exist_ok=True)
    nor_dir.mkdir(parents=True, exist_ok=True)

    col_headers = ["Input", "GT", "WinCLIP+", "AdaptCLIP", "AnomalyDINO", "FoundAD", "CARD (Ours)"]
    pad = 4
    header_h = 26
    n_cols = 7
    panel_w = n_cols * tile_size + (n_cols + 1) * pad
    panel_h = header_h + tile_size + 2 * pad

    contrast_rows = []
    saved_count = 0

    for idx, item in enumerate(test_items):
        img_full = ds_dir / item["img_path"]
        pil_rgb = Image.open(img_full).convert("RGB").resize((tile_size, tile_size), Image.BICUBIC)
        rgb_np = np.asarray(pil_rgb, dtype=np.uint8)

        anom = int(item.get("anomaly", 0))
        mask_rel = item.get("mask_path", "")
        if anom == 1 and mask_rel and (ds_dir / mask_rel).is_file():
            gt_mask = (np.asarray(Image.open(ds_dir / mask_rel).convert("L").resize((tile_size, tile_size), Image.BILINEAR)) > 0).astype(np.uint8)
        else:
            gt_mask = np.zeros((tile_size, tile_size), dtype=np.uint8)

        # GT overlay (green contour + translucent red fill on original image)
        gt_vis = rgb_np.copy()
        if gt_mask.any():
            red = np.zeros_like(gt_vis)
            red[:, :, 0] = 255
            gt_vis = np.where(gt_mask[:, :, None] > 0, (0.45 * gt_vis + 0.55 * red).astype(np.uint8), gt_vis)
            contours, _ = cv2.findContours(gt_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(gt_vis, contours, -1, (0, 255, 0), 2)

        tiles = [rgb_np, gt_vis]
        per_img_aps = {}
        for algo in ALGORITHMS:
            raw_m = algo_maps[algo][idx]
            lo, hi = algo_norm_bounds[algo]
            norm_m = np.clip((raw_m - lo) / (hi - lo + 1e-8), 0.0, 1.0)
            heat_bgr = cv2.applyColorMap((norm_m * 255.0).astype(np.uint8), cv2.COLORMAP_JET)
            heat_rgb = cv2.cvtColor(heat_bgr, cv2.COLOR_BGR2RGB)
            blend = np.clip(0.52 * rgb_np.astype(np.float32) + 0.48 * heat_rgb.astype(np.float32), 0, 255).astype(np.uint8)
            tiles.append(blend)
            if anom == 1 and gt_mask.any() and gt_mask.sum() < gt_mask.size:
                per_img_aps[algo] = float(average_precision_score(gt_mask.ravel(), raw_m.ravel())) * 100.0
            else:
                per_img_aps[algo] = float("nan")

        canvas = Image.new("RGB", (panel_w, panel_h), (255, 255, 255))
        draw = ImageDraw.Draw(canvas)
        for ci, (hdr, tile_np) in enumerate(zip(col_headers, tiles)):
            x0 = pad + ci * (tile_size + pad)
            label = hdr
            if ci >= 2:
                algo = ALGORITHMS[ci - 2]
                ap_v = per_img_aps[algo]
                if not math.isnan(ap_v):
                    label = f"{hdr} (AP:{ap_v:.0f})"
            color = (192, 0, 0) if ci == 6 else (30, 30, 30)
            draw.text((x0 + 4, 5), label, fill=color)
            canvas.paste(Image.fromarray(tile_np), (x0, header_h + pad))

        stem = Path(item["img_path"]).stem
        defect_tag = Path(item["img_path"]).parent.name
        fname = f"{idx:04d}_{defect_tag}_{stem}.png"
        dst = (abn_dir if anom == 1 else nor_dir) / fname
        canvas.save(dst, optimize=True)
        saved_count += 1

        if anom == 1 and not math.isnan(per_img_aps["CARD"]):
            best_base = max(per_img_aps[a] for a in ALGORITHMS[:-1])
            contrast_rows.append(
                {
                    "dataset": dataset,
                    "cls": cls_name,
                    "filename": fname,
                    "rel_img_path": item["img_path"],
                    "png_path": str(dst),
                    "margin_CARD_vs_best_base": round(per_img_aps["CARD"] - best_base, 2),
                    **{f"AP_{a}": round(per_img_aps[a], 2) for a in ALGORITHMS},
                }
            )

    contrast_rows.sort(key=lambda r: r["margin_CARD_vs_best_base"], reverse=True)
    if contrast_rows:
        csv_path = cls_out / "top_contrast_index.csv"
        with open(csv_path, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(contrast_rows[0].keys()))
            w.writeheader()
            w.writerows(contrast_rows)

        # Build a clean top-6 vertical contact sheet for instant visual selection
        top_imgs = [Image.open(r["png_path"]) for r in contrast_rows[:6]]
        sheet = Image.new("RGB", (panel_w, sum(im.height for im in top_imgs)), (255, 255, 255))
        y = 0
        for im in top_imgs:
            sheet.paste(im, (0, y))
            y += im.height
            im.close()
        sheet.save(cls_out / "summary_top6.png", optimize=True)

    print(
        f"  [rendered] {dataset}/{cls_name}: {saved_count} PNGs "
        f"(abnormal={len(contrast_rows)}, normal={saved_count - len(contrast_rows)}) -> {cls_out}"
    )
    return contrast_rows[0] if contrast_rows else None


def run_orchestrator(args):
    from PIL import Image

    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    tmp_root = out_root / "_tmp_maps"
    script_path = Path(__file__).resolve()

    top1_rows = []
    t_all = time.time()

    # Expand any bare dataset names (e.g. "Power_box") into all classes from meta.json
    expanded_targets = []
    for target in args.targets:
        if "/" in target:
            expanded_targets.append(target)
        else:
            meta_p = DATASETS_ROOT / target / "meta.json"
            if not meta_p.is_file():
                raise ValueError(f"Target must be '<dataset>/<class>' or a valid dataset name with meta.json, got: {target}")
            ds_classes = list(json.loads(meta_p.read_text(encoding="utf-8"))["test"].keys())
            for c in ds_classes:
                expanded_targets.append(f"{target}/{c}")

    for target in expanded_targets:
        ds, cls_name = target.split("/", 1)
        cls_out = out_root / ds / cls_name
        done_marker = cls_out / "top_contrast_index.csv"
        if args.resume and done_marker.is_file():
            print(f"\n[SKIP-RESUME] {ds}/{cls_name} already rendered at {cls_out}")
            with open(done_marker, "r", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            if rows:
                top1_rows.append(rows[0])
            continue

        print(f"\n================ Qualitative Heatmaps: {ds}/{cls_name} ({args.k_shot}-shot, seed={args.seed}) ================")
        cls_tmp = tmp_root / ds / cls_name
        cls_tmp.mkdir(parents=True, exist_ok=True)

        ok = True
        for algo in ALGORITHMS:
            py_exe = ENV_PYTHON[algo]
            npz_out = cls_tmp / f"{algo.replace('+', 'plus')}.npz"
            cmd = [
                str(py_exe),
                str(script_path),
                "--worker",
                algo,
                "--worker_out",
                str(npz_out),
                "--dataset",
                ds,
                "--cls",
                cls_name,
                "--k_shot",
                str(args.k_shot),
                "--seed",
                str(args.seed),
                "--tile_size",
                str(args.tile_size),
            ]
            proc = subprocess.run(
                cmd,
                cwd=str(REPO_DIR[algo]),
                env=build_conda_subprocess_env(py_exe),
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            if proc.returncode != 0 or not npz_out.is_file():
                print(f"  [FAIL] {algo} on {ds}/{cls_name} (rc={proc.returncode})")
                ok = False
                break

        if ok:
            best_row = render_category_panels(ds, cls_name, cls_tmp, out_root, args.tile_size)
            if best_row is not None:
                top1_rows.append(best_row)

        # Immediately remove temporary raw anomaly maps so ONLY PNG panels remain on disk
        shutil.rmtree(cls_tmp, ignore_errors=True)
        gc.collect()

    shutil.rmtree(tmp_root, ignore_errors=True)

    # Combine 1 top-contrast sample from each finished target into an instant showcase
    if len(top1_rows) >= 2:
        imgs = [Image.open(r["png_path"]) for r in top1_rows if Path(r["png_path"]).is_file()]
        if imgs:
            w = max(im.width for im in imgs)
            h = sum(im.height for im in imgs)
            showcase = Image.new("RGB", (w, h), (255, 255, 255))
            y = 0
            for im in imgs:
                showcase.paste(im, (0, y))
                y += im.height
                im.close()
            if list(args.targets) == list(DEFAULT_TARGETS):
                showcase_name = "all_7ds_top1_showcase.png"
            else:
                first_ds = args.targets[0].split("/", 1)[0]
                showcase_name = f"showcase_{first_ds}.png"
            showcase_path = out_root / showcase_name
            showcase.save(showcase_path, optimize=True)
            print(f"\nSaved {len(imgs)}-target top-1 showcase figure: {showcase_path}")

    print(f"\nAll qualitative heatmaps finished in {time.time() - t_all:.1f}s -> {out_root}")


def main():
    parser = argparse.ArgumentParser("Generate targeted qualitative heatmap comparison panels (PNG only)")
    parser.add_argument("--targets", nargs="+", default=DEFAULT_TARGETS)
    parser.add_argument("--k_shot", type=int, default=4)
    parser.add_argument("--seed", type=int, default=10)
    parser.add_argument("--tile_size", type=int, default=256)
    parser.add_argument("--out_root", type=str, default=str(DEFAULT_OUT_ROOT))
    parser.add_argument("--resume", action="store_true", default=True)
    parser.add_argument("--no_resume", dest="resume", action="store_false")
    parser.add_argument("--worker", type=str, default=None, choices=ALGORITHMS)
    parser.add_argument("--worker_out", type=str, default=None)
    parser.add_argument("--dataset", type=str, default=None)
    parser.add_argument("--cls", type=str, default=None)
    args = parser.parse_args()

    if args.worker is not None:
        run_worker(args)
    else:
        run_orchestrator(args)


if __name__ == "__main__":
    main()
