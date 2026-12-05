r"""Standardized efficiency benchmark for the 5 comparison FSAD methods + CARD-Lite.

Measures apples-to-apples computational efficiency in isolated Conda subprocesses
(ensuring 100% clean GPU VRAM isolation per algorithm without re-running full
multi-dataset evaluations or retraining any model):
  1. WinCLIP+    (CVPR 2023) -> E:\env\miniconda\envs\winclip+\python.exe
  2. AdaptCLIP   (2025)      -> E:\env\miniconda\Hold_temporarily\envs\Adaptclip\python.exe
  3. AnomalyDINO (WACV 2025) -> E:\env\miniconda\Hold_temporarily\envs\DictAS_SubspaceAD_AnomalyDINO\python.exe
  4. FoundAD     (ICLR 2026) -> E:\env\miniconda\Hold_temporarily\envs\DictAS_SubspaceAD_AnomalyDINO\python.exe
  5. CARD        (Ours)      -> E:\env\miniconda\Hold_temporarily\envs\Adaptclip\python.exe
  6. CARD-Lite   (Ours)      -> E:\env\miniconda\Hold_temporarily\envs\Adaptclip\python.exe

Metrics reported per (algorithm, k_shot):
  - Total Params (M) & Trainable / Adapter Params (M) & Adapter Weight Size (MB)
  - Target-Domain Adaptation / Training Time (s): 0 for all except FoundAD
    (automatically aggregated from saved FoundAD train_meta.json logs)
  - Reference Bank Build Time (ms) for k normal reference images
  - Single-Image Pure Inference Latency (ms/img, batch=1, mean ± std) & FPS
    (preloaded tensors -> GPU transfer + forward + matching + postprocessing,
     synchronized with torch.cuda.synchronize() after warmup)
  - Peak GPU VRAM (GB) via torch.cuda.max_memory_allocated()

Usage:
  python models_test/benchmark_efficiency.py
  python models_test/benchmark_efficiency.py --shots 1 4 --warmup 10 --runs 50
  python models_test/benchmark_efficiency.py --algorithms CARD CARD-Lite --shots 4
"""
from __future__ import annotations

import argparse
import csv
import datetime
import gc
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

# =============================================================================
# Paths & Environment Configuration (aligned with run_comparison_baselines.py)
# =============================================================================

WORKSPACE_ROOT = Path(r"E:\projects\FSAD\AdaptCLIP_old")
DATASETS_ROOT = Path(r"E:\projects\datasets")
OUT_ROOT = (
    WORKSPACE_ROOT
    / "Reference"
    / "comparison-algorithm_results"
    / "efficiency_benchmark"
)

ALL_ALGORITHMS = [
    "WinCLIP+",
    "AdaptCLIP",
    "AnomalyDINO",
    "FoundAD",
    "CARD",
    "CARD-Lite",
]

SEVEN_DATASETS = ["mvtec", "Visa", "BTAD", "MPDD", "SDD", "DTD", "part_glass"]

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
    "CARD-Lite": Path(r"E:\env\miniconda\Hold_temporarily\envs\Adaptclip\python.exe"),
}

REPO_DIR = {
    "WinCLIP+": Path(r"E:\projects\FSAD\WinCLIP+"),
    "AdaptCLIP": WORKSPACE_ROOT,
    "AnomalyDINO": Path(r"E:\projects\FSAD\AnomalyDINO"),
    "FoundAD": Path(r"E:\projects\FSAD\FoundAD"),
    "CARD": WORKSPACE_ROOT,
    "CARD-Lite": WORKSPACE_ROOT,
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


# =============================================================================
# Shared Utilities
# =============================================================================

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


def count_params(*modules) -> int:
    seen = set()
    total = 0
    for m in modules:
        if m is None:
            continue
        for p in m.parameters():
            pid = id(p)
            if pid not in seen:
                seen.add(pid)
                total += p.numel()
    return total


def count_param_bytes(*modules) -> int:
    seen = set()
    total = 0
    for m in modules:
        if m is None:
            continue
        for p in m.parameters():
            pid = id(p)
            if pid not in seen:
                seen.add(pid)
                total += p.numel() * p.element_size()
    return total


def load_category_samples(dataset: str, cls_name: str, k_shot: int, seed: int, n_needed: int):
    """Load real reference & query image paths using official AdaptCLIP sampling."""
    import torch

    ds_dir = DATASETS_ROOT / dataset
    meta_path = ds_dir / "meta.json"
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    test_meta = meta["test"]
    if cls_name not in test_meta:
        cls_name = sorted(test_meta.keys())[0]
    train_meta = meta.get("train") or test_meta
    train_pool = [
        x for x in train_meta.get(cls_name, []) if int(x.get("anomaly", 0)) == 0
    ] or train_meta.get(cls_name, [])

    torch.manual_seed(seed)
    ref_idxs = torch.randint(0, len(train_pool), (k_shot,)).tolist()
    ref_paths = [str(ds_dir / train_pool[i]["img_path"]) for i in ref_idxs]

    test_items = test_meta[cls_name]
    query_paths = [str(ds_dir / test_items[i % len(test_items)]["img_path"]) for i in range(n_needed)]
    return cls_name, ref_paths, query_paths


def read_foundad_train_times(dataset: str, k_shot: int, seed: int) -> dict:
    """Read exact recorded FoundAD target-domain training time from train_meta.json."""
    root = WEIGHTS["FoundAD"]["predictor_root"]
    cur_meta = root / dataset / f"{k_shot}shot_seed{seed}" / "train_meta.json"
    cur_sec = None
    if cur_meta.is_file():
        with open(cur_meta, "r", encoding="utf-8") as f:
            cur_sec = float(json.load(f).get("total_elapsed_sec", 0.0))

    all_secs = []
    for ds in SEVEN_DATASETS:
        for s in (10, 20, 30):
            mp = root / ds / f"{k_shot}shot_seed{s}" / "train_meta.json"
            if mp.is_file():
                try:
                    with open(mp, "r", encoding="utf-8") as f:
                        v = json.load(f).get("total_elapsed_sec")
                    if v is not None:
                        all_secs.append(float(v))
                except Exception:
                    pass
    avg_7ds = sum(all_secs) / len(all_secs) if all_secs else cur_sec
    return {
        "target_train_time_cur_ds_s": round(cur_sec, 2) if cur_sec is not None else None,
        "target_train_time_7ds_avg_s": round(avg_7ds, 2) if avg_7ds is not None else None,
        "target_train_meta_count": len(all_secs),
    }


def summarize_timings(ms_list: list[float]) -> tuple[float, float, float]:
    import numpy as np

    arr = np.asarray(ms_list, dtype=np.float64)
    mean_ms = float(arr.mean())
    std_ms = float(arr.std(ddof=1)) if arr.size > 1 else 0.0
    fps = 1000.0 / mean_ms if mean_ms > 0 else 0.0
    return mean_ms, std_ms, fps


def gpu_info() -> dict:
    import torch

    if not torch.cuda.is_available():
        return {"device": "cpu", "torch_version": torch.__version__}
    return {
        "device": torch.cuda.get_device_name(0),
        "vram_total_gb": round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2),
        "torch_version": torch.__version__,
    }


# =============================================================================
# Per-Algorithm Workers (each runs in its dedicated Conda environment)
# =============================================================================

def bench_winclip(dataset: str, cls_name: str, k_shot: int, seed: int, warmup: int, runs: int) -> dict:
    import torch
    import torch.nn.functional as F
    import torchvision.transforms as transforms
    from PIL import Image

    repo = REPO_DIR["WinCLIP+"]
    sys.path.insert(0, str(repo))
    from eval_comparison_winclip import harmonic_aggregation_fast
    from reproduce_WinCLIP import CLIP_AD, compute_score, compute_sim, few_shot, prepare_text_future

    device = "cuda" if torch.cuda.is_available() else "cpu"
    img_size = 240
    patch_size = 16
    cls_name, ref_paths, query_paths = load_category_samples(dataset, cls_name, k_shot, seed, warmup + runs)

    if device == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    model = CLIP_AD("ViT-B-16-plus-240", pretrained=str(WEIGHTS["WinCLIP+"]["pretrained"]))
    model.to(device).eval()

    preprocess = model.preprocess
    preprocess.transforms[0] = transforms.Resize(
        size=(img_size, img_size),
        interpolation=transforms.InterpolationMode.BICUBIC,
        max_size=None,
        antialias=None,
    )
    preprocess.transforms[1] = transforms.CenterCrop(size=(img_size, img_size))

    ref_tensors = [preprocess(Image.open(p).convert("RGB")).unsqueeze(0) for p in ref_paths]
    query_tensors = [preprocess(Image.open(p).convert("RGB")).unsqueeze(0) for p in query_paths]

    total_p = count_params(model)
    trainable_p = 0
    adapter_mb = 0.0

    with torch.no_grad():
        normal_text_feats, abnormal_text_feats = prepare_text_future(model, [cls_name])
        txt_cat_single = torch.cat((normal_text_feats, abnormal_text_feats), dim=1).permute(0, 2, 1)

        # Reference bank build time
        if device == "cuda":
            torch.cuda.synchronize()
        t_ref0 = time.perf_counter()
        l_list, m_list, p_list = [], [], []
        for rt in ref_tensors:
            lt, mt, pt, _, _, _ = model.encode_image(rt.to(device), patch_size)
            l_list.append(lt[0])
            m_list.append(mt[0])
            p_list.append(pt[0])
        large_mem = {cls_name: torch.cat(l_list, dim=0)}
        mid_mem = {cls_name: torch.cat(m_list, dim=0)}
        patch_mem = {cls_name: torch.cat(p_list, dim=0)}
        if device == "cuda":
            torch.cuda.synchronize()
        ref_build_ms = (time.perf_counter() - t_ref0) * 1000.0

        def step_one(qt):
            images = qt.to(device)
            b, _, h, w = images.shape
            lt, mt, pt, ct, l_scale, m_scale = model.encode_image(images, patch_size)
            z0 = compute_score(ct.clone(), txt_cat_single.clone())[:, 0, 1]
            l_sim = compute_sim(lt.clone(), txt_cat_single.clone())[:, :, 1]
            m_sim = compute_sim(mt.clone(), txt_cat_single.clone())[:, :, 1]
            l_sc = harmonic_aggregation_fast((b, h // patch_size, w // patch_size), l_sim, l_scale).to(device)
            m_sc = harmonic_aggregation_fast((b, h // patch_size, w // patch_size), m_sim, m_scale).to(device)
            zs_map = torch.nan_to_num(
                3.0 / (1.0 / l_sc + 1.0 / m_sc + 1.0 / z0.unsqueeze(1).unsqueeze(1)),
                nan=0.0, posinf=0.0, neginf=0.0,
            ).unsqueeze(1)
            ml = few_shot(large_mem, lt, [cls_name])
            mm = few_shot(mid_mem, mt, [cls_name])
            mp = few_shot(patch_mem, pt, [cls_name])
            ml = harmonic_aggregation_fast((b, h // patch_size, w // patch_size), ml, l_scale).to(device)
            mm = harmonic_aggregation_fast((b, h // patch_size, w // patch_size), mm, m_scale).to(device)
            mp = mp.reshape((b, h // patch_size, w // patch_size)).to(device)
            fs_sc = torch.nan_to_num((ml + mm + mp) / 3.0, nan=0.0, posinf=0.0, neginf=0.0)
            cmap = F.interpolate((zs_map + fs_sc.unsqueeze(1)).float(), size=(h, w), mode="bilinear", align_corners=False)
            cscore = (z0 + fs_sc.amax(dim=(1, 2))) / 2.0
            return cmap, cscore

        for i in range(warmup):
            _ = step_one(query_tensors[i])
        if device == "cuda":
            torch.cuda.synchronize()
            peak_total_gb = torch.cuda.max_memory_allocated() / (1024**3)
            torch.cuda.reset_peak_memory_stats()
        else:
            peak_total_gb = 0.0

        latencies = []
        for i in range(warmup, warmup + runs):
            if device == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            _ = step_one(query_tensors[i])
            if device == "cuda":
                torch.cuda.synchronize()
            latencies.append((time.perf_counter() - t0) * 1000.0)

        peak_infer_gb = torch.cuda.max_memory_allocated() / (1024**3) if device == "cuda" else 0.0

    mean_ms, std_ms, fps = summarize_timings(latencies)
    return {
        "algorithm": "WinCLIP+",
        "backbone": "CLIP ViT-B/16+ (240)",
        "resolution": "240×240",
        "dataset": dataset,
        "cls_name": cls_name,
        "k_shot": k_shot,
        "total_params_M": round(total_p / 1e6, 2),
        "trainable_params_M": round(trainable_p / 1e6, 2),
        "adapter_weight_MB": round(adapter_mb, 2),
        "target_train_time_s": 0.0,
        "ref_build_ms": round(ref_build_ms, 2),
        "infer_ms_mean": round(mean_ms, 2),
        "infer_ms_std": round(std_ms, 2),
        "fps": round(fps, 2),
        "peak_vram_gb": round(max(peak_infer_gb, peak_total_gb), 2),
        "peak_vram_infer_gb": round(peak_infer_gb, 2),
        "gpu": gpu_info(),
    }


def bench_adaptclip(dataset: str, cls_name: str, k_shot: int, seed: int, warmup: int, runs: int) -> dict:
    import torch
    from PIL import Image

    sys.path.insert(0, str(WORKSPACE_ROOT))
    import adaptcliplib
    from adaptcliplib import PQAdapter, TextualAdapter, VisualAdapter, fusion_fun
    from eval_comparison_adaptclip import gpu_gaussian_filter
    from tools import get_transform

    device = "cuda" if torch.cuda.is_available() else "cpu"
    image_size = 518
    features_list = [6, 12, 18, 24]
    dpam_layer = 20
    cls_name, ref_paths, query_paths = load_category_samples(dataset, cls_name, k_shot, seed, warmup + runs)

    if device == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    ckpt_path = (
        WEIGHTS["AdaptCLIP"]["train_on_visa"]
        if dataset.lower() == "mvtec"
        else WEIGHTS["AdaptCLIP"]["train_on_mvtec"]
    )
    model, _ = adaptcliplib.load(str(WEIGHTS["AdaptCLIP"]["pretrained_backbone"]), device=device)
    model.visual.DAPM_replace(DPAM_layer=dpam_layer)
    textual_learner = TextualAdapter(model.to("cpu"), image_size, 12)
    visual_learner = VisualAdapter(image_size, 14, input_dim=768, reduction=4)
    pq_learner = PQAdapter(image_size, 14, context=True, input_dim=768, mid_dim=128, layers_num=4)

    ckpt = torch.load(str(ckpt_path), map_location="cpu")
    textual_learner.load_state_dict(ckpt["textual_learner"])
    visual_learner.load_state_dict(ckpt["visual_learner"])
    pq_learner.load_state_dict(ckpt["pq_learner"])
    del ckpt

    model.to(device).eval()
    textual_learner.to(device).eval()
    visual_learner.to(device).eval()
    pq_learner.to(device).eval()

    total_p = count_params(model, textual_learner, visual_learner, pq_learner)
    trainable_p = count_params(textual_learner, visual_learner, pq_learner)
    adapter_mb = count_param_bytes(textual_learner, visual_learner, pq_learner) / (1024**2)

    preprocess, _ = get_transform(image_size=image_size)
    ref_tensors = [preprocess(Image.open(p).convert("RGB")) for p in ref_paths]
    query_tensors = [preprocess(Image.open(p).convert("RGB")).unsqueeze(0) for p in query_paths]

    with torch.no_grad():
        textual_learner.prepare_static_text_feature(model)
        static_text_features = textual_learner.static_text_features
        learned_prompts, tokenized_prompts = textual_learner()
        learned_text_features = model.encode_text_learn(learned_prompts, tokenized_prompts).float()

        if device == "cuda":
            torch.cuda.synchronize()
        t_ref0 = time.perf_counter()
        ref_batch = torch.stack(ref_tensors, dim=0).to(device)
        img_mem, patch_mems = model.encode_image(ref_batch, features_list, DPAM_layer=dpam_layer)
        prompt_feats = img_mem.unsqueeze(0).contiguous()
        prompt_patch_feats = [pm.unsqueeze(0).contiguous() for pm in patch_mems]
        if device == "cuda":
            torch.cuda.synchronize()
        ref_build_ms = (time.perf_counter() - t_ref0) * 1000.0

        def step_one(qt):
            q_img = qt.to(device)
            q_f, q_pf = model.encode_image(q_img, features_list, DPAM_layer=dpam_layer)
            g_vl, l_vl = visual_learner(q_f, q_pf, static_text_features)
            g_tl, l_tl = textual_learner.compute_global_local_score(q_f, q_pf, learned_text_features)
            g_pq, l_pq_list, align_list = pq_learner(q_f, q_pf, prompt_feats, prompt_patch_feats)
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
            imax = pmap.view(1, -1).max(dim=1).values
            ipred = fusion_fun(
                [g_vl.softmax(-1)[:, 1], g_tl.softmax(-1)[:, 1], g_pq_s],
                fusion_type="average_mean",
            )
            ipred = fusion_fun([ipred, imax], fusion_type="harmonic_mean")
            return pmap, ipred

        for i in range(warmup):
            _ = step_one(query_tensors[i])
        if device == "cuda":
            torch.cuda.synchronize()
            peak_total_gb = torch.cuda.max_memory_allocated() / (1024**3)
            torch.cuda.reset_peak_memory_stats()
        else:
            peak_total_gb = 0.0

        latencies = []
        for i in range(warmup, warmup + runs):
            if device == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            _ = step_one(query_tensors[i])
            if device == "cuda":
                torch.cuda.synchronize()
            latencies.append((time.perf_counter() - t0) * 1000.0)

        peak_infer_gb = torch.cuda.max_memory_allocated() / (1024**3) if device == "cuda" else 0.0

    mean_ms, std_ms, fps = summarize_timings(latencies)
    return {
        "algorithm": "AdaptCLIP",
        "backbone": "CLIP ViT-L/14@336",
        "resolution": "518×518",
        "dataset": dataset,
        "cls_name": cls_name,
        "k_shot": k_shot,
        "total_params_M": round(total_p / 1e6, 2),
        "trainable_params_M": round(trainable_p / 1e6, 2),
        "adapter_weight_MB": round(adapter_mb, 2),
        "target_train_time_s": 0.0,
        "ref_build_ms": round(ref_build_ms, 2),
        "infer_ms_mean": round(mean_ms, 2),
        "infer_ms_std": round(std_ms, 2),
        "fps": round(fps, 2),
        "peak_vram_gb": round(max(peak_infer_gb, peak_total_gb), 2),
        "peak_vram_infer_gb": round(peak_infer_gb, 2),
        "gpu": gpu_info(),
    }


def bench_anomalydino(dataset: str, cls_name: str, k_shot: int, seed: int, warmup: int, runs: int) -> dict:
    import numpy as np
    import torch
    import torch.nn.functional as F

    repo = REPO_DIR["AnomalyDINO"]
    sys.path.insert(0, str(repo))
    from eval_comparison_anomalydino import (
        OfflineDINOv2Wrapper,
        _load_rgb_np,
        cosine_1nn_distance_gpu,
        get_preprocess_flags,
    )
    from src.post_eval import mean_top1p
    from src.utils import augment_image, dists2map

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    resolution = 448
    eval_hw = (518, 518)
    cls_name, ref_paths, query_paths = load_category_samples(dataset, cls_name, k_shot, seed, warmup + runs)

    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    model = OfflineDINOv2Wrapper(
        model_name="dinov2_vits14",
        checkpoint_path=str(WEIGHTS["AnomalyDINO"]["checkpoint"]),
        device=device,
        smaller_edge_size=resolution,
    )
    masking_map, rotation_map = get_preprocess_flags(dataset, [cls_name], "agnostic")
    use_masking = masking_map[cls_name]
    use_rotation = rotation_map[cls_name]

    total_p = count_params(model.model)
    trainable_p = 0
    adapter_mb = 0.0

    ref_rgb = [_load_rgb_np(p) for p in ref_paths]
    query_prepared = [model.prepare_image(_load_rgb_np(p)) for p in query_paths]

    with torch.inference_mode():
        if device.type == "cuda":
            torch.cuda.synchronize()
        t_ref0 = time.perf_counter()
        bank_parts = []
        for img_ref in ref_rgb:
            aug_imgs = augment_image(img_ref) if use_rotation else [img_ref]
            prepared = [model.prepare_image(a) for a in aug_imgs]
            ref_tensors = [p[0] for p in prepared]
            feats_list = model.extract_features_batch(ref_tensors)
            cat_f = np.concatenate(feats_list, axis=0).astype(np.float32)
            bank_parts.append(F.normalize(torch.from_numpy(cat_f).to(device), dim=-1))
        bank = torch.cat(bank_parts, dim=0)
        if device.type == "cuda":
            torch.cuda.synchronize()
        ref_build_ms = (time.perf_counter() - t_ref0) * 1000.0

        def step_one(q_tensor, grid_sz):
            feats = model.extract_features(q_tensor)
            if use_masking:
                mask2 = model.compute_background_mask(feats, grid_sz, threshold=10, masking_type=True)
            else:
                mask2 = np.ones(feats.shape[0], dtype=bool)
            out_d = np.zeros(mask2.shape[0], dtype=np.float32)
            valid = feats[mask2].astype(np.float32)
            if valid.shape[0] > 0:
                q_norm = F.normalize(torch.from_numpy(valid).to(device), dim=-1)
                dists = cosine_1nn_distance_gpu(q_norm, bank)
                out_d[mask2] = dists.cpu().numpy()
            iscore = float(mean_top1p(out_d))
            amap = dists2map(out_d.reshape(grid_sz), eval_hw)
            return amap, iscore

        for i in range(warmup):
            _ = step_one(*query_prepared[i])
        if device.type == "cuda":
            torch.cuda.synchronize()
            peak_total_gb = torch.cuda.max_memory_allocated() / (1024**3)
            torch.cuda.reset_peak_memory_stats()
        else:
            peak_total_gb = 0.0

        latencies = []
        for i in range(warmup, warmup + runs):
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            _ = step_one(*query_prepared[i])
            if device.type == "cuda":
                torch.cuda.synchronize()
            latencies.append((time.perf_counter() - t0) * 1000.0)

        peak_infer_gb = torch.cuda.max_memory_allocated() / (1024**3) if device.type == "cuda" else 0.0

    mean_ms, std_ms, fps = summarize_timings(latencies)
    return {
        "algorithm": "AnomalyDINO",
        "backbone": "DINOv2 ViT-S/14",
        "resolution": "448×448",
        "dataset": dataset,
        "cls_name": cls_name,
        "k_shot": k_shot,
        "total_params_M": round(total_p / 1e6, 2),
        "trainable_params_M": round(trainable_p / 1e6, 2),
        "adapter_weight_MB": round(adapter_mb, 2),
        "target_train_time_s": 0.0,
        "ref_build_ms": round(ref_build_ms, 2),
        "infer_ms_mean": round(mean_ms, 2),
        "infer_ms_std": round(std_ms, 2),
        "fps": round(fps, 2),
        "peak_vram_gb": round(max(peak_infer_gb, peak_total_gb), 2),
        "peak_vram_infer_gb": round(peak_infer_gb, 2),
        "gpu": gpu_info(),
    }


def bench_foundad(dataset: str, cls_name: str, k_shot: int, seed: int, warmup: int, runs: int) -> dict:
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

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    eval_hw = (518, 518)
    cls_name, _, query_paths = load_category_samples(dataset, cls_name, k_shot, seed, warmup + runs)

    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    pred_ckpt = (
        WEIGHTS["FoundAD"]["predictor_root"]
        / dataset
        / f"{k_shot}shot_seed{seed}"
        / "predictor_step2000.pth"
    )
    predictor, meta = load_trained_predictor(pred_ckpt, device)
    enc = load_offline_dinov2_vitl14(str(WEIGHTS["FoundAD"]["backbone"]), device)
    crop_size = int(meta["crop_size"])
    n_layer = int(meta["n_layer"])
    feat_normed = bool(meta.get("feat_normed", False))
    k_top = get_k_top(dataset, 10, 6)

    total_p = count_params(enc, predictor)
    trainable_p = count_params(predictor)
    adapter_mb = count_param_bytes(predictor) / (1024**2)

    test_tf = transforms.Compose(build_base_transform(crop_size))
    query_tensors = [test_tf(Image.open(p).convert("RGB")).unsqueeze(0) for p in query_paths]

    with torch.inference_mode():
        def step_one(qt):
            t_img = qt.to(device, non_blocking=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                h = extract_dinov2_intermediate(enc, t_img, n_layer=n_layer, feat_normed=feat_normed)
                p = predictor(h)
            patch_err = F.mse_loss(h.float(), p.float(), reduction="none").mean(dim=2)
            h_grid = int(math.isqrt(patch_err.shape[1]))
            iscore = torch.topk(patch_err, min(k_top, patch_err.shape[1]), dim=1).values.mean(dim=1)
            pmap = F.interpolate(
                patch_err.view(-1, 1, h_grid, h_grid),
                size=eval_hw,
                mode="bilinear",
                align_corners=False,
            ).squeeze(1)
            return pmap, iscore

        for i in range(warmup):
            _ = step_one(query_tensors[i])
        if device.type == "cuda":
            torch.cuda.synchronize()
            peak_total_gb = torch.cuda.max_memory_allocated() / (1024**3)
            torch.cuda.reset_peak_memory_stats()
        else:
            peak_total_gb = 0.0

        latencies = []
        for i in range(warmup, warmup + runs):
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            _ = step_one(query_tensors[i])
            if device.type == "cuda":
                torch.cuda.synchronize()
            latencies.append((time.perf_counter() - t0) * 1000.0)

        peak_infer_gb = torch.cuda.max_memory_allocated() / (1024**3) if device.type == "cuda" else 0.0

    train_info = read_foundad_train_times(dataset, k_shot, seed)
    mean_ms, std_ms, fps = summarize_timings(latencies)
    return {
        "algorithm": "FoundAD",
        "backbone": "DINOv2 ViT-L/14",
        "resolution": f"{crop_size}×{crop_size}",
        "dataset": dataset,
        "cls_name": cls_name,
        "k_shot": k_shot,
        "total_params_M": round(total_p / 1e6, 2),
        "trainable_params_M": round(trainable_p / 1e6, 2),
        "adapter_weight_MB": round(adapter_mb, 2),
        "target_train_time_s": train_info["target_train_time_7ds_avg_s"],
        "target_train_time_cur_ds_s": train_info["target_train_time_cur_ds_s"],
        "ref_build_ms": 0.0,
        "infer_ms_mean": round(mean_ms, 2),
        "infer_ms_std": round(std_ms, 2),
        "fps": round(fps, 2),
        "peak_vram_gb": round(max(peak_infer_gb, peak_total_gb), 2),
        "peak_vram_infer_gb": round(peak_infer_gb, 2),
        "gpu": gpu_info(),
    }


def bench_card(dataset: str, cls_name: str, k_shot: int, seed: int, warmup: int, runs: int, lite: bool = False) -> dict:
    """Benchmark CARD (O15 + P14 + DINOv2) or CARD-Lite (single-weight P14 ONLY + DINOv2)."""
    import torch
    from PIL import Image

    sys.path.insert(0, str(WORKSPACE_ROOT))
    sys.path.insert(0, str(WORKSPACE_ROOT / "models_test"))

    import adaptcliplib
    from adaptcliplib import PQAdapter, TextualAdapter, VisualAdapter, fusion_fun
    from branch_diagnostics_utils import smooth_maps
    from cra_model import ContextResidualAggregation, PQAResidualHook
    from dino_align_model import (
        encode_dino_patches,
        fuse_values,
        grid_to_map_and_score,
        knn1_cosine_distance_grid,
        load_frozen_dinov2,
        resolve_dino_layers,
    )
    from eval_comparison_experiment_v import ExperimentVBundle, _safe_harmonic_mean
    from h_inference import select_score
    from q_refaug_tta_model import apply_view, invert_view, resolve_query_views, resolve_ref_views
    from rma_model import ReferenceMatchingAdapter
    from tools import get_transform

    device = "cuda" if torch.cuda.is_available() else "cpu"
    image_size = 518
    features_list = [6, 12, 18, 24]
    dpam_layer = 20
    ref_views = resolve_ref_views("d4")
    query_views = resolve_query_views("hflip")
    dino_layers = resolve_dino_layers("midhigh4")
    cls_name, ref_paths, query_paths = load_category_samples(dataset, cls_name, k_shot, seed, warmup + runs)

    w_cfg = WEIGHTS["CARD"]
    src_key = "train_on_visa" if dataset.lower() == "mvtec" else "train_on_mvtec"
    src_ckpts = w_cfg[src_key]

    if device == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    preprocess, _ = get_transform(image_size=image_size)
    ref_tensors = [preprocess(Image.open(p).convert("RGB")) for p in ref_paths]
    query_tensors = [preprocess(Image.open(p).convert("RGB")).unsqueeze(0) for p in query_paths]

    if not lite:
        # Full CARD: CLIP + O15 + P14 + DINOv2
        bundle = ExperimentVBundle(
            h_checkpoint=src_ckpts["H"],
            o_checkpoint=src_ckpts["O"],
            p_checkpoint=src_ckpts["P"],
            pretrained_model=w_cfg["pretrained_backbone"],
            dino_checkpoint=w_cfg["dino_checkpoint"],
            dino_layers=dino_layers,
            image_size=image_size,
            sigma=4,
            features_list=features_list,
            device=device,
        )
        o_mods = (bundle.o_textual, bundle.o_visual, bundle.o_pq, bundle.o_rma, bundle.o_cra)
        p_mods = (bundle.p_textual, bundle.p_visual, bundle.p_pq, bundle.p_rma, bundle.p_cra)
        total_p = count_params(bundle.clip_model, bundle.dino_model, *o_mods, *p_mods)
        trainable_p = count_params(*o_mods, *p_mods)
        adapter_mb = count_param_bytes(*o_mods, *p_mods) / (1024**2)

        def encode_clip(x):
            return bundle.encode_clip(x)

        def encode_dino(x):
            return bundle.encode_dino(x, use_fp16=True)

        def clip_branch_step(cf, cp, pf, pp, path_list):
            o_score = bundle.predict_o_score_encoded(cf, cp, pf, pp, path_list)
            p_map = bundle.predict_p_map_encoded(cf, cp, pf, pp, path_list)
            return p_map, o_score

        w_image, w_pixel = 0.20, 0.20
        cleanup_fn = bundle.close
    else:
        # CARD-Lite: CLIP + single-weight P14 ONLY (NO O15 loaded!) + DINOv2
        clip_model, _ = adaptcliplib.load(str(w_cfg["pretrained_backbone"]), device=device)
        clip_model.visual.DAPM_replace(DPAM_layer=dpam_layer)
        clip_model.to(device).eval().requires_grad_(False)

        p_payload = torch.load(src_ckpts["P"], map_location="cpu", weights_only=True)
        p_cand = p_payload["candidate"]
        p_spec = p_payload.get("model_spec")
        if p_spec is None:
            h_meta = torch.load(src_ckpts["H"], map_location="cpu", weights_only=True)
            p_spec = h_meta["model_spec"]
            del h_meta

        def _make_proxy():
            def token_embedding(tokens):
                with torch.no_grad():
                    return clip_model.token_embedding(tokens.to(clip_model.token_embedding.weight.device)).detach().cpu()
            return SimpleNamespace(
                transformer=clip_model.transformer,
                ln_final=clip_model.ln_final,
                token_embedding=token_embedding,
            )

        p_textual = TextualAdapter(_make_proxy(), image_size, 12)
        p_visual = VisualAdapter(image_size, 14, input_dim=768, reduction=4)
        p_pq = PQAdapter(image_size, 14, context=True, input_dim=768, mid_dim=128, layers_num=4)
        p_rma = ReferenceMatchingAdapter(**p_spec)
        p_cra = ContextResidualAggregation(dim=768, layers=4, kernel=3)

        p_textual.load_state_dict(p_cand["textual_learner"], strict=True)
        p_visual.load_state_dict(p_cand["visual_learner"], strict=True)
        p_pq.load_state_dict(p_cand["pq_learner"], strict=True)
        p_rma.load_state_dict(p_cand["rma"], strict=True)
        p_cra.load_state_dict(p_cand["cra"], strict=True)
        del p_payload, p_cand

        p_mods = (p_textual, p_visual, p_pq, p_rma, p_cra)
        for m in p_mods:
            m.to(device).eval().requires_grad_(False)
        p_textual.prepare_static_text_feature(clip_model)
        with torch.no_grad():
            ctx, tok = p_textual()
            p_text = clip_model.encode_text_learn(ctx, tok).float()
        p_hook = PQAResidualHook(p_pq, p_cra)
        dino_model = load_frozen_dinov2(w_cfg["dino_checkpoint"], device=device, image_size=image_size)

        total_p = count_params(clip_model, dino_model, *p_mods)
        trainable_p = count_params(*p_mods)
        adapter_mb = count_param_bytes(*p_mods) / (1024**2)

        def encode_clip(x):
            return clip_model.encode_image(x.to(device), features_list, DPAM_layer=dpam_layer)

        def encode_dino(x):
            return encode_dino_patches(dino_model, x, dino_layers, device, use_fp16=True)

        def clip_branch_step(cf, cp, pf, pp, path_list):
            # Single-pass P14 produces BOTH localization map (12.5% RMA) & image score (25% RMA H-formula)
            with p_hook.active(True):
                va_g, va_p = p_visual(cf, cp, p_textual.static_text_features)
                ta_g, ta_p = p_textual.compute_global_local_score(cf, cp, p_text)
                pq_g, pq_p, align_local = p_pq(cf, cp, pf, pp)
            _, local_logits = p_rma(cp, pp)

            pqa = torch.concat([v[:, 1].detach().unsqueeze(1) for v in pq_p], dim=1).mean(dim=1).detach()
            no_align = fusion_fun([va_p[:, 1].detach(), ta_p[:, 1].detach(), pqa], fusion_type="average_mean")
            align = _safe_harmonic_mean(align_local)[:, 0]
            local_rma = local_logits.softmax(1)[:, 1]

            # Pixel localization map (12.5% RMA)
            raw_125 = _safe_harmonic_mean([(1.0 - 0.125) * no_align + 0.125 * local_rma, align])
            p_map = smooth_maps(raw_125, 4.0).cpu()

            # Image anomaly score (25% RMA + H-formula 0.75*SE + 0.25*G0)
            if isinstance(pq_g, list):
                pq_score = torch.concat([v.softmax(-1).unsqueeze(-1) for v in pq_g], dim=-1).mean(dim=-1).detach()[:, 1]
            else:
                pq_score = pq_g.softmax(-1)[:, 1].detach()
            fixed_global = fusion_fun(
                [va_g.softmax(-1)[:, 1].detach(), ta_g.softmax(-1)[:, 1].detach(), pq_score],
                fusion_type="average_mean",
            )
            raw_25 = _safe_harmonic_mean([(3.0 * no_align + local_rma) / 4.0, align])
            map_25 = smooth_maps(raw_25, 4.0).cpu()
            max_25 = map_25.flatten(1).max(1).values.to(fixed_global.device)
            se25 = _safe_harmonic_mean([fixed_global, max_25]).cpu()
            p_score = select_score(se25, fixed_global.detach().cpu(), "H")
            return p_map, p_score

        w_image, w_pixel = 0.35, 0.20
        cleanup_fn = p_hook.close

    n_clip_layers = len(features_list)
    n_dino_layers = len(dino_layers)

    try:
        with torch.no_grad():
            # 1) Reference bank build time (k references × D4 8 views, CLIP + DINOv2)
            if device == "cuda":
                torch.cuda.synchronize()
            t_ref0 = time.perf_counter()
            base_refs = torch.stack(ref_tensors, dim=0)  # [k, 3, H, W]
            c_img_v, c_patch_v, d_v = [], [[] for _ in range(n_clip_layers)], [[] for _ in range(n_dino_layers)]
            for view in ref_views:
                aug = apply_view(base_refs, view)
                img_f, patch_fs = encode_clip(aug)
                c_img_v.append(img_f.detach())
                for l_i in range(n_clip_layers):
                    c_patch_v[l_i].append(patch_fs[l_i].detach())
                dino_fs = encode_dino(aug)
                for l_i in range(n_dino_layers):
                    d_v[l_i].append(dino_fs[l_i].detach().float())
                del aug, img_f, patch_fs, dino_fs
            img_mem_dev = torch.cat(c_img_v, dim=0).contiguous()  # [8*k, D]
            patch_mems_dev = [torch.cat(c_patch_v[l_i], dim=0).contiguous() for l_i in range(n_clip_layers)]
            dino_mems_dev = [
                torch.cat(d_v[l_i], dim=0).reshape(-1, d_v[l_i][0].shape[-1]).contiguous()
                for l_i in range(n_dino_layers)
            ]
            pf_batch1 = img_mem_dev.unsqueeze(0).contiguous()
            pp_batch1 = [p.unsqueeze(0).contiguous() for p in patch_mems_dev]
            if device == "cuda":
                torch.cuda.synchronize()
            ref_build_ms = (time.perf_counter() - t_ref0) * 1000.0

            def step_one(qt, qpath):
                t_maps, t_scores, d_grids = [], [], []
                for view in query_views:
                    qv = apply_view(qt, view)
                    cf, cp = encode_clip(qv)
                    pm, sc = clip_branch_step(cf, cp, pf_batch1, pp_batch1, [qpath])
                    t_maps.append(invert_view(pm, view).contiguous())
                    t_scores.append(sc)

                    df = encode_dino(qv)
                    grids = [
                        knn1_cosine_distance_grid(df[l_i], dino_mems_dev[l_i], chunk_size=512)
                        for l_i in range(n_dino_layers)
                    ]
                    avg_g = torch.stack(grids, dim=0).mean(dim=0).detach().cpu()
                    d_grids.append(invert_view(avg_g, view).contiguous())

                t_map = torch.stack(t_maps, dim=0).mean(dim=0)
                t_score = torch.stack(t_scores, dim=0).mean(dim=0)
                d_grid = torch.stack(d_grids, dim=0).mean(dim=0)
                d_map, d_score = grid_to_map_and_score(d_grid, image_size=image_size, sigma=4.0, top_ratio=0.01)
                fused_map = fuse_values(t_map, d_map, w_pixel, mode="linear")
                fused_score = fuse_values(t_score, d_score, w_image, mode="linear")
                return fused_map, fused_score

            for i in range(warmup):
                _ = step_one(query_tensors[i], query_paths[i])
            if device == "cuda":
                torch.cuda.synchronize()
                peak_total_gb = torch.cuda.max_memory_allocated() / (1024**3)
                torch.cuda.reset_peak_memory_stats()
            else:
                peak_total_gb = 0.0

            latencies = []
            for i in range(warmup, warmup + runs):
                if device == "cuda":
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                _ = step_one(query_tensors[i], query_paths[i])
                if device == "cuda":
                    torch.cuda.synchronize()
                latencies.append((time.perf_counter() - t0) * 1000.0)

            peak_infer_gb = torch.cuda.max_memory_allocated() / (1024**3) if device == "cuda" else 0.0
    finally:
        cleanup_fn()

    mean_ms, std_ms, fps = summarize_timings(latencies)
    return {
        "algorithm": "CARD-Lite" if lite else "CARD",
        "backbone": "CLIP ViT-L/14 + DINOv2 ViT-L/14-reg4",
        "resolution": "518×518",
        "dataset": dataset,
        "cls_name": cls_name,
        "k_shot": k_shot,
        "total_params_M": round(total_p / 1e6, 2),
        "trainable_params_M": round(trainable_p / 1e6, 2),
        "adapter_weight_MB": round(adapter_mb, 2),
        "target_train_time_s": 0.0,
        "ref_build_ms": round(ref_build_ms, 2),
        "infer_ms_mean": round(mean_ms, 2),
        "infer_ms_std": round(std_ms, 2),
        "fps": round(fps, 2),
        "peak_vram_gb": round(max(peak_infer_gb, peak_total_gb), 2),
        "peak_vram_infer_gb": round(peak_infer_gb, 2),
        "gpu": gpu_info(),
    }


def run_worker(args):
    algo = args.worker
    if algo == "WinCLIP+":
        res = bench_winclip(args.dataset, args.cls, args.k_shot, args.seed, args.warmup, args.runs)
    elif algo == "AdaptCLIP":
        res = bench_adaptclip(args.dataset, args.cls, args.k_shot, args.seed, args.warmup, args.runs)
    elif algo == "AnomalyDINO":
        res = bench_anomalydino(args.dataset, args.cls, args.k_shot, args.seed, args.warmup, args.runs)
    elif algo == "FoundAD":
        res = bench_foundad(args.dataset, args.cls, args.k_shot, args.seed, args.warmup, args.runs)
    elif algo == "CARD":
        res = bench_card(args.dataset, args.cls, args.k_shot, args.seed, args.warmup, args.runs, lite=False)
    elif algo == "CARD-Lite":
        res = bench_card(args.dataset, args.cls, args.k_shot, args.seed, args.warmup, args.runs, lite=True)
    else:
        raise ValueError(f"Unsupported worker algorithm: {algo}")

    out_path = Path(args.worker_out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"[OK] {algo:12s} | {args.k_shot}-shot | "
        f"Total={res['total_params_M']:.2f}M | Trainable={res['trainable_params_M']:.2f}M | "
        f"Latency={res['infer_ms_mean']:.2f}±{res['infer_ms_std']:.2f} ms ({res['fps']:.2f} FPS) | "
        f"PeakVRAM={res['peak_vram_gb']:.2f} GB | RefBuild={res['ref_build_ms']:.1f} ms"
    )


# =============================================================================
# Orchestrator (runs isolated subprocess per (algorithm, k_shot) & aggregates)
# =============================================================================

def save_reports(results: list[dict], out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    json_path = out_dir / "efficiency_summary.json"
    json_path.write_text(
        json.dumps({"updated_at": ts, "results": results}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    fields = [
        "algorithm",
        "backbone",
        "resolution",
        "k_shot",
        "total_params_M",
        "trainable_params_M",
        "adapter_weight_MB",
        "target_train_time_s",
        "ref_build_ms",
        "infer_ms_mean",
        "infer_ms_std",
        "fps",
        "peak_vram_gb",
        "peak_vram_infer_gb",
    ]
    csv_path = out_dir / "efficiency_summary.csv"
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in results:
            w.writerow(r)

    gpu_str = ""
    if results and isinstance(results[0].get("gpu"), dict):
        g = results[0]["gpu"]
        gpu_str = f"{g.get('device', 'unknown')} ({g.get('vram_total_gb', '?')} GB, PyTorch {g.get('torch_version', '?')})"

    lines = [
        "# 少样本缺陷检测对比算法效率与资源开销基准测试",
        "",
        f"- 测试时间：`{ts}`",
        f"- 测试硬件：`{gpu_str}`",
        f"- 评测协议：`batch_size = 1` 单图端到端推理（含 GPU 传输、主干与适配前向、近邻匹配及后处理平滑，不含磁盘解码），`torch.cuda.synchronize()` 精确同步计时",
        "",
        "| Shot | 算法 | 骨干网络 | 输入分辨率 | 总参数量 (M) | 可训练/适配参数 (M) | 适配权重 (MB) | 目标域测试期训练 (s) | 参考建库 (ms) | 单图推理时延 (ms) | 吞吐量 (FPS) | 峰值显存 (GB) |",
        "| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in results:
        t_tr = r.get("target_train_time_s")
        t_tr_str = "0" if (t_tr is None or float(t_tr) == 0.0) else f"{float(t_tr):.1f}"
        lat_str = f"{r['infer_ms_mean']:.1f} ± {r['infer_ms_std']:.1f}"
        lines.append(
            f"| {r['k_shot']}-shot | {r['algorithm']} | {r['backbone']} | {r['resolution']} | "
            f"{r['total_params_M']:.2f} | {r['trainable_params_M']:.2f} | {r['adapter_weight_MB']:.2f} | "
            f"{t_tr_str} | {r['ref_build_ms']:.1f} | {lat_str} | {r['fps']:.2f} | {r['peak_vram_gb']:.2f} |"
        )

    md_path = out_dir / "efficiency_summary.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nSaved efficiency reports to:\n  - {json_path}\n  - {csv_path}\n  - {md_path}")


def run_orchestrator(args):
    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    script_path = Path(__file__).resolve()
    results = []

    for k_shot in args.shots:
        for algo in args.algorithms:
            py_exe = ENV_PYTHON[algo]
            if not py_exe.is_file():
                print(f"[SKIP] Missing Python env for {algo}: {py_exe}")
                continue
            worker_out = out_root / f"worker_{algo.replace('+', 'plus')}_{k_shot}shot.json"
            cmd = [
                str(py_exe),
                str(script_path),
                "--worker",
                algo,
                "--worker_out",
                str(worker_out),
                "--dataset",
                args.dataset,
                "--cls",
                args.cls,
                "--k_shot",
                str(k_shot),
                "--seed",
                str(args.seed),
                "--warmup",
                str(args.warmup),
                "--runs",
                str(args.runs),
            ]
            print(f"\n>>> Benchmarking {algo} ({k_shot}-shot, dataset={args.dataset}/{args.cls}) ...")
            proc = subprocess.run(
                cmd,
                cwd=str(REPO_DIR[algo]),
                env=build_conda_subprocess_env(py_exe),
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            if proc.returncode != 0 or not worker_out.is_file():
                print(f"[FAIL] {algo} ({k_shot}-shot) exited with code {proc.returncode}")
                continue
            results.append(json.loads(worker_out.read_text(encoding="utf-8")))
            gc.collect()

    if results:
        save_reports(results, out_root)
    else:
        print("No benchmark results collected.")


def main():
    parser = argparse.ArgumentParser("Standardized multi-env efficiency benchmark (latency, FPS, VRAM, params)")
    parser.add_argument("--algorithms", nargs="+", default=ALL_ALGORITHMS, choices=ALL_ALGORITHMS)
    parser.add_argument("--dataset", type=str, default="BTAD")
    parser.add_argument("--cls", type=str, default="01")
    parser.add_argument("--shots", type=int, nargs="+", default=[1, 4])
    parser.add_argument("--k_shot", type=int, default=4, help="Used internally in --worker mode")
    parser.add_argument("--seed", type=int, default=10)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--runs", type=int, default=50)
    parser.add_argument("--out_root", type=str, default=str(OUT_ROOT))
    parser.add_argument("--worker", type=str, default=None, choices=ALL_ALGORITHMS)
    parser.add_argument("--worker_out", type=str, default=None)
    args = parser.parse_args()

    if args.worker is not None:
        run_worker(args)
    else:
        run_orchestrator(args)


if __name__ == "__main__":
    main()
