r"""Plan B: 6-algorithm x 7-dataset x 3-shot x 3-seed (10/20/30) Error-Rate Evaluator.

Evaluates image-level False Positive Rate (FPR / 误检率), False Negative Rate
(FNR / 漏检率), Industrial Weighted Error (0.2*FPR + 0.8*FNR), FPR@95%TPR,
part_glass confusion counts, and I-AUROC (for exact parity check) across all
6 thesis comparison algorithms:
  1. WinCLIP+    (CVPR 2023)   -> Conda env: winclip+
  2. AdaptCLIP   (2025)        -> Conda env: Adaptclip
  3. AnomalyDINO (WACV 2025)   -> Conda env: DictAS_SubspaceAD_AnomalyDINO
  4. FoundAD     (ICLR 2026)   -> Conda env: DictAS_SubspaceAD_AnomalyDINO
  5. CARD        (Ours)        -> Conda env: Adaptclip
  6. CARD-Lite   (Ours)        -> Conda env: Adaptclip

Zero-loss speed optimizations (100% mathematically equivalent to full runs):
  - Image-level scores only: skips all [N, 518, 518] pixel map interpolation,
    mask loading, and pixel Evaluator calls.
  - Scheme-B 9x single-pass feature reuse across all (1/2/4-shot x seed 10/20/30)
    combos per category.
  - Merges CARD + CARD-Lite into ONE shared GPU pass (`CARD_and_Lite`), sharing
    CLIP + DINOv2-reg4 encoding, D4 memories, precomputed query-only VA/TA, and
    exact GPU separable Gaussian filtering (`gpu_gaussian_filter(sigma=4.0)`).
  - Isolated child subprocess per (worker, dataset) -> 100% VRAM reclamation
    between runs + per-(algo, dataset) `--resume` checkpointing.

Outputs saved to:
  E:\projects\FSAD\AdaptCLIP_old\Reference\comparison-algorithm_results\error_rates_3seed\
    - <algo>/<dataset>/<k>shot/scores_seed{10,20,30}.csv
    - <algo>/<dataset>/<k>shot/error_metrics.json
    - error_rates_3seed_summary.{md,csv,json}

Usage:
  python models_test/eval_comparison_error_rates.py
  python models_test/eval_comparison_error_rates.py --datasets mvtec Visa BTAD MPDD SDD DTD part_glass --shots 1 2 4 --seeds 10 20 30
  python models_test/eval_comparison_error_rates.py --aggregate_only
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

import numpy as np

WORKSPACE_ROOT = Path(r"E:\projects\FSAD\AdaptCLIP_old")
DATASETS_ROOT = Path(r"E:\projects\datasets")
RESULTS_ROOT = WORKSPACE_ROOT / "Reference" / "comparison-algorithm_results"
DEFAULT_OUT_ROOT = RESULTS_ROOT / "error_rates_3seed"

ALL_ALGORITHMS = ["WinCLIP+", "AdaptCLIP", "AnomalyDINO", "FoundAD", "CARD", "CARD-Lite"]
SEVEN_DATASETS = ["mvtec", "Visa", "BTAD", "MPDD", "SDD", "DTD", "part_glass"]
ALL_SHOTS = [1, 2, 4]
ALL_SEEDS = [10, 20, 30]

METRICS_ORDER = [
    "I-AUROC",
    "FPR@F1max",
    "FNR@F1max",
    "FPR@W0.2",
    "FNR@W0.2",
    "WeightedErr",
    "FPR@95%TPR",
]

ENV_PYTHON = {
    "WinCLIP+": Path(r"E:\env\miniconda\envs\winclip+\python.exe"),
    "AdaptCLIP": Path(r"E:\env\miniconda\Hold_temporarily\envs\Adaptclip\python.exe"),
    "AnomalyDINO": Path(r"E:\env\miniconda\Hold_temporarily\envs\DictAS_SubspaceAD_AnomalyDINO\python.exe"),
    "FoundAD": Path(r"E:\env\miniconda\Hold_temporarily\envs\DictAS_SubspaceAD_AnomalyDINO\python.exe"),
    "CARD": Path(r"E:\env\miniconda\Hold_temporarily\envs\Adaptclip\python.exe"),
    "CARD-Lite": Path(r"E:\env\miniconda\Hold_temporarily\envs\Adaptclip\python.exe"),
    "CARD_and_Lite": Path(r"E:\env\miniconda\Hold_temporarily\envs\Adaptclip\python.exe"),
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
        "pretrained": Path(r"E:\projects\FSAD\WinCLIP+\weights\vit_b_16_plus_240-laion400m_e31-8fb26589.pt"),
    },
    "AdaptCLIP": {
        "pretrained_backbone": Path(r"E:\projects\FSAD\AdaptCLIP\checkpoint\train_base\ViT-L-14-336px.pt"),
        "train_on_mvtec": Path(r"E:\projects\FSAD\AdaptCLIP_old\checkpoint\mvtec_three_adapters_ctx_seed10\epoch_15.pth"),
        "train_on_visa": Path(r"E:\projects\FSAD\AdaptCLIP\checkpoint\Visa\epoch_15.pth"),
    },
    "AnomalyDINO": {
        "checkpoint": Path(r"E:\projects\FSAD\AnomalyDINO\checkpoints\dinov2_vits14_pretrain.pth"),
    },
    "FoundAD": {
        "backbone": Path(r"E:\projects\FSAD\FoundAD\checkpoints\dinov2_vitl14_pretrain.pth"),
        "predictor_root": Path(r"E:\projects\FSAD\FoundAD\checkpoints\comparison_predictors"),
    },
    "CARD": {
        "pretrained_backbone": Path(r"E:\projects\FSAD\AdaptCLIP\checkpoint\train_base\ViT-L-14-336px.pt"),
        "dino_checkpoint": Path(r"E:\projects\FSAD\AdaptCLIP_old\checkpoint\DINOV2\dinov2_vitl14_reg4_pretrain.pth"),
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
# Core Pure-NumPy Exact Metrics (works identically in all 3 Conda environments)
# =============================================================================

def build_conda_env(python_exe: Path) -> dict[str, str]:
    env = os.environ.copy()
    env_root = python_exe.parent
    prepend = [
        str(env_root),
        str(env_root / "Scripts"),
        str(env_root / "Library" / "bin"),
        str(env_root / "Library" / "usr" / "bin"),
        str(env_root / "Library" / "mingw-w64" / "bin"),
    ]
    env["PATH"] = os.pathsep.join(prepend + [env.get("PATH", "")])
    env["CONDA_PREFIX"] = str(env_root)
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    return env


def compute_mean_std(values) -> tuple[float, float]:
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return float("nan"), float("nan")
    mean_v = float(np.mean(arr))
    std_v = float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0
    return mean_v, std_v


def compute_binary_error_metrics(labels: np.ndarray, scores: np.ndarray) -> dict:
    """Exact vectorized AUROC + FPR/FNR/WeightedErr/FPR@95%TPR + confusion matrices."""
    y = np.asarray(labels, dtype=np.int64).ravel()
    s = np.nan_to_num(np.asarray(scores, dtype=np.float64).ravel(), nan=0.0, posinf=0.0, neginf=0.0)
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return {}

    order = np.argsort(-s, kind="mergesort")
    s_sorted = s[order]
    y_sorted = y[order]

    tps_all = np.cumsum(y_sorted)
    fps_all = np.cumsum(1 - y_sorted)
    distinct_end = np.r_[np.where(s_sorted[:-1] != s_sorted[1:])[0], len(s_sorted) - 1]
    tp = np.r_[0, tps_all[distinct_end]]
    fp = np.r_[0, fps_all[distinct_end]]
    fn = n_pos - tp
    tn = n_neg - fp

    tpr = tp / float(n_pos)
    fpr = fp / float(n_neg)
    fnr = fn / float(n_pos)
    auroc = float(np.sum((fpr[1:] - fpr[:-1]) * (tpr[1:] + tpr[:-1]) * 0.5) * 100.0)

    prec = np.where((tp + fp) > 0, tp / np.maximum(tp + fp, 1), 0.0)
    f1 = np.where((prec + tpr) > 0, 2.0 * prec * tpr / np.maximum(prec + tpr, 1e-12), 0.0)
    w_err = 0.2 * fpr + 0.8 * fnr

    # 1) Optimal F1max operating point (tie-break: lower FNR, then lower FPR)
    best_f1_idx = int(np.lexsort((fpr, fnr, -f1))[0])
    # 2) Optimal industrial weighted error (0.2*FPR + 0.8*FNR) operating point
    best_w_idx = int(np.lexsort((fpr, fnr, w_err))[0])
    # 3) Minimum FPR with TPR >= 0.95 (FNR <= 5%)
    valid_95 = np.where(tpr >= 0.95 - 1e-12)[0]
    idx_95 = int(valid_95[np.argmin(fpr[valid_95])]) if len(valid_95) > 0 else int(np.argmax(tpr))

    return {
        "I-AUROC": auroc,
        "FPR@F1max": float(fpr[best_f1_idx] * 100.0),
        "FNR@F1max": float(fnr[best_f1_idx] * 100.0),
        "FPR@W0.2": float(fpr[best_w_idx] * 100.0),
        "FNR@W0.2": float(fnr[best_w_idx] * 100.0),
        "WeightedErr": float(w_err[best_w_idx] * 100.0),
        "FPR@95%TPR": float(fpr[idx_95] * 100.0),
        "n_pos": n_pos,
        "n_neg": n_neg,
        "cm_F1max": {"TP": int(tp[best_f1_idx]), "FN": int(fn[best_f1_idx]), "FP": int(fp[best_f1_idx]), "TN": int(tn[best_f1_idx])},
        "cm_W0.2": {"TP": int(tp[best_w_idx]), "FN": int(fn[best_w_idx]), "FP": int(fp[best_w_idx]), "TN": int(tn[best_w_idx])},
        "cm_95TPR": {"TP": int(tp[idx_95]), "FN": int(fn[idx_95]), "FP": int(fp[idx_95]), "TN": int(tn[idx_95])},
    }


def sample_indices_official(pool_len: int, k_shot: int, seed: int) -> list[int]:
    import torch
    torch.manual_seed(seed)
    return torch.randint(0, pool_len, (k_shot,)).tolist()


def algo_dataset_complete(out_root: Path, algo: str, dataset: str, shots: list[int], seeds: list[int]) -> bool:
    for k in shots:
        mp = out_root / algo / dataset / f"{k}shot" / "error_metrics.json"
        if not mp.is_file():
            return False
        try:
            data = json.loads(mp.read_text(encoding="utf-8"))
            if not set(int(s) for s in seeds).issubset(set(int(s) for s in data.get("seeds", []))):
                return False
            for s in seeds:
                if not (out_root / algo / dataset / f"{k}shot" / f"scores_seed{s}.csv").is_file():
                    return False
        except Exception:
            return False
    return True


def save_algo_dataset_outputs(
    out_root: Path,
    algo: str,
    dataset: str,
    obj_list: list[str],
    shots: list[int],
    seeds: list[int],
    records_by_combo: dict[tuple[int, int], list[tuple[str, str, int, float]]],
    elapsed_sec: float,
):
    """Write per-(k, seed) scores CSV + per-k aggregated error_metrics.json for one (algo, dataset)."""
    ds_root = out_root / algo / dataset
    ds_root.mkdir(parents=True, exist_ok=True)

    for k in shots:
        shot_dir = ds_root / f"{k}shot"
        shot_dir.mkdir(parents=True, exist_ok=True)

        per_seed_mean = {}
        per_seed_cls = {}
        for s in seeds:
            rows = records_by_combo[(k, s)]
            csv_path = shot_dir / f"scores_seed{s}.csv"
            with open(csv_path, "w", encoding="utf-8", newline="") as f:
                w = csv.writer(f)
                w.writerow(["Category", "Image Path", "Label", "Score"])
                for cls_name, rel_path, label, score in rows:
                    w.writerow([cls_name, rel_path, int(label), f"{float(score):.8f}"])

            by_cls = {c: ([], []) for c in obj_list}
            for cls_name, _, label, score in rows:
                by_cls[cls_name][0].append(int(label))
                by_cls[cls_name][1].append(float(score))

            cls_metrics = {}
            for c in obj_list:
                cls_metrics[c] = compute_binary_error_metrics(np.asarray(by_cls[c][0]), np.asarray(by_cls[c][1]))
            per_seed_cls[str(s)] = cls_metrics

            seed_mean = {
                m: round(float(np.nanmean([cls_metrics[c][m] for c in obj_list if m in cls_metrics[c]])), 4)
                for m in METRICS_ORDER
            }
            per_seed_mean[str(s)] = seed_mean

        agg_mean, agg_std, agg_fmt = {}, {}, {}
        for m in METRICS_ORDER:
            mv, sv = compute_mean_std([per_seed_mean[str(s)][m] for s in seeds])
            agg_mean[m] = round(mv, 4)
            agg_std[m] = round(sv, 4)
            agg_fmt[m] = f"{mv:.1f} ± {sv:.1f}"

        per_class_agg = {}
        for c in obj_list:
            per_class_agg[c] = {"per_seed": {str(s): per_seed_cls[str(s)][c] for s in seeds}}
            for m in METRICS_ORDER:
                vals = [per_seed_cls[str(s)][c][m] for s in seeds if m in per_seed_cls[str(s)][c]]
                mv, sv = compute_mean_std(vals)
                per_class_agg[c][m] = {"mean": round(mv, 4), "std": round(sv, 4), "fmt": f"{mv:.1f} ± {sv:.1f}"}

        payload = {
            "algorithm": algo,
            "dataset": dataset,
            "k_shots": k,
            "seeds": seeds,
            "elapsed_sec": round(elapsed_sec, 2),
            "metrics_order": METRICS_ORDER,
            "mean": agg_mean,
            "std": agg_std,
            "mean_std": agg_fmt,
            "per_seed_mean": per_seed_mean,
            "per_class": per_class_agg,
        }
        (shot_dir / "error_metrics.json").write_text(
            json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(
            f"  [SAVED] {algo:11s} | {dataset:10s} | {k}-shot | "
            f"I-AUROC={agg_fmt['I-AUROC']} | FPR@F1={agg_fmt['FPR@F1max']} | "
            f"FNR@F1={agg_fmt['FNR@F1max']} | W-Err={agg_fmt['WeightedErr']} | "
            f"FPR@95={agg_fmt['FPR@95%TPR']}",
            flush=True,
        )


# =============================================================================
# Per-Algorithm Scheme-B Image-Only Workers (100% exact score parity)
# =============================================================================

def _load_rgb_pil(path: str):
    from PIL import Image, UnidentifiedImageError
    try:
        img = Image.open(path)
    except UnidentifiedImageError:
        import tifffile as tiff
        img = Image.fromarray(tiff.imread(path))
    if img.mode == "L":
        img = Image.merge("RGB", (img.copy(), img.copy(), img.copy()))
    elif img.mode != "RGB":
        img = img.convert("RGB")
    return img


def worker_winclip(dataset: str, shots: list[int], seeds: list[int], out_root: Path):
    import torch
    import torchvision.transforms as transforms
    from tqdm import tqdm

    sys.path.insert(0, str(REPO_DIR["WinCLIP+"]))
    from eval_comparison_winclip import harmonic_aggregation_fast
    from reproduce_WinCLIP import CLIP_AD, compute_score, few_shot, prepare_text_future

    t0 = time.time()
    combos = [(k, s) for k in shots for s in seeds]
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

    ds_dir = DATASETS_ROOT / dataset
    meta = json.loads((ds_dir / "meta.json").read_text(encoding="utf-8"))
    meta_test = meta["test"]
    meta_train = meta.get("train") or meta_test
    obj_list = list(meta_test.keys())

    with torch.no_grad():
        normal_text_feats, abnormal_text_feats = prepare_text_future(model, obj_list)
        records = {c: [] for c in combos}

        for cls_idx, cls_name in enumerate(obj_list):
            pool = [x for x in meta_train.get(cls_name, []) if int(x.get("anomaly", 0)) == 0] or meta_train.get(cls_name, [])
            combo_rps, unique_rps, seen = {}, [], set()
            for k, s in combos:
                idxs = sample_indices_official(len(pool), k, s)
                rps = [pool[i]["img_path"] for i in idxs]
                combo_rps[(k, s)] = rps
                for rp in rps:
                    if rp not in seen:
                        seen.add(rp)
                        unique_rps.append(rp)

            ref_map = {}
            for rp in unique_rps:
                rt = preprocess(_load_rgb_pil(str(ds_dir / rp))).unsqueeze(0).to(device)
                lt, mt, pt, _, _, _ = model.encode_image(rt, patch_size)
                ref_map[rp] = (lt[0], mt[0], pt[0])

            combo_mems = {}
            for c in combos:
                rps = combo_rps[c]
                combo_mems[c] = (
                    {cls_name: torch.cat([ref_map[rp][0] for rp in rps], dim=0)},
                    {cls_name: torch.cat([ref_map[rp][1] for rp in rps], dim=0)},
                    {cls_name: torch.cat([ref_map[rp][2] for rp in rps], dim=0)},
                )
            del ref_map

            txt_cat_single = torch.cat(
                (normal_text_feats[cls_idx : cls_idx + 1], abnormal_text_feats[cls_idx : cls_idx + 1]), dim=1
            ).permute(0, 2, 1)

            test_items = meta_test[cls_name]
            bs = 32
            for start in tqdm(range(0, len(test_items), bs), desc=f"WinCLIP+ {dataset}/{cls_name}", leave=False):
                chunk = test_items[start : start + bs]
                imgs = torch.stack([preprocess(_load_rgb_pil(str(ds_dir / x["img_path"]))) for x in chunk], dim=0).to(device)
                b, _, h, w = imgs.shape
                cls_b = [cls_name] * b
                lt, mt, pt, ct, l_scale, m_scale = model.encode_image(imgs, patch_size)
                z0 = compute_score(ct.clone(), txt_cat_single.expand(b, -1, -1).clone())[:, 0, 1]

                for c in combos:
                    l_mem, m_mem, p_mem = combo_mems[c]
                    ml = harmonic_aggregation_fast((b, h // patch_size, w // patch_size), few_shot(l_mem, lt, cls_b), l_scale).to(device)
                    mm = harmonic_aggregation_fast((b, h // patch_size, w // patch_size), few_shot(m_mem, mt, cls_b), m_scale).to(device)
                    mp = few_shot(p_mem, pt, cls_b).reshape((b, h // patch_size, w // patch_size)).to(device)
                    fs_sc = torch.nan_to_num((ml + mm + mp) / 3.0, nan=0.0, posinf=0.0, neginf=0.0)
                    sc = ((z0 + fs_sc.amax(dim=(1, 2))) / 2.0).detach().cpu().numpy().astype(np.float32)
                    for item, val in zip(chunk, sc):
                        records[c].append((cls_name, item["img_path"], int(item.get("anomaly", 0)), float(val)))
            del combo_mems
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    save_algo_dataset_outputs(out_root, "WinCLIP+", dataset, obj_list, shots, seeds, records, time.time() - t0)


def worker_adaptclip(dataset: str, shots: list[int], seeds: list[int], out_root: Path):
    import torch
    from tqdm import tqdm

    sys.path.insert(0, str(WORKSPACE_ROOT))
    import adaptcliplib
    from adaptcliplib import PQAdapter, TextualAdapter, VisualAdapter, fusion_fun
    from eval_comparison_adaptclip import encode_unique_prompts, gpu_gaussian_filter
    from tools import get_transform

    t0 = time.time()
    combos = [(k, s) for k in shots for s in seeds]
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

    ds_dir = DATASETS_ROOT / dataset
    meta = json.loads((ds_dir / "meta.json").read_text(encoding="utf-8"))
    meta_test = meta["test"]
    meta_train = meta.get("train") or meta_test
    obj_list = list(meta_test.keys())

    with torch.no_grad():
        textual.prepare_static_text_feature(model)
        static_txt = textual.static_text_features
        lp, tp = textual()
        learned_txt = model.encode_text_learn(lp, tp).float()

        records = {c: [] for c in combos}
        for cls_name in obj_list:
            pool = [x for x in meta_train.get(cls_name, []) if int(x.get("anomaly", 0)) == 0] or meta_train.get(cls_name, [])
            combo_rps, unique_rps, seen = {}, [], set()
            for k, s in combos:
                idxs = sample_indices_official(len(pool), k, s)
                rps = [pool[i]["img_path"] for i in idxs]
                combo_rps[(k, s)] = rps
                for rp in rps:
                    if rp not in seen:
                        seen.add(rp)
                        unique_rps.append(rp)

            ref_map = encode_unique_prompts(model, str(ds_dir), unique_rps, preprocess, features_list, dpam_layer, 8, device)
            combo_mems = {}
            for c in combos:
                rps = combo_rps[c]
                img_mem = torch.stack([ref_map[rp][0] for rp in rps], dim=0)
                patch_mems = [torch.stack([ref_map[rp][1][li] for rp in rps], dim=0) for li in range(4)]
                combo_mems[c] = (img_mem, patch_mems)
            del ref_map

            test_items = meta_test[cls_name]
            bs = 8
            for start in tqdm(range(0, len(test_items), bs), desc=f"AdaptCLIP {dataset}/{cls_name}", leave=False):
                chunk = test_items[start : start + bs]
                q_imgs = torch.stack([preprocess(_load_rgb_pil(str(ds_dir / x["img_path"]))) for x in chunk], dim=0).to(device)
                b = q_imgs.shape[0]
                qf, qpf = model.encode_image(q_imgs, features_list, DPAM_layer=dpam_layer)
                g_vl, l_vl = visual(qf, qpf, static_txt)
                g_tl, l_tl = textual.compute_global_local_score(qf, qpf, learned_txt)
                g_vl_s = g_vl.softmax(-1)[:, 1]
                g_tl_s = g_tl.softmax(-1)[:, 1]
                l_vl_s = l_vl[:, 1]
                l_tl_s = l_tl[:, 1]

                for c in combos:
                    img_mem, patch_mems = combo_mems[c]
                    pf = img_mem.unsqueeze(0).expand(b, -1, -1).contiguous()
                    pp = [pm.unsqueeze(0).expand(b, -1, -1, -1).contiguous() for pm in patch_mems]
                    g_pq, l_pq_list, align_list = pq(qf, qpf, pf, pp)
                    l_pq = torch.concat([x[:, 1].unsqueeze(1) for x in l_pq_list], dim=1).mean(dim=1)
                    align = fusion_fun(align_list, fusion_type="harmonic_mean")[:, 0]
                    if isinstance(g_pq, list):
                        g_pq_s = torch.concat([x.softmax(-1).unsqueeze(-1) for x in g_pq], dim=-1).mean(dim=-1)[:, 1]
                    else:
                        g_pq_s = g_pq.softmax(-1)[:, 1]
                    pmap = fusion_fun([l_vl_s, l_tl_s, l_pq], fusion_type="average_mean")
                    pmap = fusion_fun([pmap, align], fusion_type="harmonic_mean")
                    pmap = gpu_gaussian_filter(pmap.float(), sigma=4.0)
                    pmap = torch.nan_to_num(pmap, nan=0.0, posinf=0.0, neginf=0.0)
                    imax = pmap.view(b, -1).max(dim=1).values
                    ipred = fusion_fun([g_vl_s, g_tl_s, g_pq_s], fusion_type="average_mean")
                    ipred = fusion_fun([ipred, imax], fusion_type="harmonic_mean")
                    ipred = torch.nan_to_num(ipred, nan=0.0, posinf=0.0, neginf=0.0).detach().cpu().numpy().astype(np.float32)
                    for item, val in zip(chunk, ipred):
                        records[c].append((cls_name, item["img_path"], int(item.get("anomaly", 0)), float(val)))
            del combo_mems
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    save_algo_dataset_outputs(out_root, "AdaptCLIP", dataset, obj_list, shots, seeds, records, time.time() - t0)


def worker_anomalydino(dataset: str, shots: list[int], seeds: list[int], out_root: Path):
    import torch
    import torch.nn.functional as F
    from tqdm import tqdm

    sys.path.insert(0, str(REPO_DIR["AnomalyDINO"]))
    from eval_comparison_anomalydino import (
        OfflineDINOv2Wrapper,
        _load_rgb_np,
        cosine_1nn_distance_gpu,
        get_preprocess_flags,
    )
    from src.post_eval import mean_top1p
    from src.utils import augment_image

    t0 = time.time()
    combos = [(k, s) for k in shots for s in seeds]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = OfflineDINOv2Wrapper(
        model_name="dinov2_vits14",
        checkpoint_path=str(WEIGHTS["AnomalyDINO"]["checkpoint"]),
        device=device,
        smaller_edge_size=448,
    )

    ds_dir = DATASETS_ROOT / dataset
    meta = json.loads((ds_dir / "meta.json").read_text(encoding="utf-8"))
    meta_test = meta["test"]
    meta_train = meta.get("train") or meta_test
    obj_list = list(meta_test.keys())
    masking_map, rotation_map = get_preprocess_flags(dataset, obj_list, "agnostic")

    records = {c: [] for c in combos}
    with torch.inference_mode():
        for cls_name in obj_list:
            pool = [x for x in meta_train.get(cls_name, []) if int(x.get("anomaly", 0)) == 0] or meta_train.get(cls_name, [])
            use_masking = masking_map[cls_name]
            use_rotation = rotation_map[cls_name]

            combo_rps, unique_rps, seen = {}, [], set()
            for k, s in combos:
                idxs = sample_indices_official(len(pool), k, s)
                rps = [pool[i]["img_path"] for i in idxs]
                combo_rps[(k, s)] = rps
                for rp in rps:
                    if rp not in seen:
                        seen.add(rp)
                        unique_rps.append(rp)

            ref_feat_map = {}
            for rp in unique_rps:
                img_ref = _load_rgb_np(str(ds_dir / rp))
                aug_imgs = augment_image(img_ref) if use_rotation else [img_ref]
                prepared = [model.prepare_image(a) for a in aug_imgs]
                ref_tensors = [p[0] for p in prepared]
                ref_grids = [p[1] for p in prepared]
                feats_list = []
                for bi in range(0, len(ref_tensors), 16):
                    feats_list.extend(model.extract_features_batch(ref_tensors[bi : bi + 16]))
                per_img_feats = []
                for feats, grid_sz in zip(feats_list, ref_grids):
                    mask_ref = model.compute_background_mask(feats, grid_sz, threshold=10, masking_type=False)
                    per_img_feats.append(feats[mask_ref])
                cat_f = np.concatenate(per_img_feats, axis=0).astype(np.float32)
                ref_feat_map[rp] = F.normalize(torch.from_numpy(cat_f).to(device), dim=-1)

            combo_banks = {c: torch.cat([ref_feat_map[rp] for rp in combo_rps[c]], dim=0) for c in combos}
            del ref_feat_map

            test_items = meta_test[cls_name]
            idx_ptr = 0
            pbar = tqdm(total=len(test_items), desc=f"AnomalyDINO {dataset}/{cls_name}", leave=False)
            while idx_ptr < len(test_items):
                batch_tensors, batch_grids, batch_items = [], [], []
                first_shape = None
                while idx_ptr < len(test_items) and len(batch_tensors) < 16:
                    item = test_items[idx_ptr]
                    t_img, grid_sz = model.prepare_image(_load_rgb_np(str(ds_dir / item["img_path"])))
                    if first_shape is None:
                        first_shape = tuple(t_img.shape)
                    elif tuple(t_img.shape) != first_shape:
                        break
                    batch_tensors.append(t_img)
                    batch_grids.append(grid_sz)
                    batch_items.append(item)
                    idx_ptr += 1

                batch_feats = model.extract_features_batch(batch_tensors)
                for features2, grid_sz, item in zip(batch_feats, batch_grids, batch_items):
                    if use_masking:
                        mask2 = model.compute_background_mask(features2, grid_sz, threshold=10, masking_type=True)
                    else:
                        mask2 = np.ones(features2.shape[0], dtype=bool)
                    valid_feats = features2[mask2].astype(np.float32)
                    q_norm = F.normalize(torch.from_numpy(valid_feats).to(device), dim=-1) if valid_feats.shape[0] > 0 else None
                    anom = int(item.get("anomaly", 0))
                    rp = item["img_path"]
                    for c in combos:
                        out_d = np.zeros(mask2.shape[0], dtype=np.float32)
                        if q_norm is not None:
                            out_d[mask2] = cosine_1nn_distance_gpu(q_norm, combo_banks[c]).cpu().numpy()
                        records[c].append((cls_name, rp, anom, float(mean_top1p(out_d))))
                pbar.update(len(batch_items))
            pbar.close()
            del combo_banks
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    save_algo_dataset_outputs(out_root, "AnomalyDINO", dataset, obj_list, shots, seeds, records, time.time() - t0)


def worker_foundad(dataset: str, shots: list[int], seeds: list[int], out_root: Path):
    import torch
    import torch.nn.functional as F
    import torchvision.transforms as transforms
    from PIL import Image
    from tqdm import tqdm

    repo = REPO_DIR["FoundAD"]
    sys.path.insert(0, str(repo))
    sys.path.insert(0, str(repo / "foundad"))
    from eval_comparison_foundad import get_k_top, load_trained_predictor
    from src.datasets.dataset import build_base_transform
    from train_comparison_foundad import extract_dinov2_intermediate, load_offline_dinov2_vitl14

    t0 = time.time()
    combos = [(k, s) for k in shots for s in seeds]
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    predictors = {}
    meta_ref = None
    for k, s in combos:
        cpath = WEIGHTS["FoundAD"]["predictor_root"] / dataset / f"{k}shot_seed{s}" / "predictor_step2000.pth"
        pred, meta = load_trained_predictor(cpath, device)
        if meta_ref is None:
            meta_ref = meta
        predictors[(k, s)] = pred

    crop_size = int(meta_ref["crop_size"])
    n_layer = int(meta_ref["n_layer"])
    feat_normed = bool(meta_ref.get("feat_normed", False))
    k_top = get_k_top(dataset, 10, 6)

    enc = load_offline_dinov2_vitl14(str(WEIGHTS["FoundAD"]["backbone"]), device)
    test_tf = transforms.Compose(build_base_transform(crop_size))

    ds_dir = DATASETS_ROOT / dataset
    ds_meta = json.loads((ds_dir / "meta.json").read_text(encoding="utf-8"))
    test_meta = ds_meta["test"]
    obj_list = list(test_meta.keys())

    records = {c: [] for c in combos}
    with torch.inference_mode():
        for cls_name in obj_list:
            test_items = test_meta[cls_name]
            n_test = len(test_items)
            enc_chunks = []
            bs = 16
            for start in tqdm(range(0, n_test, bs), desc=f"FoundAD {dataset}/{cls_name}", leave=False):
                chunk = test_items[start : start + bs]
                t_imgs = torch.stack(
                    [test_tf(Image.open(ds_dir / x["img_path"]).convert("RGB")) for x in chunk], dim=0
                ).to(device, non_blocking=True)
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                    h = extract_dinov2_intermediate(enc, t_imgs, n_layer=n_layer, feat_normed=feat_normed)
                enc_chunks.append(h.float().cpu())
            enc_all = torch.cat(enc_chunks, dim=0)
            del enc_chunks

            pred_bs = 32
            for c in combos:
                pred_model = predictors[c]
                sp_scores = []
                for start in range(0, n_test, pred_bs):
                    e_b = enc_all[start : start + pred_bs].to(device, non_blocking=True)
                    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                        p_b = pred_model(e_b)
                    patch_err = F.mse_loss(e_b.float(), p_b.float(), reduction="none").mean(dim=2)
                    k_eff = min(k_top, patch_err.shape[1])
                    sc = torch.topk(patch_err, k_eff, dim=1).values.mean(dim=1)
                    sp_scores.append(sc.cpu().numpy())
                scores_arr = np.concatenate(sp_scores, axis=0).astype(np.float32)
                for item, val in zip(test_items, scores_arr):
                    records[c].append((cls_name, item["img_path"], int(item.get("anomaly", 0)), float(val)))
            del enc_all
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    save_algo_dataset_outputs(out_root, "FoundAD", dataset, obj_list, shots, seeds, records, time.time() - t0)


def worker_card_and_lite(
    dataset: str,
    shots: list[int],
    seeds: list[int],
    out_root: Path,
    run_card: bool = True,
    run_lite: bool = True,
):
    """Unified single-pass image-score worker producing BOTH CARD (w_i=0.20) and CARD-Lite (w_i=0.35)."""
    import torch
    from tqdm import tqdm

    sys.path.insert(0, str(WORKSPACE_ROOT))
    sys.path.insert(0, str(WORKSPACE_ROOT / "models_test"))

    from adaptcliplib import fusion_fun
    from dino_align_model import fuse_values, knn1_cosine_distance_grid, resolve_dino_layers
    from eval_comparison_adaptclip import gpu_gaussian_filter
    from eval_comparison_experiment_v import (
        ExperimentVBundle,
        _safe_harmonic_mean,
        assemble_combo_memories,
        encode_unique_refs_dual,
    )
    from h_inference import select_score
    from q_refaug_tta_model import apply_view, invert_view, resolve_query_views, resolve_ref_views
    from tools import get_transform, setup_seed

    t0 = time.time()
    combos = [(k, s) for k in shots for s in seeds]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    setup_seed(seeds[0])

    ref_views = resolve_ref_views("d4")
    query_views = resolve_query_views("hflip")
    dino_layers = resolve_dino_layers("midhigh4")
    w_cfg = WEIGHTS["CARD"]
    src = w_cfg["train_on_visa"] if dataset.lower() == "mvtec" else w_cfg["train_on_mvtec"]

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
    ds_dir = DATASETS_ROOT / dataset
    meta = json.loads((ds_dir / "meta.json").read_text(encoding="utf-8"))
    meta_test = meta["test"]
    meta_train = meta.get("train") or meta_test
    obj_list = list(meta_test.keys())

    card_records = {c: [] for c in combos}
    lite_records = {c: [] for c in combos}

    def _branch_score_with_precomputed_vata(
        pq_mod, rma_mod, hook_mod, va_g_s, va_p_s, ta_g_s, ta_p_s, sf, sp, pf, pp, sigma_val: float
    ):
        _, local_logits = rma_mod(sp, pp)
        before = hook_mod.calls
        with hook_mod.active(True):
            pq_g, pq_p, align_local = pq_mod(sf, sp, pf, pp)
        if hook_mod.calls - before != 4:
            raise RuntimeError("Incorrect CRA layer coverage in CARD/CARD-Lite image score prediction.")
        pqa = torch.concat([v[:, 1].detach().unsqueeze(1) for v in pq_p], dim=1).mean(dim=1).detach()
        no_align = fusion_fun([va_p_s, ta_p_s, pqa], fusion_type="average_mean")
        align = _safe_harmonic_mean(align_local)[:, 0]

        if isinstance(pq_g, list):
            pq_score = torch.concat([v.softmax(-1).unsqueeze(-1) for v in pq_g], dim=-1).mean(dim=-1).detach()[:, 1]
        else:
            pq_score = pq_g.softmax(-1)[:, 1].detach()
        fixed_global = fusion_fun([va_g_s, ta_g_s, pq_score], fusion_type="average_mean")

        local_rma = local_logits.softmax(1)[:, 1]
        raw_25 = _safe_harmonic_mean([(3.0 * no_align + local_rma) / 4.0, align])
        map_25 = gpu_gaussian_filter(raw_25.float(), sigma=sigma_val)
        max_25 = map_25.flatten(1).max(1).values
        se25 = _safe_harmonic_mean([fixed_global, max_25]).detach().cpu()
        return select_score(se25, fixed_global.detach().cpu(), "H")

    try:
        with torch.no_grad():
            for cls_name in obj_list:
                pool = [x for x in meta_train.get(cls_name, []) if int(x.get("anomaly", 0)) == 0] or meta_train.get(cls_name, [])
                combo_rps, unique_rps, seen = {}, [], set()
                for k, s in combos:
                    idxs = sample_indices_official(len(pool), k, s)
                    rps = [pool[i]["img_path"] for i in idxs]
                    combo_rps[(k, s)] = rps
                    for rp in rps:
                        if rp not in seen:
                            seen.add(rp)
                            unique_rps.append(rp)

                ref_clip_map, ref_dino_map = encode_unique_refs_dual(
                    bundle, str(ds_dir), unique_rps, preprocess, ref_views, batch_size=8
                )
                clip_mems, dino_mems = assemble_combo_memories(
                    combo_rps, ref_clip_map, ref_dino_map, len(ref_views), 4, len(dino_layers)
                )
                del ref_clip_map, ref_dino_map

                test_items = meta_test[cls_name]
                chunk_sz = 16
                for ch_start in tqdm(
                    range(0, len(test_items), chunk_sz),
                    desc=f"CARD+Lite {dataset}/{cls_name}",
                    leave=False,
                ):
                    chunk = test_items[ch_start : ch_start + chunk_sz]
                    chunk_images = torch.stack(
                        [preprocess(_load_rgb_pil(str(ds_dir / x["img_path"]))) for x in chunk], dim=0
                    )
                    n_q = chunk_images.shape[0]

                    # 1) Encode CLIP + DINOv2 + query-only VA/TA ONCE per TTA view
                    encoded_views = {}
                    for view in query_views:
                        transformed = apply_view(chunk_images, view)
                        c_img_p, c_pat_p, d_p = [], [[] for _ in range(4)], [[] for _ in range(len(dino_layers))]
                        o_vg, o_vp, o_tg, o_tp = [], [], [], []
                        p_vg, p_vp, p_tg, p_tp = [], [], [], []
                        for st in range(0, n_q, 8):
                            sub = transformed[st : st + 8]
                            cf, cp = bundle.encode_clip(sub)
                            c_img_p.append(cf.detach().cpu())
                            for li in range(4):
                                c_pat_p[li].append(cp[li].detach().cpu())

                            if run_card:
                                vg, vp = bundle.o_visual(cf, cp, bundle.o_textual.static_text_features)
                                tg, tp = bundle.o_textual.compute_global_local_score(cf, cp, bundle.o_text)
                                o_vg.append(vg.softmax(-1)[:, 1].detach().cpu())
                                o_vp.append(vp[:, 1].detach().cpu())
                                o_tg.append(tg.softmax(-1)[:, 1].detach().cpu())
                                o_tp.append(tp[:, 1].detach().cpu())
                                del vg, vp, tg, tp

                            if run_lite:
                                vg, vp = bundle.p_visual(cf, cp, bundle.p_textual.static_text_features)
                                tg, tp = bundle.p_textual.compute_global_local_score(cf, cp, bundle.p_text)
                                p_vg.append(vg.softmax(-1)[:, 1].detach().cpu())
                                p_vp.append(vp[:, 1].detach().cpu())
                                p_tg.append(tg.softmax(-1)[:, 1].detach().cpu())
                                p_tp.append(tp[:, 1].detach().cpu())
                                del vg, vp, tg, tp

                            df = bundle.encode_dino(sub)
                            for li in range(len(dino_layers)):
                                d_p[li].append(df[li].detach().cpu())
                            del sub, cf, cp, df

                        encoded_views[view] = {
                            "cf": torch.cat(c_img_p, dim=0),
                            "cp": [torch.cat(p, dim=0) for p in c_pat_p],
                            "df": [torch.cat(p, dim=0) for p in d_p],
                            "o_vata": (
                                torch.cat(o_vg, dim=0), torch.cat(o_vp, dim=0),
                                torch.cat(o_tg, dim=0), torch.cat(o_tp, dim=0),
                            ) if run_card else None,
                            "p_vata": (
                                torch.cat(p_vg, dim=0), torch.cat(p_vp, dim=0),
                                torch.cat(p_tg, dim=0), torch.cat(p_tp, dim=0),
                            ) if run_lite else None,
                        }
                        del transformed

                    # 2) Evaluate all 9 (k_shot, seed) combos reusing shared encodings & VA/TA
                    for c in combos:
                        img_mem_dev = clip_mems[c][0].to(device)
                        pat_mems_dev = [p.to(device) for p in clip_mems[c][1]]
                        dino_mems_dev = [d.to(device, dtype=torch.float32) for d in dino_mems[c]]
                        s_aug = img_mem_dev.shape[0]
                        micro_bs = max(1, min(n_q, 32 // max(1, s_aug)))

                        o_view_scores, p_view_scores, dino_view_grids = [], [], []
                        for view in query_views:
                            ev = encoded_views[view]
                            qf_all, qp_all, qd_all = ev["cf"], ev["cp"], ev["df"]
                            o_parts, p_parts = [], []
                            for st in range(0, n_q, micro_bs):
                                ed = min(st + micro_bs, n_q)
                                b_sub = ed - st
                                sf = qf_all[st:ed].to(device)
                                sp = [p[st:ed].to(device) for p in qp_all]
                                pf = img_mem_dev.unsqueeze(0).expand(b_sub, *img_mem_dev.shape).contiguous()
                                pp = [p.unsqueeze(0).expand(b_sub, *p.shape).contiguous() for p in pat_mems_dev]

                                if run_card:
                                    ovg, ovp, otg, otp = ev["o_vata"]
                                    os_b = _branch_score_with_precomputed_vata(
                                        bundle.o_pq, bundle.o_rma, bundle.o_hook,
                                        ovg[st:ed].to(device), ovp[st:ed].to(device),
                                        otg[st:ed].to(device), otp[st:ed].to(device),
                                        sf, sp, pf, pp, bundle.sigma,
                                    )
                                    o_parts.append(os_b)

                                if run_lite:
                                    pvg, pvp, ptg, ptp = ev["p_vata"]
                                    ps_b = _branch_score_with_precomputed_vata(
                                        bundle.p_pq, bundle.p_rma, bundle.p_hook,
                                        pvg[st:ed].to(device), pvp[st:ed].to(device),
                                        ptg[st:ed].to(device), ptp[st:ed].to(device),
                                        sf, sp, pf, pp, bundle.sigma,
                                    )
                                    p_parts.append(ps_b)

                                del sf, sp, pf, pp

                            if run_card:
                                o_view_scores.append(torch.cat(o_parts, dim=0))
                            if run_lite:
                                p_view_scores.append(torch.cat(p_parts, dim=0))

                            grids = [
                                knn1_cosine_distance_grid(qd_all[li].to(device), dino_mems_dev[li], chunk_size=512)
                                for li in range(len(dino_layers))
                            ]
                            avg_g = torch.stack(grids, dim=0).mean(dim=0).detach().cpu()
                            dino_view_grids.append(invert_view(avg_g, view).contiguous())
                            del grids, avg_g

                        # Exact DINOv2 image score directly from distance grid (no map upsampling needed!)
                        d_grid = torch.stack(dino_view_grids, dim=0).mean(dim=0)
                        flat_d = d_grid.flatten(1)
                        top_k = max(1, int(round(flat_d.shape[1] * 0.01)))
                        d_score = flat_d.topk(top_k, dim=1).values.mean(dim=1)

                        if run_card:
                            o_score = torch.stack(o_view_scores, dim=0).mean(dim=0)
                            fused_card = torch.nan_to_num(
                                fuse_values(o_score, d_score, 0.20, mode="linear"), nan=0.0, posinf=0.0, neginf=0.0
                            ).numpy().astype(np.float32)
                            for item, val in zip(chunk, fused_card):
                                card_records[c].append((cls_name, item["img_path"], int(item.get("anomaly", 0)), float(val)))

                        if run_lite:
                            p_score = torch.stack(p_view_scores, dim=0).mean(dim=0)
                            fused_lite = torch.nan_to_num(
                                fuse_values(p_score, d_score, 0.35, mode="linear"), nan=0.0, posinf=0.0, neginf=0.0
                            ).numpy().astype(np.float32)
                            for item, val in zip(chunk, fused_lite):
                                lite_records[c].append((cls_name, item["img_path"], int(item.get("anomaly", 0)), float(val)))

                        del img_mem_dev, pat_mems_dev, dino_mems_dev
                    del encoded_views

                del clip_mems, dino_mems
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
    finally:
        bundle.close()

    elapsed = time.time() - t0
    if run_card:
        save_algo_dataset_outputs(out_root, "CARD", dataset, obj_list, shots, seeds, card_records, elapsed)
    if run_lite:
        save_algo_dataset_outputs(out_root, "CARD-Lite", dataset, obj_list, shots, seeds, lite_records, elapsed)


# =============================================================================
# Cross-Dataset Aggregation & Summary Report
# =============================================================================

def write_summary_tables(out_root: Path, algorithms: list[str], datasets: list[str], shots: list[int], seeds: list[int]):
    out_root.mkdir(parents=True, exist_ok=True)
    ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # Collect per-(algo, dataset, shot) loaded JSON
    loaded = {}
    for algo in algorithms:
        for ds in datasets:
            for k in shots:
                mp = out_root / algo / ds / f"{k}shot" / "error_metrics.json"
                if mp.is_file():
                    loaded[(algo, ds, k)] = json.loads(mp.read_text(encoding="utf-8"))

    # Macro averages across datasets (compute per-seed macro mean first, then 3-seed mean ± std!)
    macro_summary = {}
    csv_rows = []
    for k in shots:
        macro_summary[str(k)] = {}
        for algo in algorithms:
            avail_ds = [ds for ds in datasets if (algo, ds, k) in loaded]
            if not avail_ds:
                continue
            per_seed_macro = {str(s): {} for s in seeds}
            for s in seeds:
                sk = str(s)
                for m in METRICS_ORDER:
                    vals = [
                        loaded[(algo, ds, k)]["per_seed_mean"][sk][m]
                        for ds in avail_ds
                        if sk in loaded[(algo, ds, k)].get("per_seed_mean", {})
                    ]
                    if vals:
                        per_seed_macro[sk][m] = float(np.mean(vals))

            algo_agg = {"n_datasets": len(avail_ds), "datasets": avail_ds}
            row = {"shot": k, "scope": f"Macro-{len(avail_ds)}ds", "algorithm": algo}
            for m in METRICS_ORDER:
                s_vals = [per_seed_macro[str(s)][m] for s in seeds if m in per_seed_macro[str(s)]]
                mv, sv = compute_mean_std(s_vals)
                algo_agg[m] = {"mean": round(mv, 4), "std": round(sv, 4), "fmt": f"{mv:.1f} ± {sv:.1f}"}
                row[m] = f"{mv:.1f} ± {sv:.1f}"
                row[f"{m}_mean"] = round(mv, 4)
                row[f"{m}_std"] = round(sv, 4)
            macro_summary[str(k)][algo] = algo_agg
            csv_rows.append(row)

            # Per-dataset detail rows
            for ds in avail_ds:
                d_data = loaded[(algo, ds, k)]
                drow = {"shot": k, "scope": ds, "algorithm": algo}
                for m in METRICS_ORDER:
                    drow[m] = d_data["mean_std"][m]
                    drow[f"{m}_mean"] = d_data["mean"][m]
                    drow[f"{m}_std"] = d_data["std"][m]
                csv_rows.append(drow)

    is_full_7ds = list(datasets) == SEVEN_DATASETS
    stem = "error_rates_3seed_summary" if is_full_7ds else f"error_rates_3seed_{'_'.join(datasets)}_summary"
    json_path = out_root / f"{stem}.json"
    csv_path = out_root / f"{stem}.csv"
    md_path = out_root / f"{stem}.md"

    # Save JSON
    json_payload = {
        "updated_at": ts,
        "algorithms": algorithms,
        "datasets": datasets,
        "shots": shots,
        "seeds": seeds,
        "macro_summary": macro_summary,
    }
    json_path.write_text(
        json.dumps(json_payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Save CSV
    fields = ["shot", "scope", "algorithm"] + METRICS_ORDER + [f"{m}_mean" for m in METRICS_ORDER] + [f"{m}_std" for m in METRICS_ORDER]
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(csv_rows)

    # Save Markdown
    scope_label = "七数据集" if is_full_7ds else f"自定义数据集（{', '.join(datasets)}）"
    md = [
        f"# 六对比算法 × {scope_label} × 三随机种子（10/20/30）误检率（FPR）与漏检率（FNR）完整汇总",
        "",
        f"- 更新时间：`{ts}`",
        f"- 数据集（{len(datasets)} 个）：`{', '.join(datasets)}`",
        f"- Shot / Seed：`shots={shots}`, `seeds={seeds}`（3-seed `mean ± std`, ddof=1）",
        "- 指标定义（除 `I-AUROC` 越高越好外，其余 6 项均**越低越好**，单位 `%`）：",
        "  - `FPR@F1max` / `FNR@F1max`：最优 `I-F1max` 阈值下的误检率与漏检率",
        "  - `FPR@W0.2` / `FNR@W0.2` / `WeightedErr`：工业不对称代价 `0.2×FPR + 0.8×FNR` 最优阈值下的误检率、漏检率与加权错误率",
        "  - `FPR@95%TPR`：在强制召回率 `≥ 95%`（漏检率 `≤ 5%`）约束下的最低误检率",
        "",
        "## 一、全数据集宏平均对比（3-seed mean ± std, %）",
        "",
        "| Shot | 算法 | 数据集数 | I-AUROC ↑ | FPR@F1max ↓ | FNR@F1max ↓ | FPR@W0.2 ↓ | FNR@W0.2 ↓ | WeightedErr ↓ | FPR@95%TPR ↓ |",
        "| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for k in shots:
        for algo in algorithms:
            ag = macro_summary.get(str(k), {}).get(algo)
            if not ag:
                continue
            md.append(
                f"| {k}-shot | **{algo}** | {ag['n_datasets']} | {ag['I-AUROC']['fmt']} | "
                f"{ag['FPR@F1max']['fmt']} | {ag['FNR@F1max']['fmt']} | "
                f"{ag['FPR@W0.2']['fmt']} | {ag['FNR@W0.2']['fmt']} | "
                f"{ag['WeightedErr']['fmt']} | {ag['FPR@95%TPR']['fmt']} |"
            )

    # part_glass confusion matrix section
    if "part_glass" in datasets:
        md += [
            "",
            "## 二、`part_glass` 真实产线数据集混淆矩阵均值（100 正常 + 29 缺陷，3-seed 均值）",
            "",
            "| Shot | 算法 | I-AUROC ↑ | F1max 误检(FP/100) ↓ | F1max 漏检(FN/29) ↓ | W0.2 误检(FP/100) ↓ | W0.2 漏检(FN/29) ↓ | 95%TPR 误检(FP/100) ↓ |",
            "| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        for k in shots:
            for algo in algorithms:
                d = loaded.get((algo, "part_glass", k))
                if not d:
                    continue
                cls_key = next(iter(d["per_class"].keys()))
                ps = d["per_class"][cls_key]["per_seed"]
                fp_f1 = np.mean([ps[str(s)]["cm_F1max"]["FP"] for s in seeds if str(s) in ps])
                fn_f1 = np.mean([ps[str(s)]["cm_F1max"]["FN"] for s in seeds if str(s) in ps])
                fp_w = np.mean([ps[str(s)]["cm_W0.2"]["FP"] for s in seeds if str(s) in ps])
                fn_w = np.mean([ps[str(s)]["cm_W0.2"]["FN"] for s in seeds if str(s) in ps])
                fp_95 = np.mean([ps[str(s)]["cm_95TPR"]["FP"] for s in seeds if str(s) in ps])
                md.append(
                    f"| {k}-shot | **{algo}** | {d['mean_std']['I-AUROC']} | "
                    f"{fp_f1:.1f} / 100 | {fn_f1:.1f} / 29 | "
                    f"{fp_w:.1f} / 100 | {fn_w:.1f} / 29 | {fp_95:.1f} / 100 |"
                )

    md += [
        "",
        "## 三、逐数据集详细结果（3-seed mean ± std, %）",
        "",
        "| Shot | Dataset | 算法 | I-AUROC ↑ | FPR@F1max ↓ | FNR@F1max ↓ | WeightedErr ↓ | FPR@95%TPR ↓ |",
        "| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for k in shots:
        for ds in datasets:
            for algo in algorithms:
                d = loaded.get((algo, ds, k))
                if not d:
                    continue
                ms = d["mean_std"]
                md.append(
                    f"| {k}-shot | {ds} | {algo} | {ms['I-AUROC']} | {ms['FPR@F1max']} | "
                    f"{ms['FNR@F1max']} | {ms['WeightedErr']} | {ms['FPR@95%TPR']} |"
                )

    md_path.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(
        f"\nSaved Plan B error-rate summary:\n"
        f"  - {md_path}\n"
        f"  - {csv_path}\n"
        f"  - {json_path}",
        flush=True,
    )


# =============================================================================
# Multi-Env Orchestrator & CLI
# =============================================================================

def run_orchestrator(args):
    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    script_path = Path(__file__).resolve()

    if args.aggregate_only:
        write_summary_tables(out_root, args.algorithms, args.datasets, args.shots, args.seeds)
        return

    # Build deduplicated worker plan (merge CARD + CARD-Lite into one GPU pass when both requested)
    worker_jobs = []
    has_card = "CARD" in args.algorithms
    has_lite = "CARD-Lite" in args.algorithms
    non_card_algos = [a for a in args.algorithms if a not in ("CARD", "CARD-Lite")]

    for algo in non_card_algos:
        for ds in args.datasets:
            worker_jobs.append((algo, [algo], ds))

    if has_card and has_lite:
        for ds in args.datasets:
            worker_jobs.append(("CARD_and_Lite", ["CARD", "CARD-Lite"], ds))
    elif has_card:
        for ds in args.datasets:
            worker_jobs.append(("CARD", ["CARD"], ds))
    elif has_lite:
        for ds in args.datasets:
            worker_jobs.append(("CARD-Lite", ["CARD-Lite"], ds))

    total_jobs = len(worker_jobs)
    t_all = time.time()
    for idx, (worker_key, covers_algos, ds) in enumerate(worker_jobs, 1):
        if args.resume and all(algo_dataset_complete(out_root, a, ds, args.shots, args.seeds) for a in covers_algos):
            print(f"[{idx}/{total_jobs}] [SKIP-RESUME] {worker_key} on {ds} already completed.", flush=True)
            continue

        py_exe = ENV_PYTHON[worker_key]
        if not py_exe.is_file():
            raise FileNotFoundError(f"Conda Python not found for {worker_key}: {py_exe}")

        cmd = [
            str(py_exe),
            str(script_path),
            "--worker_algo",
            worker_key,
            "--worker_dataset",
            ds,
            "--shots",
            *[str(k) for k in args.shots],
            "--seeds",
            *[str(s) for s in args.seeds],
            "--out_root",
            str(out_root),
        ]
        print(
            f"\n[{idx}/{total_jobs}] >>> Running {worker_key} on {ds} "
            f"(shots={args.shots}, seeds={args.seeds}, env={py_exe.parent.name}) ...",
            flush=True,
        )
        t_job = time.time()
        proc = subprocess.run(
            cmd,
            cwd=str(WORKSPACE_ROOT),
            env=build_conda_env(py_exe),
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if proc.returncode != 0:
            raise RuntimeError(f"Worker {worker_key} failed on {ds} (rc={proc.returncode})")
        print(f"[{idx}/{total_jobs}] <<< Finished {worker_key} on {ds} in {time.time() - t_job:.1f}s", flush=True)
        gc.collect()

    write_summary_tables(out_root, args.algorithms, args.datasets, args.shots, args.seeds)
    print(f"\nAll Plan B error-rate jobs finished in {(time.time() - t_all) / 60.0:.2f} min.", flush=True)


def run_worker(args):
    out_root = Path(args.out_root)
    wk = args.worker_algo
    ds = args.worker_dataset
    if wk == "WinCLIP+":
        worker_winclip(ds, args.shots, args.seeds, out_root)
    elif wk == "AdaptCLIP":
        worker_adaptclip(ds, args.shots, args.seeds, out_root)
    elif wk == "AnomalyDINO":
        worker_anomalydino(ds, args.shots, args.seeds, out_root)
    elif wk == "FoundAD":
        worker_foundad(ds, args.shots, args.seeds, out_root)
    elif wk == "CARD_and_Lite":
        worker_card_and_lite(ds, args.shots, args.seeds, out_root, run_card=True, run_lite=True)
    elif wk == "CARD":
        worker_card_and_lite(ds, args.shots, args.seeds, out_root, run_card=True, run_lite=False)
    elif wk == "CARD-Lite":
        worker_card_and_lite(ds, args.shots, args.seeds, out_root, run_card=False, run_lite=True)
    else:
        raise ValueError(f"Unknown worker_algo: {wk}")


def main():
    parser = argparse.ArgumentParser("Plan B: 6-algorithm x 7-dataset x 3-shot x 3-seed FPR/FNR Evaluator")
    parser.add_argument("--algorithms", nargs="+", default=ALL_ALGORITHMS, choices=ALL_ALGORITHMS)
    parser.add_argument("--datasets", nargs="+", default=SEVEN_DATASETS)
    parser.add_argument("--shots", type=int, nargs="+", default=ALL_SHOTS)
    parser.add_argument("--seeds", type=int, nargs="+", default=ALL_SEEDS)
    parser.add_argument("--out_root", type=str, default=str(DEFAULT_OUT_ROOT))
    parser.add_argument("--resume", action="store_true", default=True)
    parser.add_argument("--no_resume", dest="resume", action="store_false")
    parser.add_argument("--aggregate_only", action="store_true", default=False)
    parser.add_argument("--worker_algo", type=str, default=None)
    parser.add_argument("--worker_dataset", type=str, default=None)
    args = parser.parse_args()

    if args.worker_algo is not None:
        run_worker(args)
    else:
        run_orchestrator(args)


if __name__ == "__main__":
    main()
