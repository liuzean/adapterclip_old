r"""Scheme-B multi-dataset comparison evaluation script for official AdaptCLIP.

Reuses official AdaptCLIP modules (adaptcliplib, test helpers, tools) without
modifying any original source files.

Optimization (100% mathematically equivalent to running 9 independent passes):
  For a fixed dataset and checkpoint, query image CLIP features, VisualAdapter
  outputs, and TextualAdapter outputs are independent of k_shot (1/2/4) and
  seed (10/20/30). This script iterates per category in a single streaming pass:
    1. Samples k-shot normal references for every (k_shot, seed) using exact
       official AdaptCLIP sampling (torch.manual_seed(seed) + torch.randint).
    2. Encodes deduplicated reference images once and builds all (k, seed)
       prompt memories for the current category.
    3. Streams query batches once: runs CLIP visual backbone + VA + TA once,
       then feeds the shared features to PQAdapter for each (k, seed).
    4. Evaluates all 6 metrics per (k, seed) for the category immediately and
       releases pixel maps before moving to the next category.
    5. Aggregates per-seed metrics and computes 3-seed mean ± std (ddof=1,
       matching official tools/compute_fs_mean_std.py).
"""

import argparse
import gc
import json
import logging
import os
import time
import warnings

import numpy as np
import tifffile as tiff
import torch
import torch.nn.functional as F
import torch.utils.data as data
from PIL import Image, UnidentifiedImageError
from tabulate import tabulate
from tqdm import tqdm

import adaptcliplib
from adaptcliplib import PQAdapter, TextualAdapter, VisualAdapter, fusion_fun
from test import DEFAULT_PRETRAINED_MODEL, resolve_pretrained_model_type
from tools import Evaluator, get_transform, setup_seed

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

METRICS_ORDER = ["I-AUROC", "I-AP", "I-F1max", "P-AUROC", "P-AP", "P-F1max"]

_GAUSS_KERNEL_CACHE = {}


def gpu_gaussian_filter(x: torch.Tensor, sigma: float = 4.0, truncate: float = 4.0) -> torch.Tensor:
    """Exact GPU separable 2D Gaussian filter matching scipy.ndimage.gaussian_filter (mode='reflect')."""
    if sigma <= 0:
        return x
    radius = int(truncate * sigma + 0.5)
    key = (float(sigma), float(truncate), str(x.device), x.dtype)
    k = _GAUSS_KERNEL_CACHE.get(key)
    if k is None:
        coords = torch.arange(-radius, radius + 1, device=x.device, dtype=torch.float32)
        k1d = torch.exp(-0.5 * (coords / float(sigma)) ** 2)
        k1d = (k1d / k1d.sum()).to(dtype=x.dtype)
        k = (k1d.view(1, 1, -1, 1), k1d.view(1, 1, 1, -1))
        _GAUSS_KERNEL_CACHE[key] = k
    kh, kw = k

    def _pad_reflect_scipy(t: torch.Tensor, pad: int, dim: int) -> torch.Tensor:
        left = torch.flip(t.narrow(dim, 0, pad), dims=(dim,))
        right = torch.flip(t.narrow(dim, t.shape[dim] - pad, pad), dims=(dim,))
        return torch.cat([left, t, right], dim=dim)

    t = x.unsqueeze(1)
    t = F.conv2d(_pad_reflect_scipy(t, radius, dim=2), kh)
    t = F.conv2d(_pad_reflect_scipy(t, radius, dim=3), kw)
    return t[:, 0]


def _load_rgb(path):
    try:
        img = Image.open(path)
    except UnidentifiedImageError:
        img = Image.fromarray(tiff.imread(path))
    if img.mode == "L":
        img = Image.merge("RGB", (img.copy(), img.copy(), img.copy()))
    elif img.mode != "RGB":
        img = img.convert("RGB")
    return img


def _load_mask(root, mask_path, img_size_wh, anomaly):
    w, h = img_size_wh
    if anomaly == 0 or not mask_path:
        return Image.fromarray(np.zeros((h, w), dtype=np.uint8), mode="L")
    full_path = os.path.join(root, mask_path)
    if not os.path.isfile(full_path):
        return Image.fromarray(np.zeros((h, w), dtype=np.uint8), mode="L")
    mask = np.array(Image.open(full_path).convert("L")) > 0
    return Image.fromarray(mask.astype(np.uint8) * 255, mode="L")


class SingleClassTestDataset(data.Dataset):
    def __init__(self, root, items, transform, target_transform):
        self.root = root
        self.items = items
        self.transform = transform
        self.target_transform = target_transform

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        d = self.items[idx]
        img_path = os.path.join(self.root, d["img_path"])
        img = _load_rgb(img_path)
        anomaly = int(d.get("anomaly", 0))
        img_mask = _load_mask(self.root, d.get("mask_path", ""), img.size, anomaly)
        return {
            "img": self.transform(img),
            "img_mask": self.target_transform(img_mask),
            "cls_name": d["cls_name"],
            "anomaly": anomaly,
            "img_path": img_path,
        }


def build_logger(save_dir, log_name):
    os.makedirs(save_dir, exist_ok=True)
    logger = logging.getLogger(f"adaptclip_{save_dir}_{log_name}")
    logger.handlers.clear()
    logger.setLevel(logging.INFO)
    logger.propagate = False
    fmt = logging.Formatter("%(asctime)s - %(levelname)s: %(message)s", datefmt="%y-%m-%d %H:%M:%S")
    fh = logging.FileHandler(os.path.join(save_dir, log_name), mode="w", encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(sh)
    return logger


def sample_indices_official(pool_len, k_shot, seed):
    """Exact match to official AdaptCLIP PromptDataset sampling."""
    torch.manual_seed(seed)
    return torch.randint(0, pool_len, (k_shot,)).tolist()


def compute_mean_std(values):
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return float("nan"), float("nan")
    mean_v = float(np.mean(arr))
    std_v = float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0
    return mean_v, std_v


def evaluate_six_metrics_isolated(res_dict, cls_name, device):
    """Run fresh image & pixel Evaluators per (class, combo) so torchmetrics never leaks VRAM or state."""
    img_eval = Evaluator(device, metrics=["I-AUROC", "I-AP", "I-F1max"], sample_level=False)
    img_res = img_eval.run(res_dict, cls_name)
    del img_eval

    pix_eval = Evaluator(device, metrics=["P-AUROC", "P-AP", "P-F1max"], sample_level=False)
    pix_res = pix_eval.run(res_dict, cls_name)
    del pix_eval

    out = {}
    out.update(img_res)
    out.update(pix_res)
    return out


@torch.no_grad()
def encode_unique_prompts(model, root, rel_paths, preprocess, features_list, dpam_layer, batch_size, device):
    """Encode deduplicated normal support images once for the current class."""
    img_tensors = [preprocess(_load_rgb(os.path.join(root, rp))) for rp in rel_paths]
    feat_img_list = []
    feat_patch_lists = [[] for _ in range(len(features_list))]

    for i in range(0, len(img_tensors), batch_size):
        batch = torch.stack(img_tensors[i : i + batch_size], dim=0).to(device)
        img_f, patch_fs = model.encode_image(batch, features_list, DPAM_layer=dpam_layer)
        feat_img_list.append(img_f)
        for l_idx in range(len(features_list)):
            feat_patch_lists[l_idx].append(patch_fs[l_idx])

    all_img_f = torch.cat(feat_img_list, dim=0)  # [U, D]
    all_patch_fs = [torch.cat(pl, dim=0) for pl in feat_patch_lists]  # list of [U, L, D]
    return {
        rp: (all_img_f[idx], [pf[idx] for pf in all_patch_fs])
        for idx, rp in enumerate(rel_paths)
    }


@torch.no_grad()
def run_eval(args):
    t0 = time.time()
    os.makedirs(args.save_root, exist_ok=True)
    shots = list(args.shots)
    seeds = list(args.seeds)
    combos = [(k, s) for k in shots for s in seeds]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    pretrained_model_type = resolve_pretrained_model_type(args.pretrained_model)
    if pretrained_model_type == "ViT-L/14@336px":
        model, _ = adaptcliplib.load(args.pretrained_model, device=device)
        model.visual.DAPM_replace(DPAM_layer=20)
        patch_size = 14
        input_dim = 768
        dpam_layer = 20
    elif pretrained_model_type == "VITB16_PLUS_240":
        model, _ = adaptcliplib.load(args.pretrained_model, device=device)
        model.visual.DAPM_replace(DPAM_layer=10)
        patch_size = 16
        input_dim = 640
        dpam_layer = 10
    else:
        raise ValueError(f"Unsupported pretrained model: {args.pretrained_model}")

    preprocess, target_transform = get_transform(image_size=args.image_size)
    with open(os.path.join(args.test_data_path, "meta.json"), "r", encoding="utf-8") as f:
        meta = json.load(f)
    meta_test = meta["test"]
    meta_train = meta.get("train") or meta_test
    obj_list = list(meta_test.keys())

    textual_learner = TextualAdapter(model.to("cpu"), args.image_size, args.n_ctx)
    visual_learner = VisualAdapter(
        args.image_size, patch_size, input_dim=input_dim, reduction=args.vl_reduction
    )
    pq_learner = PQAdapter(
        args.image_size,
        patch_size,
        context=args.pq_context,
        input_dim=input_dim,
        mid_dim=args.pq_mid_dim,
        layers_num=len(args.features_list),
    )

    checkpoint_adapter = torch.load(args.checkpoint_path, map_location="cpu")
    textual_learner.load_state_dict(checkpoint_adapter["textual_learner"])
    visual_learner.load_state_dict(checkpoint_adapter["visual_learner"])
    pq_learner.load_state_dict(checkpoint_adapter["pq_learner"])

    model.to(device).eval()
    textual_learner.to(device).eval()
    visual_learner.to(device).eval()
    pq_learner.to(device).eval()

    textual_learner.prepare_static_text_feature(model)
    static_text_features = textual_learner.static_text_features
    learned_prompts, tokenized_prompts = textual_learner()
    learned_text_features = model.encode_text_learn(learned_prompts, tokenized_prompts).float()

    # Storage for per-combo per-class metrics and prompt logs
    per_combo_cls_metrics = {c: {} for c in combos}
    per_combo_prompts = {c: [] for c in combos}

    print(
        f"[AdaptCLIP Scheme-B] dataset={args.dataset} | classes={len(obj_list)} | "
        f"shots={shots} | seeds={seeds} | ckpt={args.checkpoint_path}"
    )

    for cls_name in obj_list:
        train_pool = meta_train.get(cls_name, [])
        if not train_pool:
            raise RuntimeError(f"No train samples for class '{cls_name}' in {args.test_data_path}")

        # 1) Sample all (k, seed) indices and deduplicate reference image paths
        combo_rel_paths = {}
        unique_paths_ordered = []
        seen_paths = set()
        for k, s in combos:
            idxs = sample_indices_official(len(train_pool), k, s)
            rps = [train_pool[i]["img_path"] for i in idxs]
            combo_rel_paths[(k, s)] = rps
            for rp in rps:
                per_combo_prompts[(k, s)].append(f"{cls_name}\t{rp}")
                if rp not in seen_paths:
                    seen_paths.add(rp)
                    unique_paths_ordered.append(rp)

        # 2) Encode deduplicated references once & build per-(k, seed) memory tensors
        ref_feat_map = encode_unique_prompts(
            model,
            args.test_data_path,
            unique_paths_ordered,
            preprocess,
            args.features_list,
            dpam_layer,
            args.batch_size,
            device,
        )
        combo_memories = {}
        n_layers = len(args.features_list)
        for k, s in combos:
            rps = combo_rel_paths[(k, s)]
            img_mem = torch.stack([ref_feat_map[rp][0] for rp in rps], dim=0)  # [k, D]
            patch_mems = [
                torch.stack([ref_feat_map[rp][1][l_i] for rp in rps], dim=0)  # [k, L, D]
                for l_i in range(n_layers)
            ]
            combo_memories[(k, s)] = (img_mem, patch_mems)
        del ref_feat_map

        # 3) Single streaming pass over current class test images
        cls_test_ds = SingleClassTestDataset(
            args.test_data_path, meta_test[cls_name], preprocess, target_transform
        )
        cls_loader = data.DataLoader(
            cls_test_ds, batch_size=args.batch_size, shuffle=False, num_workers=0
        )

        gt_masks_cls = []
        gt_anoms_cls = []
        pr_masks_by_combo = {c: [] for c in combos}
        pr_anoms_by_combo = {c: [] for c in combos}

        for items in tqdm(cls_loader, desc=f"AdaptCLIP {args.dataset}/{cls_name}", leave=False):
            query_image = items["img"].to(device)
            b = query_image.shape[0]
            gt_anom = items["anomaly"].int()
            gt_mask = (items["img_mask"][:, 0] > 0.5).int()
            gt_masks_cls.append(gt_mask)
            gt_anoms_cls.append(gt_anom)

            # Shared backbone + VA + TA (computed ONCE for all 9 (shot, seed) combos)
            query_feats, query_patch_feats = model.encode_image(
                query_image, args.features_list, DPAM_layer=dpam_layer
            )
            global_vl_logit, local_vl_map = visual_learner(
                query_feats, query_patch_feats, static_text_features
            )
            local_vl_map = local_vl_map[:, 1].detach()
            global_vl_score = global_vl_logit.softmax(-1)[:, 1].detach()

            global_tl_logit, local_tl_map = textual_learner.compute_global_local_score(
                query_feats, query_patch_feats, learned_text_features
            )
            local_tl_map = local_tl_map[:, 1].detach()
            global_tl_score = global_tl_logit.softmax(-1)[:, 1].detach()

            # Lightweight PQAdapter + fusion for each (k, seed)
            for combo in combos:
                img_mem, patch_mems = combo_memories[combo]
                prompt_feats = img_mem.unsqueeze(0).expand(b, -1, -1).contiguous()
                prompt_patch_feats = [
                    pm.unsqueeze(0).expand(b, -1, -1, -1).contiguous() for pm in patch_mems
                ]

                global_pq_logit, local_pq_map_list, align_score_list = pq_learner(
                    query_feats, query_patch_feats, prompt_feats, prompt_patch_feats
                )
                local_pq_map = (
                    torch.concat([x[:, 1].unsqueeze(1) for x in local_pq_map_list], dim=1)
                    .mean(dim=1)
                    .detach()
                )
                align_score = fusion_fun(align_score_list, fusion_type="harmonic_mean")[:, 0]

                if isinstance(global_pq_logit, list):
                    global_pq_score = (
                        torch.concat(
                            [x.softmax(-1).unsqueeze(-1) for x in global_pq_logit], dim=-1
                        )
                        .mean(dim=-1)[:, 1]
                        .detach()
                    )
                else:
                    global_pq_score = global_pq_logit.softmax(-1)[:, 1].detach()

                pixel_map = fusion_fun(
                    [local_vl_map, local_tl_map, local_pq_map], fusion_type=args.fusion_type
                )
                pixel_map = fusion_fun([pixel_map, align_score], fusion_type="harmonic_mean")
                pixel_map = gpu_gaussian_filter(pixel_map.float(), sigma=float(args.sigma))
                pixel_map = torch.nan_to_num(pixel_map, nan=0.0, posinf=0.0, neginf=0.0)

                anomaly_map_max = pixel_map.view(b, -1).max(dim=1).values
                image_pred = fusion_fun(
                    [global_vl_score, global_tl_score, global_pq_score],
                    fusion_type=args.fusion_type,
                )
                image_pred = fusion_fun([image_pred, anomaly_map_max], fusion_type="harmonic_mean")
                image_pred = torch.nan_to_num(image_pred, nan=0.0, posinf=0.0, neginf=0.0).cpu()

                pr_masks_by_combo[combo].append(pixel_map.cpu())
                pr_anoms_by_combo[combo].append(image_pred)

        # 4) Evaluate current category across all combos and immediately release memory
        gt_masks_cat = torch.cat(gt_masks_cls, dim=0).to(device)
        gt_anoms_cat = torch.cat(gt_anoms_cls, dim=0).to(device)
        cls_names_arr = np.array([cls_name] * gt_anoms_cat.shape[0])

        for combo in combos:
            pr_masks_cat = torch.cat(pr_masks_by_combo[combo], dim=0).to(device)
            pr_anoms_cat = torch.cat(pr_anoms_by_combo[combo], dim=0).to(device)
            res_dict = {
                "cls_names": cls_names_arr,
                "gt_masks": gt_masks_cat,
                "pr_masks": pr_masks_cat,
                "gt_anomalys": gt_anoms_cat,
                "pr_anomalys": pr_anoms_cat,
            }
            m_res = evaluate_six_metrics_isolated(res_dict, cls_name, device)
            per_combo_cls_metrics[combo][cls_name] = {
                m: round(float(m_res[m] * 100.0), 4) for m in METRICS_ORDER
            }
            del pr_masks_cat, pr_anoms_cat, res_dict
            pr_masks_by_combo[combo].clear()
            pr_anoms_by_combo[combo].clear()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        del gt_masks_cat, gt_anoms_cat, gt_masks_cls, gt_anoms_cls, combo_memories
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    elapsed_total = round(time.time() - t0, 2)

    # 5) Save per-shot per-seed JSONs, aggregated mean ± std metrics.json, and log.txt
    for k in shots:
        shot_dir = os.path.join(args.save_root, f"{k}shot")
        os.makedirs(shot_dir, exist_ok=True)
        logger = build_logger(shot_dir, "log.txt")

        per_seed_mean = {}
        for s in seeds:
            prompt_path = os.path.join(shot_dir, f"prompts_seed{s}.txt")
            with open(prompt_path, "w", encoding="utf-8") as f:
                f.write("\n".join(per_combo_prompts[(k, s)]) + "\n")

            cls_map = per_combo_cls_metrics[(k, s)]
            seed_mean = {
                m: round(float(np.nanmean([cls_map[c][m] for c in obj_list])), 4)
                for m in METRICS_ORDER
            }
            per_seed_mean[str(s)] = seed_mean
            seed_payload = {
                "algorithm": "AdaptCLIP",
                "dataset": args.dataset,
                "test_data_path": args.test_data_path,
                "k_shots": k,
                "seed": s,
                "checkpoint_path": args.checkpoint_path,
                "image_size": args.image_size,
                "metrics_order": METRICS_ORDER,
                "mean": seed_mean,
                "per_class": cls_map,
            }
            with open(os.path.join(shot_dir, f"metrics_seed{s}.json"), "w", encoding="utf-8") as f:
                json.dump(seed_payload, f, indent=2, ensure_ascii=False)

        agg_mean, agg_std, agg_fmt = {}, {}, {}
        for m in METRICS_ORDER:
            mv, sv = compute_mean_std([per_seed_mean[str(s)][m] for s in seeds])
            agg_mean[m] = round(mv, 4)
            agg_std[m] = round(sv, 4)
            agg_fmt[m] = f"{mv:.1f} ± {sv:.1f}"

        per_class_mean, per_class_std, per_class_fmt = {}, {}, {}
        for c in obj_list:
            per_class_mean[c], per_class_std[c], per_class_fmt[c] = {}, {}, {}
            for m in METRICS_ORDER:
                mv, sv = compute_mean_std([per_combo_cls_metrics[(k, s)][c][m] for s in seeds])
                per_class_mean[c][m] = round(mv, 4)
                per_class_std[c][m] = round(sv, 4)
                per_class_fmt[c][m] = f"{mv:.1f} ± {sv:.1f}"

        table_rows = []
        for c in obj_list:
            table_rows.append([c] + [per_class_fmt[c][m] for m in METRICS_ORDER])
        if len(obj_list) > 1:
            table_rows.append(["Avg"] + [agg_fmt[m] for m in METRICS_ORDER])
        tab = tabulate(table_rows, headers=["Name"] + METRICS_ORDER, tablefmt="pipe")
        logger.info(
            f"AdaptCLIP | dataset={args.dataset} | {k}-shot | seeds={seeds} | total_ds_time={elapsed_total}s\n{tab}"
        )

        summary_payload = {
            "algorithm": "AdaptCLIP",
            "dataset": args.dataset,
            "test_data_path": args.test_data_path,
            "k_shots": k,
            "seeds": seeds,
            "std_ddof": 1 if len(seeds) > 1 else 0,
            "checkpoint_path": args.checkpoint_path,
            "image_size": args.image_size,
            "dataset_total_elapsed_sec": elapsed_total,
            "metrics_order": METRICS_ORDER,
            "mean": agg_mean,
            "std": agg_std,
            "mean_std": agg_fmt,
            "per_seed_mean": per_seed_mean,
            "per_class_mean": per_class_mean,
            "per_class_std": per_class_std,
        }
        out_json = os.path.join(shot_dir, "metrics.json")
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(summary_payload, f, indent=2, ensure_ascii=False)
        logger.info(f"Saved aggregated metrics JSON to: {out_json}")


def main():
    parser = argparse.ArgumentParser("AdaptCLIP Scheme-B Comparison Eval")
    parser.add_argument("--dataset", type=str, required=True)
    parser.add_argument("--test_data_path", type=str, required=True)
    parser.add_argument("--save_root", type=str, required=True)
    parser.add_argument("--checkpoint_path", type=str, required=True)
    parser.add_argument("--pretrained_model", type=str, default=DEFAULT_PRETRAINED_MODEL)
    parser.add_argument("--shots", type=int, nargs="+", default=[1, 2, 4])
    parser.add_argument("--seeds", type=int, nargs="+", default=[10, 20, 30])
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--image_size", type=int, default=518)
    parser.add_argument("--features_list", type=int, nargs="+", default=[6, 12, 18, 24])
    parser.add_argument("--n_ctx", type=int, default=12)
    parser.add_argument("--vl_reduction", type=int, default=4)
    parser.add_argument("--pq_mid_dim", type=int, default=128)
    parser.add_argument("--pq_context", action="store_true", default=True)
    parser.add_argument("--fusion_type", type=str, default="average_mean")
    parser.add_argument("--sigma", type=int, default=4)
    args = parser.parse_args()

    setup_seed(args.seeds[0])
    run_eval(args)


if __name__ == "__main__":
    main()
