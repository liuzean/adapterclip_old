r"""Scheme-B multi-seed comparison evaluation script for Experiment V (T_dino).

Evaluates Experiment V (O fresh_joint image score + P five_scratch pixel map +
D4 RefAug + HFlip Query TTA + frozen DINOv2 ViT-L/14 reg4 midhigh4 linear
fusion w_image=0.20, w_pixel=0.20) across 1/2/4-shot x seeds 10/20/30, saving
outputs in the exact comparison-algorithm_results Scheme-B layout so
models_test/run_comparison_baselines.py aggregates them automatically.

Optimization (100% mathematically equivalent to running 9 independent passes):
  For a fixed dataset and checkpoint triple (H, O, P), query CLIP features and
  query DINOv2 patch features for each TTA view ('id', 'hflip') are completely
  independent of (k_shot, seed). Per category:
    1. Samples k-shot normal references for every (k_shot, seed) using exact
       official AdaptCLIP sampling (torch.manual_seed(seed) + torch.randint).
    2. Deduplicates reference images across all (k_shot, seed) combos and
       encodes their D4-augmented CLIP and DINOv2 features ONCE.
    3. Processes queries in bounded chunks (default 16 queries): encodes CLIP
       and DINOv2 for ('id', 'hflip') ONCE per chunk, then evaluates all 9
       (k_shot, seed) combos by transferring each combo's memory once per chunk.
    4. Evaluates all 6 metrics via tools.Evaluator immediately per category and
       releases pixel maps + GPU cache before the next category.
"""
from __future__ import annotations

import argparse
import gc
import json
import logging
import os
import sys
import time
import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import tifffile as tiff
import torch
import torch.utils.data as data
from PIL import Image, UnidentifiedImageError
from tabulate import tabulate
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
MODELS_TEST = Path(__file__).resolve().parent
for _p in (str(ROOT), str(MODELS_TEST)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from dino_align_model import (
    DEFAULT_DINO_CHECKPOINT,
    encode_dino_patches,
    fuse_values,
    grid_to_map_and_score,
    knn1_cosine_distance_grid,
    load_frozen_dinov2,
    resolve_dino_layers,
)
from q_refaug_tta_model import (
    apply_view,
    invert_view,
    resolve_query_views,
    resolve_ref_views,
)

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

METRICS_ORDER = ["I-AUROC", "I-AP", "I-F1max", "P-AUROC", "P-AP", "P-F1max"]
DEFAULT_PRETRAINED_MODEL = Path(r"E:\projects\FSAD\AdaptCLIP\checkpoint\train_base\ViT-L-14-336px.pt")


def _load_rgb(path: str) -> Image.Image:
    try:
        img = Image.open(path)
    except UnidentifiedImageError:
        img = Image.fromarray(tiff.imread(path))
    if img.mode == "L":
        img = Image.merge("RGB", (img.copy(), img.copy(), img.copy()))
    elif img.mode != "RGB":
        img = img.convert("RGB")
    return img


def _load_mask(root: str, mask_path: str, img_size_wh: tuple[int, int], anomaly: int) -> Image.Image:
    w, h = img_size_wh
    if anomaly == 0 or not mask_path:
        return Image.fromarray(np.zeros((h, w), dtype=np.uint8), mode="L")
    full_path = os.path.join(root, mask_path)
    if not os.path.isfile(full_path):
        return Image.fromarray(np.zeros((h, w), dtype=np.uint8), mode="L")
    mask = np.array(Image.open(full_path).convert("L")) > 0
    return Image.fromarray(mask.astype(np.uint8) * 255, mode="L")


class SingleClassTestDataset(data.Dataset):
    def __init__(self, root: str, items: list[dict], transform, target_transform):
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


def build_logger(save_dir: str, log_name: str):
    os.makedirs(save_dir, exist_ok=True)
    logger = logging.getLogger(f"expv_{save_dir}_{log_name}")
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


def sample_indices_official(pool_len: int, k_shot: int, seed: int) -> list[int]:
    """Exact match to official AdaptCLIP PromptDataset sampling."""
    torch.manual_seed(seed)
    return torch.randint(0, pool_len, (k_shot,)).tolist()


def compute_mean_std(values) -> tuple[float, float]:
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return float("nan"), float("nan")
    mean_v = float(np.mean(arr))
    std_v = float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0
    return mean_v, std_v


def evaluate_six_metrics_isolated(res_dict: dict, cls_name: str, device: str) -> dict:
    """Run fresh image & pixel Evaluators per (class, combo) so torchmetrics never leaks VRAM or state."""
    from tools import Evaluator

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


def _safe_harmonic_mean(tensor_list: list[torch.Tensor]) -> torch.Tensor:
    """Exact harmonic mean matching adaptcliplib.fusion_fun while safely returning 0.0 when any term <= 0.

    Prevents (+inf) + (-inf) = NaN when float32 cosine similarity hits 1.0 (e.g., exact
    patch match under D4 RefAug or constant-color background regions), matching official
    AdaptCLIP's nan_to_num(..., 0.0) behavior while staying bit-identical for all > 0 inputs.
    """
    stacked = torch.stack([t.clamp(min=0.0) for t in tensor_list], dim=0)
    has_zero = (stacked <= 0.0).any(dim=0)
    safe_vals = torch.where(stacked <= 0.0, torch.ones_like(stacked), stacked)
    inv_sum = (1.0 / safe_vals).sum(dim=0)
    hm = stacked.size(0) / inv_sum
    return torch.where(has_zero, torch.zeros_like(hm), hm)


class ExperimentVBundle:
    """Unified O-score + P-map + frozen DINOv2 predictor supporting both MVTec and VisA weights."""

    def __init__(
        self,
        *,
        h_checkpoint: Path,
        o_checkpoint: Path,
        p_checkpoint: Path,
        pretrained_model: Path,
        dino_checkpoint: Path,
        dino_layers: tuple[int, ...],
        image_size: int = 518,
        sigma: int = 4,
        features_list: list[int] | tuple[int, ...] = (6, 12, 18, 24),
        n_ctx: int = 12,
        vl_reduction: int = 4,
        pq_mid_dim: int = 128,
        pq_context: bool = True,
        dpam_layer: int = 20,
        device: str = "cuda",
    ):
        import adaptcliplib
        from adaptcliplib import PQAdapter, TextualAdapter, VisualAdapter
        from cra_model import ContextResidualAggregation, PQAResidualHook
        from rma_model import ReferenceMatchingAdapter
        from test import resolve_pretrained_model_type

        self.device = device
        self.dpam_layer = int(dpam_layer)
        self.dino_layers = tuple(dino_layers)
        self.image_size = int(image_size)
        self.sigma = float(sigma)
        self.config = SimpleNamespace(
            features_list=list(features_list),
            image_size=int(image_size),
            n_ctx=int(n_ctx),
            vl_reduction=int(vl_reduction),
            pq_mid_dim=int(pq_mid_dim),
            pq_context=bool(pq_context),
            sigma=int(sigma),
        )

        if resolve_pretrained_model_type(str(pretrained_model)) != "ViT-L/14@336px":
            raise ValueError(f"Experiment V requires CLIP ViT-L/14@336px, got {pretrained_model}")

        self.clip_model, _ = adaptcliplib.load(str(pretrained_model), device=device)
        self.clip_model.visual.DAPM_replace(DPAM_layer=self.dpam_layer)
        self.clip_model.to(device).eval().requires_grad_(False)

        # Load payloads on CPU
        h_payload = torch.load(h_checkpoint, map_location="cpu", weights_only=True)
        o_payload = torch.load(o_checkpoint, map_location="cpu", weights_only=True)
        p_payload = torch.load(p_checkpoint, map_location="cpu", weights_only=True)

        self.h_epoch = h_payload.get("epoch")
        self.o_epoch = o_payload.get("epoch")
        self.p_epoch = p_payload.get("epoch")

        def _make_clip_proxy():
            model_ref = self.clip_model

            def token_embedding(tokens):
                with torch.no_grad():
                    return model_ref.token_embedding(tokens.to(model_ref.token_embedding.weight.device)).detach().cpu()

            return SimpleNamespace(
                transformer=model_ref.transformer,
                ln_final=model_ref.ln_final,
                token_embedding=token_embedding,
            )

        # 1) O-branch (H's TA/VA/RMA + O's PQA/CRA) -> image score
        self.o_textual = TextualAdapter(_make_clip_proxy(), self.config.image_size, self.config.n_ctx)
        self.o_visual = VisualAdapter(self.config.image_size, 14, input_dim=768, reduction=self.config.vl_reduction)
        self.o_pq = PQAdapter(
            self.config.image_size, 14, context=self.config.pq_context,
            input_dim=768, mid_dim=self.config.pq_mid_dim, layers_num=len(self.config.features_list),
        )
        self.o_rma = ReferenceMatchingAdapter(**h_payload["model_spec"])
        self.o_cra = ContextResidualAggregation(dim=768, layers=4, kernel=3)

        self.o_textual.load_state_dict(h_payload["textual_learner"], strict=True)
        self.o_visual.load_state_dict(h_payload["visual_learner"], strict=True)
        self.o_rma.load_state_dict(h_payload["rma"], strict=True)
        o_cand = o_payload["candidate"]
        self.o_pq.load_state_dict(o_cand["pq"], strict=True)
        self.o_cra.load_state_dict(o_cand["cra"], strict=True)

        for m in (self.o_textual, self.o_visual, self.o_pq, self.o_rma, self.o_cra):
            m.to(device).eval().requires_grad_(False)
        self.o_textual.prepare_static_text_feature(self.clip_model)
        with torch.no_grad():
            ctx, tok = self.o_textual()
            self.o_text = self.clip_model.encode_text_learn(ctx, tok).float()
        self.o_hook = PQAResidualHook(self.o_pq, self.o_cra)

        # 2) P-branch (five_scratch TA/VA/PQA/RMA/CRA) -> pixel map
        p_cand = p_payload["candidate"]
        p_spec = p_payload.get("model_spec", h_payload["model_spec"])
        self.p_textual = TextualAdapter(_make_clip_proxy(), self.config.image_size, self.config.n_ctx)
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

        for m in (self.p_textual, self.p_visual, self.p_pq, self.p_rma, self.p_cra):
            m.to(device).eval().requires_grad_(False)
        self.p_textual.static_text_features = self.o_textual.static_text_features.detach()
        with torch.no_grad():
            ctx, tok = self.p_textual()
            self.p_text = self.clip_model.encode_text_learn(ctx, tok).float()
        self.p_hook = PQAResidualHook(self.p_pq, self.p_cra)

        del h_payload, o_payload, p_payload

        # 3) Frozen DINOv2 ViT-L/14 reg4
        self.dino_model = load_frozen_dinov2(dino_checkpoint, device=device, image_size=self.image_size)

    @torch.no_grad()
    def encode_clip(self, images: torch.Tensor):
        return self.clip_model.encode_image(
            images.to(self.device), self.config.features_list, DPAM_layer=self.dpam_layer
        )

    @torch.no_grad()
    def encode_dino(self, images: torch.Tensor, use_fp16: bool = True) -> list[torch.Tensor]:
        return encode_dino_patches(self.dino_model, images, self.dino_layers, self.device, use_fp16=use_fp16)

    @torch.no_grad()
    def predict_o_score_encoded(self, features, patches, pf, pp, paths) -> torch.Tensor:
        """Exact O fresh_joint image score (0.75*SE25 + 0.25*G0) with zero-safe harmonic mean."""
        from adaptcliplib import fusion_fun
        from branch_diagnostics_utils import smooth_maps
        from h_inference import select_score

        _, local_logits = self.o_rma(patches, pp)
        before = self.o_hook.calls
        with self.o_hook.active(True):
            va_g, va_p = self.o_visual(features, patches, self.o_textual.static_text_features)
            ta_g, ta_p = self.o_textual.compute_global_local_score(features, patches, self.o_text)
            pq_g, pq_p, align_local = self.o_pq(features, patches, pf, pp)
        if self.o_hook.calls - before != 4:
            raise RuntimeError("Incorrect CRA layer coverage in O-branch score prediction.")
        if len(pq_p) != 4 or len(align_local) != 4:
            raise ValueError("Original PQA must return four local and alignment maps.")

        pqa = torch.concat([v[:, 1].detach().unsqueeze(1) for v in pq_p], dim=1).mean(dim=1).detach()
        no_align = fusion_fun([va_p[:, 1].detach(), ta_p[:, 1].detach(), pqa], fusion_type="average_mean")
        align = _safe_harmonic_mean(align_local)[:, 0]

        if isinstance(pq_g, list):
            pq_score = torch.concat([v.softmax(-1).unsqueeze(-1) for v in pq_g], dim=-1).mean(dim=-1).detach()[:, 1].detach()
        else:
            pq_score = pq_g.softmax(-1)[:, 1].detach()
        fixed_global = fusion_fun(
            [va_g.softmax(-1)[:, 1].detach(), ta_g.softmax(-1)[:, 1].detach(), pq_score],
            fusion_type="average_mean",
        )

        local_rma = local_logits.softmax(1)[:, 1]
        raw_l1 = _safe_harmonic_mean([(3.0 * no_align + local_rma) / 4.0, align])
        map_l1 = smooth_maps(raw_l1, self.config.sigma).cpu()
        max_l1 = map_l1.flatten(1).max(1).values.to(fixed_global.device)
        se25 = _safe_harmonic_mean([fixed_global, max_l1]).cpu()
        return select_score(se25, fixed_global.detach().cpu(), "H")

    @torch.no_grad()
    def predict_p_map_encoded(self, features, patches, pf, pp, paths) -> torch.Tensor:
        """Exact P five_scratch localization map (12.5% RMA local + ALIGN + sigma=4) with zero-safe harmonic mean."""
        from adaptcliplib import fusion_fun
        from branch_diagnostics_utils import smooth_maps

        before = self.p_hook.calls
        with self.p_hook.active(True):
            _, va_p = self.p_visual(features, patches, self.p_textual.static_text_features)
            _, ta_p = self.p_textual.compute_global_local_score(features, patches, self.p_text)
            _, pq_p, align_local = self.p_pq(features, patches, pf, pp)
        if self.p_hook.calls - before != 4:
            raise RuntimeError("Incorrect CRA layer coverage in P-branch map prediction.")
        if len(pq_p) != 4 or len(align_local) != 4:
            raise ValueError("Original PQA must return four local and alignment maps.")

        pqa = torch.concat([v[:, 1].detach().unsqueeze(1) for v in pq_p], dim=1).mean(dim=1).detach()
        no_align = fusion_fun([va_p[:, 1].detach(), ta_p[:, 1].detach(), pqa], fusion_type="average_mean")
        align = _safe_harmonic_mean(align_local)[:, 0]

        _, local_logits = self.p_rma(patches, pp)
        mixed = (1.0 - 0.125) * no_align + 0.125 * local_logits.softmax(1)[:, 1]
        raw_125 = _safe_harmonic_mean([mixed, align])
        return smooth_maps(raw_125, self.config.sigma).cpu()

    def close(self):
        for name in ("o_hook", "p_hook"):
            hook = getattr(self, name, None)
            if hook is not None:
                hook.close()
                setattr(self, name, None)


@torch.no_grad()
def encode_unique_refs_dual(
    bundle,
    root: str,
    rel_paths: list[str],
    preprocess,
    ref_views: tuple[str, ...],
    batch_size: int,
):
    """Encode deduplicated normal support images across all D4 views ONCE for CLIP and DINOv2.

    Returns:
      ref_clip_map: dict[rp] -> (img_f [V_ref, D], [patch_l [V_ref, 1+L, D] ...]) on CPU
      ref_dino_map: dict[rp] -> [dino_l [V_ref, L_dino, D_dino] float16 ...] on CPU
    """
    img_tensors = [preprocess(_load_rgb(os.path.join(root, rp))) for rp in rel_paths]
    n_clip_layers = len(bundle.config.features_list)
    n_dino_layers = len(bundle.dino_layers)

    # View-indexed lists of chunks across all unique refs
    clip_img_by_view = [[] for _ in ref_views]
    clip_patch_by_view = [[[] for _ in range(n_clip_layers)] for _ in ref_views]
    dino_by_view = [[[] for _ in range(n_dino_layers)] for _ in ref_views]

    for start in range(0, len(img_tensors), batch_size):
        base_batch = torch.stack(img_tensors[start : start + batch_size], dim=0)
        for v_idx, view in enumerate(ref_views):
            aug_batch = apply_view(base_batch, view)
            img_f, patch_fs = bundle.encode_clip(aug_batch)
            clip_img_by_view[v_idx].append(img_f.detach().cpu())
            for l_i in range(n_clip_layers):
                clip_patch_by_view[v_idx][l_i].append(patch_fs[l_i].detach().cpu())
            del img_f, patch_fs

            dino_fs = bundle.encode_dino(aug_batch)
            for l_i in range(n_dino_layers):
                dino_by_view[v_idx][l_i].append(dino_fs[l_i].detach().to(dtype=torch.float16, device="cpu"))
            del aug_batch, dino_fs
        del base_batch

    # Stack to [V_ref, U, ...] then slice per unique path
    clip_img_all = torch.stack([torch.cat(chunks, dim=0) for chunks in clip_img_by_view], dim=0)  # [V, U, D]
    clip_patch_all = [
        torch.stack([torch.cat(clip_patch_by_view[v_idx][l_i], dim=0) for v_idx in range(len(ref_views))], dim=0)
        for l_i in range(n_clip_layers)
    ]  # each [V, U, 1+L, D]
    dino_all = [
        torch.stack([torch.cat(dino_by_view[v_idx][l_i], dim=0) for v_idx in range(len(ref_views))], dim=0)
        for l_i in range(n_dino_layers)
    ]  # each [V, U, L_dino, D_dino] fp16

    ref_clip_map = {}
    ref_dino_map = {}
    for u_idx, rp in enumerate(rel_paths):
        ref_clip_map[rp] = (
            clip_img_all[:, u_idx].contiguous(),
            [p[:, u_idx].contiguous() for p in clip_patch_all],
        )
        ref_dino_map[rp] = [d[:, u_idx].contiguous() for d in dino_all]
    return ref_clip_map, ref_dino_map


def assemble_combo_memories(
    combo_rel_paths: dict[tuple[int, int], list[str]],
    ref_clip_map: dict,
    ref_dino_map: dict,
    n_ref_views: int,
    n_clip_layers: int,
    n_dino_layers: int,
):
    """Assemble per-(k, seed) memories in exact view-major order on CPU.

    Matches build_augmented_prompt_memory & build_dino_augmented_memory ordering:
    (v=0, r=0..k-1), (v=1, r=0..k-1), ..., (v=V-1, r=0..k-1).
    """
    clip_memories = {}
    dino_memories = {}
    for combo, rps in combo_rel_paths.items():
        # [V, k, ...] -> [V*k, ...]
        img_stack = torch.stack([ref_clip_map[rp][0] for rp in rps], dim=1)  # [V, k, D]
        img_mem = img_stack.reshape(n_ref_views * len(rps), -1).contiguous()

        patch_mems = []
        for l_i in range(n_clip_layers):
            p_stack = torch.stack([ref_clip_map[rp][1][l_i] for rp in rps], dim=1)  # [V, k, 1+L, D]
            patch_mems.append(p_stack.reshape(n_ref_views * len(rps), p_stack.shape[2], p_stack.shape[3]).contiguous())
        clip_memories[combo] = (img_mem, patch_mems)

        dino_mems = []
        for l_i in range(n_dino_layers):
            d_stack = torch.stack([ref_dino_map[rp][l_i] for rp in rps], dim=1)  # [V, k, L_d, D_d]
            dino_mems.append(d_stack.reshape(-1, d_stack.shape[-1]).contiguous())
        dino_memories[combo] = dino_mems
    return clip_memories, dino_memories


@torch.no_grad()
def predict_chunk_with_feature_reuse(
    bundle,
    chunk_images: torch.Tensor,
    chunk_paths: list[str],
    combos: list[tuple[int, int]],
    clip_memories: dict,
    dino_memories: dict,
    query_views: tuple[str, ...],
    *,
    encode_batch_size: int = 8,
    max_gallery_batch: int = 32,
    fusion_mode: str = "linear",
    w_image: float = 0.20,
    w_pixel: float = 0.20,
    dino_chunk_size: int = 512,
    dino_top_ratio: float = 0.01,
) -> dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor]]:
    """Encode query chunk ONCE per TTA view, then evaluate all (k, seed) combos exactly.

    100% mathematically equivalent to running QRefAugTTAPredictor + DinoAlignPredictor
    independently for each (k, seed) combo.
    """
    n_queries = chunk_images.shape[0]
    n_clip_layers = len(bundle.config.features_list)
    n_dino_layers = len(bundle.dino_layers)

    # 1) Encode CLIP + DINOv2 ONCE per query view for the whole chunk (stored on CPU)
    encoded_views = {}
    for view in query_views:
        transformed = apply_view(chunk_images, view)
        c_img_parts = []
        c_patch_parts = [[] for _ in range(n_clip_layers)]
        d_parts = [[] for _ in range(n_dino_layers)]
        for start in range(0, n_queries, encode_batch_size):
            sub_img = transformed[start : start + encode_batch_size]
            cf, cp = bundle.encode_clip(sub_img)
            c_img_parts.append(cf.detach().cpu())
            for l_i in range(n_clip_layers):
                c_patch_parts[l_i].append(cp[l_i].detach().cpu())
            del cf, cp

            df = bundle.encode_dino(sub_img)
            for l_i in range(n_dino_layers):
                d_parts[l_i].append(df[l_i].detach().cpu())
            del sub_img, df
        encoded_views[view] = (
            torch.cat(c_img_parts, dim=0),
            [torch.cat(parts, dim=0) for parts in c_patch_parts],
            [torch.cat(parts, dim=0) for parts in d_parts],
        )
        del transformed

    # 2) Evaluate every (k, seed) combo reusing the shared encodings
    results = {}
    for combo in combos:
        img_mem_cpu, patch_mems_cpu = clip_memories[combo]
        dino_mems_cpu = dino_memories[combo]

        img_mem_dev = img_mem_cpu.to(bundle.device)
        patch_mems_dev = [p.to(bundle.device) for p in patch_mems_cpu]
        dino_mems_dev = [d.to(bundle.device, dtype=torch.float32) for d in dino_mems_cpu]

        s_aug = img_mem_dev.shape[0]
        micro_bs = max(1, min(n_queries, max_gallery_batch // max(1, s_aug)))

        t_view_maps = []
        t_view_scores = []
        dino_view_grids = []

        for view in query_views:
            q_feat_all, q_patch_all, q_dino_all = encoded_views[view]

            # T branch: O image score + P pixel map (micro-batched to cap VRAM)
            p_map_parts, o_score_parts = [], []
            for start in range(0, n_queries, micro_bs):
                end = min(start + micro_bs, n_queries)
                b_sub = end - start
                sub_f = q_feat_all[start:end].to(bundle.device)
                sub_p = [p[start:end].to(bundle.device) for p in q_patch_all]
                sub_paths = chunk_paths[start:end]
                pf = img_mem_dev.unsqueeze(0).expand(b_sub, *img_mem_dev.shape).contiguous()
                pp = [p.unsqueeze(0).expand(b_sub, *p.shape).contiguous() for p in patch_mems_dev]

                o_score = bundle.predict_o_score_encoded(sub_f, sub_p, pf, pp, sub_paths)
                p_map = bundle.predict_p_map_encoded(sub_f, sub_p, pf, pp, sub_paths)
                o_score_parts.append(o_score.detach().cpu())
                p_map_parts.append(p_map.detach().cpu())
                del sub_f, sub_p, pf, pp, o_score, p_map

            raw_t_map = torch.cat(p_map_parts, dim=0)
            raw_t_score = torch.cat(o_score_parts, dim=0)
            t_view_maps.append(invert_view(raw_t_map, view).contiguous())
            t_view_scores.append(raw_t_score)
            del raw_t_map, raw_t_score

            # DINOv2 branch: chunked k=1 cosine distance grid per layer
            grids = [
                knn1_cosine_distance_grid(
                    q_dino_all[l_i].to(bundle.device),
                    dino_mems_dev[l_i],
                    chunk_size=dino_chunk_size,
                )
                for l_i in range(n_dino_layers)
            ]
            avg_layer_grid = torch.stack(grids, dim=0).mean(dim=0).detach().cpu()
            dino_view_grids.append(invert_view(avg_layer_grid, view).contiguous())
            del grids, avg_layer_grid

        t_map = t_view_maps[0] if len(t_view_maps) == 1 else torch.stack(t_view_maps, dim=0).mean(dim=0)
        t_score = t_view_scores[0] if len(t_view_scores) == 1 else torch.stack(t_view_scores, dim=0).mean(dim=0)
        dino_grid = dino_view_grids[0] if len(dino_view_grids) == 1 else torch.stack(dino_view_grids, dim=0).mean(dim=0)
        dino_map, dino_score = grid_to_map_and_score(
            dino_grid, image_size=bundle.image_size, sigma=bundle.sigma, top_ratio=dino_top_ratio
        )

        fused_map = fuse_values(t_map, dino_map, w_pixel, mode=fusion_mode)
        fused_score = fuse_values(t_score, dino_score, w_image, mode=fusion_mode)
        fused_map = torch.nan_to_num(fused_map, nan=0.0, posinf=0.0, neginf=0.0)
        fused_score = torch.nan_to_num(fused_score, nan=0.0, posinf=0.0, neginf=0.0)
        results[combo] = (fused_map, fused_score)

        del img_mem_dev, patch_mems_dev, dino_mems_dev, t_view_maps, t_view_scores, dino_view_grids
        del t_map, t_score, dino_grid, dino_map, dino_score

    del encoded_views
    return results


@torch.no_grad()
def run_eval(args):
    from tools import get_transform, setup_seed

    t0 = time.time()
    os.makedirs(args.save_root, exist_ok=True)
    shots = list(args.shots)
    seeds = list(args.seeds)
    combos = [(k, s) for k in shots for s in seeds]

    ref_views = resolve_ref_views(args.ref_aug)
    query_views = resolve_query_views(args.query_tta)
    dino_layers = resolve_dino_layers(args.dino_layers)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    setup_seed(seeds[0])

    bundle = ExperimentVBundle(
        h_checkpoint=Path(args.h_checkpoint),
        o_checkpoint=Path(args.o_checkpoint),
        p_checkpoint=Path(args.p_checkpoint),
        pretrained_model=Path(args.pretrained_model),
        dino_checkpoint=Path(args.dino_checkpoint),
        dino_layers=dino_layers,
        image_size=args.image_size,
        sigma=args.sigma,
        features_list=args.features_list,
        device=device,
    )

    try:
        preprocess, target_transform = get_transform(image_size=args.image_size)
        with open(os.path.join(args.test_data_path, "meta.json"), "r", encoding="utf-8") as f:
            meta = json.load(f)
        meta_test = meta["test"]
        meta_train = meta.get("train") or meta_test
        obj_list = list(meta_test.keys())

        per_combo_cls_metrics = {c: {} for c in combos}
        per_combo_prompts = {c: [] for c in combos}

        print(
            f"[ExperimentV Scheme-B] dataset={args.dataset} | classes={len(obj_list)} | "
            f"shots={shots} | seeds={seeds} | ref_aug={args.ref_aug} | query_tta={args.query_tta} | "
            f"dino={args.dino_layers}/{args.fusion_mode}/wi={args.w_image}/wp={args.w_pixel}",
            flush=True,
        )
        print(
            f"  H={args.h_checkpoint} (ep{bundle.h_epoch})\n"
            f"  O={args.o_checkpoint} (ep{bundle.o_epoch})\n"
            f"  P={args.p_checkpoint} (ep{bundle.p_epoch})",
            flush=True,
        )

        for cls_name in obj_list:
            train_pool = meta_train.get(cls_name, [])
            if not train_pool:
                raise RuntimeError(f"No train samples for class '{cls_name}' in {args.test_data_path}")

            # 1) Sample all (k, seed) indices & deduplicate unique reference paths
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

            # 2) Encode deduplicated D4-augmented refs ONCE for CLIP & DINOv2
            ref_clip_map, ref_dino_map = encode_unique_refs_dual(
                bundle, args.test_data_path, unique_paths_ordered, preprocess, ref_views, args.batch_size
            )
            clip_memories, dino_memories = assemble_combo_memories(
                combo_rel_paths,
                ref_clip_map,
                ref_dino_map,
                len(ref_views),
                len(bundle.config.features_list),
                len(dino_layers),
            )
            del ref_clip_map, ref_dino_map

            # 3) Stream current class queries in bounded chunks with exact feature reuse
            cls_test_ds = SingleClassTestDataset(
                args.test_data_path, meta_test[cls_name], preprocess, target_transform
            )
            cls_loader = data.DataLoader(
                cls_test_ds, batch_size=args.query_chunk_size, shuffle=False, num_workers=0
            )

            gt_masks_cls = []
            gt_anoms_cls = []
            pr_masks_by_combo = {c: [] for c in combos}
            pr_anoms_by_combo = {c: [] for c in combos}

            for items in tqdm(cls_loader, desc=f"ExperimentV {args.dataset}/{cls_name}", leave=False):
                gt_anoms_cls.append(items["anomaly"].int())
                gt_masks_cls.append((items["img_mask"][:, 0] > 0.5).int())

                chunk_res = predict_chunk_with_feature_reuse(
                    bundle,
                    items["img"],
                    list(items["img_path"]),
                    combos,
                    clip_memories,
                    dino_memories,
                    query_views,
                    encode_batch_size=args.batch_size,
                    max_gallery_batch=args.max_gallery_batch,
                    fusion_mode=args.fusion_mode,
                    w_image=args.w_image,
                    w_pixel=args.w_pixel,
                )
                for combo in combos:
                    pmap, pscore = chunk_res[combo]
                    pr_masks_by_combo[combo].append(pmap)
                    pr_anoms_by_combo[combo].append(pscore)
                del chunk_res

            # 4) Evaluate current category across all combos & immediately release memory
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

            del gt_masks_cat, gt_anoms_cat, gt_masks_cls, gt_anoms_cls, clip_memories, dino_memories
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        elapsed_total = round(time.time() - t0, 2)

        # 5) Save Scheme-B artifacts matching eval_comparison_adaptclip.py schema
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
                    "algorithm": "ExperimentV",
                    "dataset": args.dataset,
                    "test_data_path": args.test_data_path,
                    "k_shots": k,
                    "seed": s,
                    "h_checkpoint": str(args.h_checkpoint),
                    "o_checkpoint": str(args.o_checkpoint),
                    "p_checkpoint": str(args.p_checkpoint),
                    "dino_checkpoint": str(args.dino_checkpoint),
                    "h_epoch": bundle.h_epoch,
                    "o_epoch": bundle.o_epoch,
                    "p_epoch": bundle.p_epoch,
                    "ref_aug": args.ref_aug,
                    "query_tta": args.query_tta,
                    "dino_layers": args.dino_layers,
                    "fusion_mode": args.fusion_mode,
                    "w_image": args.w_image,
                    "w_pixel": args.w_pixel,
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

            table_rows = [[c] + [per_class_fmt[c][m] for m in METRICS_ORDER] for c in obj_list]
            if len(obj_list) > 1:
                table_rows.append(["Avg"] + [agg_fmt[m] for m in METRICS_ORDER])
            tab = tabulate(table_rows, headers=["Name"] + METRICS_ORDER, tablefmt="pipe")
            logger.info(
                f"ExperimentV | dataset={args.dataset} | {k}-shot | seeds={seeds} | total_ds_time={elapsed_total}s\n{tab}"
            )

            summary_payload = {
                "algorithm": "ExperimentV",
                "dataset": args.dataset,
                "test_data_path": args.test_data_path,
                "k_shots": k,
                "seeds": seeds,
                "std_ddof": 1 if len(seeds) > 1 else 0,
                "h_checkpoint": str(args.h_checkpoint),
                "o_checkpoint": str(args.o_checkpoint),
                "p_checkpoint": str(args.p_checkpoint),
                "dino_checkpoint": str(args.dino_checkpoint),
                "h_epoch": bundle.h_epoch,
                "o_epoch": bundle.o_epoch,
                "p_epoch": bundle.p_epoch,
                "ref_aug": args.ref_aug,
                "query_tta": args.query_tta,
                "dino_layers": args.dino_layers,
                "fusion_mode": args.fusion_mode,
                "w_image": args.w_image,
                "w_pixel": args.w_pixel,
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
    finally:
        bundle.close()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def main(argv=None):
    parser = argparse.ArgumentParser("Experiment V (T_dino) Scheme-B Multi-Seed Comparison Eval")
    parser.add_argument("--dataset", type=str, required=True)
    parser.add_argument("--test_data_path", type=str, required=True)
    parser.add_argument("--save_root", type=str, required=True)
    parser.add_argument("--h_checkpoint", type=str, required=True)
    parser.add_argument("--o_checkpoint", type=str, required=True)
    parser.add_argument("--p_checkpoint", type=str, required=True)
    parser.add_argument("--pretrained_model", type=str, default=str(DEFAULT_PRETRAINED_MODEL))
    parser.add_argument("--dino_checkpoint", type=str, default=str(DEFAULT_DINO_CHECKPOINT))
    parser.add_argument("--shots", type=int, nargs="+", default=[1, 2, 4])
    parser.add_argument("--seeds", type=int, nargs="+", default=[10, 20, 30])
    parser.add_argument("--ref_aug", type=str, default="d4")
    parser.add_argument("--query_tta", type=str, default="hflip")
    parser.add_argument("--dino_layers", type=str, default="midhigh4")
    parser.add_argument("--fusion_mode", type=str, default="linear")
    parser.add_argument("--w_image", type=float, default=0.20)
    parser.add_argument("--w_pixel", type=float, default=0.20)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--query_chunk_size", type=int, default=16)
    parser.add_argument("--max_gallery_batch", type=int, default=32)
    parser.add_argument("--image_size", type=int, default=518)
    parser.add_argument("--features_list", type=int, nargs="+", default=[6, 12, 18, 24])
    parser.add_argument("--sigma", type=int, default=4)
    args = parser.parse_args(argv)
    run_eval(args)


if __name__ == "__main__":
    main()
