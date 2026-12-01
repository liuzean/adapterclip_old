"""Experiment W model components: multi-k DINO-ALIGN and zero-leakage reference self-calibration.

Builds on Experiment V's frozen DINOv2 ViT-L/14 reg4 DINO-ALIGN without altering any
locked historical files. Adds two training-free, zero-target-leakage mechanisms:
  1. Single-matmul multi-k nearest-neighbor cosine distance (k=1 and k=3 simultaneously).
  2. Per-category normal-reference SNR scale alignment (LOO for S>=2, self-distinct for S=1)
     plus shot-adaptive fusion weights w(S).
"""
from __future__ import annotations

import math
from typing import Iterable

import numpy as np
import torch
import torch.nn.functional as F

from dino_align_model import (
    DEFAULT_DINO_CHECKPOINT,
    DINO_LAYER_PRESETS,
    DINO_MODEL_NAME,
    DinoCategoryMemoryCache,
    FUSION_MODES,
    build_dino_augmented_memory,
    clip_to_imagenet,
    encode_dino_patches,
    fuse_values,
    grid_to_map_and_score,
    load_frozen_dinov2,
    resolve_dino_layers,
    resolve_query_views,
    resolve_ref_views,
)
from p14_single_refaug_tta_model import P14SingleRefAugTTAPredictor
from q_refaug_tta_model import (
    CategoryMemoryCache,
    VALID_VIEWS,
    apply_view,
    invert_view,
)


DEFAULT_SHOT_W_IMAGE = {1: 0.20, 2: 0.30, 4: 0.40}
DEFAULT_SHOT_W_PIXEL = {1: 0.20, 2: 0.30, 4: 0.35}


def resolve_shot_weight(shot: int, schedule: dict[int, float]) -> float:
    shot_int = int(shot)
    if shot_int in schedule:
        w = float(schedule[shot_int])
    else:
        keys = sorted(schedule)
        if shot_int <= keys[0]:
            w = float(schedule[keys[0]])
        elif shot_int >= keys[-1]:
            w = float(schedule[keys[-1]])
        else:
            lo = max(k for k in keys if k < shot_int)
            hi = min(k for k in keys if k > shot_int)
            alpha = (shot_int - lo) / (hi - lo)
            w = float(schedule[lo]) * (1.0 - alpha) + float(schedule[hi]) * alpha
    if not (0.0 <= w <= 1.0):
        raise ValueError(f'Resolved fusion weight out of [0, 1]: {w}')
    return w


def knn_cosine_distance_grids(
    query_patches: torch.Tensor,
    ref_gallery: torch.Tensor,
    ks: Iterable[int] = (1, 3),
    *,
    chunk_size: int = 512,
    exclude_self_rank0: bool = False,
) -> dict[int, torch.Tensor]:
    """Compute chunked top-k mean cosine distance grids for multiple k values in ONE matmul.

    Args:
        query_patches: [B, L, D] L2-normalized float32
        ref_gallery: [M, D] L2-normalized float32
        ks: positive integer k values (e.g. (1, 3))
        exclude_self_rank0: when True (1-shot self-calibration), drop rank-0 exact self-match.
    Returns:
        dict[k] -> [B, side, side] float32 cosine distance tensor on query_patches.device.
    """
    k_list = tuple(sorted({int(k) for k in ks}))
    if not k_list or any(k < 1 for k in k_list):
        raise ValueError(f'ks must be positive integers, got {ks!r}.')

    b, num_patches, dim = query_patches.shape
    side = math.isqrt(num_patches)
    if side * side != num_patches:
        raise ValueError(f'Patch count must be a square grid, got {num_patches}.')

    gallery_size = int(ref_gallery.shape[0])
    offset = 1 if exclude_self_rank0 else 0
    if gallery_size <= offset:
        raise ValueError(f'Gallery size {gallery_size} too small for exclude_self_rank0={exclude_self_rank0}.')
    eff_max_k = min(max(k_list) + offset, gallery_size)

    q_flat = query_patches.reshape(b * num_patches, dim)
    r_t = ref_gallery.transpose(0, 1)
    dists_by_k = {
        k: torch.empty(b * num_patches, device=query_patches.device, dtype=torch.float32)
        for k in k_list
    }

    for start in range(0, b * num_patches, chunk_size):
        end = min(start + chunk_size, b * num_patches)
        sim = q_flat[start:end] @ r_t
        if eff_max_k == 1 and offset == 0:
            top_vals = sim.amax(dim=-1, keepdim=True)
        else:
            top_vals = sim.topk(eff_max_k, dim=-1, largest=True, sorted=True).values
        usable = top_vals[:, offset:]
        for k in k_list:
            k_take = min(k, usable.shape[1])
            mean_sim = usable[:, :k_take].mean(dim=-1)
            dists_by_k[k][start:end] = (1.0 - mean_sim).clamp(min=0.0)
        del sim, top_vals, usable

    return {k: tensor.reshape(b, side, side) for k, tensor in dists_by_k.items()}


def apply_calibrated_fusion(
    t_val: torch.Tensor,
    d_val: torch.Tensor,
    weight: float,
    gamma: float = 1.0,
    mode: str = 'linear',
) -> torch.Tensor:
    """Fuse Experiment T output with SNR-calibrated DINO output gamma * d_val."""
    g = float(gamma)
    if not math.isfinite(g) or g <= 0.0:
        raise ValueError(f'Calibration gain gamma must be finite and positive, got {g}.')
    scaled_d = d_val if g == 1.0 else (d_val * g)
    return fuse_values(t_val, scaled_d, weight, mode=mode)


class DinoAlignV2Predictor:
    """Single-pass multi-k frozen DINOv2 ALIGN predictor with D4 ref aug & HFlip query TTA."""

    def __init__(
        self,
        dino_model,
        memory_cache: DinoCategoryMemoryCache,
        layer_indices: tuple[int, ...],
        query_views: tuple[str, ...],
        *,
        knn_ks: Iterable[int] = (1, 3),
        image_size: int = 518,
        sigma: float = 4.0,
        top_ratio: float = 0.01,
        chunk_size: int = 512,
        use_fp16: bool = True,
    ):
        if not query_views or query_views[0] != 'id' or any(v not in VALID_VIEWS for v in query_views):
            raise ValueError(f'Invalid query_views: {query_views!r}')
        self.dino_model = dino_model
        self.memory_cache = memory_cache
        self.layer_indices = tuple(layer_indices)
        self.query_views = tuple(query_views)
        self.knn_ks = tuple(sorted({int(k) for k in knn_ks}))
        if not self.knn_ks or any(k < 1 for k in self.knn_ks):
            raise ValueError(f'Invalid knn_ks: {knn_ks!r}')
        self.image_size = int(image_size)
        self.sigma = float(sigma)
        self.top_ratio = float(top_ratio)
        self.chunk_size = int(chunk_size)
        self.use_fp16 = bool(use_fp16)

    def _predict_grids_single_view(self, images_view: torch.Tensor, classes: list[str]) -> dict[int, torch.Tensor]:
        """Return dict[k] -> [B, side, side] layer-averaged cosine distance grid on CPU."""
        feats_by_layer = encode_dino_patches(
            self.dino_model, images_view, self.layer_indices,
            self.memory_cache.device, use_fp16=self.use_fp16,
        )
        if len(set(classes)) == 1:
            gallery = self.memory_cache.get(classes[0])
            per_k_layers = {k: [] for k in self.knn_ks}
            for lvl in range(len(self.layer_indices)):
                grids = knn_cosine_distance_grids(
                    feats_by_layer[lvl], gallery[lvl], self.knn_ks, chunk_size=self.chunk_size,
                )
                for k in self.knn_ks:
                    per_k_layers[k].append(grids[k])
            return {
                k: torch.stack(per_k_layers[k], dim=0).mean(dim=0).detach().cpu()
                for k in self.knn_ks
            }

        per_k_samples = {k: [] for k in self.knn_ks}
        for idx, cat in enumerate(classes):
            gallery = self.memory_cache.get(cat)
            per_k_layers = {k: [] for k in self.knn_ks}
            for lvl in range(len(self.layer_indices)):
                grids = knn_cosine_distance_grids(
                    feats_by_layer[lvl][idx:idx + 1], gallery[lvl], self.knn_ks, chunk_size=self.chunk_size,
                )
                for k in self.knn_ks:
                    per_k_layers[k].append(grids[k])
            for k in self.knn_ks:
                per_k_samples[k].append(torch.stack(per_k_layers[k], dim=0).mean(dim=0)[0].detach().cpu())
        return {k: torch.stack(per_k_samples[k], dim=0) for k in self.knn_ks}

    def predict_batch(
        self, images: torch.Tensor, classes,
    ) -> tuple[dict[int, torch.Tensor], dict[int, torch.Tensor]]:
        """Return (maps_by_k, scores_by_k) on CPU after query TTA."""
        classes = list(classes)
        view_grids = {k: [] for k in self.knn_ks}
        for view in self.query_views:
            transformed = apply_view(images, view)
            grids = self._predict_grids_single_view(transformed, classes)
            for k in self.knn_ks:
                view_grids[k].append(invert_view(grids[k], view).contiguous())
            del transformed, grids

        maps_by_k, scores_by_k = {}, {}
        for k in self.knn_ks:
            avg_grid = view_grids[k][0] if len(view_grids[k]) == 1 else torch.stack(view_grids[k], dim=0).mean(dim=0)
            maps_by_k[k], scores_by_k[k] = grid_to_map_and_score(
                avg_grid, image_size=self.image_size, sigma=self.sigma, top_ratio=self.top_ratio,
            )
        return maps_by_k, scores_by_k


def compute_reference_calibration(
    state,
    engine,
    donor,
    dino_model,
    prompt_dataset,
    obj_list,
    view_list,
    dino_layers: tuple[int, ...],
    ref_views: tuple[str, ...],
    query_views: tuple[str, ...],
    *,
    knn_ks: Iterable[int] = (1, 3),
    gamma_min: float = 0.5,
    gamma_max: float = 2.0,
    eps: float = 1e-4,
    dpam_layer: int = 20,
    top_ratio: float = 0.01,
    chunk_size: int = 512,
    use_fp16: bool = True,
) -> dict[str, dict]:
    """Compute zero-leakage per-category normal-reference scale calibration gamma_c.

    Uses ONLY normal reference images (never target test queries):
      - S >= 2: Exact Leave-One-Image-Out (LOO) normal maps for both T and DINO(k).
      - S == 1: T normal residual map against its D4 gallery, and DINO leave-self-rank0-out
        normal patch distance map on the single reference image.
    gamma_c(k) = clip(std(M_T_ref) / (std(M_D_ref(k)) + eps), gamma_min, gamma_max).
    """
    k_list = tuple(sorted({int(k) for k in knn_ks}))
    if gamma_min <= 0.0 or gamma_max < gamma_min:
        raise ValueError(f'Invalid gamma bounds: [{gamma_min}, {gamma_max}]')

    grouped: dict[str, list[dict]] = {}
    multi_view = len(view_list) > 1
    for idx in range(len(prompt_dataset)):
        item = prompt_dataset[idx]
        obj = str(item['cls_name'])
        vid = str(item['view_id'])
        key = f'{obj}_{vid}' if multi_view else obj
        grouped.setdefault(key, []).append(item)

    expected_keys = [
        f'{obj}_{vid}' for obj in obj_list for vid in view_list
    ] if multi_view else list(obj_list)

    t_key = 'P14_refaug_tta' if len(query_views) > 1 else 'P14_refaug'
    stats: dict[str, dict] = {}
    num_dino_layers = len(dino_layers)
    num_clip_layers = len(state.config.features_list)

    with torch.no_grad():
        for key in expected_keys:
            items = grouped.get(key, [])
            if not items:
                raise ValueError(f'No normal reference images found for category key {key!r}.')
            shot_count = len(items)
            ref_imgs = torch.stack([it['img'] for it in items], dim=0)  # [S, 3, H, W]
            ref_paths = [str(it['img_path']) for it in items]

            # Encode all S references × V ref_views ONCE per category
            clip_img_per_ref = []
            clip_patch_per_ref = []
            dino_patch_per_ref = []
            for r in range(shot_count):
                base_img = ref_imgs[r:r + 1]
                r_clip_imgs = []
                r_clip_patches = [[] for _ in range(num_clip_layers)]
                r_dino_patches = [[] for _ in range(num_dino_layers)]
                for sv in ref_views:
                    aug = apply_view(base_img, sv)
                    c_img, c_patches = state.model.encode_image(
                        aug.to(state.device), state.config.features_list, DPAM_layer=dpam_layer,
                    )
                    r_clip_imgs.append(c_img.detach().cpu())
                    for li in range(num_clip_layers):
                        r_clip_patches[li].append(c_patches[li].detach().cpu())

                    d_feats = encode_dino_patches(
                        dino_model, aug, dino_layers, state.device, use_fp16=use_fp16,
                    )
                    for li in range(num_dino_layers):
                        r_dino_patches[li].append(d_feats[li].detach().to(dtype=torch.float16, device='cpu'))
                    del aug, c_img, c_patches, d_feats

                clip_img_per_ref.append(torch.cat(r_clip_imgs, dim=0))  # [V, D]
                clip_patch_per_ref.append([torch.cat(p, dim=0) for p in r_clip_patches])  # list of [V, 1+L, D]
                dino_patch_per_ref.append([
                    torch.cat(p, dim=0).reshape(-1, p[0].shape[-1]).contiguous()
                    for p in r_dino_patches
                ])  # list of [V*L, D]

            t_maps_all = []
            d_maps_all = {k: [] for k in k_list}

            if shot_count >= 2:
                method = 'loo'
                gen = torch.Generator(device='cpu').manual_seed(10)
                for r in range(shot_count):
                    others = [j for j in range(shot_count) if j != r]
                    loo_clip_img = {key: torch.cat([clip_img_per_ref[j] for j in others], dim=0)}
                    loo_clip_patch = {
                        key: [
                            torch.cat([clip_patch_per_ref[j][li] for j in others], dim=0)
                            for li in range(num_clip_layers)
                        ]
                    }
                    loo_t_cache = CategoryMemoryCache(loo_clip_img, loo_clip_patch, state.device)
                    # T and P14 produce bit-identical pixel maps; skip redundant O15 score pass
                    loo_t_pred = P14SingleRefAugTTAPredictor(
                        state, engine, loo_t_cache, ref_views, query_views, dpam_layer=dpam_layer,
                    )
                    try:
                        t_m, _ = loo_t_pred.predict_batch(ref_imgs[r:r + 1], [key], [ref_paths[r]])
                    except ValueError as err:
                        if 'NaN/Inf' not in str(err):
                            raise
                        # Identical pure-background border patches across two normal refs: break exact cos==1.0
                        jit = torch.randn(ref_imgs[r:r + 1].shape, generator=gen, dtype=ref_imgs.dtype) * 1e-3
                        t_m, _ = loo_t_pred.predict_batch(ref_imgs[r:r + 1] + jit, [key], [ref_paths[r]])
                    t_maps_all.append(t_m[t_key][0].float())
                    loo_t_cache.clear()

                    loo_dino_mem = {
                        key: [
                            torch.cat([dino_patch_per_ref[j][li] for j in others], dim=0)
                            for li in range(num_dino_layers)
                        ]
                    }
                    loo_d_cache = DinoCategoryMemoryCache(loo_dino_mem, state.device)
                    loo_d_pred = DinoAlignV2Predictor(
                        dino_model, loo_d_cache, dino_layers, query_views,
                        knn_ks=k_list,
                        image_size=state.config.image_size,
                        sigma=state.config.sigma,
                        top_ratio=top_ratio,
                        chunk_size=chunk_size,
                        use_fp16=use_fp16,
                    )
                    d_m, _ = loo_d_pred.predict_batch(ref_imgs[r:r + 1], [key])
                    for k in k_list:
                        d_maps_all[k].append(d_m[k][0].float())
                    loo_d_cache.clear()
                    del loo_clip_img, loo_clip_patch, loo_dino_mem, loo_t_pred, loo_d_pred, t_m, d_m
            else:
                method = 'self_1shot'
                # Exclude the exact 'id' view from the 1-shot calibration gallery and add
                # tiny deterministic sensor-level jitter (1e-3) to the query copy so exact
                # self-matches (cos_sim == 1.0 -> align == 0 -> harmonic_mean NaN) cannot occur.
                gen = torch.Generator(device='cpu').manual_seed(10)
                jitter = torch.randn(ref_imgs[0:1].shape, generator=gen, dtype=ref_imgs.dtype) * 1e-3
                if len(ref_views) > 1:
                    cal_query_img = ref_imgs[0:1] + jitter
                    self_clip_img = {key: clip_img_per_ref[0][1:]}
                    self_clip_patch = {key: [p[1:] for p in clip_patch_per_ref[0]]}
                    self_ref_views = ref_views[1:]
                else:
                    cal_query_img = apply_view(ref_imgs[0:1], 'hflip') + jitter
                    self_clip_img = {key: clip_img_per_ref[0]}
                    self_clip_patch = {key: clip_patch_per_ref[0]}
                    self_ref_views = ref_views
                self_t_cache = CategoryMemoryCache(self_clip_img, self_clip_patch, state.device)
                self_t_pred = P14SingleRefAugTTAPredictor(
                    state, engine, self_t_cache, self_ref_views, ('id',), dpam_layer=dpam_layer,
                )
                try:
                    t_m, _ = self_t_pred.predict_batch(cal_query_img, [key], [ref_paths[0]])
                    t_maps_all.append(t_m['P14_refaug'][0].float())
                except ValueError as err:
                    if 'NaN/Inf' not in str(err):
                        raise
                    method = 'self_1shot_fallback'
                    t_maps_all.append(torch.zeros((state.config.image_size, state.config.image_size), dtype=torch.float32))
                finally:
                    self_t_cache.clear()

                # DINO 1-shot self-calibration: exclude rank-0 exact self-patch match on id view
                id_feats = encode_dino_patches(
                    dino_model, ref_imgs[0:1], dino_layers, state.device, use_fp16=use_fp16,
                )
                per_k_layers = {k: [] for k in k_list}
                for li in range(num_dino_layers):
                    self_gal = id_feats[li][0]  # [L, D]
                    grids = knn_cosine_distance_grids(
                        id_feats[li], self_gal, k_list, chunk_size=chunk_size, exclude_self_rank0=True,
                    )
                    for k in k_list:
                        per_k_layers[k].append(grids[k])
                for k in k_list:
                    avg_grid = torch.stack(per_k_layers[k], dim=0).mean(dim=0).detach().cpu()
                    d_map, _ = grid_to_map_and_score(
                        avg_grid, image_size=state.config.image_size, sigma=state.config.sigma, top_ratio=top_ratio,
                    )
                    d_maps_all[k].append(d_map[0].float())
                del self_clip_img, self_clip_patch, self_t_pred, id_feats, cal_query_img, jitter

            t_stack = torch.stack(t_maps_all, dim=0)
            sigma_t = float(t_stack.std(unbiased=False).item())
            mean_t = float(t_stack.mean().item())
            rec = dict(
                Category=key,
                Shot=shot_count,
                CalibrationMethod=method,
                MeanT=mean_t,
                SigmaT=sigma_t,
            )
            for k in k_list:
                d_stack = torch.stack(d_maps_all[k], dim=0)
                sigma_d = float(d_stack.std(unbiased=False).item())
                mean_d = float(d_stack.mean().item())
                raw_ratio = 1.0 if method == 'self_1shot_fallback' else (sigma_t / (sigma_d + float(eps)))
                gamma = float(np.clip(raw_ratio, gamma_min, gamma_max))
                rec[f'MeanD_k{k}'] = mean_d
                rec[f'SigmaD_k{k}'] = sigma_d
                rec[f'RawRatio_k{k}'] = float(raw_ratio)
                rec[f'Gamma_k{k}'] = gamma
            stats[key] = rec
            del clip_img_per_ref, clip_patch_per_ref, dino_patch_per_ref, t_maps_all, d_maps_all

    return stats


__all__ = [
    'DEFAULT_DINO_CHECKPOINT',
    'DEFAULT_SHOT_W_IMAGE',
    'DEFAULT_SHOT_W_PIXEL',
    'DINO_LAYER_PRESETS',
    'DINO_MODEL_NAME',
    'DinoAlignV2Predictor',
    'DinoCategoryMemoryCache',
    'FUSION_MODES',
    'apply_calibrated_fusion',
    'build_dino_augmented_memory',
    'clip_to_imagenet',
    'compute_reference_calibration',
    'encode_dino_patches',
    'fuse_values',
    'grid_to_map_and_score',
    'knn_cosine_distance_grids',
    'load_frozen_dinov2',
    'resolve_dino_layers',
    'resolve_query_views',
    'resolve_ref_views',
    'resolve_shot_weight',
]
