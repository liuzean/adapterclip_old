"""Frozen DINOv2 ViT-L/14 reg4 training-free DINO-ALIGN branch and T+DINO fusion.

Loads the local Meta DINOv2 checkpoint offline via timm, converts CLIP-normalized
518x518 tensors directly to ImageNet normalization, builds a CPU-stored D4-augmented
normal patch gallery, and computes chunked k=1 cosine distance maps (37x37 -> 518x518,
sigma=4) and top-1% patch-mean image scores with HFlip query TTA.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter

from adaptcliplib.constants import OPENAI_DATASET_MEAN, OPENAI_DATASET_STD
from q_refaug_tta_model import (
    VALID_VIEWS,
    apply_view,
    invert_view,
    resolve_query_views,
    resolve_ref_views,
)


DEFAULT_DINO_CHECKPOINT = Path(
    r'E:\projects\FSAD\AdaptCLIP_old\checkpoint\DINOV2\dinov2_vitl14_reg4_pretrain.pth'
)
DINO_MODEL_NAME = 'vit_large_patch14_reg4_dinov2.lvd142m'
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
DINO_LAYER_PRESETS = {
    'uniform4': (5, 11, 17, 23),   # 1-indexed blocks 6, 12, 18, 24 (matches CLIP depth)
    'midhigh4': (11, 15, 19, 23),  # 1-indexed blocks 12, 16, 20, 24 (stronger semantic+geom)
}
FUSION_MODES = ('linear', 'geom', 'harmonic_mix')


def resolve_dino_layers(preset: str) -> tuple[int, ...]:
    if preset in DINO_LAYER_PRESETS:
        return DINO_LAYER_PRESETS[preset]
    raise ValueError(f'Unknown dino_layers preset: {preset!r}. Expected one of {tuple(DINO_LAYER_PRESETS)}.')


def clip_to_imagenet(images: torch.Tensor) -> torch.Tensor:
    """Exact channel affine conversion from CLIP normalization to ImageNet normalization."""
    device = images.device
    dtype = images.dtype
    clip_mean = torch.tensor(OPENAI_DATASET_MEAN, device=device, dtype=dtype).view(1, 3, 1, 1)
    clip_std = torch.tensor(OPENAI_DATASET_STD, device=device, dtype=dtype).view(1, 3, 1, 1)
    dino_mean = torch.tensor(IMAGENET_MEAN, device=device, dtype=dtype).view(1, 3, 1, 1)
    dino_std = torch.tensor(IMAGENET_STD, device=device, dtype=dtype).view(1, 3, 1, 1)
    return (images * clip_std + clip_mean - dino_mean) / dino_std


def load_frozen_dinov2(
    checkpoint_path: Path | str = DEFAULT_DINO_CHECKPOINT,
    device: str | torch.device = 'cuda',
    image_size: int = 518,
):
    """Load local Meta DINOv2 ViT-L/14 reg4 checkpoint completely offline."""
    import timm

    ckpt = Path(checkpoint_path).resolve()
    if not ckpt.is_file():
        raise FileNotFoundError(f'DINOv2 checkpoint not found: {ckpt}')
    model = timm.create_model(
        DINO_MODEL_NAME,
        pretrained=True,
        pretrained_cfg_overlay={'file': str(ckpt)},
        img_size=int(image_size),
        num_classes=0,
    )
    model.to(device).eval().requires_grad_(False)
    return model


def encode_dino_patches(
    dino_model,
    images_clip_norm: torch.Tensor,
    layer_indices: tuple[int, ...],
    device: str | torch.device,
    *,
    use_fp16: bool = True,
) -> list[torch.Tensor]:
    """Return L2-normalized float32 patch tokens [B, L, D] for each requested block index."""
    x = clip_to_imagenet(images_clip_norm.to(device))
    amp_enabled = bool(use_fp16 and torch.device(device).type == 'cuda')
    with torch.no_grad():
        with torch.amp.autocast('cuda', dtype=torch.float16, enabled=amp_enabled):
            feats = dino_model.forward_intermediates(
                x,
                indices=list(layer_indices),
                return_prefix_tokens=False,
                output_fmt='NLC',
                norm=True,
                intermediates_only=True,
            )
    return [F.normalize(f.float(), dim=-1) for f in feats]


def build_dino_augmented_memory(
    dino_model,
    prompt_dataloader,
    device,
    obj_list,
    view_list,
    layer_indices: tuple[int, ...],
    ref_views: tuple[str, ...],
    *,
    use_fp16: bool = True,
) -> dict[str, list[torch.Tensor]]:
    """Build CPU float16 D4-augmented normal patch gallery per category.

    Returns dict[category] -> list of len(layer_indices) tensors of shape
    [S * K_ref * L, D] (L2-normalized, float16 on CPU).
    """
    if not ref_views or ref_views[0] != 'id' or any(v not in VALID_VIEWS for v in ref_views):
        raise ValueError(f'Invalid ref_views: {ref_views!r}')
    num_layers = len(layer_indices)
    layer_chunks = [[] for _ in range(num_layers)]
    cls_names = []
    view_ids = []

    with torch.no_grad():
        for items in prompt_dataloader:
            base_image = items['img']
            batch_cls = list(items['cls_name'])
            batch_vids = list(items['view_id'])
            for spatial_view in ref_views:
                aug_img = apply_view(base_image, spatial_view)
                feats = encode_dino_patches(
                    dino_model, aug_img, layer_indices, device, use_fp16=use_fp16,
                )
                cls_names.extend(batch_cls)
                view_ids.extend(batch_vids)
                for lvl in range(num_layers):
                    layer_chunks[lvl].append(feats[lvl].detach().to(dtype=torch.float16, device='cpu'))
                del aug_img, feats

    cls_arr = np.asarray(cls_names)
    vid_arr = np.asarray(view_ids)
    stacked = [torch.cat(chunks, dim=0) for chunks in layer_chunks]  # each [N_total, L, D]

    memory = {}
    for obj in obj_list:
        if len(view_list) > 1:
            for vid in view_list:
                mask = (cls_arr == obj) & (vid_arr == vid)
                key = f'{obj}_{vid}'
                memory[key] = [t[mask].reshape(-1, t.shape[-1]).contiguous() for t in stacked]
        else:
            mask = cls_arr == obj
            memory[obj] = [t[mask].reshape(-1, t.shape[-1]).contiguous() for t in stacked]
    return memory


class DinoCategoryMemoryCache:
    """Keep full DINOv2 augmented memory on CPU (fp16); cache active category on GPU."""

    def __init__(self, memory: dict[str, list[torch.Tensor]], device):
        self.memory = memory
        self.device = torch.device(device)
        self._cached_key = None
        self._cached_layers = None

    def clear(self):
        self._cached_key = None
        self._cached_layers = None

    def get(self, category: str) -> list[torch.Tensor]:
        if self._cached_key != category:
            self._cached_key = category
            self._cached_layers = [t.to(self.device, dtype=torch.float32) for t in self.memory[category]]
        return self._cached_layers


def knn1_cosine_distance_grid(
    query_patches: torch.Tensor,
    ref_gallery: torch.Tensor,
    *,
    chunk_size: int = 512,
) -> torch.Tensor:
    """Chunked k=1 cosine distance 1 - max_r cos(q, r) -> [B, side, side].

    Args:
        query_patches: [B, L, D] L2-normalized float32
        ref_gallery: [M, D] L2-normalized float32
    """
    b, num_patches, dim = query_patches.shape
    side = math.isqrt(num_patches)
    if side * side != num_patches:
        raise ValueError(f'Patch count must be a square grid, got {num_patches}.')
    q_flat = query_patches.reshape(b * num_patches, dim)
    r_t = ref_gallery.transpose(0, 1)
    dists = torch.empty(b * num_patches, device=query_patches.device, dtype=torch.float32)
    for start in range(0, b * num_patches, chunk_size):
        end = min(start + chunk_size, b * num_patches)
        sim_max = (q_flat[start:end] @ r_t).amax(dim=-1)
        dists[start:end] = (1.0 - sim_max).clamp(min=0.0)
    return dists.reshape(b, side, side)


def fuse_values(t_val: torch.Tensor, d_val: torch.Tensor, weight: float, mode: str = 'linear') -> torch.Tensor:
    """Combine Experiment T output and DINOv2 output on matching [0, 1]-like scales."""
    w = float(weight)
    if not (0.0 <= w <= 1.0):
        raise ValueError(f'Fusion weight must be in [0, 1], got {w}.')
    if w == 0.0:
        return t_val
    if w == 1.0:
        return d_val
    if mode == 'linear':
        return (1.0 - w) * t_val + w * d_val
    if mode == 'geom':
        eps = 1e-6
        return (t_val.clamp(min=eps).pow(1.0 - w)) * (d_val.clamp(min=eps).pow(w))
    if mode == 'harmonic_mix':
        h = (2.0 * t_val * d_val) / (t_val + d_val + 1e-8)
        return (1.0 - w) * t_val + w * h
    raise ValueError(f'Unknown fusion mode: {mode!r}. Expected one of {FUSION_MODES}.')


def grid_to_map_and_score(
    dist_grid: torch.Tensor,
    image_size: int = 518,
    sigma: float = 4.0,
    top_ratio: float = 0.01,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert [B, H_g, W_g] patch distance grid to smoothed [B, H, W] map and top-p% score [B]."""
    flat = dist_grid.flatten(1)
    top_k = max(1, int(round(flat.shape[1] * float(top_ratio))))
    score = flat.topk(top_k, dim=1).values.mean(dim=1).detach().cpu()

    upsampled = F.interpolate(
        dist_grid.unsqueeze(1), size=(int(image_size), int(image_size)),
        mode='bilinear', align_corners=False,
    )[:, 0].detach().cpu().numpy()
    smoothed = np.stack([gaussian_filter(m, sigma=sigma) for m in upsampled], axis=0)
    pixel_map = torch.from_numpy(smoothed.astype(np.float32, copy=False))
    return pixel_map, score


class DinoAlignPredictor:
    """Training-free frozen DINOv2 k=1 ALIGN predictor with D4 reference aug & HFlip TTA."""

    def __init__(
        self,
        dino_model,
        memory_cache: DinoCategoryMemoryCache,
        layer_indices: tuple[int, ...],
        query_views: tuple[str, ...],
        *,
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
        self.image_size = int(image_size)
        self.sigma = float(sigma)
        self.top_ratio = float(top_ratio)
        self.chunk_size = int(chunk_size)
        self.use_fp16 = bool(use_fp16)

    def _predict_grid_single_view(self, images_view: torch.Tensor, classes: list[str]) -> torch.Tensor:
        """Return [B, 37, 37] layer-averaged k=1 cosine distance grid on CPU."""
        feats_by_layer = encode_dino_patches(
            self.dino_model, images_view, self.layer_indices,
            self.memory_cache.device, use_fp16=self.use_fp16,
        )
        b = images_view.shape[0]
        # Fast contiguous single-category path
        if len(set(classes)) == 1:
            gallery = self.memory_cache.get(classes[0])
            grids = [
                knn1_cosine_distance_grid(feats_by_layer[lvl], gallery[lvl], chunk_size=self.chunk_size)
                for lvl in range(len(self.layer_indices))
            ]
            return torch.stack(grids, dim=0).mean(dim=0).detach().cpu()
        # Mixed-category boundary batch
        out = []
        for idx, cat in enumerate(classes):
            gallery = self.memory_cache.get(cat)
            grids = [
                knn1_cosine_distance_grid(
                    feats_by_layer[lvl][idx:idx + 1], gallery[lvl], chunk_size=self.chunk_size,
                )
                for lvl in range(len(self.layer_indices))
            ]
            out.append(torch.stack(grids, dim=0).mean(dim=0)[0].detach().cpu())
        return torch.stack(out, dim=0)

    def predict_batch(self, images: torch.Tensor, classes) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (dino_map [B, 518, 518], dino_score [B]) on CPU after query TTA."""
        classes = list(classes)
        view_grids = []
        for view in self.query_views:
            transformed = apply_view(images, view)
            grid = self._predict_grid_single_view(transformed, classes)
            view_grids.append(invert_view(grid, view).contiguous())
            del transformed, grid
        avg_grid = view_grids[0] if len(view_grids) == 1 else torch.stack(view_grids, dim=0).mean(dim=0)
        return grid_to_map_and_score(
            avg_grid, image_size=self.image_size, sigma=self.sigma, top_ratio=self.top_ratio,
        )


__all__ = [
    'DEFAULT_DINO_CHECKPOINT',
    'DINO_LAYER_PRESETS',
    'DINO_MODEL_NAME',
    'DinoAlignPredictor',
    'DinoCategoryMemoryCache',
    'FUSION_MODES',
    'build_dino_augmented_memory',
    'clip_to_imagenet',
    'encode_dino_patches',
    'fuse_values',
    'grid_to_map_and_score',
    'knn1_cosine_distance_grid',
    'load_frozen_dinov2',
    'resolve_dino_layers',
    'resolve_query_views',
    'resolve_ref_views',
]
