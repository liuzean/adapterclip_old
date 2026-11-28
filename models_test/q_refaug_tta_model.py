"""Training-free reference augmentation and query TTA on locked Experiment Q.

Reuses the verified frozen CLIP ViT-L/14@336px backbone, O15 fresh-joint score
path, and P14 five-scratch localization path without altering any original
AdaptCLIP file or historical checkpoint/script.
"""
from __future__ import annotations

import numpy as np
import torch


REF_AUG_PRESETS = {
    'none': ('id',),
    'hflip': ('id', 'hflip'),
    'hv180': ('id', 'hflip', 'vflip', 'rot180'),
    'd4': (
        'id', 'hflip', 'vflip', 'rot180',
        'rot90', 'rot270', 'hflip_rot90', 'hflip_rot270',
    ),
}

QUERY_TTA_PRESETS = {
    'none': ('id',),
    'hflip': ('id', 'hflip'),
    'hv180': ('id', 'hflip', 'vflip', 'rot180'),
}

VALID_VIEWS = frozenset(REF_AUG_PRESETS['d4'])


def resolve_ref_views(preset: str) -> tuple[str, ...]:
    if preset not in REF_AUG_PRESETS:
        raise ValueError(f'Unknown ref_aug preset: {preset!r}. Expected one of {tuple(REF_AUG_PRESETS)}.')
    return REF_AUG_PRESETS[preset]


def resolve_query_views(preset: str) -> tuple[str, ...]:
    if preset not in QUERY_TTA_PRESETS:
        raise ValueError(f'Unknown query_tta preset: {preset!r}. Expected one of {tuple(QUERY_TTA_PRESETS)}.')
    return QUERY_TTA_PRESETS[preset]


def apply_view(tensor: torch.Tensor, view: str) -> torch.Tensor:
    """Apply an exact lossless D4 spatial transform on the last two dims (H, W)."""
    if view == 'id':
        return tensor
    if view == 'hflip':
        return torch.flip(tensor, dims=(-1,))
    if view == 'vflip':
        return torch.flip(tensor, dims=(-2,))
    if view == 'rot180':
        return torch.rot90(tensor, k=2, dims=(-2, -1))
    if view == 'rot90':
        return torch.rot90(tensor, k=1, dims=(-2, -1))
    if view == 'rot270':
        return torch.rot90(tensor, k=3, dims=(-2, -1))
    if view == 'hflip_rot90':
        return torch.rot90(torch.flip(tensor, dims=(-1,)), k=1, dims=(-2, -1))
    if view == 'hflip_rot270':
        return torch.rot90(torch.flip(tensor, dims=(-1,)), k=3, dims=(-2, -1))
    raise ValueError(f'Unknown spatial view: {view!r}')


def invert_view(tensor: torch.Tensor, view: str) -> torch.Tensor:
    """Exact inverse of apply_view on the last two dims (H, W)."""
    if view in ('id', 'hflip', 'vflip', 'rot180'):
        return apply_view(tensor, view)
    if view == 'rot90':
        return torch.rot90(tensor, k=3, dims=(-2, -1))
    if view == 'rot270':
        return torch.rot90(tensor, k=1, dims=(-2, -1))
    if view == 'hflip_rot90':
        return torch.flip(torch.rot90(tensor, k=3, dims=(-2, -1)), dims=(-1,))
    if view == 'hflip_rot270':
        return torch.flip(torch.rot90(tensor, k=1, dims=(-2, -1)), dims=(-1,))
    raise ValueError(f'Unknown spatial view: {view!r}')


def build_augmented_prompt_memory(
    model,
    prompt_dataloader,
    device,
    obj_list,
    view_list,
    features_list,
    dpam_layer: int,
    ref_views: tuple[str, ...],
):
    """Build CPU-stored normal reference memory augmented with exact spatial views.

    When ref_views == ('id',), produces the exact same per-category memory tensors
    as test.build_prompt_memory, stored on CPU so large D4 galleries never exhaust
    GPU VRAM across multi-category datasets.
    """
    if not ref_views or ref_views[0] != 'id' or any(v not in VALID_VIEWS for v in ref_views):
        raise ValueError(f'ref_views must start with "id" and use valid D4 views: {ref_views!r}')
    scale_num = len(features_list)
    image_chunks = []
    patch_chunks = [[] for _ in range(scale_num)]
    cls_names = []
    view_ids = []

    with torch.no_grad():
        for items in prompt_dataloader:
            base_image = items['img'].to(device)
            batch_cls = list(items['cls_name'])
            batch_view_ids = list(items['view_id'])
            for spatial_view in ref_views:
                aug_image = apply_view(base_image, spatial_view)
                image_feat, patch_feat = model.encode_image(
                    aug_image, features_list, DPAM_layer=dpam_layer,
                )
                cls_names.extend(batch_cls)
                view_ids.extend(batch_view_ids)
                image_chunks.append(image_feat.detach().cpu())
                for layer_idx in range(scale_num):
                    patch_chunks[layer_idx].append(patch_feat[layer_idx].detach().cpu())
                del aug_image, image_feat, patch_feat
            del base_image

    image_all = torch.cat(image_chunks, dim=0)
    patch_all = [torch.cat(chunks, dim=0) for chunks in patch_chunks]
    cls_array = np.asarray(cls_names)
    view_array = np.asarray(view_ids)

    prompt_image_memory = {}
    prompt_patch_memory = {}
    for obj in obj_list:
        if len(view_list) > 1:
            for vid in view_list:
                mask = (cls_array == obj) & (view_array == vid)
                key = f'{obj}_{vid}'
                prompt_image_memory[key] = image_all[mask].contiguous()
                prompt_patch_memory[key] = [p[mask].contiguous() for p in patch_all]
        else:
            mask = (cls_array == obj)
            prompt_image_memory[obj] = image_all[mask].contiguous()
            prompt_patch_memory[obj] = [p[mask].contiguous() for p in patch_all]
    return prompt_image_memory, prompt_patch_memory


class CategoryMemoryCache:
    """Keep full augmented prompt memory on CPU; cache active category on device."""

    def __init__(self, image_memory: dict, patch_memory: dict, device):
        self.image_memory = image_memory
        self.patch_memory = patch_memory
        self.device = device
        self._cached_key = None
        self._cached_image = None
        self._cached_patches = None

    def clear(self):
        self._cached_key = None
        self._cached_image = None
        self._cached_patches = None

    def _get_category(self, category: str):
        if self._cached_key != category:
            self._cached_key = category
            self._cached_image = self.image_memory[category].to(self.device)
            self._cached_patches = [p.to(self.device) for p in self.patch_memory[category]]
        return self._cached_image, self._cached_patches

    def associate(self, target_class_names):
        """Return (pf [B, S_aug, D], pp 4*[B, S_aug, 1+L, D]) on self.device."""
        names = list(target_class_names)
        if not names:
            raise ValueError('Empty target_class_names in CategoryMemoryCache.associate.')
        # Fast path: contiguous single-category batch (almost every batch).
        if len(set(names)) == 1:
            img_ref, patch_refs = self._get_category(names[0])
            b = len(names)
            pf = img_ref.unsqueeze(0).expand(b, *img_ref.shape).contiguous()
            pp = [p.unsqueeze(0).expand(b, *p.shape).contiguous() for p in patch_refs]
            return pf, pp
        # Mixed-category boundary batch: build from CPU tensors and transfer once.
        level_num = len(self.patch_memory[names[0]])
        pf = torch.stack([self.image_memory[c] for c in names], dim=0).to(self.device)
        pp = [
            torch.stack([self.patch_memory[c][lvl] for c in names], dim=0).to(self.device)
            for lvl in range(level_num)
        ]
        return pf, pp


def predict_o15_score_only(donor, features, patches, pf, pp, paths) -> torch.Tensor:
    """Exact O15 fresh_joint image score without running unused H/K paths.

    Matches donor.predict(features, patches, pf, pp, paths)[1]['O_full'] while
    skipping the unused H and K forward passes and unused 12.5% O map smoothing.
    """
    from fusion_ablation import infer_batch
    from h_inference import select_score
    from rma_output_ablation_utils import route_outputs

    shared = (features, pf, *patches, *pp)
    versions = [value._version for value in shared]
    with torch.no_grad():
        global_logits, local_logits = donor.state.rma(patches, pp)
        before = donor.candidate_hook.calls
        with donor.candidate_hook.active(True):
            old, maps, scores, _, _, native, extra = infer_batch(
                donor.state.config, features, patches, pf, pp,
                *donor.state.adapters[:2], donor.candidate_pq, donor.state.text, paths,
            )
        if donor.candidate_hook.calls - before != 4:
            raise RuntimeError('Incorrect CRA layer coverage during O15 score prediction.')
        _, _, scored, _ = route_outputs(
            old, maps, scores, native, extra, global_logits,
            local_logits, donor.state.config.sigma,
        )
        image_score = select_score(scored['G0_L1'], native.detach().cpu(), 'H')
    if versions != [value._version for value in shared]:
        raise RuntimeError('O15 prediction mutated shared CLIP feature tensors.')
    if not torch.isfinite(image_score).all() or image_score.shape != (features.shape[0],):
        raise ValueError('Invalid O15 image score shape or nonfinite value.')
    return image_score


class QRefAugTTAPredictor:
    """Compute Q_refaug (view 0) and Q_refaug_tta (view-averaged) on locked O15 + P14."""

    def __init__(
        self,
        state,
        engine,
        donor,
        memory_cache: CategoryMemoryCache,
        ref_views: tuple[str, ...],
        query_views: tuple[str, ...],
        *,
        max_gallery_batch: int = 32,
        dpam_layer: int = 20,
    ):
        if not query_views or query_views[0] != 'id' or any(v not in VALID_VIEWS for v in query_views):
            raise ValueError(f'query_views must start with "id" and use valid D4 views: {query_views!r}')
        self.state = state
        self.engine = engine
        self.donor = donor
        self.memory_cache = memory_cache
        self.ref_views = tuple(ref_views)
        self.query_views = tuple(query_views)
        self.max_gallery_batch = max(1, int(max_gallery_batch))
        self.dpam_layer = int(dpam_layer)
        self.conditions = ('Q_refaug', 'Q_refaug_tta') if len(self.query_views) > 1 else ('Q_refaug',)

    def _predict_encoded(self, features, patches, classes, paths):
        """Run O15 image score + P14 localization map with safe micro-batching."""
        batch_size = features.shape[0]
        s_aug = self.memory_cache.image_memory[classes[0]].shape[0]
        micro_bs = max(1, min(batch_size, self.max_gallery_batch // max(1, s_aug)))

        map_parts, score_parts = [], []
        for start in range(0, batch_size, micro_bs):
            end = min(start + micro_bs, batch_size)
            sub_features = features[start:end]
            sub_patches = [p[start:end] for p in patches]
            sub_classes = classes[start:end]
            sub_paths = paths[start:end]
            pf, pp = self.memory_cache.associate(sub_classes)
            o_score = predict_o15_score_only(self.donor, sub_features, sub_patches, pf, pp, sub_paths)
            p_map, _ = self.engine.predict(sub_features, sub_patches, pf, pp, sub_paths)
            score_parts.append(o_score.detach().cpu())
            map_parts.append(p_map.detach().cpu())
            del pf, pp, o_score, p_map
        return torch.cat(map_parts, dim=0), torch.cat(score_parts, dim=0)

    def _predict_single_view(self, images_view: torch.Tensor, classes, paths):
        with torch.no_grad():
            features, patches = self.state.model.encode_image(
                images_view.to(self.state.device),
                self.state.config.features_list,
                DPAM_layer=self.dpam_layer,
            )
            pixel_map, image_score = self._predict_encoded(features, patches, classes, paths)
            del features, patches
        return pixel_map, image_score

    def predict_batch(self, images: torch.Tensor, classes, paths):
        """Return (maps_by_condition, scores_by_condition) on CPU for one query batch."""
        classes = list(classes)
        paths = list(paths)
        view_maps = []
        view_scores = []
        for view in self.query_views:
            transformed = apply_view(images, view)
            raw_map, raw_score = self._predict_single_view(transformed, classes, paths)
            restored_map = invert_view(raw_map, view).contiguous()
            view_maps.append(restored_map)
            view_scores.append(raw_score)
            del transformed, raw_map

        maps = {'Q_refaug': view_maps[0]}
        scores = {'Q_refaug': view_scores[0]}
        if len(self.query_views) > 1:
            maps['Q_refaug_tta'] = torch.stack(view_maps, dim=0).mean(dim=0)
            scores['Q_refaug_tta'] = torch.stack(view_scores, dim=0).mean(dim=0)
        return maps, scores

    def verify_o_parity_on_batch(self, images: torch.Tensor, classes, paths) -> float:
        """Verify predict_o15_score_only matches full donor.predict()['O_full']."""
        with torch.no_grad():
            features, patches = self.state.model.encode_image(
                images[:1].to(self.state.device),
                self.state.config.features_list,
                DPAM_layer=self.dpam_layer,
            )
            pf, pp = self.memory_cache.associate([classes[0]])
            fast_score = predict_o15_score_only(self.donor, features, patches, pf, pp, [paths[0]])
            _, full_scores = self.donor.predict(features, patches, pf, pp, [paths[0]])
            diff = float((fast_score - full_scores['O_full']).abs().max().item())
            del features, patches, pf, pp, full_scores
        return diff
