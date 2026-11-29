"""Single-weight P14 predictor with training-free Reference Augmentation + Query TTA.

Uses ONLY the single P14 five-scratch adapter set (VA, TA, PQA, RMA, CRA) on top
of frozen CLIP ViT-L/14@336px — no O15 donor model is loaded or executed.
Reuses view transforms and CPU/GPU memory cache directly from q_refaug_tta_model.
"""
from __future__ import annotations

import torch

from q_refaug_tta_model import (
    CategoryMemoryCache,
    VALID_VIEWS,
    apply_view,
    build_augmented_prompt_memory,
    invert_view,
    resolve_query_views,
    resolve_ref_views,
)


class P14SingleRefAugTTAPredictor:
    """Compute P14_refaug (view 0) and P14_refaug_tta (view-averaged) using P14 alone."""

    def __init__(
        self,
        state,
        engine,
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
        self.memory_cache = memory_cache
        self.ref_views = tuple(ref_views)
        self.query_views = tuple(query_views)
        self.max_gallery_batch = max(1, int(max_gallery_batch))
        self.dpam_layer = int(dpam_layer)
        self.conditions = ('P14_refaug', 'P14_refaug_tta') if len(self.query_views) > 1 else ('P14_refaug',)

    def _predict_encoded(self, features, patches, classes, paths):
        """Run single-weight P14 (localization map + native H-formula image score)."""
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
            p_map, p_score = self.engine.predict(sub_features, sub_patches, pf, pp, sub_paths)
            map_parts.append(p_map.detach().cpu())
            score_parts.append(p_score.detach().cpu())
            del pf, pp, p_map, p_score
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

        maps = {'P14_refaug': view_maps[0]}
        scores = {'P14_refaug': view_scores[0]}
        if len(self.query_views) > 1:
            maps['P14_refaug_tta'] = torch.stack(view_maps, dim=0).mean(dim=0)
            scores['P14_refaug_tta'] = torch.stack(view_scores, dim=0).mean(dim=0)
        return maps, scores


__all__ = [
    'CategoryMemoryCache',
    'P14SingleRefAugTTAPredictor',
    'apply_view',
    'build_augmented_prompt_memory',
    'invert_view',
    'resolve_query_views',
    'resolve_ref_views',
]
