"""Shared inference for CARD, its VisA source selection, and the original A control.

Inference only. The model's score is never re-derived from its resized evaluation map.
"""
from copy import copy
from types import SimpleNamespace

import torch

import eval_comparison_experiment_v as v
from dino_align_model import DINO_LAYER_PRESETS, fuse_values, grid_to_map_and_score, knn1_cosine_distance_grid
from eval_comparison_card_lite import CARDLiteBundle
from run_comparison_baselines import WEIGHTS


class OriginalA:
    """Original three adapters only, with the same encode interfaces as ExperimentVBundle."""
    encode_clip = v.ExperimentVBundle.encode_clip
    encode_dino = v.ExperimentVBundle.encode_dino

    def __init__(self, source, layers):
        import adaptcliplib
        from dino_align_model import load_frozen_dinov2
        self.device, self.dpam_layer, self.dino_layers = 'cuda', 20, layers
        self.config = SimpleNamespace(features_list=[6, 12, 18, 24])
        cfg = WEIGHTS['AdaptCLIP']
        self.clip_model, _ = adaptcliplib.load(str(cfg['pretrained_backbone']), device=self.device)
        self.clip_model.visual.DAPM_replace(DPAM_layer=20)
        self.ta = adaptcliplib.TextualAdapter(self.clip_model.to('cpu'), 518, 12)
        self.va = adaptcliplib.VisualAdapter(518, 14, input_dim=768, reduction=4)
        self.pq = adaptcliplib.PQAdapter(518, 14, context=True, input_dim=768, mid_dim=128, layers_num=4)
        weights = torch.load(cfg[source], map_location='cpu', weights_only=True)
        for module, key in ((self.ta, 'textual'), (self.va, 'visual'), (self.pq, 'pq')):
            module.load_state_dict(weights[key + '_learner'], strict=True)
        for module in (self.clip_model, self.ta, self.va, self.pq):
            module.to(self.device).eval().requires_grad_(False)
        self.ta.prepare_static_text_feature(self.clip_model)
        self.text = self.clip_model.encode_text_learn(*self.ta()).float()
        self.dino_model = load_frozen_dinov2(WEIGHTS['ExperimentV']['dino_checkpoint'],
                                            device=self.device, image_size=518)

    def predict(self, features, patches, pf, pp):
        """Use eval_comparison_adaptclip.py's three-way average, ALIGN and sigma=4."""
        from adaptcliplib import fusion_fun
        from eval_comparison_adaptclip import gpu_gaussian_filter
        vg, vm = self.va(features, patches, self.ta.static_text_features)
        tg, tm = self.ta.compute_global_local_score(features, patches, self.text)
        pg, pm, align = self.pq(features, patches, pf, pp)
        if isinstance(pg, list):
            pg_score = torch.stack([x.softmax(-1) for x in pg], -1).mean(-1)[:, 1]
        else:
            pg_score = pg.softmax(-1)[:, 1]
        local = fusion_fun([vm[:, 1], tm[:, 1], torch.stack([x[:, 1] for x in pm], 1).mean(1)],
                           fusion_type='average_mean')
        aligned = fusion_fun(align, fusion_type='harmonic_mean')[:, 0]
        pixel = gpu_gaussian_filter(fusion_fun([local, aligned], fusion_type='harmonic_mean').float(), sigma=4.)
        pixel = torch.nan_to_num(pixel, nan=0., posinf=0., neginf=0.)
        global_score = fusion_fun([vg.softmax(-1)[:, 1], tg.softmax(-1)[:, 1], pg_score],
                                  fusion_type='average_mean')
        score = fusion_fun([global_score, pixel.flatten(1).amax(1)], fusion_type='harmonic_mean')
        return pixel.cpu(), torch.nan_to_num(score, nan=0., posinf=0., neginf=0.).cpu()


def query_adapters(bundle, features, patches):
    """Cache VA/TA logits and maps only for this exact microbatch and view.

    Bind the original scoring methods to a shallow copy, leaving their fusion,
    CRA hooks, per-reference RMA/PQA and smoothing code unchanged. No model
    weights are copied. O and P use separate learned adapters.
    """
    cached = copy(bundle)
    branches = [('va', 'ta', 'text')] if isinstance(bundle, OriginalA) else [
        ('o_visual', 'o_textual', 'o_text'), ('p_visual', 'p_textual', 'p_text')]
    for va, ta, text in branches:
        visual, textual = getattr(bundle, va), getattr(bundle, ta)
        v_out = visual(features, patches, textual.static_text_features)
        t_out = textual.compute_global_local_score(features, patches, getattr(bundle, text))
        setattr(cached, va, lambda *args, result=v_out: result)
        setattr(cached, ta, SimpleNamespace(static_text_features=textual.static_text_features,
                                            compute_global_local_score=lambda *args, result=t_out: result))
    return cached


def predict_clip(bundle, features, patches, memory, paths, lite, cache=None):
    """Microbatch to at most 32 query/reference pairs, returning [B,H,W] and [B] scores."""
    gallery, banks = memory
    step = max(1, 32 // len(gallery))
    maps, scores, single = [], [], []
    for off in range(0, len(paths), step):
        sl = slice(off, off+step)
        n = len(paths[sl])
        inputs = (features[sl], [p[sl] for p in patches],
                  gallery[None].expand(n, -1, -1).contiguous(),
                  [p[None].expand(n, -1, -1, -1).contiguous() for p in banks])
        active = bundle
        if cache is not None:
            if (off, n) not in cache:
                cache[off, n] = query_adapters(bundle, *inputs[:2])
            active = cache[off, n]
        if isinstance(active, OriginalA):
            pixel, score = active.predict(*inputs)
        else:
            score = active.predict_o_score_encoded(*inputs, paths[sl])
            if lite:
                # Same P branch and identical 12.5% localization for both methods.
                pixel, p_score = CARDLiteBundle.predict_p_map_and_score_encoded(active, *inputs)
                single.append(p_score)
            else:
                pixel = active.predict_p_map_encoded(*inputs, paths[sl])
        maps.append(pixel)
        scores.append(score)
    return torch.cat(maps), torch.cat(scores), torch.cat(single) if single else None


def predict_batch(bundle, batch, paths, cm, dm, presets, lite, parts):
    """Encode each view once. Transfer just one gallery at a time for both views."""
    order = {l: i for i, l in enumerate(bundle.dino_layers)}
    views = {}
    for view in v.resolve_query_views('hflip'):
        imgs = v.apply_view(batch, view)
        views[view] = (*bundle.encode_clip(imgs), bundle.encode_dino(imgs))
    if len(views) != 2:
        raise ValueError('Expected paired identity and flipped views')
    caches = {view: {} if len(parts) > 1 else None for view in views}
    for combo, dest in parts.items():
        gallery, banks = cm[combo]
        memory = gallery.to(bundle.device), [p.to(bundle.device) for p in banks]
        pair = []
        for view, (f, patches, _) in views.items():
            pix, score, pscore = predict_clip(bundle, f, patches, memory, paths, lite, caches[view])
            pair.append((v.invert_view(pix, view), score, pscore))
        del memory
        for i, name in enumerate(('clip', 'score', 'lite') if lite else ('clip', 'score')):
            dest[name].append((pair[0][i] + pair[1][i]) * .5)
        del pair

        # Reuse the same float32 gallery across views, without keeping every
        # layer and seed resident on the GPU. Preserve the original layer means.
        grids = {view: [] for view in views}
        for i, bank in enumerate(dm[combo]):
            ref = bank.to(bundle.device, dtype=torch.float32)
            for view, (_, _, dino) in views.items():
                grids[view].append(knn1_cosine_distance_grid(dino[i], ref, chunk_size=512))
            del ref
        for preset in presets:
            restored = []
            for view, layers in grids.items():
                g = torch.stack([layers[order[l]] for l in DINO_LAYER_PRESETS[preset]]).mean(0)
                restored.append(v.invert_view(g.cpu(), view))
            dest[preset].append((restored[0] + restored[1]) * .5)


def encode_category_refs(bundle, data, refs, transform):
    """Keep Z's first-seen order and reference batch boundaries across output groups."""
    ref_views = v.resolve_ref_views('d4')
    unique = list(dict.fromkeys(p for paths in refs.values() for p in paths))
    return v.encode_unique_refs_dual(bundle, str(data), unique, transform, ref_views, 8)


def predict_category(bundle, data, items, refs, presets, transform, lite, *, encoded_refs=None):
    """Reuse both encoders across reference seeds and DINO presets; restore flips before averaging."""
    enc = encoded_refs if encoded_refs is not None else encode_category_refs(bundle, data, refs, transform)
    cm, dm = v.assemble_combo_memories(refs, *enc, len(v.resolve_ref_views('d4')), 4, len(bundle.dino_layers))
    del enc
    parts = {s: {k: [] for k in ('clip', 'score', 'lite', *presets)} for s in refs}
    for offset in range(0, len(items), 8):
        paths = [str(data / r['img_path']) for r in items[offset:offset+8]]
        batch = torch.stack([transform(v._load_rgb(path)) for path in paths])
        predict_batch(bundle, batch, paths, cm, dm, presets, lite, parts)
        if offset % 80 == 0:
            print(f"  {items[0]['cls_name']} {offset+len(paths)}/{len(items)}", flush=True)

    del cm, dm
    for combo, dest in parts.items():
        clip, score = torch.cat(dest.pop('clip')), torch.cat(dest.pop('score'))
        pscore = torch.cat(dest.pop('lite')) if lite else None
        for preset in presets:
            dmap, dscore = grid_to_map_and_score(torch.cat(dest[preset]), image_size=518, sigma=4., top_ratio=.01)
            yield combo, preset, clip, score, pscore, dmap, dscore
        dest.clear()


@torch.no_grad()
def run_models(job, data, groups, refs, configs, collect):
    """VisA validation never uses MVTec data. Only the selected configuration is sent to its test."""
    from tools import get_transform, setup_seed
    setup_seed(10)
    source = 'train_on_visa' if job['dataset'] == 'mvtec' or job['method'] == 'select' else 'train_on_mvtec'
    cfg = WEIGHTS['ExperimentV']
    checkpoints = cfg[source]
    control = job['method'] == 'A_geo_dino'
    lite = job['method'] == 'CARD_pair'
    presets = list(dict.fromkeys(c['preset'] for c in configs))
    layers = tuple(sorted({l for p in presets for l in DINO_LAYER_PRESETS[p]}))
    bundle = OriginalA(source, layers) if control else v.ExperimentVBundle(
        h_checkpoint=checkpoints['H'], o_checkpoint=checkpoints['O'], p_checkpoint=checkpoints['P'],
        pretrained_model=cfg['pretrained_backbone'], dino_checkpoint=cfg['dino_checkpoint'],
        dino_layers=layers, device='cuda')
    try:
        transform, _ = get_transform(image_size=518)
        for cls, items in groups.items():
            support = {s: by_class[cls] for s, by_class in refs.items()}
            clip_only = {}
            for combo, preset, clip, score, ps, dmap, ds in predict_category(
                    bundle, data, items, support, presets, transform, lite):
                for config in configs:
                    if config['preset'] != preset:
                        continue
                    w, mode = config['weight'], config['mode']
                    final = fuse_values(clip, dmap, w, mode=mode)
                    native = fuse_values(score, ds, w, mode=mode)
                    # At zero DINO weight, both layer presets have the same CLIP map.
                    shared = clip_only.get(combo) if w == 0 else None
                    pixel = collect(config['name'], cls, combo, native.numpy(), final, shared)
                    if w == 0:
                        clip_only[combo] = pixel
                    if lite:
                        lite_score = fuse_values(ps, ds, .35, mode='linear')
                        collect('CARD-Lite', cls, combo, lite_score.numpy(), None, pixel)
            del clip, dmap, final
            torch.cuda.empty_cache()
        return dict(source=source, weights=WEIGHTS['AdaptCLIP'][source] if control else checkpoints,
                    clip=cfg['pretrained_backbone'], dino=cfg['dino_checkpoint'],
                    ref_aug='d4', query_tta='hflip', sigma=4, layers_zero_based=layers,
                    lite_weights=dict(image=.35, pixel=.20) if lite else None)
    finally:
        if not control:
            bundle.close()
