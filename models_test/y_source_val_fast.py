"""Fast MVTec held-out source validation (345 queries, 1/2/4-shot, zero target leakage)
for Experiment Y candidates:
  1. Shot-adaptive raw linear fusion weights (no gamma damping) on V (T + DINOv2)
  2. Shot-adaptive raw linear fusion weights on single-weight X (P14 + DINOv2, no O15)
  3. SubspaceAD-style DINOv2-PCA subspace residual (ev=0.95, 0.99) vs DINOv2-kNN and fused with T.
"""
from __future__ import annotations

import copy
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / 'models_test') not in sys.path:
    sys.path.insert(0, str(ROOT / 'models_test'))

from dino_align_model import (
    DEFAULT_DINO_CHECKPOINT,
    DinoCategoryMemoryCache,
    apply_view,
    build_dino_augmented_memory,
    encode_dino_patches,
    fuse_values,
    grid_to_map_and_score,
    invert_view,
    knn1_cosine_distance_grid,
    load_frozen_dinov2,
    resolve_dino_layers,
    resolve_query_views,
    resolve_ref_views,
)
from fusion_ablation_utils import RecordedPromptDataset, new_directory, write_csv
from h_inference import load_model
from p14_single_refaug_tta_model import P14SingleRefAugTTAPredictor
from pqa_common_metrics import binary_metrics
from pqa_cra_p_dual_utils import H_WEIGHT, P_RUN, preflight as q_preflight
from pqa_training_routes_test import _load_candidate, _load_reference_donor
from q_refaug_tta_model import (
    CategoryMemoryCache,
    QRefAugTTAPredictor,
    build_augmented_prompt_memory,
)
from rma_reliability_utils import source_inputs
from rma_utils import FIELDS, cleanup
from tools import get_transform


def fit_pca_subspace(gallery_fp16_cpu: torch.Tensor, device, ev_ratios=(0.95, 0.99)):
    """Fit centered PCA subspace on L2-normalized [M, D] DINO patches via covariance eigh."""
    x = gallery_fp16_cpu.to(device=device, dtype=torch.float32)
    mu = x.mean(dim=0, keepdim=True)  # [1, D]
    xc = x - mu
    cov = (xc.transpose(0, 1) @ xc) / max(1, x.shape[0] - 1)
    eigvals, eigvecs = torch.linalg.eigh(cov)
    # Descending order
    eigvals = eigvals.flip(0).clamp(min=0.0)
    eigvecs = eigvecs.flip(1)
    cum = torch.cumsum(eigvals, dim=0) / (eigvals.sum() + 1e-12)
    bases = {}
    for ev in ev_ratios:
        r = int(torch.searchsorted(cum, torch.tensor(float(ev), device=device)).item()) + 1
        r = max(1, min(r, eigvecs.shape[1] - 1))
        bases[ev] = eigvecs[:, :r].contiguous()  # [D, r]
    return mu.contiguous(), bases


def gpu_pixel_metrics(y_true_gpu: torch.Tensor, y_score_cpu: torch.Tensor, device) -> tuple[float, float, float]:
    """Exact continuous-map AUROC, AP, F1max on CUDA (~15ms for 10M pixels vs ~6s on CPU)."""
    s = y_score_cpu.to(device=device, dtype=torch.float32).reshape(-1)
    y = y_true_gpu
    order = torch.argsort(s, descending=True)
    y_sorted = y[order]
    n_pos = y_sorted.sum()
    n_total = y_sorted.numel()
    n_neg = n_total - n_pos
    if n_pos <= 0 or n_neg <= 0:
        return 0.0, 0.0, 0.0
    tp = torch.cumsum(y_sorted, dim=0)
    idx = torch.arange(1, n_total + 1, device=device, dtype=torch.float32)
    fp = idx - tp
    tpr = tp / n_pos
    fpr = fp / n_neg
    auroc = float(torch.trapz(tpr, fpr).item()) * 100.0
    prec = tp / idx
    ap = float((prec * y_sorted).sum().item() / n_pos.item()) * 100.0
    f1max = float(((2.0 * tp) / (n_pos + idx)).max().item()) * 100.0
    del s, order, y_sorted, tp, idx, fp, tpr, fpr, prec
    return auroc, ap, f1max


def pca_residual_grid(query_patches: torch.Tensor, mu: torch.Tensor, basis: torch.Tensor) -> torch.Tensor:
    """Compute [B, side, side] L2 subspace reconstruction residual norm for [B, L, D] patches."""
    b, num_patches, dim = query_patches.shape
    side = int(round(num_patches ** 0.5))
    qc = query_patches - mu.unsqueeze(0)  # [B, L, D]
    proj = (qc @ basis) @ basis.transpose(0, 1)
    res = (qc - proj).norm(dim=-1)  # [B, L]
    return res.reshape(b, side, side)


def main():
    t0 = time.perf_counter()
    q_plan = q_preflight(P_RUN)
    source, split_data, _ = source_inputs(H_WEIGHT)
    out_dir = new_directory(ROOT / 'results/y_source_val', 'mvtec_val_y_candidates_seed10')

    dino_layers = resolve_dino_layers('midhigh4')
    ref_views = resolve_ref_views('d4')
    query_views = resolve_query_views('hflip')
    ev_ratios = (0.95, 0.99)
    w_grid = (0.20, 0.30, 0.35, 0.40, 1.0)
    shots = (1, 2, 4)

    state = engine = donor = dino_model = None
    try:
        state = load_model(H_WEIGHT, source, out_dir, 0)
        state.memory = None
        cleanup()
        engine = _load_candidate(state, 'five_scratch', q_plan['source_plans']['p'])
        donor = _load_reference_donor(state, q_plan['donor_weight'])
        engine.set_training(False)
        donor.set_training(False)
        dino_model = load_frozen_dinov2(
            DEFAULT_DINO_CHECKPOINT, device=state.device, image_size=state.config.image_size,
        )

        base = state.loader.dataset
        val_data = copy.copy(base)
        val_data.data_all = split_data['validation_queries']
        val_data.length = len(split_data['validation_queries'])
        val_loader = torch.utils.data.DataLoader(val_data, batch_size=8, shuffle=False, num_workers=0)
        transform, target_transform = get_transform(image_size=state.config.image_size)

        all_rows = []
        for shot in shots:
            ts0 = time.perf_counter()
            print(f'=== MVTec Source Val (Y candidates): {shot}-shot ===', flush=True)
            refs = [
                row for cat in split_data['classes']
                for row in [r for r in split_data['validation_supports'] if r['cls_name'] == cat][:shot]
            ]
            prompts = RecordedPromptDataset(
                state.config.test_data_path, refs, split_data['classes'], transform, target_transform,
            )
            prompt_loader = torch.utils.data.DataLoader(prompts, batch_size=8, shuffle=False)

            t_img_mem, t_patch_mem = build_augmented_prompt_memory(
                state.model, prompt_loader, state.device,
                val_data.obj_list, val_data.view_list, state.config.features_list, 20, ref_views,
            )
            t_cache = CategoryMemoryCache(t_img_mem, t_patch_mem, state.device)
            t_pred = QRefAugTTAPredictor(state, engine, donor, t_cache, ref_views, query_views)
            p14_pred = P14SingleRefAugTTAPredictor(state, engine, t_cache, ref_views, query_views)

            dino_mem = build_dino_augmented_memory(
                dino_model, prompt_loader, state.device,
                val_data.obj_list, val_data.view_list, dino_layers, ref_views,
            )
            dino_cache = DinoCategoryMemoryCache(dino_mem, state.device)

            # Active-category PCA cache on GPU
            pca_cache_key = [None]
            pca_cache_val = [None]

            def get_pca(cat: str):
                if pca_cache_key[0] != cat:
                    pca_cache_key[0] = cat
                    pca_cache_val[0] = [
                        fit_pca_subspace(dino_mem[cat][lvl], state.device, ev_ratios)
                        for lvl in range(len(dino_layers))
                    ]
                return pca_cache_val[0]

            cat_i, cat_p = {}, {}
            cur_cat = None
            cur_masks, cur_labels = [], []
            buf = {
                't_map': [], 't_score': [], 'p14_score': [],
                'knn_map': [], 'knn_score': [],
                'pca95_map': [], 'pca95_score': [],
                'pca99_map': [], 'pca99_score': [],
            }

            def flush_cat():
                if cur_cat is None:
                    return
                y_img = np.asarray(cur_labels, dtype=np.int64)
                y_pix_gpu = torch.from_numpy(np.stack(cur_masks, axis=0)).to(device=state.device, dtype=torch.float32).reshape(-1)
                tm = torch.stack(buf['t_map'], dim=0)
                ts = torch.stack(buf['t_score'], dim=0)
                ps = torch.stack(buf['p14_score'], dim=0)
                km = torch.stack(buf['knn_map'], dim=0)
                ks = torch.stack(buf['knn_score'], dim=0)
                p95m = torch.stack(buf['pca95_map'], dim=0)
                p95s = torch.stack(buf['pca95_score'], dim=0)
                p99m = torch.stack(buf['pca99_map'], dim=0)
                p99s = torch.stack(buf['pca99_score'], dim=0)

                # Compute pixel metrics ONCE per unique fused pixel map on GPU (~15ms each!)
                for w in w_grid:
                    fm = fuse_values(tm, km, w, mode='linear')
                    pm_val = gpu_pixel_metrics(y_pix_gpu, fm, state.device)
                    cat_p.setdefault(('V_T_plus_kNN', w), []).append(pm_val)
                    cat_p.setdefault(('X_P14_plus_kNN', w), []).append(pm_val)
                    cat_i.setdefault(('V_T_plus_kNN', w), []).append(
                        binary_metrics(y_img, fuse_values(ts, ks, w, mode='linear').numpy())
                    )
                    cat_i.setdefault(('X_P14_plus_kNN', w), []).append(
                        binary_metrics(y_img, fuse_values(ps, ks, w, mode='linear').numpy())
                    )

                # PCA95 & PCA99 (test w=0.20, 0.35, 1.0)
                for fam, add_s, add_m in (
                    ('Y_T_plus_PCA95', p95s, p95m),
                    ('Y_T_plus_PCA99', p99s, p99m),
                ):
                    for w in (0.20, 0.35, 1.0):
                        cat_i.setdefault((fam, w), []).append(
                            binary_metrics(y_img, fuse_values(ts, add_s, w, mode='linear').numpy())
                        )
                        cat_p.setdefault((fam, w), []).append(
                            gpu_pixel_metrics(y_pix_gpu, fuse_values(tm, add_m, w, mode='linear'), state.device)
                        )

                # Hybrid DINO (0.5*kNN + 0.5*PCA99) fused with T
                hyb_s = 0.5 * ks + 0.5 * p99s
                hyb_m = 0.5 * km + 0.5 * p99m
                for w in (0.20, 0.35, 1.0):
                    cat_i.setdefault(('Y_T_plus_kNN_PCA99', w), []).append(
                        binary_metrics(y_img, fuse_values(ts, hyb_s, w, mode='linear').numpy())
                    )
                    cat_p.setdefault(('Y_T_plus_kNN_PCA99', w), []).append(
                        gpu_pixel_metrics(y_pix_gpu, fuse_values(tm, hyb_m, w, mode='linear'), state.device)
                    )
                del y_pix_gpu
                print(f'    [{shot}s] flushed {cur_cat}', flush=True)

                t_cache.clear()
                dino_cache.clear()
                pca_cache_key[0] = None
                pca_cache_val[0] = None
                cleanup()

            with torch.no_grad():
                for items in val_loader:
                    imgs = items['img']
                    classes = list(items['cls_name'])
                    paths = list(items['img_path'])

                    t_maps, t_scores = t_pred.predict_batch(imgs, classes, paths)
                    _, p14_scores = p14_pred.predict_batch(imgs, classes, paths)
                    tm_b = t_maps['Q_refaug_tta']
                    ts_b = t_scores['Q_refaug_tta']
                    ps_b = p14_scores['P14_refaug_tta']

                    # Single DINOv2 forward per query view -> compute kNN + PCA95 + PCA99 grids together!
                    vg_knn, vg_p95, vg_p99 = [], [], []
                    for view in query_views:
                        aug = apply_view(imgs, view)
                        feats = encode_dino_patches(dino_model, aug, dino_layers, state.device)
                        if len(set(classes)) == 1:
                            gal = dino_cache.get(classes[0])
                            pca_lvls = get_pca(classes[0])
                            g_knn = torch.stack([knn1_cosine_distance_grid(feats[i], gal[i]) for i in range(len(dino_layers))], 0).mean(0).cpu()
                            g_p95 = torch.stack([pca_residual_grid(feats[i], pca_lvls[i][0], pca_lvls[i][1][0.95]) for i in range(len(dino_layers))], 0).mean(0).cpu()
                            g_p99 = torch.stack([pca_residual_grid(feats[i], pca_lvls[i][0], pca_lvls[i][1][0.99]) for i in range(len(dino_layers))], 0).mean(0).cpu()
                        else:
                            lk, l95, l99 = [], [], []
                            for bi, cat in enumerate(classes):
                                gal = dino_cache.get(cat)
                                pca_lvls = get_pca(cat)
                                lk.append(torch.stack([knn1_cosine_distance_grid(feats[i][bi:bi + 1], gal[i])[0] for i in range(len(dino_layers))], 0).mean(0).cpu())
                                l95.append(torch.stack([pca_residual_grid(feats[i][bi:bi + 1], pca_lvls[i][0], pca_lvls[i][1][0.95])[0] for i in range(len(dino_layers))], 0).mean(0).cpu())
                                l99.append(torch.stack([pca_residual_grid(feats[i][bi:bi + 1], pca_lvls[i][0], pca_lvls[i][1][0.99])[0] for i in range(len(dino_layers))], 0).mean(0).cpu())
                            g_knn, g_p95, g_p99 = torch.stack(lk, 0), torch.stack(l95, 0), torch.stack(l99, 0)

                        vg_knn.append(invert_view(g_knn, view).contiguous())
                        vg_p95.append(invert_view(g_p95, view).contiguous())
                        vg_p99.append(invert_view(g_p99, view).contiguous())
                        del aug, feats, g_knn, g_p95, g_p99

                    km_b, ks_b = grid_to_map_and_score(torch.stack(vg_knn, 0).mean(0), state.config.image_size, state.config.sigma, 0.01)
                    p95m_b, p95s_b = grid_to_map_and_score(torch.stack(vg_p95, 0).mean(0), state.config.image_size, state.config.sigma, 0.01)
                    p99m_b, p99s_b = grid_to_map_and_score(torch.stack(vg_p99, 0).mean(0), state.config.image_size, state.config.sigma, 0.01)

                    for bi, cat in enumerate(classes):
                        if cur_cat is not None and cat != cur_cat:
                            flush_cat()
                            cur_masks.clear()
                            cur_labels.clear()
                            for v in buf.values():
                                v.clear()
                        cur_cat = cat
                        cur_masks.append((items['img_mask'][bi, 0] > 0.5).numpy())
                        cur_labels.append(int(items['anomaly'][bi]))
                        buf['t_map'].append(tm_b[bi].clone())
                        buf['t_score'].append(ts_b[bi].clone())
                        buf['p14_score'].append(ps_b[bi].clone())
                        buf['knn_map'].append(km_b[bi].clone())
                        buf['knn_score'].append(ks_b[bi].clone())
                        buf['pca95_map'].append(p95m_b[bi].clone())
                        buf['pca95_score'].append(p95s_b[bi].clone())
                        buf['pca99_map'].append(p99m_b[bi].clone())
                        buf['pca99_score'].append(p99s_b[bi].clone())
                    del imgs, t_maps, t_scores, p14_scores, tm_b, ts_b, ps_b, km_b, ks_b, p95m_b, p95s_b, p99m_b, p99s_b
            flush_cat()

            for (fam, w), im_list in sorted(cat_i.items()):
                pm_list = cat_p[(fam, w)]
                im = np.mean(im_list, axis=0)
                pm = np.mean(pm_list, axis=0)
                all_rows.append(dict(
                    Shot=shot, Family=fam, Weight=w,
                    **{FIELDS[i]: float(im[i]) for i in range(3)},
                    **{FIELDS[3 + i]: float(pm[i]) for i in range(3)},
                    ImageMean=float(np.mean(im)),
                    PixelMean=float(np.mean(pm)),
                    SixMetricMean=float((np.sum(im) + np.sum(pm)) / 6.0),
                ))
            print(f'  {shot}-shot done in {time.perf_counter() - ts0:.1f}s', flush=True)
            del t_cache, dino_cache, t_img_mem, t_patch_mem, dino_mem, t_pred, p14_pred
            cleanup()

        write_csv(out_dir / 'mvtec_y_source_val.csv', list(all_rows[0]), all_rows)
        print(f'\nSaved MVTec source val to: {out_dir} (total {time.perf_counter() - t0:.1f}s)', flush=True)
        for shot in shots:
            print(f'\n--- MVTec Source Val {shot}-shot ---')
            sub = [r for r in all_rows if r['Shot'] == shot]
            v_base = [r for r in sub if r['Family'] == 'V_T_plus_kNN' and abs(r['Weight'] - 0.20) < 1e-6][0]
            print(f"  [Baseline V (w=0.20)] I={v_base['ImageMean']:.3f} P={v_base['PixelMean']:.3f} AVG={v_base['SixMetricMean']:.3f}")
            for fam in ('V_T_plus_kNN', 'X_P14_plus_kNN', 'Y_T_plus_PCA95', 'Y_T_plus_PCA99', 'Y_T_plus_kNN_PCA99'):
                f_rows = [r for r in sub if r['Family'] == fam]
                best = max(f_rows, key=lambda x: x['SixMetricMean'])
                best_i = max(f_rows, key=lambda x: x['ImageMean'])
                best_p = max(f_rows, key=lambda x: x['PixelMean'])
                solo = [r for r in f_rows if abs(r['Weight'] - 1.0) < 1e-6]
                solo_str = f" | solo(w=1.0)={solo[0]['SixMetricMean']:.3f}" if solo else ''
                print(
                    f"  {fam:18s}: best w={best['Weight']:.2f} AVG={best['SixMetricMean']:.3f} "
                    f"(vs V {best['SixMetricMean'] - v_base['SixMetricMean']:+.3f}) | "
                    f"bestI(w={best_i['Weight']:.2f})={best_i['ImageMean']:.3f} "
                    f"bestP(w={best_p['Weight']:.2f})={best_p['PixelMean']:.3f}{solo_str}"
                )
    finally:
        for v in (donor, engine):
            if v is not None:
                v.close()
        state = engine = donor = dino_model = None
        cleanup()


if __name__ == '__main__':
    main()
