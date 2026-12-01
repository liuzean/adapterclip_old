"""Experiment W (Direction 1): k=3 DINO-ALIGN + Zero-Leakage Reference Self-Calibration.

Runs standalone across all six target datasets × 1/2/4-shot (seed=10) in isolated
per-round child subprocesses with full CUDA cache release after every shot.

In ONE GPU pass per round, evaluates three complementary conditions:
  - T_dino_k3:       pure k=3 nearest-neighbor ablation at Experiment V's locked weights (0.20/0.20)
  - T_dino_k1_calib: k=1 + normal-reference SNR self-calibration (gamma_c) + shot-adaptive w(S)
  - T_dino_k3_calib: k=3 + normal-reference SNR self-calibration (gamma_c) + shot-adaptive w(S)

Also verifies internal T and V(k=1, w=0.20) score parity against locked baselines,
and provides --source_val on MVTec held-out split (1/2/4-shot) for source inspection.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fusion_ablation_utils import new_directory, path_key, project_path, read_csv, read_json, write_csv
from pqa_training_routes_test import _load_candidate, _load_reference_donor
from pqa_training_routes_utils import NUMERICAL_TOLERANCES, prediction_close, target_inputs
from q_refaug_tta_dino_calib_utils import (
    A_RUN,
    CONDITIONS,
    DATASETS,
    DEFAULT_DINO_CKPT,
    FIELDS,
    FLAGS,
    H_WEIGHT,
    P_RUN,
    Q_RUN,
    RESULT_ROOT,
    ROUND_FILES,
    SHOTS,
    SUMMARY_FILES,
    T_RUN,
    U_RUN,
    V_RUN,
    checked_session,
    compare_round_metrics,
    compute_round_error_rates,
    preflight,
    session_lock,
    summarize,
    verified_complete,
    verify_plan,
)
from rma_control_io import write_json, write_progress
from rma_utils import MetricsBuffer, cleanup, digest, run_child, save_tables


def evaluate_w_round(
    state,
    t_predictor,
    dino_predictor,
    calib_stats: dict[str, dict],
    loader,
    output: Path,
    expected,
    v_history_scores,
    *,
    knn_k: int,
    fusion_mode: str,
    base_w_image: float,
    base_w_pixel: float,
    calib_w_image: float,
    calib_w_pixel: float,
    progress=None,
):
    """Evaluate T_dino_k3, T_dino_k1_calib, T_dino_k3_calib in one pass while auditing V parity."""
    import numpy as np
    import torch
    from dino_align_v2_model import apply_calibrated_fusion, fuse_values
    from pqa_common_metrics import CommonMetrics

    output = Path(output)
    common = CommonMetrics(
        state.config.test_data_path, output, CONDITIONS, image_size=state.config.image_size,
    )
    buffer = None
    count = 0
    closed = set()
    pixels, images, score_rows, parity_checks = [], [], [], []
    category_paths = []

    def flush_category():
        def predictions():
            for name in CONDITIONS:
                maps_arr = np.stack([value.numpy() for value in buffer.maps[name]])
                scores_arr = np.asarray([float(value) for value in buffer.scores[name]])
                yield name, maps_arr, scores_arr

        common.add_category(
            buffer.category,
            category_paths,
            buffer.labels,
            predictions(),
            expected_masks=[value.numpy() for value in buffer.masks],
        )
        local_rows, global_rows = buffer.finish(state.device)
        pixels.extend(local_rows)
        images.extend(global_rows)
        category_paths.clear()
        save_tables(output, pixels, images)
        t_predictor.memory_cache.clear()
        dino_predictor.memory_cache.clear()
        cleanup()

    t_key = 'Q_refaug_tta' if len(t_predictor.query_views) > 1 else 'Q_refaug'
    g1_key = 'Gamma_k1'
    gk_key = f'Gamma_k{int(knn_k)}'

    with torch.no_grad():
        for batch_idx, items in enumerate(loader, 1):
            if progress is not None:
                progress(batch_idx, count)
            query_images = items['img']
            classes = list(items['cls_name'])
            paths = list(items['img_path'])

            t_maps, t_scores = t_predictor.predict_batch(query_images, classes, paths)
            t_map, t_score = t_maps[t_key], t_scores[t_key]
            d_maps_by_k, d_scores_by_k = dino_predictor.predict_batch(query_images, classes)

            d1_map, d1_score = d_maps_by_k[1], d_scores_by_k[1]
            dk_map, dk_score = d_maps_by_k[int(knn_k)], d_scores_by_k[int(knn_k)]

            # Internal Experiment V reference score (for exact parity audit)
            v_check_score = fuse_values(t_score, d1_score, base_w_image, mode=fusion_mode)

            # Condition 1: pure k=3 ablation on Experiment V's locked weights
            k3_map = fuse_values(t_map, dk_map, base_w_pixel, mode=fusion_mode)
            k3_score = fuse_values(t_score, dk_score, base_w_image, mode=fusion_mode)

            # Conditions 2 & 3: per-category SNR calibration gamma_c + shot-adaptive weights
            gamma_k1 = torch.tensor(
                [float(calib_stats[c][g1_key]) for c in classes], dtype=d1_score.dtype,
            )
            gamma_kk = torch.tensor(
                [float(calib_stats[c][gk_key]) for c in classes], dtype=dk_score.dtype,
            )
            k1_cal_map = fuse_values(
                t_map, d1_map * gamma_k1.view(-1, 1, 1), calib_w_pixel, mode=fusion_mode,
            )
            k1_cal_score = fuse_values(
                t_score, d1_score * gamma_k1, calib_w_image, mode=fusion_mode,
            )
            k3_cal_map = fuse_values(
                t_map, dk_map * gamma_kk.view(-1, 1, 1), calib_w_pixel, mode=fusion_mode,
            )
            k3_cal_score = fuse_values(
                t_score, dk_score * gamma_kk, calib_w_image, mode=fusion_mode,
            )

            maps = {
                'T_dino_k3': k3_map,
                'T_dino_k1_calib': k1_cal_map,
                'T_dino_k3_calib': k3_cal_map,
            }
            scores = {
                'T_dino_k3': k3_score,
                'T_dino_k1_calib': k1_cal_score,
                'T_dino_k3_calib': k3_cal_score,
            }

            if (any(val.shape != items['img_mask'][:, 0].shape or not torch.isfinite(val).all()
                    for val in maps.values())
                    or any(val.shape != (len(classes),) or not torch.isfinite(val).all()
                           for val in scores.values())):
                raise ValueError('Invalid Experiment W map/score shapes or nonfinite predictions.')

            for idx, category in enumerate(classes):
                if count >= len(expected):
                    raise ValueError('Extra evaluation query encountered.')
                query = expected[count]
                path = paths[idx]
                label = int(items['anomaly'][idx])
                if (category != query['Category']
                        or path_key(path) != path_key(query['Image Path'])
                        or label != int(query['Sample Type'] == 'Anomaly')):
                    raise ValueError('Evaluation query identity, order, or label changed.')

                if v_history_scores is not None:
                    hist = v_history_scores[count]
                    if (category != hist['Category']
                            or path_key(path) != path_key(hist['Image Path'])
                            or label != int(hist['Label'])):
                        raise ValueError('Locked Experiment V score ledger mismatch.')
                    for cond_label, actual_val, ref_val in (
                        ('T_branch', float(t_score[idx]), float(hist['T_branch'])),
                        ('V_T_dino', float(v_check_score[idx]), float(hist['T_dino'])),
                    ):
                        passed = prediction_close(actual_val, ref_val)
                        parity_checks.append(dict(
                            Category=category,
                            **{'Image Path': path},
                            Condition=cond_label,
                            Delta=actual_val - ref_val,
                            Passed=passed,
                            AbsoluteTolerance=NUMERICAL_TOLERANCES['prediction_atol'],
                            RelativeTolerance=NUMERICAL_TOLERANCES['prediction_rtol'],
                        ))
                        if not passed:
                            write_csv(output / 'parity_checks.csv', list(parity_checks[0]), parity_checks)
                            raise ValueError(
                                f'Internal {cond_label} score diverged from locked Experiment V: '
                                f'{actual_val} vs {ref_val}'
                            )

                if buffer is None or category != buffer.category:
                    if buffer is not None:
                        flush_category()
                        closed.add(buffer.category)
                    if category in closed:
                        raise ValueError('Evaluation categories must remain contiguous.')
                    buffer = MetricsBuffer(category, conditions=CONDITIONS)
                buffer.append(items['img_mask'][idx, 0] > 0.5, label, maps, scores, idx)
                category_paths.append(path)
                score_rows.append(dict(
                    Category=category,
                    **{'Image Path': path},
                    Label=label,
                    T_branch=float(t_score[idx]),
                    DINO_k1=float(d1_score[idx]),
                    DINO_k3=float(dk_score[idx]),
                    V_parity=float(v_check_score[idx]),
                    T_dino_k3=float(k3_score[idx]),
                    T_dino_k1_calib=float(k1_cal_score[idx]),
                    T_dino_k3_calib=float(k3_cal_score[idx]),
                ))
                count += 1
            del (
                query_images, t_maps, t_scores, t_map, t_score,
                d_maps_by_k, d_scores_by_k, d1_map, d1_score, dk_map, dk_score,
                v_check_score, k3_map, k3_score, k1_cal_map, k1_cal_score,
                k3_cal_map, k3_cal_score, maps, scores,
            )

    if buffer is None or count != len(expected):
        raise ValueError('Incomplete evaluation query coverage.')
    flush_category()
    historical_rows = save_tables(output, pixels, images)
    write_csv(output / 'image_scores.csv', list(score_rows[0]), score_rows)
    if parity_checks:
        write_csv(output / 'parity_checks.csv', list(parity_checks[0]), parity_checks)
    else:
        write_csv(
            output / 'parity_checks.csv',
            ['Category', 'Image Path', 'Condition', 'Delta', 'Passed', 'AbsoluteTolerance', 'RelativeTolerance'],
            [],
        )
    common.finish()
    max_delta = max((abs(float(r['Delta'])) for r in parity_checks), default=0.0)
    return historical_rows, score_rows, max_delta


def worker(args, session: Path, plan: dict):
    """Isolated child process for one (dataset, shot); exits to release all CUDA state."""
    import torch
    from dino_align_v2_model import (
        DinoAlignV2Predictor,
        DinoCategoryMemoryCache,
        build_dino_augmented_memory,
        compute_reference_calibration,
        load_frozen_dinov2,
        resolve_dino_layers,
        resolve_query_views,
        resolve_ref_views,
        resolve_shot_weight,
    )
    from fusion_ablation_utils import RecordedPromptDataset
    from h_inference import load_model
    from pqa_cra_joint_train import state_digest
    from q_refaug_tta_model import (
        CategoryMemoryCache,
        QRefAugTTAPredictor,
        build_augmented_prompt_memory,
    )
    from tools import get_transform

    key = f'{args._dataset}/{args._shot}'
    if key not in plan['jobs']:
        raise ValueError(f'Unscheduled Experiment W dataset/shot: {key}')
    output = project_path(args._output, ROOT)
    if output.parent != session / args._dataset:
        raise ValueError('Worker output escaped its dataset directory.')
    output.mkdir(parents=True, exist_ok=False)

    status = dict(
        complete=False,
        experiment=plan['experiment'],
        dataset=args._dataset,
        shot=args._shot,
        processed_queries=0,
    )
    write_json(output / 'run_status.json', status)

    state = engine = donor = dino_model = t_cache = dino_cache = None
    try:
        verify_plan(plan)
        q_plan = plan['q_plan']
        job = plan['jobs'][key]
        v_folder = Path(job['v_folder'])
        t_folder = Path(job['t_folder'])
        q_folder = Path(job['q_folder'])
        a_folder = Path(job['a_folder'])
        u_folder = Path(job['u_folder'])

        inputs, _, _, _, _ = target_inputs(
            q_plan['reference_run'], q_plan['dual_run'], args._dataset, args._shot,
        )
        for name in ('references.csv', 'sample_manifest.csv'):
            rows = read_csv(inputs['history'] / name)
            key_fn = (
                (lambda rs: [(r['Category'], path_key(r['Image Path'])) for r in rs])
                if name == 'references.csv'
                else (lambda rs: [(r['Category'], path_key(r['Image Path']), r['Sample Type']) for r in rs])
            )
            if any(key_fn(rows) != key_fn(read_csv(f / name)) for f in (v_folder, t_folder, q_folder, a_folder, u_folder)):
                raise ValueError('Reference/query ledgers disagree with locked baselines.')
            write_csv(output / name, list(rows[0]), rows)

        ref_views = resolve_ref_views(plan['ref_aug'])
        query_views = resolve_query_views(plan['query_tta'])
        dino_layers = resolve_dino_layers(plan['dino_layers'])
        knn_k = int(plan['knn_k'])
        wi_sched = {int(k): float(v) for k, v in plan['w_image_by_shot'].items()}
        wp_sched = {int(k): float(v) for k, v in plan['w_pixel_by_shot'].items()}
        calib_w_image = resolve_shot_weight(args._shot, wi_sched)
        calib_w_pixel = resolve_shot_weight(args._shot, wp_sched)

        write_json(output / 'experiment_config.json', dict(
            inputs['config'],
            experiment=plan['experiment'],
            ref_aug=plan['ref_aug'],
            ref_views=list(ref_views),
            query_tta=plan['query_tta'],
            query_views=list(query_views),
            dino_layers_preset=plan['dino_layers'],
            dino_layer_indices=list(dino_layers),
            fusion_mode=plan['fusion_mode'],
            knn_k=knn_k,
            base_w_image=plan['base_w_image'],
            base_w_pixel=plan['base_w_pixel'],
            calib_w_image_for_shot=calib_w_image,
            calib_w_pixel_for_shot=calib_w_pixel,
            gamma_min=plan['gamma_min'],
            gamma_max=plan['gamma_max'],
            top_ratio=plan['top_ratio'],
            dino_checkpoint=plan['dino_checkpoint'],
            dino_checkpoint_sha256=plan['dino_checkpoint_sha256'],
            conditions=list(CONDITIONS),
            output_definition=plan['output_definition'],
        ))

        state = load_model(H_WEIGHT, inputs, output, 0)
        state.memory = None
        cleanup()
        engine = _load_candidate(state, 'five_scratch', q_plan['source_plans']['p'])
        donor = _load_reference_donor(state, q_plan['donor_weight'])
        engine.set_training(False)
        donor.set_training(False)
        initial_p = state_digest(engine.candidate_state())
        initial_o = state_digest(donor.candidate_state())

        dino_model = load_frozen_dinov2(
            plan['dino_checkpoint'], device=state.device, image_size=state.config.image_size,
        )
        initial_dino = state_digest(dino_model.state_dict())

        transform, target_transform = get_transform(image_size=state.config.image_size)
        prompts = RecordedPromptDataset(
            state.config.test_data_path, inputs['references'], inputs['classes'],
            transform, target_transform,
        )
        prompt_loader = torch.utils.data.DataLoader(
            prompts, batch_size=state.config.batch_size, shuffle=False,
        )

        # 1. Zero-leakage normal-reference self-calibration (LOO for S>=2, self-distinct for S=1)
        calib_stats = compute_reference_calibration(
            state, engine, donor, dino_model, prompts,
            state.loader.dataset.obj_list, state.loader.dataset.view_list,
            dino_layers, ref_views, query_views,
            knn_ks=(1, knn_k),
            gamma_min=plan['gamma_min'],
            gamma_max=plan['gamma_max'],
            dpam_layer=20,
            top_ratio=plan['top_ratio'],
        )
        calib_rows = [
            dict(
                **rec,
                CalibWImage=calib_w_image,
                CalibWPixel=calib_w_pixel,
            )
            for rec in calib_stats.values()
        ]
        write_csv(output / 'calibration_stats.csv', list(calib_rows[0]), calib_rows)
        cleanup()

        # 2. Build full D4 normal reference memories for T and DINOv2
        aug_image_mem, aug_patch_mem = build_augmented_prompt_memory(
            state.model, prompt_loader, state.device,
            state.loader.dataset.obj_list, state.loader.dataset.view_list,
            state.config.features_list, 20, ref_views,
        )
        t_cache = CategoryMemoryCache(aug_image_mem, aug_patch_mem, state.device)
        t_predictor = QRefAugTTAPredictor(state, engine, donor, t_cache, ref_views, query_views)

        dino_mem = build_dino_augmented_memory(
            dino_model, prompt_loader, state.device,
            state.loader.dataset.obj_list, state.loader.dataset.view_list,
            dino_layers, ref_views,
        )
        dino_cache = DinoCategoryMemoryCache(dino_mem, state.device)
        dino_predictor = DinoAlignV2Predictor(
            dino_model, dino_cache, dino_layers, query_views,
            knn_ks=(1, knn_k),
            image_size=state.config.image_size,
            sigma=state.config.sigma,
            top_ratio=plan['top_ratio'],
        )

        def progress(batch_idx, count):
            status.update(batch=batch_idx, processed_queries=count)
            write_progress(output / 'evaluation_progress.json', status)

        v_history_scores = (
            read_csv(v_folder / 'image_scores.csv')
            if (plan['ref_aug'] == 'd4'
                and plan['query_tta'] == 'hflip'
                and plan['dino_layers'] == 'midhigh4'
                and plan['fusion_mode'] == 'linear'
                and abs(float(plan['base_w_image']) - 0.20) < 1e-9)
            else None
        )
        historical_rows, score_rows, max_parity_delta = evaluate_w_round(
            state, t_predictor, dino_predictor, calib_stats, state.loader, output,
            inputs['manifest'], v_history_scores,
            knn_k=knn_k,
            fusion_mode=plan['fusion_mode'],
            base_w_image=plan['base_w_image'],
            base_w_pixel=plan['base_w_pixel'],
            calib_w_image=calib_w_image,
            calib_w_pixel=calib_w_pixel,
            progress=progress,
        )
        fpr_rows = compute_round_error_rates(score_rows, args._dataset, args._shot, seed=10)
        write_csv(output / 'fpr_fnr_by_product.csv', list(fpr_rows[0]), fpr_rows)

        hist_deltas = compare_round_metrics(
            historical_rows,
            read_csv(v_folder / 'metrics_combined.csv'),
            read_csv(t_folder / 'metrics_combined.csv'),
            read_csv(a_folder / 'six_metrics.csv'),
            read_csv(q_folder / 'metrics_combined.csv'),
            read_csv(u_folder / 'metrics_combined.csv'),
            inputs['classes'],
            'historical',
        )
        common_deltas = compare_round_metrics(
            read_csv(output / 'common_metrics.csv'),
            read_csv(v_folder / 'common_metrics.csv'),
            read_csv(t_folder / 'common_metrics.csv'),
            read_csv(a_folder / 'common_metrics.csv'),
            read_csv(q_folder / 'common_metrics.csv'),
            read_csv(u_folder / 'common_metrics.csv'),
            inputs['classes'],
            'common',
        )
        write_csv(output / 'deltas.csv', list(hist_deltas[0]), hist_deltas)
        write_csv(output / 'common_deltas.csv', list(common_deltas[0]), common_deltas)

        engine.check_integrity()
        donor.check_integrity()
        if (state_digest(engine.candidate_state()) != initial_p
                or state_digest(donor.candidate_state()) != initial_o
                or state_digest(dino_model.state_dict()) != initial_dino):
            raise ValueError('Model parameters or BN state changed during Experiment W inference.')
        verify_plan(plan)

        status.update({flag: True for flag in FLAGS})
        status.update(
            processed_queries=len(inputs['manifest']),
            max_tv_parity_delta=max_parity_delta,
            artifact_sha256={name: digest(output / name) for name in ROUND_FILES},
        )
        write_json(output / 'run_status.json', status)
    except BaseException as error:
        status.update(complete=False, error=str(error) or type(error).__name__)
        write_json(output / 'run_status.json', status)
        raise
    finally:
        for cache in (t_cache, dino_cache):
            if cache is not None:
                cache.clear()
        for value in (donor, engine):
            if value is not None:
                value.close()
        state = engine = donor = dino_model = t_cache = dino_cache = None
        cleanup()


def run_source_validation(args):
    """Held-out MVTec source validation (1/2/4-shot): inspect k=1/3 and calibrated weights."""
    import copy
    import numpy as np
    import torch
    from dino_align_v2_model import (
        DinoAlignV2Predictor,
        DinoCategoryMemoryCache,
        build_dino_augmented_memory,
        compute_reference_calibration,
        fuse_values,
        load_frozen_dinov2,
        resolve_dino_layers,
        resolve_query_views,
        resolve_ref_views,
    )
    from fusion_ablation_utils import RecordedPromptDataset
    from h_inference import load_model
    from pqa_common_metrics import binary_metrics
    from q_refaug_tta_model import (
        CategoryMemoryCache,
        QRefAugTTAPredictor,
        build_augmented_prompt_memory,
    )
    from rma_reliability_utils import source_inputs
    from tools import get_transform

    q_plan = preflight(
        args.p_run, args.v_run, args.t_run, args.q_run, args.a_run, args.u_run,
        args.dino_checkpoint, ref_aug=args.ref_aug, query_tta=args.query_tta, knn_k=args.knn_k,
    )['q_plan']
    source, split_data, _ = source_inputs(H_WEIGHT)
    out_dir = new_directory(
        RESULT_ROOT / 'source_val',
        f'mvtec_val_w_k{args.knn_k}_{args.dino_layers}_{args.ref_aug}_{args.query_tta}_seed10',
    )

    dino_layers = resolve_dino_layers(args.dino_layers)
    ref_views = resolve_ref_views(args.ref_aug)
    query_views = resolve_query_views(args.query_tta)
    weights_grid = (0.20, 0.30, 0.35, 0.40, 0.50)
    knn_ks = (1, int(args.knn_k))
    t_key = 'Q_refaug_tta' if len(query_views) > 1 else 'Q_refaug'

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
            args.dino_checkpoint, device=state.device, image_size=state.config.image_size,
        )

        base = state.loader.dataset
        val_data = copy.copy(base)
        val_data.data_all = split_data['validation_queries']
        val_data.length = len(split_data['validation_queries'])
        val_loader = torch.utils.data.DataLoader(val_data, batch_size=8, shuffle=False, num_workers=0)
        transform, target_transform = get_transform(image_size=state.config.image_size)

        all_rows = []
        for shot in args.shots:
            print(f'=== MVTec Source Val (W): {shot}-shot ===', flush=True)
            refs = [
                row for cat in split_data['classes']
                for row in [r for r in split_data['validation_supports'] if r['cls_name'] == cat][:shot]
            ]
            prompts = RecordedPromptDataset(
                state.config.test_data_path, refs, split_data['classes'], transform, target_transform,
            )
            prompt_loader = torch.utils.data.DataLoader(prompts, batch_size=8, shuffle=False)
            calib_stats = compute_reference_calibration(
                state, engine, donor, dino_model, prompts,
                val_data.obj_list, val_data.view_list,
                dino_layers, ref_views, query_views,
                knn_ks=knn_ks, gamma_min=args.gamma_min, gamma_max=args.gamma_max,
                top_ratio=args.top_ratio,
            )
            t_img_mem, t_patch_mem = build_augmented_prompt_memory(
                state.model, prompt_loader, state.device,
                val_data.obj_list, val_data.view_list, state.config.features_list, 20, ref_views,
            )
            t_cache = CategoryMemoryCache(t_img_mem, t_patch_mem, state.device)
            t_pred = QRefAugTTAPredictor(state, engine, donor, t_cache, ref_views, query_views)
            dino_mem = build_dino_augmented_memory(
                dino_model, prompt_loader, state.device,
                val_data.obj_list, val_data.view_list, dino_layers, ref_views,
            )
            dino_cache = DinoCategoryMemoryCache(dino_mem, state.device)
            dino_pred = DinoAlignV2Predictor(
                dino_model, dino_cache, dino_layers, query_views,
                knn_ks=knn_ks, image_size=state.config.image_size,
                sigma=state.config.sigma, top_ratio=args.top_ratio,
            )

            cat_i, cat_p = {}, {}
            cur_cat = None
            cur_masks, cur_labels, cur_tm, cur_ts = [], [], [], []
            cur_dm = {k: [] for k in knn_ks}
            cur_ds = {k: [] for k in knn_ks}

            def flush_cat():
                if cur_cat is None:
                    return
                y_img = np.asarray(cur_labels, dtype=np.int64)
                y_pix = np.stack(cur_masks, axis=0).astype(bool)
                tm = torch.stack(cur_tm, dim=0)
                ts = torch.stack(cur_ts, dim=0)
                for k in knn_ks:
                    dm = torch.stack(cur_dm[k], dim=0)
                    ds = torch.stack(cur_ds[k], dim=0)
                    gamma_c = float(calib_stats[cur_cat][f'Gamma_k{k}'])
                    for use_cal, g in ((False, 1.0), (True, gamma_c)):
                        for w in weights_grid:
                            key = (k, use_cal, w)
                            fs = fuse_values(ts, ds * g, w, mode=args.fusion_mode).numpy()
                            fm = fuse_values(tm, dm * g, w, mode=args.fusion_mode).numpy()
                            cat_i.setdefault(key, []).append(binary_metrics(y_img, fs))
                            cat_p.setdefault(key, []).append(binary_metrics(y_pix, fm))
                t_cache.clear()
                dino_cache.clear()
                cleanup()

            with torch.no_grad():
                for items in val_loader:
                    imgs = items['img']
                    classes = list(items['cls_name'])
                    paths = list(items['img_path'])
                    t_maps, t_scores = t_pred.predict_batch(imgs, classes, paths)
                    dm_b, ds_b = dino_pred.predict_batch(imgs, classes)
                    for bi, cat in enumerate(classes):
                        if cur_cat is not None and cat != cur_cat:
                            flush_cat()
                            cur_masks.clear(); cur_labels.clear(); cur_tm.clear(); cur_ts.clear()
                            for k in knn_ks:
                                cur_dm[k].clear(); cur_ds[k].clear()
                        cur_cat = cat
                        cur_masks.append((items['img_mask'][bi, 0] > 0.5).numpy())
                        cur_labels.append(int(items['anomaly'][bi]))
                        cur_tm.append(t_maps[t_key][bi].clone())
                        cur_ts.append(t_scores[t_key][bi].clone())
                        for k in knn_ks:
                            cur_dm[k].append(dm_b[k][bi].clone())
                            cur_ds[k].append(ds_b[k][bi].clone())
                    del imgs, t_maps, t_scores, dm_b, ds_b
            flush_cat()

            for (k, use_cal, w), im_list in sorted(cat_i.items()):
                pm_list = cat_p[(k, use_cal, w)]
                i_m = np.mean(im_list, axis=0)
                p_m = np.mean(pm_list, axis=0)
                all_rows.append(dict(
                    Shot=shot, KnnK=k, Calibrated=use_cal, Weight=w,
                    **{FIELDS[i]: float(i_m[i]) for i in range(3)},
                    **{FIELDS[3 + i]: float(p_m[i]) for i in range(3)},
                    ImageMean=float(np.mean(i_m)),
                    PixelMean=float(np.mean(p_m)),
                    SixMetricMean=float((np.sum(i_m) + np.sum(p_m)) / 6.0),
                ))
            del t_cache, dino_cache, t_img_mem, t_patch_mem, dino_mem, t_pred, dino_pred
            cleanup()

        write_csv(out_dir / 'source_val_w_grid.csv', list(all_rows[0]), all_rows)
        print('Experiment W source validation saved to:', out_dir, flush=True)
        for shot in args.shots:
            sub = [r for r in all_rows if r['Shot'] == shot]
            best = max(sub, key=lambda x: x['SixMetricMean'])
            print(
                f"Shot {shot}: best k={best['KnnK']} cal={best['Calibrated']} w={best['Weight']:.2f} "
                f"| I={best['ImageMean']:.3f} P={best['PixelMean']:.3f} AVG={best['SixMetricMean']:.3f}",
                flush=True,
            )
    finally:
        for value in (donor, engine):
            if value is not None:
                value.close()
        state = engine = donor = dino_model = None
        cleanup()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--ref_aug', default='d4', choices=('none', 'hflip', 'hv180', 'd4'))
    parser.add_argument('--query_tta', default='hflip', choices=('none', 'hflip', 'hv180'))
    parser.add_argument('--dino_layers', default='midhigh4', choices=('uniform4', 'midhigh4'))
    parser.add_argument('--fusion_mode', default='linear', choices=('linear', 'geom', 'harmonic_mix'))
    parser.add_argument('--knn_k', type=int, default=3, help='Nearest-neighbor count k for DINO-ALIGN (default: 3).')
    parser.add_argument('--base_w_image', type=float, default=0.20, help='Fixed image weight for T_dino_k3 ablation.')
    parser.add_argument('--base_w_pixel', type=float, default=0.20, help='Fixed pixel weight for T_dino_k3 ablation.')
    parser.add_argument('--w_image_1s', type=float, default=0.20)
    parser.add_argument('--w_image_2s', type=float, default=0.30)
    parser.add_argument('--w_image_4s', type=float, default=0.40)
    parser.add_argument('--w_pixel_1s', type=float, default=0.20)
    parser.add_argument('--w_pixel_2s', type=float, default=0.30)
    parser.add_argument('--w_pixel_4s', type=float, default=0.35)
    parser.add_argument('--gamma_min', type=float, default=0.5)
    parser.add_argument('--gamma_max', type=float, default=2.0)
    parser.add_argument('--top_ratio', type=float, default=0.01)
    parser.add_argument('--dino_checkpoint', default=str(DEFAULT_DINO_CKPT))
    parser.add_argument('--datasets', nargs='+', default=list(DATASETS), choices=list(DATASETS))
    parser.add_argument('--shots', type=int, nargs='+', default=list(SHOTS), choices=list(SHOTS))
    parser.add_argument('--p_run', default=str(P_RUN))
    parser.add_argument('--v_run', default=str(V_RUN))
    parser.add_argument('--t_run', default=str(T_RUN))
    parser.add_argument('--q_run', default=str(Q_RUN))
    parser.add_argument('--a_run', default=str(A_RUN))
    parser.add_argument('--u_run', default=str(U_RUN))
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--status', help='Read saved progress without loading models.')
    modes.add_argument('--resume_from', help='Verify saved contracts and completed jobs, then continue.')
    modes.add_argument('--source_val', action='store_true', help='Run MVTec held-out source validation (1/2/4-shot).')
    for name in ('session', 'output', 'dataset', 'shot'):
        parser.add_argument('--_' + name, type=int if name == 'shot' else str, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    hidden = [getattr(args, '_' + name) is not None for name in ('session', 'output', 'dataset', 'shot')]
    if any(hidden) and (not all(hidden) or args.status or args.resume_from or args.source_val):
        parser.error('Incomplete internal worker arguments.')
    tokens = sys.argv[1:] if argv is None else argv
    if args.resume_from and any(token.startswith('--') and token.split('=', 1)[0] != '--resume_from' for token in tokens):
        parser.error('Resume restores the saved contract; supply --resume_from alone.')
    for attr in ('p_run', 'v_run', 't_run', 'q_run', 'a_run', 'u_run', 'dino_checkpoint'):
        setattr(args, attr, project_path(getattr(args, attr), ROOT))
    return args


def main(argv=None):
    args = parse_args(argv)
    root = RESULT_ROOT.resolve()
    if args.status:
        session = project_path(args.status, ROOT)
        session.relative_to(root)
        status = read_json(session / 'run_status.json')
        plan = read_json(session / 'campaign_config.json')
        total = len(plan.get('jobs', {}))
        print('只显示最后保存进度，不启动模型，也不判断进程是否仍在运行。', flush=True)
        print('配置：', plan.get('experiment'), '；当前：', status.get('current'),
              '；已完成：', len(status.get('completed_jobs', [])), f'/{total}')
        print('完成状态：', status.get('complete'), '；结果目录：', session, flush=True)
        current = status.get('current_output')
        if current:
            folder = Path(current).resolve()
            folder.relative_to(session)
            if (folder / 'evaluation_progress.json').is_file():
                progress = read_json(folder / 'evaluation_progress.json')
                print('最近保存batch：', progress.get('batch'),
                      '；已处理查询：', progress.get('processed_queries'), flush=True)
        return
    if args.source_val:
        run_source_validation(args)
        return
    if args._session:
        session = project_path(args._session, ROOT)
        session.relative_to(root)
        worker(args, session, read_json(session / 'campaign_config.json'))
        return
    if args.resume_from:
        session = project_path(args.resume_from, ROOT)
        session.relative_to(root)
        plan = read_json(session / 'campaign_config.json')
        status = read_json(session / 'run_status.json')
        verify_plan(plan)
        if set(status.get('job_results', {})) - set(plan['jobs']):
            raise ValueError('Resume session contains an unscheduled job.')
    else:
        plan = preflight(
            args.p_run, args.v_run, args.t_run, args.q_run, args.a_run, args.u_run,
            args.dino_checkpoint,
            ref_aug=args.ref_aug, query_tta=args.query_tta,
            dino_layers=args.dino_layers, fusion_mode=args.fusion_mode,
            knn_k=args.knn_k,
            base_w_image=args.base_w_image, base_w_pixel=args.base_w_pixel,
            w_image_by_shot={1: args.w_image_1s, 2: args.w_image_2s, 4: args.w_image_4s},
            w_pixel_by_shot={1: args.w_pixel_1s, 2: args.w_pixel_2s, 4: args.w_pixel_4s},
            gamma_min=args.gamma_min, gamma_max=args.gamma_max,
            top_ratio=args.top_ratio,
            datasets=args.datasets, shots=args.shots,
        )
        session = new_directory(root, f"{plan['experiment']}_seed10")
        write_json(session / 'campaign_config.json', plan)
        status = dict(complete=False, current=None, completed_jobs=[], job_results={})
        write_json(session / 'run_status.json', status)

    with session_lock(session):
        try:
            if status.get('complete') is True:
                checked_session(session, plan, status)
                print('已完成并通过核对：', session, flush=True)
                return
            for key, spec in plan['jobs'].items():
                dataset, shot = key.split('/')
                status.update(complete=False, current=dict(dataset=dataset, shot=int(shot)))
                previous = status['job_results'].get(key)
                if previous:
                    old = Path(previous).resolve()
                    old.relative_to(session)
                    if (old / 'run_status.json').is_file() and read_json(old / 'run_status.json').get('complete'):
                        verified_complete(old, spec['queries'])
                        if key not in status['completed_jobs']:
                            status['completed_jobs'].append(key)
                        continue
                parent = session / dataset
                parent.mkdir(parents=True, exist_ok=True)
                output, number = parent / f'{shot}shot_seed10', 2
                while output.exists():
                    output = parent / f'{shot}shot_seed10_run{number:02d}'
                    number += 1
                status['job_results'][key] = str(output)
                status['current_output'] = str(output)
                status.pop('error', None)
                if key in status['completed_jobs']:
                    status['completed_jobs'].remove(key)
                write_json(session / 'run_status.json', status)
                print(f"{plan['experiment']}：{dataset}，{shot}-shot", flush=True)
                try:
                    run_child([
                        sys.executable, '-u', str(Path(__file__).resolve()),
                        '--_session', str(session),
                        '--_output', str(output),
                        '--_dataset', dataset,
                        '--_shot', shot,
                    ])
                finally:
                    cleanup()
                verified_complete(output, spec['queries'])
                status['completed_jobs'].append(key)
                write_json(session / 'run_status.json', status)
            summarize(session, plan, status)
            verify_plan(plan)
            status.update(
                complete=True,
                current=None,
                summary_sha256={name: digest(session / name) for name in SUMMARY_FILES},
            )
            status.pop('error', None)
            write_json(session / 'run_status.json', status)
            checked_session(session, plan, status)
            print(f"{plan['experiment']} 全部完成：{session}", flush=True)
        except BaseException as error:
            status.update(complete=False, error=str(error) or type(error).__name__)
            write_json(session / 'run_status.json', status)
            print('测试停止，后续条件不启动。当前：', status.get('current'),
                  '；结果目录：', session, flush=True)
            raise


if __name__ == '__main__':
    main()
