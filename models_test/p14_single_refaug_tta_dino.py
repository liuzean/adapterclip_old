"""Experiment X (Option 2A): Single-weight P14 + DINOv2 ablation WITHOUT O15 donor.

Runs standalone across all six target datasets × 1/2/4-shot (seed=10) in isolated
per-round child subprocesses with full CUDA cache release after every shot.

Loads ONLY single-weight P14 (five_scratch epoch 14) + frozen DINOv2 ViT-L/14 reg4
(o15_donor_loaded=False) and evaluates two conditions in ONE GPU pass:
  - P14_dino:       pure O15-removal ablation using Experiment V's locked weights (wi=0.20, wp=0.20)
  - P14_dino_img35: higher DINO image weight (wi=0.35, wp=0.20) testing image compensation without O15

Automatically verifies internal P14 score parity against locked Experiment U and
pixel-metric parity against locked Experiment V (T_dino).
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fusion_ablation_utils import new_directory, path_key, project_path, read_csv, read_json, write_csv
from p14_single_refaug_tta_dino_utils import (
    A_RUN,
    CONDITIONS,
    DATASETS,
    DEFAULT_DINO_CKPT,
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
    check_v_pixel_parity,
    checked_session,
    compare_round_metrics,
    compute_round_error_rates,
    preflight,
    session_lock,
    summarize,
    verified_complete,
    verify_plan,
)
from pqa_training_routes_test import _load_candidate
from pqa_training_routes_utils import NUMERICAL_TOLERANCES, prediction_close, target_inputs
from rma_control_io import write_json, write_progress
from rma_utils import MetricsBuffer, cleanup, digest, run_child, save_tables


def evaluate_p14_plus_dino(
    state,
    p14_predictor,
    dino_predictor,
    loader,
    output: Path,
    expected,
    u_history_scores,
    *,
    knn_k: int,
    fusion_mode: str,
    w_image: float,
    w_image_alt: float,
    w_pixel: float,
    progress=None,
):
    """Evaluate P14_dino and P14_dino_img35 in one pass while auditing internal U scores."""
    import numpy as np
    import torch
    from dino_align_model import fuse_values
    from pqa_common_metrics import CommonMetrics

    output = Path(output)
    common = CommonMetrics(
        state.config.test_data_path, output, CONDITIONS, image_size=state.config.image_size,
    )
    buffer = None
    count = 0
    closed = set()
    pixels, images, score_rows, u_checks = [], [], [], []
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
        p14_predictor.memory_cache.clear()
        dino_predictor.memory_cache.clear()
        cleanup()

    p14_key = 'P14_refaug_tta' if len(p14_predictor.query_views) > 1 else 'P14_refaug'
    with torch.no_grad():
        for batch_idx, items in enumerate(loader, 1):
            if progress is not None:
                progress(batch_idx, count)
            query_images = items['img']
            classes = list(items['cls_name'])
            paths = list(items['img_path'])

            p_maps, p_scores = p14_predictor.predict_batch(query_images, classes, paths)
            p_map, p_score = p_maps[p14_key], p_scores[p14_key]
            d_maps_by_k, d_scores_by_k = dino_predictor.predict_batch(query_images, classes)
            dino_map, dino_score = d_maps_by_k[int(knn_k)], d_scores_by_k[int(knn_k)]

            fused_map = fuse_values(p_map, dino_map, w_pixel, mode=fusion_mode)
            fused_score = fuse_values(p_score, dino_score, w_image, mode=fusion_mode)
            fused_score_alt = fuse_values(p_score, dino_score, w_image_alt, mode=fusion_mode)

            maps = {'P14_dino': fused_map, 'P14_dino_img35': fused_map}
            scores = {'P14_dino': fused_score, 'P14_dino_img35': fused_score_alt}

            if (any(val.shape != items['img_mask'][:, 0].shape or not torch.isfinite(val).all()
                    for val in maps.values())
                    or any(val.shape != (len(classes),) or not torch.isfinite(val).all()
                           for val in scores.values())):
                raise ValueError('Invalid Experiment X map/score shapes or nonfinite predictions.')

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

                if u_history_scores is not None:
                    hist = u_history_scores[count]
                    if (category != hist['Category']
                            or path_key(path) != path_key(hist['Image Path'])
                            or label != int(hist['Label'])):
                        raise ValueError('Locked Experiment U score ledger mismatch.')
                    actual_u = float(p_score[idx])
                    ref_u = float(hist[p14_key])
                    passed = prediction_close(actual_u, ref_u)
                    u_checks.append(dict(
                        Category=category,
                        **{'Image Path': path},
                        Condition=p14_key,
                        Delta=actual_u - ref_u,
                        Passed=passed,
                        AbsoluteTolerance=NUMERICAL_TOLERANCES['prediction_atol'],
                        RelativeTolerance=NUMERICAL_TOLERANCES['prediction_rtol'],
                    ))
                    if not passed:
                        write_csv(output / 'u_score_checks.csv', list(u_checks[0]), u_checks)
                        raise ValueError(f'Internal P14 score diverged from locked Experiment U: {actual_u} vs {ref_u}')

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
                    P14_branch=float(p_score[idx]),
                    DINO_branch=float(dino_score[idx]),
                    P14_dino=float(fused_score[idx]),
                    P14_dino_img35=float(fused_score_alt[idx]),
                ))
                count += 1
            del (
                query_images, p_maps, p_scores, p_map, p_score,
                d_maps_by_k, d_scores_by_k, dino_map, dino_score,
                fused_map, fused_score, fused_score_alt, maps, scores,
            )

    if buffer is None or count != len(expected):
        raise ValueError('Incomplete evaluation query coverage.')
    flush_category()
    historical_rows = save_tables(output, pixels, images)
    write_csv(output / 'image_scores.csv', list(score_rows[0]), score_rows)
    if u_checks:
        write_csv(output / 'u_score_checks.csv', list(u_checks[0]), u_checks)
    else:
        write_csv(
            output / 'u_score_checks.csv',
            ['Category', 'Image Path', 'Condition', 'Delta', 'Passed', 'AbsoluteTolerance', 'RelativeTolerance'],
            [],
        )
    common.finish()
    max_u_delta = max((abs(float(r['Delta'])) for r in u_checks), default=0.0)
    return historical_rows, score_rows, max_u_delta


def worker(args, session: Path, plan: dict):
    """Isolated child process for one (dataset, shot); loads ONLY P14 + DINOv2 (no O15)."""
    import torch
    from dino_align_v2_model import (
        DinoAlignV2Predictor,
        DinoCategoryMemoryCache,
        build_dino_augmented_memory,
        load_frozen_dinov2,
        resolve_dino_layers,
        resolve_query_views,
        resolve_ref_views,
    )
    from fusion_ablation_utils import RecordedPromptDataset
    from h_inference import load_model
    from p14_single_refaug_tta_model import (
        CategoryMemoryCache,
        P14SingleRefAugTTAPredictor,
        build_augmented_prompt_memory,
    )
    from pqa_cra_joint_train import state_digest
    from tools import get_transform

    key = f'{args._dataset}/{args._shot}'
    if key not in plan['jobs']:
        raise ValueError(f'Unscheduled Experiment X dataset/shot: {key}')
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

    state = engine = dino_model = p14_cache = dino_cache = None
    try:
        verify_plan(plan)
        q_plan = plan['q_plan']
        job = plan['jobs'][key]
        v_folder = Path(job['v_folder'])
        t_folder = Path(job['t_folder'])
        u_folder = Path(job['u_folder'])
        q_folder = Path(job['q_folder'])
        a_folder = Path(job['a_folder'])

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
            if any(key_fn(rows) != key_fn(read_csv(f / name)) for f in (v_folder, t_folder, u_folder, q_folder, a_folder)):
                raise ValueError('Reference/query ledgers disagree with locked baselines.')
            write_csv(output / name, list(rows[0]), rows)

        ref_views = resolve_ref_views(plan['ref_aug'])
        query_views = resolve_query_views(plan['query_tta'])
        dino_layers = resolve_dino_layers(plan['dino_layers'])
        knn_k = int(plan['knn_k'])

        write_json(output / 'experiment_config.json', dict(
            inputs['config'],
            experiment=plan['experiment'],
            single_weight_clip='P14_five_scratch_epoch14',
            o15_donor_loaded=False,
            ref_aug=plan['ref_aug'],
            ref_views=list(ref_views),
            query_tta=plan['query_tta'],
            query_views=list(query_views),
            dino_layers_preset=plan['dino_layers'],
            dino_layer_indices=list(dino_layers),
            fusion_mode=plan['fusion_mode'],
            knn_k=knn_k,
            w_image=plan['w_image'],
            w_image_alt=plan['w_image_alt'],
            w_pixel=plan['w_pixel'],
            top_ratio=plan['top_ratio'],
            dino_checkpoint=plan['dino_checkpoint'],
            dino_checkpoint_sha256=plan['dino_checkpoint_sha256'],
            conditions=list(CONDITIONS),
            output_definition=plan['output_definition'],
        ))

        state = load_model(H_WEIGHT, inputs, output, 0)
        state.memory = None
        cleanup()

        # Load ONLY P14 five_scratch candidate + frozen DINOv2; NEVER load O15 donor!
        engine = _load_candidate(state, 'five_scratch', q_plan['source_plans']['p'])
        engine.set_training(False)
        initial_p = state_digest(engine.candidate_state())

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

        aug_image_mem, aug_patch_mem = build_augmented_prompt_memory(
            state.model, prompt_loader, state.device,
            state.loader.dataset.obj_list, state.loader.dataset.view_list,
            state.config.features_list, 20, ref_views,
        )
        p14_cache = CategoryMemoryCache(aug_image_mem, aug_patch_mem, state.device)
        p14_predictor = P14SingleRefAugTTAPredictor(state, engine, p14_cache, ref_views, query_views)

        dino_mem = build_dino_augmented_memory(
            dino_model, prompt_loader, state.device,
            state.loader.dataset.obj_list, state.loader.dataset.view_list,
            dino_layers, ref_views,
        )
        dino_cache = DinoCategoryMemoryCache(dino_mem, state.device)
        dino_predictor = DinoAlignV2Predictor(
            dino_model, dino_cache, dino_layers, query_views,
            knn_ks=(knn_k,),
            image_size=state.config.image_size,
            sigma=state.config.sigma,
            top_ratio=plan['top_ratio'],
        )

        def progress(batch_idx, count):
            status.update(batch=batch_idx, processed_queries=count)
            write_progress(output / 'evaluation_progress.json', status)

        u_history_scores = (
            read_csv(u_folder / 'image_scores.csv')
            if (plan['ref_aug'] == 'd4' and plan['query_tta'] == 'hflip')
            else None
        )
        historical_rows, score_rows, max_u_delta = evaluate_p14_plus_dino(
            state, p14_predictor, dino_predictor, state.loader, output,
            inputs['manifest'], u_history_scores,
            knn_k=knn_k,
            fusion_mode=plan['fusion_mode'],
            w_image=plan['w_image'],
            w_image_alt=plan['w_image_alt'],
            w_pixel=plan['w_pixel'],
            progress=progress,
        )
        fpr_rows = compute_round_error_rates(score_rows, args._dataset, args._shot, seed=10)
        write_csv(output / 'fpr_fnr_by_product.csv', list(fpr_rows[0]), fpr_rows)

        v_hist = read_csv(v_folder / 'metrics_combined.csv')
        v_comm = read_csv(v_folder / 'common_metrics.csv')
        comm_rows = read_csv(output / 'common_metrics.csv')

        hist_deltas = compare_round_metrics(
            historical_rows,
            v_hist,
            read_csv(t_folder / 'metrics_combined.csv'),
            read_csv(u_folder / 'metrics_combined.csv'),
            read_csv(a_folder / 'six_metrics.csv'),
            read_csv(q_folder / 'metrics_combined.csv'),
            inputs['classes'],
            'historical',
        )
        common_deltas = compare_round_metrics(
            comm_rows,
            v_comm,
            read_csv(t_folder / 'common_metrics.csv'),
            read_csv(u_folder / 'common_metrics.csv'),
            read_csv(a_folder / 'common_metrics.csv'),
            read_csv(q_folder / 'common_metrics.csv'),
            inputs['classes'],
            'common',
        )
        write_csv(output / 'deltas.csv', list(hist_deltas[0]), hist_deltas)
        write_csv(output / 'common_deltas.csv', list(common_deltas[0]), common_deltas)

        v_parity_checks = (
            check_v_pixel_parity(
                historical_rows, v_hist, inputs['classes'], 'historical',
                ref_aug=plan['ref_aug'], query_tta=plan['query_tta'],
                dino_layers=plan['dino_layers'], fusion_mode=plan['fusion_mode'],
                knn_k=knn_k, w_pixel=plan['w_pixel'],
            )
            + check_v_pixel_parity(
                comm_rows, v_comm, inputs['classes'], 'common',
                ref_aug=plan['ref_aug'], query_tta=plan['query_tta'],
                dino_layers=plan['dino_layers'], fusion_mode=plan['fusion_mode'],
                knn_k=knn_k, w_pixel=plan['w_pixel'],
            )
        )
        if v_parity_checks:
            write_csv(output / 'v_pixel_parity_checks.csv', list(v_parity_checks[0]), v_parity_checks)
            if not all(row['Passed'] for row in v_parity_checks):
                worst = max(abs(float(row['DeltaPP'])) for row in v_parity_checks)
                raise ValueError(f'P14+DINOv2 pixel parity vs V failed (max delta={worst:.6f} pp).')
        else:
            write_csv(
                output / 'v_pixel_parity_checks.csv',
                ['Protocol', 'Category', 'Condition', 'ReferenceCondition', 'Metric', 'DeltaPP', 'Passed'],
                [],
            )

        engine.check_integrity()
        if (state_digest(engine.candidate_state()) != initial_p
                or state_digest(dino_model.state_dict()) != initial_dino):
            raise ValueError('Model parameters or BN state changed during Experiment X inference.')
        verify_plan(plan)

        status.update({flag: True for flag in FLAGS})
        status.update(
            processed_queries=len(inputs['manifest']),
            max_u_score_delta=max_u_delta,
            max_v_pixel_parity_delta_pp=max((abs(float(r['DeltaPP'])) for r in v_parity_checks), default=0.0),
            artifact_sha256={name: digest(output / name) for name in ROUND_FILES},
        )
        write_json(output / 'run_status.json', status)
    except BaseException as error:
        status.update(complete=False, error=str(error) or type(error).__name__)
        write_json(output / 'run_status.json', status)
        raise
    finally:
        for cache in (p14_cache, dino_cache):
            if cache is not None:
                cache.clear()
        if engine is not None:
            engine.close()
        state = engine = dino_model = p14_cache = dino_cache = None
        cleanup()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--ref_aug', default='d4', choices=('none', 'hflip', 'hv180', 'd4'))
    parser.add_argument('--query_tta', default='hflip', choices=('none', 'hflip', 'hv180'))
    parser.add_argument('--dino_layers', default='midhigh4', choices=('uniform4', 'midhigh4'))
    parser.add_argument('--fusion_mode', default='linear', choices=('linear', 'geom', 'harmonic_mix'))
    parser.add_argument('--knn_k', type=int, default=1, help='DINO-ALIGN k (default: 1, matching locked V).')
    parser.add_argument('--w_image', type=float, default=0.20, help='Primary image fusion weight (matching V).')
    parser.add_argument('--w_image_alt', type=float, default=0.35, help='Alternative image fusion weight (P14_dino_img35).')
    parser.add_argument('--w_pixel', type=float, default=0.20, help='Pixel fusion weight (matching V).')
    parser.add_argument('--top_ratio', type=float, default=0.01)
    parser.add_argument('--dino_checkpoint', default=str(DEFAULT_DINO_CKPT))
    parser.add_argument('--datasets', nargs='+', default=list(DATASETS), choices=list(DATASETS))
    parser.add_argument('--shots', type=int, nargs='+', default=list(SHOTS), choices=list(SHOTS))
    parser.add_argument('--p_run', default=str(P_RUN))
    parser.add_argument('--v_run', default=str(V_RUN))
    parser.add_argument('--t_run', default=str(T_RUN))
    parser.add_argument('--u_run', default=str(U_RUN))
    parser.add_argument('--q_run', default=str(Q_RUN))
    parser.add_argument('--a_run', default=str(A_RUN))
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--status', help='Read saved progress without loading models.')
    modes.add_argument('--resume_from', help='Verify saved contracts and completed jobs, then continue.')
    for name in ('session', 'output', 'dataset', 'shot'):
        parser.add_argument('--_' + name, type=int if name == 'shot' else str, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    hidden = [getattr(args, '_' + name) is not None for name in ('session', 'output', 'dataset', 'shot')]
    if any(hidden) and (not all(hidden) or args.status or args.resume_from):
        parser.error('Incomplete internal worker arguments.')
    tokens = sys.argv[1:] if argv is None else argv
    if args.resume_from and any(token.startswith('--') and token.split('=', 1)[0] != '--resume_from' for token in tokens):
        parser.error('Resume restores the saved contract; supply --resume_from alone.')
    for attr in ('p_run', 'v_run', 't_run', 'u_run', 'q_run', 'a_run', 'dino_checkpoint'):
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
            args.p_run, args.v_run, args.t_run, args.u_run, args.q_run, args.a_run,
            args.dino_checkpoint,
            ref_aug=args.ref_aug, query_tta=args.query_tta,
            dino_layers=args.dino_layers, fusion_mode=args.fusion_mode,
            knn_k=args.knn_k, w_image=args.w_image, w_image_alt=args.w_image_alt,
            w_pixel=args.w_pixel, top_ratio=args.top_ratio,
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
