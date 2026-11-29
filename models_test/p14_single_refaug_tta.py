"""Experiment U: Single-weight P14 + RefAug(D4) + Query TTA(HFlip) ablation.

Evaluates the single five-module P14 checkpoint (VA, TA, PQA, RMA, CRA) alone
without loading O15, across all six datasets × 1/2/4-shot (seed=10), isolating
whether single-weight deployment matches or beats locked two-weight Experiment T.
Each (dataset, shot) runs in an isolated child subprocess and clears GPU/CPU cache.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fusion_ablation_utils import new_directory, path_key, project_path, read_csv, read_json, write_csv
from p14_single_refaug_tta_utils import (
    A_RUN,
    DATASETS,
    FLAGS,
    H_WEIGHT,
    P_RUN,
    Q_RUN,
    RESULT_ROOT,
    ROUND_FILES,
    SHOTS,
    SUMMARY_FILES,
    T_RUN,
    check_pixel_parity,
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
from pqa_training_routes_utils import target_inputs
from rma_control_io import write_json, write_progress
from rma_utils import MetricsBuffer, cleanup, digest, run_child, save_tables


def evaluate_single_p14(state, predictor, loader, output: Path, expected, progress=None):
    """Evaluate contiguous categories with bounded RAM and dual historical+common metrics."""
    import numpy as np
    import torch
    from pqa_common_metrics import CommonMetrics

    output = Path(output)
    conditions = predictor.conditions
    common = CommonMetrics(
        state.config.test_data_path, output, conditions, image_size=state.config.image_size,
    )
    buffer = None
    count = 0
    closed = set()
    pixels, images, score_rows = [], [], []
    category_paths = []

    def flush_category():
        def predictions():
            for name in conditions:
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
        predictor.memory_cache.clear()
        cleanup()

    with torch.no_grad():
        for batch_idx, items in enumerate(loader, 1):
            if progress is not None:
                progress(batch_idx, count)
            query_images = items['img']
            classes = list(items['cls_name'])
            paths = list(items['img_path'])
            maps, scores = predictor.predict_batch(query_images, classes, paths)
            if set(maps) != set(conditions) or set(scores) != set(conditions):
                raise ValueError('Unexpected output condition keys from P14SingleRefAugTTAPredictor.')
            if (any(val.shape != items['img_mask'][:, 0].shape or not torch.isfinite(val).all()
                    for val in maps.values())
                    or any(val.shape != (len(classes),) or not torch.isfinite(val).all()
                           for val in scores.values())):
                raise ValueError('Invalid map/score shapes or nonfinite predictions.')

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
                if buffer is None or category != buffer.category:
                    if buffer is not None:
                        flush_category()
                        closed.add(buffer.category)
                    if category in closed:
                        raise ValueError('Evaluation categories must remain contiguous.')
                    buffer = MetricsBuffer(category, conditions=conditions)
                buffer.append(items['img_mask'][idx, 0] > 0.5, label, maps, scores, idx)
                category_paths.append(path)
                score_rows.append(dict(
                    Category=category,
                    **{'Image Path': path},
                    Label=label,
                    **{name: float(scores[name][idx]) for name in conditions},
                ))
                count += 1
            del query_images, maps, scores

    if buffer is None or count != len(expected):
        raise ValueError('Incomplete evaluation query coverage.')
    flush_category()
    historical_rows = save_tables(output, pixels, images)
    write_csv(output / 'image_scores.csv', list(score_rows[0]), score_rows)
    common.finish()
    return historical_rows, score_rows


def worker(args, session: Path, plan: dict):
    """Isolated child process for one (dataset, shot); loads P14 ONLY (no O15)."""
    import torch
    from fusion_ablation_utils import RecordedPromptDataset
    from h_inference import load_model
    from p14_single_refaug_tta_model import (
        CategoryMemoryCache,
        P14SingleRefAugTTAPredictor,
        build_augmented_prompt_memory,
        resolve_query_views,
        resolve_ref_views,
    )
    from pqa_cra_joint_train import state_digest
    from tools import get_transform

    key = f'{args._dataset}/{args._shot}'
    if key not in plan['jobs']:
        raise ValueError(f'Unscheduled p14_single_refaug_tta dataset/shot: {key}')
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

    state = engine = predictor = memory_cache = None
    try:
        verify_plan(plan)
        q_plan = plan['q_plan']
        job = plan['jobs'][key]
        p_folder = Path(job['p_folder'])
        t_folder = Path(job['t_folder'])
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
            if any(key_fn(rows) != key_fn(read_csv(f / name)) for f in (p_folder, t_folder, q_folder, a_folder)):
                raise ValueError('Reference/query ledgers disagree with locked baselines.')
            write_csv(output / name, list(rows[0]), rows)

        ref_views = resolve_ref_views(plan['ref_aug'])
        query_views = resolve_query_views(plan['query_tta'])
        write_json(output / 'experiment_config.json', dict(
            inputs['config'],
            experiment=plan['experiment'],
            single_weight_model='P14_five_scratch_epoch14',
            o15_donor_loaded=False,
            ref_aug=plan['ref_aug'],
            ref_views=list(ref_views),
            query_tta=plan['query_tta'],
            query_views=list(query_views),
            conditions=plan['conditions'],
            output_definition=plan['output_definition'],
            p_weight=q_plan['p_weight'],
            p_baseline_folder=str(p_folder),
            t_baseline_folder=str(t_folder),
            q_baseline_folder=str(q_folder),
            a_baseline_folder=str(a_folder),
        ))

        state = load_model(H_WEIGHT, inputs, output, 0)
        state.memory = None
        cleanup()

        # Load ONLY P14 five_scratch candidate; do NOT load O15 donor.
        engine = _load_candidate(state, 'five_scratch', q_plan['source_plans']['p'])
        engine.set_training(False)
        initial_p = state_digest(engine.candidate_state())

        transform, target_transform = get_transform(image_size=state.config.image_size)
        prompts = RecordedPromptDataset(
            state.config.test_data_path, inputs['references'], inputs['classes'],
            transform, target_transform,
        )
        prompt_loader = torch.utils.data.DataLoader(
            prompts, batch_size=state.config.batch_size, shuffle=False,
        )
        aug_image_mem, aug_patch_mem = build_augmented_prompt_memory(
            state.model,
            prompt_loader,
            state.device,
            state.loader.dataset.obj_list,
            state.loader.dataset.view_list,
            state.config.features_list,
            20,
            ref_views,
        )
        memory_cache = CategoryMemoryCache(aug_image_mem, aug_patch_mem, state.device)
        predictor = P14SingleRefAugTTAPredictor(
            state, engine, memory_cache, ref_views, query_views,
        )

        def progress(batch_idx, count):
            status.update(batch=batch_idx, processed_queries=count)
            write_progress(output / 'evaluation_progress.json', status)

        historical_rows, score_rows = evaluate_single_p14(
            state, predictor, state.loader, output, inputs['manifest'], progress=progress,
        )
        fpr_rows = compute_round_error_rates(
            score_rows, predictor.conditions, args._dataset, args._shot, seed=10,
        )
        write_csv(output / 'fpr_fnr_by_product.csv', list(fpr_rows[0]), fpr_rows)

        t_hist = read_csv(t_folder / 'metrics_combined.csv')
        t_comm = read_csv(t_folder / 'common_metrics.csv')
        p_hist = read_csv(p_folder / 'metrics_combined.csv')
        p_comm = read_csv(p_folder / 'common_metrics.csv')
        comm_rows = read_csv(output / 'common_metrics.csv')

        hist_deltas = compare_round_metrics(
            historical_rows, t_hist, read_csv(a_folder / 'six_metrics.csv'),
            p_hist, read_csv(q_folder / 'metrics_combined.csv'),
            inputs['classes'], predictor.conditions, 'historical',
        )
        common_deltas = compare_round_metrics(
            comm_rows, t_comm, read_csv(a_folder / 'common_metrics.csv'),
            p_comm, read_csv(q_folder / 'common_metrics.csv'),
            inputs['classes'], predictor.conditions, 'common',
        )
        write_csv(output / 'deltas.csv', list(hist_deltas[0]), hist_deltas)
        write_csv(output / 'common_deltas.csv', list(common_deltas[0]), common_deltas)

        parity_checks = (
            check_pixel_parity(
                historical_rows, t_hist, p_hist, inputs['classes'], predictor.conditions,
                plan['ref_aug'], plan['query_tta'], 'historical',
            )
            + check_pixel_parity(
                comm_rows, t_comm, p_comm, inputs['classes'], predictor.conditions,
                plan['ref_aug'], plan['query_tta'], 'common',
            )
        )
        if parity_checks:
            write_csv(output / 'pixel_parity_checks.csv', list(parity_checks[0]), parity_checks)
            if not all(row['Passed'] for row in parity_checks):
                worst = max(abs(float(row['DeltaPP'])) for row in parity_checks)
                raise ValueError(f'Single-weight P14 pixel parity check failed (max delta={worst:.6f} pp).')
        else:
            write_csv(
                output / 'pixel_parity_checks.csv',
                ['Protocol', 'Category', 'Condition', 'ReferenceSource', 'ReferenceCondition', 'Metric', 'DeltaPP', 'Passed'],
                [],
            )

        engine.check_integrity()
        if state_digest(engine.candidate_state()) != initial_p:
            raise ValueError('P14 candidate parameters or BN state changed during inference.')
        verify_plan(plan)

        status.update({flag: True for flag in FLAGS})
        status.update(
            processed_queries=len(inputs['manifest']),
            max_pixel_parity_delta_pp=max((abs(float(r['DeltaPP'])) for r in parity_checks), default=0.0),
            artifact_sha256={name: digest(output / name) for name in ROUND_FILES},
        )
        write_json(output / 'run_status.json', status)
    except BaseException as error:
        status.update(complete=False, error=str(error) or type(error).__name__)
        write_json(output / 'run_status.json', status)
        raise
    finally:
        if memory_cache is not None:
            memory_cache.clear()
        if engine is not None:
            engine.close()
        state = engine = predictor = memory_cache = None
        cleanup()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--ref_aug', default='d4', choices=('none', 'hflip', 'hv180', 'd4'),
                        help='Reference augmentation preset (default: d4).')
    parser.add_argument('--query_tta', default='hflip', choices=('none', 'hflip', 'hv180'),
                        help='Query TTA preset (default: hflip).')
    parser.add_argument('--datasets', nargs='+', default=list(DATASETS), choices=list(DATASETS),
                        help='Target datasets to evaluate (default: all six).')
    parser.add_argument('--shots', type=int, nargs='+', default=list(SHOTS), choices=list(SHOTS),
                        help='Few-shot counts to evaluate (default: 1 2 4).')
    parser.add_argument('--p_run', default=str(P_RUN), help='Completed P14 five_scratch session.')
    parser.add_argument('--t_run', default=str(T_RUN), help='Completed locked Experiment T session.')
    parser.add_argument('--q_run', default=str(Q_RUN), help='Completed locked Q_seed10 session.')
    parser.add_argument('--a_run', default=str(A_RUN), help='Completed locked original_A session.')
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
    args.p_run = project_path(args.p_run, ROOT)
    args.t_run = project_path(args.t_run, ROOT)
    args.q_run = project_path(args.q_run, ROOT)
    args.a_run = project_path(args.a_run, ROOT)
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
            args.p_run, args.t_run, args.q_run, args.a_run,
            ref_aug=args.ref_aug, query_tta=args.query_tta,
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
