r"""O初始化补充的双输出验证：新建CRA组第15轮图像分数与H第14轮定位图。

项目根目录运行：python .\models_test\pqa_cra_fresh_dual_output.py
默认六数据集依次运行1/2/4-shot、seed=10；每个条件使用独立子进程。
同次预测保存历史与共同评价，核对逐图分数及离线组合六指标。
--status读取最后进度，--resume_from恢复未完成的dataset/shot。
"""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fusion_ablation_utils import new_directory, path_key, project_path, read_csv, read_json, write_csv
from pqa_cra_fresh_dual_utils import (
    CONDITIONS, ROUND_FILES, SOURCE_RUN, SUMMARY_FILES, FreshDualBuffer, checked_session, compare_metrics,
    preflight, summarize, verified_complete, verify_files,
)
from pqa_cra_joint_utils import FORMAT, H_WEIGHT, SETTINGS, session_lock, target_inputs
from rma_control_io import write_json, write_progress
from rma_utils import cleanup, digest, run_child

RESULT_ROOT = ROOT / 'results' / Path(__file__).stem


def route(maps, scores):
    """Return final maps [B,H,W] and native image scores [B] for three outputs."""
    import torch
    routed_maps = dict(K_dual=maps['K_dual'], O_full=maps['O_full'], O_fresh_dual=maps['K_dual'])
    routed_scores = dict(K_dual=scores['K_dual'], O_full=scores['O_full'], O_fresh_dual=scores['O_full'])
    if not torch.equal(routed_maps['O_fresh_dual'], maps['K_dual']):
        raise ValueError('Dual localization differs from the actual H donor map.')
    if not torch.equal(routed_scores['O_fresh_dual'], scores['O_full']):
        raise ValueError('Dual image score differs from the actual O_full donor score.')
    return routed_maps, routed_scores


def evaluate(state, engine, expected, history_scores, output, progress):
    """Encode each query batch once, then evaluate the actual routed outputs."""
    import numpy as np
    import torch
    from pqa_common_metrics import CommonMetrics
    from rma_utils import save_tables
    from test import prompt_association

    common = CommonMetrics(state.config.test_data_path, output, CONDITIONS, image_size=518)
    pixels, images, score_rows, score_checks = [], [], [], []
    buffer, count, closed = None, 0, set()
    category_paths = []

    def flush_category():
        def predictions():
            for condition in CONDITIONS:
                maps = None if condition == 'O_fresh_dual' else np.stack(
                    [value.numpy() for value in buffer.maps[condition]])
                donor = 'O_full' if condition == 'O_fresh_dual' else condition
                yield condition, maps, np.asarray([float(value) for value in buffer.scores[donor]])
        common.add_category(buffer.category, category_paths, buffer.labels, predictions(),
                            expected_masks=[value.numpy() for value in buffer.masks],
                            pixel_aliases={'O_fresh_dual': 'K_dual'})
        local, global_ = buffer.finish(state.device)
        pixels.extend(local)
        images.extend(global_)
        category_paths.clear()
        save_tables(output, pixels, images)
        cleanup()

    engine.set_training(False)
    with torch.no_grad():
        for batch, items in enumerate(state.loader, 1):
            progress(batch, count)
            features, patches = state.model.encode_image(items['img'].to(state.device),
                state.config.features_list, DPAM_layer=20)
            reference_features, reference_patches = prompt_association(*state.memory, items['cls_name'])
            reference_features = reference_features.to(state.device)
            reference_patches = [value.to(state.device) for value in reference_patches]
            maps, scores = engine.predict(features, patches, reference_features,
                                           reference_patches, items['img_path'])
            maps, scores = route(maps, scores)
            if (any(value.shape != items['img_mask'][:, 0].shape or not torch.isfinite(value).all()
                    for value in maps.values())
                or any(value.shape != (len(items['cls_name']),) or not torch.isfinite(value).all()
                       for value in scores.values())):
                raise ValueError('Invalid final dual localization/image-score shapes or values.')
            for index, category in enumerate(items['cls_name']):
                if count >= len(expected):
                    raise ValueError('Extra query in fresh dual verification.')
                query, saved = expected[count], history_scores[count]
                path, label = items['img_path'][index], int(items['anomaly'][index])
                if (category != query['Category'] or path_key(path) != path_key(query['Image Path'])
                    or label != int(query['Sample Type'] == 'Anomaly')
                    or category != saved['Category'] or path_key(path) != path_key(saved['Image Path'])
                    or label != int(saved['Label'])):
                    raise ValueError('Fresh O/H query identity, order or label changed.')
                for condition in ('K_dual', 'O_full'):
                    difference = float(scores[condition][index]) - float(saved[condition])
                    score_checks.append(dict(Category=category, **{'Image Path': path},
                        Condition=condition, Delta=difference, Passed=abs(difference) <= 1e-6))
                    if abs(difference) > 1e-6:
                        raise ValueError('Actual donor image score differs from completed O inference.')
                if buffer is None or category != buffer.category:
                    if buffer is not None:
                        flush_category()
                        closed.add(buffer.category)
                    if category in closed:
                        raise ValueError('Test categories must remain contiguous.')
                    buffer = FreshDualBuffer(category)
                buffer.append(items['img_mask'][index, 0] > .5, label, maps, scores, index)
                category_paths.append(path)
                score_rows.append(dict(Category=category, **{'Image Path': path}, Label=label,
                    **{condition: float(scores[condition][index]) for condition in CONDITIONS}))
                count += 1
            del features, patches, reference_features, reference_patches, maps, scores
    if buffer is None or count != len(expected):
        raise ValueError('Incomplete fresh dual query coverage.')
    flush_category()
    native = save_tables(output, pixels, images)
    common_rows = common.finish()
    write_csv(output / 'image_scores.csv', list(score_rows[0]), score_rows)
    write_csv(output / 'score_checks.csv', list(score_checks[0]), score_checks)
    return native, common_rows, count


def load_candidate(state, plan):
    """Load the source-selected fresh O15 candidate into its independent copy."""
    import torch
    from pqa_cra_joint_model import HeadCRAPaths
    from pqa_cra_joint_train import state_digest

    engine = HeadCRAPaths(state, 'fresh_joint')
    try:
        initial = engine.candidate_state()
        head_sha = state_digest({name: value for name, value in initial['pq'].items()
            if name.startswith(('local_adapter.', 'global_adapter.'))})
        weight = plan['weight']
        if (state_digest(initial) != weight['initial_state_sha256']
            or head_sha != weight['initial_head_state_sha256']
            or state_digest(initial['cra']) != weight['initial_cra_state_sha256']):
            raise ValueError('Candidate initialization differs from recorded fresh O training.')
        del initial
        payload = torch.load(weight['path'], map_location='cpu', weights_only=True)
        expected = dict(format=FORMAT, arm='fresh_joint', epoch=15, settings=SETTINGS,
            campaign_sha256=weight['campaign_sha256'],
            h_checkpoint_sha256=plan['h_checkpoint_sha256'],
            cra_checkpoint_sha256=plan['cra_checkpoint_sha256'],
            initial_state_sha256=weight['initial_state_sha256'],
            initial_head_state_sha256=weight['initial_head_state_sha256'],
            initial_cra_state_sha256=weight['initial_cra_state_sha256'],
            head_initialization='H14', cra_initialization='fresh_zero_gated_seed10')
        if any(payload.get(name) != value for name, value in expected.items()):
            raise ValueError('Selected candidate has a different route, epoch or initialization.')
        engine.load_candidate(payload['candidate'])
        engine.set_training(False)
        return engine
    except BaseException:
        engine.close()
        raise


def worker(args, session, plan):
    from h_inference import load_model
    from pqa_cra_joint_train import state_digest

    key = f'{args._dataset}/{args._shot}'
    if key not in plan['jobs']:
        raise ValueError('Unscheduled fresh dual dataset/shot.')
    output = project_path(args._output, ROOT)
    if output.parent != session / args._dataset:
        raise ValueError('Fresh dual output escaped its dataset session.')
    output.mkdir(parents=True, exist_ok=False)
    status = dict(complete=False, dataset=args._dataset, shot=args._shot, processed_queries=0)
    write_json(output / 'run_status.json', status)
    state = engine = None
    try:
        verify_files(plan)
        inputs, _, _, _, _ = target_inputs(plan['reference_run'], plan['dual_run'], args._dataset, args._shot)
        source = Path(plan['source_jobs'][key])
        recorded_scores = read_csv(source / 'image_scores.csv')
        if len(recorded_scores) != len(inputs['manifest']):
            raise ValueError('Recorded fresh O score coverage differs from fixed queries.')
        for name in ('references.csv', 'sample_manifest.csv'):
            rows = read_csv(source / name)
            if rows != read_csv(inputs['history'] / name):
                raise ValueError('Recorded fresh O identities differ from H inputs.')
            write_csv(output / name, list(rows[0]), rows)
        write_json(output / 'experiment_config.json', dict(inputs['config'], experiment='O_fresh_dual_output',
            source_o_round=str(source), weight=plan['weight'], output_rule=plan['output_rule'],
            conditions=CONDITIONS, historical_full_pixel_arrays_compared=False))
        state = load_model(H_WEIGHT, inputs, output, 0)
        engine = load_candidate(state, plan)
        candidate_sha = state_digest(engine.candidate_state())

        def progress(batch, count):
            status.update(batch=batch, processed_queries=count)
            write_progress(output / 'evaluation_progress.json', status)

        native, common, count = evaluate(state, engine, inputs['manifest'], recorded_scores, output, progress)
        checks = []
        for protocol, rows, source_name, offline_name, delta_name in (
            ('historical', native, 'metrics_combined.csv', 'offline_metrics.csv', 'deltas.csv'),
            ('common', common, 'common_metrics.csv', 'offline_common_metrics.csv', 'common_deltas.csv')):
            check, offline, differences = compare_metrics(rows, read_csv(source / source_name),
                                                          inputs['classes'], protocol)
            checks.extend(check)
            write_csv(output / offline_name, list(offline[0]), offline)
            write_csv(output / delta_name, list(differences[0]), differences)
        write_csv(output / 'metric_checks.csv', list(checks[0]), checks)
        if not all(row['Passed'] for row in checks):
            raise ValueError('Actual dual output differs from recorded donors or offline six metrics.')
        engine.check_integrity()
        if state_digest(engine.candidate_state()) != candidate_sha:
            raise ValueError('Candidate PQA/CRA parameters or running buffers changed during inference.')
        verify_files(plan)
        status.update(complete=True, processed_queries=count, same_H_map_passed=True,
            same_O_score_passed=True, historical_scores_passed=True,
            offline_six_metric_parity_passed=True, dual_evaluation_passed=True,
            frozen_integrity_passed=True, candidate_state_unchanged_passed=True,
            artifact_sha256={name: digest(output / name) for name in ROUND_FILES})
        write_json(output / 'run_status.json', status)
    except BaseException as error:
        status.update(complete=False, error=str(error) or type(error).__name__)
        write_json(output / 'run_status.json', status)
        raise
    finally:
        if engine is not None:
            engine.close()
        state = engine = None
        cleanup()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--o_run', default=str(SOURCE_RUN), help='Completed fresh O test session for the fixed epoch15.')
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--status', help='Display saved dataset/shot without starting a model.')
    modes.add_argument('--resume_from', help='Verify completed rounds and resume remaining conditions.')
    for name in ('session', 'output', 'dataset', 'shot'):
        parser.add_argument('--_' + name, type=int if name == 'shot' else str, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    hidden = [getattr(args, '_' + name) is not None for name in ('session', 'output', 'dataset', 'shot')]
    if any(hidden) and (not all(hidden) or args.status or args.resume_from):
        parser.error('Incomplete internal worker arguments.')
    tokens = sys.argv[1:] if argv is None else argv
    if args.resume_from and any(token.startswith('--') and token.split('=', 1)[0] != '--resume_from' for token in tokens):
        parser.error('Resume restores all recorded options; supply --resume_from alone.')
    args.o_run = project_path(args.o_run, ROOT)
    return args


def main(argv=None):
    args = parse_args(argv)
    if args.status:
        session = project_path(args.status, ROOT)
        session.relative_to(RESULT_ROOT.resolve())
        status = read_json(session / 'run_status.json')
        print('只显示最后保存进度，不启动模型，也不判断进程是否仍在运行。', flush=True)
        print('当前数据集/shot：', status.get('current'), '；已完成：', len(status.get('completed_jobs', [])), '/18')
        print('结果目录：', session)
        return
    if args._session:
        session = project_path(args._session, ROOT)
        session.relative_to(RESULT_ROOT.resolve())
        worker(args, session, read_json(session / 'campaign_config.json'))
        return
    if args.resume_from:
        session = project_path(args.resume_from, ROOT)
        session.relative_to(RESULT_ROOT.resolve())
        plan, status = read_json(session / 'campaign_config.json'), read_json(session / 'run_status.json')
        verify_files(plan)
        if set(status['job_results']) - set(plan['jobs']):
            raise ValueError('Resume contains an unscheduled fresh dual job.')
    else:
        plan = preflight(args.o_run)
        session = new_directory(RESULT_ROOT, 'O_fresh_dual_seed10')
        write_json(session / 'campaign_config.json', plan)
        status = dict(complete=False, current=None, completed_jobs=[], job_results={})
        write_json(session / 'run_status.json', status)
    with session_lock(session):
        try:
            if status.get('complete') is True:
                checked_session(session, plan, status)
                print('O新建CRA双输出已完成并通过核对：', session, flush=True)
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
                output = parent / f'{shot}shot_seed10'
                number = 2
                while output.exists():
                    output = parent / f'{shot}shot_seed10_run{number:02d}'
                    number += 1
                status['job_results'][key] = str(output)
                status['current_output'] = str(output)
                status.pop('error', None)
                if key in status['completed_jobs']:
                    status['completed_jobs'].remove(key)
                write_json(session / 'run_status.json', status)
                print(f'O新建CRA双输出：{dataset}，{shot}-shot', flush=True)
                try:
                    run_child([sys.executable, '-u', str(Path(__file__).resolve()),
                        '--_session', str(session), '--_output', str(output),
                        '--_dataset', dataset, '--_shot', shot])
                finally:
                    cleanup()
                verified_complete(output, spec['queries'])
                status['completed_jobs'].append(key)
                write_json(session / 'run_status.json', status)
            summarize(session, status)
            verify_files(plan)
            status.update(complete=True, current=None,
                          summary_sha256={name: digest(session / name) for name in SUMMARY_FILES})
            status.pop('error', None)
            write_json(session / 'run_status.json', status)
            checked_session(session, plan, status)
            print('O新建CRA双输出全部完成：', session, flush=True)
        except BaseException as error:
            status.update(complete=False, error=str(error) or type(error).__name__)
            write_json(session / 'run_status.json', status)
            print('测试停止，后续不启动。当前数据集/shot：', status.get('current'), flush=True)
            print('结果目录：', session, flush=True)
            raise


if __name__ == '__main__':
    main()
