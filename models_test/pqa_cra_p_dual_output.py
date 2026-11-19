"""Experiment Q: actual O-fresh15 native image scores plus actual P14 final maps."""
import argparse
import hashlib
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fusion_ablation_utils import new_directory, path_key, project_path, read_csv, read_json, write_csv
from pqa_cra_p_dual_utils import (
    ALIASES, CONDITIONS, FLAGS, H_WEIGHT, OUTPUT_DEFINITION, P_RUN, RESULT_ROOT,
    ROUND_FILES, SUMMARY_FILES, NUMERICAL_TOLERANCES, checked_session, compare_metrics,
    preflight, prediction_close, session_lock, summarize, target_inputs, verified_complete, verify_files,
)
from pqa_training_routes_test import _evaluate, _load_candidate, _load_reference_donor
from rma_control_io import write_json, write_progress
from rma_utils import cleanup, digest, run_child


def route(old_maps, old_scores, p_map, p_score):
    """Reuse complete final donor tensors without recomputing maps or scores."""
    maps = dict(K_dual=old_maps['K_dual'], O_full=old_maps['O_full'],
        O_fresh_dual=old_maps['K_dual'], route_full=p_map, route_dual=old_maps['K_dual'], Q=p_map)
    scores = dict(K_dual=old_scores['K_dual'], O_full=old_scores['O_full'],
        O_fresh_dual=old_scores['O_full'], route_full=p_score, route_dual=p_score, Q=old_scores['O_full'])
    return maps, scores


class PredictionRouter:
    """Call both frozen providers on one encoded batch and audit native outputs."""
    def __init__(self, engine, donor, history, expected):
        if len(history) != len(expected):
            raise ValueError('P historical image-score coverage differs from fixed queries.')
        self.engine, self.donor = engine, donor
        self.history, self.expected = history, expected
        self.count, self.p_checks, self.routing_checks = 0, [], []

    def __call__(self, features, patches, pf, pp, paths):
        import torch
        old_maps, old_scores = self.donor.predict(features, patches, pf, pp, paths)
        p_map, p_score = self.engine.predict(features, patches, pf, pp, paths)
        maps, scores = route(old_maps, old_scores, p_map, p_score)
        if (not torch.equal(maps['Q'], maps['route_full'])
                or not torch.equal(scores['Q'], scores['O_full'])):
            raise ValueError('Q differs from its actual final P-map/O-score donors.')
        for index, path in enumerate(paths):
            position = self.count + index
            if position >= len(self.expected):
                raise ValueError('Extra P historical-score query.')
            old, query = self.history[position], self.expected[position]
            if (path_key(path) != path_key(old['Image Path'])
                    or path_key(path) != path_key(query['Image Path'])
                    or old['Category'] != query['Category']
                    or int(old['Label']) != int(query['Sample Type'] == 'Anomaly')):
                raise ValueError('P historical image identity, order or label differs.')
            for condition in ('route_full', 'route_dual'):
                value, reference = float(p_score[index]), float(old[condition])
                passed = prediction_close(value, reference)
                self.p_checks.append(dict(Category=query['Category'], **{'Image Path': path},
                    Condition=condition, Delta=value-reference, Passed=passed,
                    AbsoluteTolerance=NUMERICAL_TOLERANCES['prediction_atol'],
                    RelativeTolerance=NUMERICAL_TOLERANCES['prediction_rtol']))
                if not passed:
                    raise ValueError('P14 native image score differs from its completed inference.')
            p_final, q_final = maps['route_full'][index], maps['Q'][index]
            map_hash = lambda value: hashlib.sha256(value.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
            self.routing_checks.append(dict(Category=query['Category'], **{'Image Path': path},
                PFinalMapSHA256=map_hash(p_final), QFinalMapSHA256=map_hash(q_final),
                MapShape='x'.join(str(value) for value in p_final.shape), MapDtype=str(p_final.dtype),
                SamePMap=bool(torch.equal(p_final, q_final)),
                OFinalScore=float(scores['O_full'][index]), QFinalScore=float(scores['Q'][index]),
                SameOScore=bool(torch.equal(scores['Q'][index], scores['O_full'][index]))))
        self.count += len(paths)
        return maps, scores

    def write_checks(self, output):
        for name, rows in (('p_score_checks.csv', self.p_checks), ('routing_checks.csv', self.routing_checks)):
            if rows:
                write_csv(Path(output) / name, list(rows[0]), rows)


def worker(args, session, plan):
    """One child owns a single dataset/shot and a single shared CLIP encoder."""
    from h_inference import load_model
    from pqa_cra_joint_train import state_digest

    key = f'{args._dataset}/{args._shot}'
    if key not in plan['jobs']:
        raise ValueError('Unscheduled Q dataset/shot.')
    output = project_path(args._output, ROOT)
    if output.parent != session / args._dataset:
        raise ValueError('Q worker output escaped its dataset directory.')
    output.mkdir(parents=True, exist_ok=False)
    status = dict(complete=False, experiment='Q', dataset=args._dataset, shot=args._shot, processed_queries=0)
    write_json(output / 'run_status.json', status)
    state = engine = donor = router = None
    try:
        verify_files(plan)
        job = plan['jobs'][key]
        folders = {name: Path(job[name + '_folder']) for name in ('p', 'o', 'dual')}
        inputs, _, _, _, original_A = target_inputs(plan['reference_run'], plan['dual_run'], args._dataset, args._shot)
        for name in ('references.csv', 'sample_manifest.csv'):
            rows = read_csv(inputs['history'] / name)
            if any(read_csv(folder / name) != rows for folder in folders.values()):
                raise ValueError('Q source reference/query identities changed.')
            write_csv(output / name, list(rows[0]), rows)
        write_json(output / 'experiment_config.json', dict(inputs['config'], experiment='Q_O15_image_P14_pixel',
            conditions=CONDITIONS, output_definition=OUTPUT_DEFINITION,
            numerical_tolerances=NUMERICAL_TOLERANCES,
            p_weight=plan['p_weight'], donor_weight=plan['donor_weight'],
            source_folders={name: str(folder) for name, folder in folders.items()},
            historical_full_pixel_arrays_compared=False))
        state = load_model(H_WEIGHT, inputs, output, 0)
        # P must own its fresh candidate before O installs hooks on the H provider.
        engine = _load_candidate(state, 'five_scratch', plan['source_plans']['p'])
        donor = _load_reference_donor(state, plan['donor_weight'])
        engine.set_training(False)
        donor.set_training(False)
        initial_p, initial_o = state_digest(engine.candidate_state()), state_digest(donor.candidate_state())
        router = PredictionRouter(engine, donor, read_csv(folders['p'] / 'image_scores.csv'), inputs['manifest'])

        def progress(batch, count):
            status.update(batch=batch, processed_queries=count)
            write_progress(output / 'evaluation_progress.json', status)

        native = _evaluate(state, state.loader, output, inputs['manifest'], router, CONDITIONS,
            aliases=ALIASES, progress=progress, common_evaluation=True,
            history_scores=read_csv(folders['dual'] / 'image_scores.csv'))
        router.write_checks(output)
        if router.count != len(inputs['manifest']):
            raise ValueError('Q router did not cover all fixed queries.')
        checks = []
        for protocol, rows, name, offline_name, delta_name in (
            ('historical', native, 'metrics_combined.csv', 'offline_metrics.csv', 'deltas.csv'),
            ('common', read_csv(output / 'common_metrics.csv'), 'common_metrics.csv', 'offline_common_metrics.csv', 'common_deltas.csv')):
            current_checks, offline, deltas = compare_metrics(rows,
                read_csv(folders['p'] / name), read_csv(folders['o'] / name), read_csv(folders['dual'] / name),
                inputs['classes'], protocol, original_A=original_A if protocol == 'historical' else None)
            checks.extend(current_checks)
            write_csv(output / offline_name, list(offline[0]), offline)
            write_csv(output / delta_name, list(deltas[0]), deltas)
        write_csv(output / 'metric_checks.csv', list(checks[0]), checks)
        if not all(row['Passed'] for row in checks):
            raise ValueError('Q historical donors or offline six metrics failed parity.')
        engine.check_integrity()
        donor.check_integrity()
        if (state_digest(engine.candidate_state()) != initial_p
                or state_digest(donor.candidate_state()) != initial_o):
            raise ValueError('P/O candidate parameters or BN state changed during Q inference.')
        verify_files(plan)
        status.update({name: True for name in FLAGS})
        status.update(processed_queries=router.count,
                      artifact_sha256={name: digest(output / name) for name in ROUND_FILES})
        write_json(output / 'run_status.json', status)
    except BaseException as error:
        if router is not None:
            router.write_checks(output)
        status.update(complete=False, error=str(error) or type(error).__name__)
        write_json(output / 'run_status.json', status)
        raise
    finally:
        for value in (donor, engine):
            if value is not None:
                value.close()
        state = engine = donor = router = None
        cleanup()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--p_run', default=str(P_RUN), help='Completed P14 five_scratch target session.')
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--status', help='Read saved progress without importing models or checking process liveness.')
    modes.add_argument('--resume_from', help='Verify saved contracts and completed jobs, then continue.')
    for name in ('session', 'output', 'dataset', 'shot'):
        parser.add_argument('--_' + name, type=int if name == 'shot' else str, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    hidden = [getattr(args, '_' + name) is not None for name in ('session', 'output', 'dataset', 'shot')]
    if any(hidden) and (not all(hidden) or args.status or args.resume_from):
        parser.error('Incomplete internal Q worker arguments.')
    tokens = sys.argv[1:] if argv is None else argv
    if args.resume_from and any(token.startswith('--') and token.split('=', 1)[0] != '--resume_from' for token in tokens):
        parser.error('Resume restores the saved contract; supply --resume_from alone.')
    args.p_run = project_path(args.p_run, ROOT)
    return args


def main(argv=None):
    args = parse_args(argv)
    root = RESULT_ROOT.resolve()
    if args.status:
        session = project_path(args.status, ROOT)
        session.relative_to(root)
        status = read_json(session / 'run_status.json')
        print('只显示最后保存进度，不启动模型，也不判断进程是否仍在运行。', flush=True)
        print('当前数据集/shot：', status.get('current'), '；已完成：', len(status.get('completed_jobs', [])), '/18')
        print('完成状态：', status.get('complete'), '；结果目录：', session, flush=True)
        current = status.get('current_output')
        if current:
            folder = Path(current).resolve()
            folder.relative_to(session)
            if (folder / 'evaluation_progress.json').is_file():
                progress = read_json(folder / 'evaluation_progress.json')
                print('最近保存batch：', progress.get('batch'), '；已处理查询：', progress.get('processed_queries'), flush=True)
        return
    if args._session:
        session = project_path(args._session, ROOT)
        session.relative_to(root)
        worker(args, session, read_json(session / 'campaign_config.json'))
        return
    if args.resume_from:
        session = project_path(args.resume_from, ROOT)
        session.relative_to(root)
        plan, status = read_json(session / 'campaign_config.json'), read_json(session / 'run_status.json')
        verify_files(plan)
        if set(status.get('job_results', {})) - set(plan['jobs']):
            raise ValueError('Q resume contains an unscheduled job.')
    else:
        plan = preflight(args.p_run)
        session = new_directory(root, 'Q_seed10')
        write_json(session / 'campaign_config.json', plan)
        status = dict(complete=False, current=None, completed_jobs=[], job_results={})
        write_json(session / 'run_status.json', status)
    with session_lock(session):
        try:
            if status.get('complete') is True:
                checked_session(session, plan, status)
                print('Q已完成并通过核对：', session, flush=True)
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
                status['job_results'][key], status['current_output'] = str(output), str(output)
                status.pop('error', None)
                if key in status['completed_jobs']:
                    status['completed_jobs'].remove(key)
                write_json(session / 'run_status.json', status)
                print(f'实验Q：{dataset}，{shot}-shot', flush=True)
                try:
                    run_child([sys.executable, '-u', str(Path(__file__).resolve()), '--_session', str(session),
                               '--_output', str(output), '--_dataset', dataset, '--_shot', shot])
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
            print('实验Q六数据集完成：', session, flush=True)
        except BaseException as error:
            status.update(complete=False, error=str(error) or type(error).__name__)
            write_json(session / 'run_status.json', status)
            print('Q测试停止，后续条件不启动。当前：', status.get('current'), '；结果目录：', session, flush=True)
            raise


if __name__ == '__main__':
    main()
