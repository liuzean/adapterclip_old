"""Bounded source evaluation and independent target workers for two new routes.

Source validation evaluates the candidate alone. Target evaluation shares one
CLIP encoding between frozen reference outputs and the newly trained model.
"""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import argparse

from fusion_ablation_utils import new_directory, path_key, project_path, read_csv, read_json, write_csv
from pqa_training_routes_utils import (
    CONDITIONS, ENTRY_POINTS, EXPERIMENTS, FORMAT, H_WEIGHT, ROUTES, ROUND_FILES,
    SETTINGS, TEST_SUMMARIES, checked_testing, compare_testing, result_root,
    session_lock, summarize_testing, target_inputs, test_plan, verified_complete_round, verify_plan,
    NUMERICAL_TOLERANCES, prediction_close,
)
from rma_control_io import write_json, write_progress
from rma_utils import MetricsBuffer, cleanup, digest, run_child, save_tables


class AliasMetricsBuffer(MetricsBuffer):
    """Store each unique output once and validate routed tensors on append."""

    def __init__(self, category, conditions, aliases=None):
        self.output_conditions = tuple(conditions)
        self.aliases = dict(aliases or {})
        unique = tuple(name for name in self.output_conditions if name not in self.aliases)
        super().__init__(category, conditions=unique)

    def append(self, mask, label, maps, scores, index):
        import torch
        for name, (pixel_source, image_source) in self.aliases.items():
            if (not torch.equal(maps[name][index], maps[pixel_source][index])
                    or not torch.equal(scores[name][index], scores[image_source][index])):
                raise ValueError('Routed output differs from its actual map/score donors: ' + name)
        super().append(mask, label, maps, scores, index)

    def finish(self, device):
        pixels, images = super().finish(device)
        for name, (pixel_source, image_source) in self.aliases.items():
            pixels.append(dict(next(row for row in pixels if row['Condition'] == pixel_source), Condition=name))
            images.append(dict(next(row for row in images if row['Condition'] == image_source), Condition=name))
        return pixels, images


def _evaluate(state, loader, output, expected, predict, conditions, *, aliases=None,
              progress=None, common_evaluation=False, history_scores=None):
    """Evaluate complete contiguous categories with a bounded map buffer.

    ``predict`` receives encoded query/reference features and image paths, and
    returns final CPU maps [B,H,W] and native image scores [B] by condition.
    """
    import torch
    from test import prompt_association

    output = Path(output)
    conditions = tuple(conditions)
    aliases = dict(aliases or {})
    common = None
    if common_evaluation:
        from pqa_common_metrics import CommonMetrics
        common = CommonMetrics(state.config.test_data_path, output, conditions,
                               image_size=state.config.image_size)
    buffer = None
    count = 0
    closed = set()
    pixels, images, score_rows, score_checks = [], [], [], []
    category_paths = []

    def flush_category():
        if common is not None:
            import numpy as np

            def predictions():
                for name in conditions:
                    image_source = aliases[name][1] if name in aliases else name
                    maps = None if name in aliases else np.stack([value.numpy() for value in buffer.maps[name]])
                    yield name, maps, np.asarray([float(value) for value in buffer.scores[image_source]])

            common.add_category(buffer.category, category_paths, buffer.labels, predictions(),
                expected_masks=[value.numpy() for value in buffer.masks],
                pixel_aliases={name: sources[0] for name, sources in aliases.items()})
        local_rows, global_rows = buffer.finish(state.device)
        pixels.extend(local_rows)
        images.extend(global_rows)
        category_paths.clear()
        save_tables(output, pixels, images)
        cleanup()

    with torch.no_grad():
        for batch, items in enumerate(loader, 1):
            if progress is not None:
                progress(batch, count)
            features, patches = state.model.encode_image(items['img'].to(state.device),
                state.config.features_list, DPAM_layer=20)
            reference_features, reference_patches = prompt_association(*state.memory, items['cls_name'])
            reference_features = reference_features.to(state.device)
            reference_patches = [value.to(state.device) for value in reference_patches]
            maps, scores = predict(features, patches, reference_features, reference_patches, items['img_path'])
            if set(maps) != set(conditions) or set(scores) != set(conditions):
                raise ValueError('Unexpected evaluation output conditions.')
            if (any(value.shape != items['img_mask'][:, 0].shape or not torch.isfinite(value).all()
                    for value in maps.values())
                    or any(value.shape != (len(items['cls_name']),) or not torch.isfinite(value).all()
                           for value in scores.values())):
                raise ValueError('Invalid final map/image-score shapes or values.')
            for index, category in enumerate(items['cls_name']):
                if count >= len(expected):
                    raise ValueError('Extra evaluation query.')
                query = expected[count]
                path = items['img_path'][index]
                label = int(items['anomaly'][index])
                if (category != query['Category'] or path_key(path) != path_key(query['Image Path'])
                        or label != int(query['Sample Type'] == 'Anomaly')):
                    raise ValueError('Evaluation query identity, order or label changed.')
                if history_scores is not None:
                    old = history_scores[count]
                    if (category != old['Category'] or path_key(path) != path_key(old['Image Path'])
                            or label != int(old['Label'])):
                        raise ValueError('Historical score identity, order or label differs.')
                    for name in ('K_dual', 'O_full', 'O_fresh_dual'):
                        value,reference=float(scores[name][index]),float(old[name])
                        delta = value-reference
                        passed=prediction_close(value,reference)
                        score_checks.append(dict(Category=category, **{'Image Path': path},
                            Condition=name, Delta=delta, Passed=passed,
                            AbsoluteTolerance=NUMERICAL_TOLERANCES['prediction_atol'],
                            RelativeTolerance=NUMERICAL_TOLERANCES['prediction_rtol']))
                        if not passed:
                            write_csv(output / 'score_checks.csv',list(score_checks[0]),score_checks)
                            raise ValueError('Frozen reference image score changed: ' + name)
                if buffer is None or category != buffer.category:
                    if buffer is not None:
                        flush_category()
                        closed.add(buffer.category)
                    if category in closed:
                        raise ValueError('Evaluation categories must remain contiguous.')
                    buffer = AliasMetricsBuffer(category, conditions, aliases)
                buffer.append(items['img_mask'][index, 0] > .5, label, maps, scores, index)
                category_paths.append(path)
                score_rows.append(dict(Category=category, **{'Image Path': path}, Label=label,
                    **{name: float(scores[name][index]) for name in conditions}))
                count += 1
            del features, patches, reference_features, reference_patches, maps, scores
    if buffer is None or count != len(expected):
        raise ValueError('Incomplete evaluation query coverage.')
    flush_category()
    rows = save_tables(output, pixels, images)
    write_csv(output / 'image_scores.csv', list(score_rows[0]), score_rows)
    if score_checks:
        write_csv(output / 'score_checks.csv', list(score_checks[0]), score_checks)
    if common is not None:
        common.finish()
    return rows


def evaluate_candidate(state, engine, loader, output, expected, progress=None,
                       common_evaluation=False, epoch0=False):
    """Return candidate-only six-metric rows for held-out source selection."""
    engine.set_training(False)
    initialization_checked = False

    def predict(features, patches, reference_features, reference_patches, paths):
        nonlocal initialization_checked
        pixel_map, image_score = engine.predict(features, patches, reference_features, reference_patches, paths)
        if epoch0 and not initialization_checked:
            if not engine.check_epoch0_outputs(features, patches, reference_features, reference_patches,
                    paths, actual_map=pixel_map, actual_score=image_score):
                raise ValueError('Candidate epoch0 output identity check did not pass.')
            initialization_checked = True
        return {'candidate': pixel_map}, {'candidate': image_score}

    rows = _evaluate(state, loader, output, expected, predict, ('candidate',),
                     progress=progress, common_evaluation=common_evaluation)
    engine.check_integrity()
    if epoch0 and not initialization_checked:
        raise ValueError('Candidate epoch0 evaluation did not inspect any prediction.')
    return rows


def evaluate_routes(state, engine, donor, loader, output, expected, history_scores,
                    progress=None):
    """Evaluate fixed references and both views of the candidate in one pass."""
    from pqa_training_routes_utils import CONDITIONS
    engine.set_training(False)
    donor.set_training(False)

    def predict(features, patches, reference_features, reference_patches, paths):
        old_maps, old_scores = donor.predict(features, patches, reference_features, reference_patches, paths)
        pixel_map, image_score = engine.predict(features, patches, reference_features, reference_patches, paths)
        maps = dict(K_dual=old_maps['K_dual'], O_full=old_maps['O_full'],
                    O_fresh_dual=old_maps['K_dual'], route_full=pixel_map, route_dual=old_maps['K_dual'])
        scores = dict(K_dual=old_scores['K_dual'], O_full=old_scores['O_full'],
                      O_fresh_dual=old_scores['O_full'], route_full=image_score, route_dual=image_score)
        return maps, scores

    rows = _evaluate(state, loader, output, expected, predict, CONDITIONS,
        aliases={'O_fresh_dual': ('K_dual', 'O_full'), 'route_dual': ('K_dual', 'route_full')},
        progress=progress, common_evaluation=True, history_scores=history_scores)
    engine.check_integrity()
    donor.check_integrity()
    return rows


def _load_reference_donor(state, weight):
    """Restore the completed fresh-O reference on the one shared frozen CLIP."""
    import torch
    from pqa_cra_joint_model import HeadCRAPaths
    from pqa_cra_joint_train import state_digest
    from pqa_cra_joint_utils import FORMAT as O_FORMAT, SETTINGS as O_SETTINGS

    engine = HeadCRAPaths(state, 'fresh_joint')
    try:
        initial = engine.candidate_state()
        head_sha = state_digest({name: value for name, value in initial['pq'].items()
                                if name.startswith(('local_adapter.', 'global_adapter.'))})
        if (state_digest(initial) != weight['initial_state_sha256']
                or head_sha != weight['initial_head_state_sha256']
                or state_digest(initial['cra']) != weight['initial_cra_state_sha256']):
            raise ValueError('Frozen O reference initialization changed.')
        del initial
        if digest(weight['path']) != weight['sha256']:
            raise ValueError('Frozen O reference checkpoint changed.')
        payload = torch.load(weight['path'], map_location='cpu', weights_only=True)
        expected = dict(format=O_FORMAT, arm='fresh_joint', epoch=weight['epoch'], settings=O_SETTINGS,
            campaign_sha256=weight['campaign_sha256'], initial_state_sha256=weight['initial_state_sha256'],
            initial_head_state_sha256=weight['initial_head_state_sha256'],
            initial_cra_state_sha256=weight['initial_cra_state_sha256'],
            head_initialization='H14', cra_initialization='fresh_zero_gated_seed10')
        if any(payload.get(name) != value for name, value in expected.items()):
            raise ValueError('Wrong frozen O reference checkpoint or initialization.')
        engine.load_candidate(payload['candidate'])
        engine.set_training(False)
        return engine
    except BaseException:
        engine.close()
        raise


def _load_candidate(state, route, plan):
    """Build the declared route and load its exact source-selected checkpoint."""
    import torch
    from pqa_training_routes_model import TrainingRouteEngine
    from pqa_cra_joint_train import state_digest

    engine = TrainingRouteEngine(state, route, model_spec=plan['rma_spec'])
    try:
        initial_sha = state_digest(engine.candidate_state())
        weight = plan['weight']
        if initial_sha != weight['initial_state_sha256']:
            raise ValueError('Target candidate initialization differs from its training record.')
        if digest(weight['path']) != weight['sha256']:
            raise ValueError('Selected training-route checkpoint changed.')
        payload = torch.load(weight['path'], map_location='cpu', weights_only=True)
        expected = dict(format=FORMAT, route=route, epoch=weight['epoch'], settings=SETTINGS,
            campaign_sha256=weight['campaign_sha256'], initial_state_sha256=initial_sha,
            initialization=plan['initialization'], model_spec=plan['rma_spec'])
        if any(payload.get(name) != value for name, value in expected.items()):
            raise ValueError('Selected candidate uses a different route, initialization or training plan.')
        if payload.get('engine_initialization') != engine.initialization_metadata:
            raise ValueError('Selected candidate engine initialization differs from its declared route.')
        engine.load_candidate(payload['candidate'])
        engine.set_training(False)
        return engine
    except BaseException:
        engine.close()
        raise


def worker(args, session, plan):
    """One dataset/shot child owns its models, metric buffers and output files."""
    from h_inference import load_model
    from pqa_cra_joint_train import state_digest

    key = f'{args._dataset}/{args._shot}'
    if plan['route'] != args.route or key not in plan['jobs']:
        raise ValueError('Unscheduled training-route test worker.')
    output = project_path(args._output, ROOT)
    if output.parent != session / args._dataset:
        raise ValueError('Training-route worker escaped its dataset directory.')
    output.mkdir(parents=True, exist_ok=False)
    status = dict(complete=False, route=args.route, dataset=args._dataset, shot=args._shot,
                  processed_queries=0)
    write_json(output / 'run_status.json', status)
    state = engine = donor = None
    try:
        verify_plan(plan)
        inputs, _, _, _, original = target_inputs(plan['reference_run'], plan['dual_run'],
                                                  args._dataset, args._shot)
        job = plan['jobs'][key]
        o_folder, dual_folder = Path(job['source_o_folder']), Path(job['source_dual_folder'])
        for name in ('references.csv', 'sample_manifest.csv'):
            rows = read_csv(inputs['history'] / name)
            if rows != read_csv(o_folder / name) or rows != read_csv(dual_folder / name):
                raise ValueError('Reference/query identities differ from the fixed comparison models.')
            write_csv(output / name, list(rows[0]), rows)
        write_json(output / 'experiment_config.json', dict(inputs['config'],
            experiment=EXPERIMENTS[args.route], route=args.route, conditions=CONDITIONS,
            settings=SETTINGS, initialization=plan['initialization'], candidate_weight=plan['weight'],
            numerical_tolerances=NUMERICAL_TOLERANCES,
            reference_weight=plan['donor_weight'], source_o_folder=str(o_folder),
            source_dual_folder=str(dual_folder), historical_full_pixel_arrays_compared=False))
        state = load_model(H_WEIGHT, inputs, output, 0)
        # Copy or initialize the independent candidate before reference CRA
        # hooks are installed on the original PQA.
        engine = _load_candidate(state, args.route, plan)
        donor = _load_reference_donor(state, plan['donor_weight'])
        initial_candidate_sha = state_digest(engine.candidate_state())
        initial_donor_sha = state_digest(donor.candidate_state())

        def progress(batch, count):
            status.update(batch=batch, processed_queries=count)
            write_progress(output / 'evaluation_progress.json', status)

        historical_scores = read_csv(dual_folder / 'image_scores.csv')
        native = evaluate_routes(state, engine, donor, state.loader, output,
                                 inputs['manifest'], historical_scores, progress)
        all_checks = []
        for protocol, filename, delta_file in (
                ('historical', 'metrics_combined.csv', 'deltas.csv'),
                ('common', 'common_metrics.csv', 'common_deltas.csv')):
            current = native if protocol == 'historical' else read_csv(output / filename)
            history = dict(o=read_csv(o_folder / filename), dual=read_csv(dual_folder / filename))
            checks, differences = compare_testing(current, history, original, inputs['classes'], protocol)
            all_checks.extend(dict(row, Protocol=protocol) for row in checks)
            write_csv(output / delta_file, list(differences[0]), differences)
        write_csv(output / 'history_checks.csv', list(all_checks[0]), all_checks)
        if not all(row['Passed'] for row in all_checks):
            raise ValueError('Frozen historical comparison metrics changed.')
        engine.check_integrity()
        donor.check_integrity()
        if (state_digest(engine.candidate_state()) != initial_candidate_sha
                or state_digest(donor.candidate_state()) != initial_donor_sha):
            raise ValueError('Candidate or reference parameters/BN state changed during target inference.')
        verify_plan(plan)
        status.update(complete=True, processed_queries=len(inputs['manifest']),
            history_parity_passed=True, frozen_integrity_passed=True, same_H_map_passed=True,
            same_route_score_passed=True, dual_evaluation_passed=True,
            candidate_state_unchanged_passed=True,
            artifact_sha256={name: digest(output / name) for name in ROUND_FILES})
        write_json(output / 'run_status.json', status)
    except BaseException as error:
        status.update(complete=False, error=str(error) or type(error).__name__)
        write_json(output / 'run_status.json', status)
        raise
    finally:
        for value in (donor, engine):
            if value is not None:
                value.close()
        state = engine = donor = None
        cleanup()


def parse_args(route, argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--training_run', default=str(result_root(route, 'train') / 'mvtec_seed10'),
                        help='Actual completed training directory whose source best checkpoint will be used.')
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--status', help='Read the last saved dataset/shot without starting a model.')
    modes.add_argument('--resume_from', help='Verify completed rounds and continue remaining conditions.')
    for name in ('session', 'output', 'dataset', 'shot', 'progress_file'):
        parser.add_argument('--_' + name, type=int if name == 'shot' else str, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    args.route = route
    hidden = [getattr(args, '_' + name) is not None for name in ('session', 'output', 'dataset', 'shot')]
    if any(hidden) and (not all(hidden) or args.status or args.resume_from):
        parser.error('Incomplete internal test-worker arguments.')
    tokens = sys.argv[1:] if argv is None else argv
    if args.resume_from and any(token.startswith('--') and token.split('=', 1)[0]
                               not in ('--resume_from', '--_progress_file') for token in tokens):
        parser.error('Resume restores the saved training and output contract.')
    args.training_run = project_path(args.training_run, ROOT)
    return args


def main(route, entry_stem, argv=None):
    """Schedule all 18 dataset/shot workers and persist resumable progress."""
    if route not in ROUTES or entry_stem != Path(ENTRY_POINTS[route]['test']).stem:
        raise ValueError('Training route and test entry point differ.')
    args = parse_args(route, argv)
    root = result_root(route, 'test').resolve()
    if args.status:
        session = project_path(args.status, ROOT)
        session.relative_to(root)
        status = read_json(session / 'run_status.json')
        print('以下只显示最后保存进度，不启动模型，也不判断进程是否仍在运行。', flush=True)
        print('当前数据集/shot：', status.get('current'), '；已完成：', len(status.get('completed_jobs', [])), '/18')
        print('结果目录：', session, flush=True)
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
        verify_plan(plan)
        if plan['route'] != route or set(status['job_results']) - set(plan['jobs']):
            raise ValueError('Test resume changes the route or condition coverage.')
    else:
        plan = test_plan(args.training_run, route)
        session = new_directory(root, EXPERIMENTS[route] + '_seed10')
        write_json(session / 'campaign_config.json', plan)
        status = dict(complete=False, route=route, current=None, completed_jobs=[], job_results={})
        write_json(session / 'run_status.json', status)
    if args._progress_file:
        write_json(project_path(args._progress_file, ROOT), dict(session=str(session), phase='testing'))
    with session_lock(session):
        try:
            for key, spec in plan['jobs'].items():
                dataset, shot = key.split('/')
                status.update(complete=False, current=dict(dataset=dataset, shot=int(shot)))
                previous = status['job_results'].get(key)
                if previous:
                    old = Path(previous).resolve()
                    old.relative_to(session)
                    if (old / 'run_status.json').is_file() and read_json(old / 'run_status.json').get('complete'):
                        verified_complete_round(old, spec['queries'])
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
                print(f'{EXPERIMENTS[route]}测试：{dataset}，{shot}-shot', flush=True)
                try:
                    run_child([sys.executable, '-u', str(ROOT / 'models_test' / ENTRY_POINTS[route]['test']),
                        '--_session', str(session), '--_output', str(output),
                        '--_dataset', dataset, '--_shot', shot])
                finally:
                    cleanup()
                verified_complete_round(output, spec['queries'])
                status['completed_jobs'].append(key)
                write_json(session / 'run_status.json', status)
            summarize_testing(session, status)
            verify_plan(plan)
            status.update(complete=True, current=None,
                          summary_sha256={name: digest(session / name) for name in TEST_SUMMARIES})
            status.pop('error', None)
            write_json(session / 'run_status.json', status)
            checked_testing(session, route)
            if args._progress_file:
                write_json(project_path(args._progress_file, ROOT), dict(session=str(session), phase='completed'))
            print(f'{EXPERIMENTS[route]}六数据集测试完成：{session}', flush=True)
        except BaseException as error:
            status.update(complete=False, error=str(error) or type(error).__name__)
            write_json(session / 'run_status.json', status)
            print('测试停止，后续不启动。当前数据集/shot：', status.get('current'), flush=True)
            print('结果目录：', session, flush=True)
            raise
