"""Sequential fixed-weight reference tests with per-round process isolation."""

import argparse
import faulthandler
from pathlib import Path
import math
import sys
import traceback

from fusion_ablation_utils import new_directory, read_csv, read_json, write_csv
from pqa_cra_joint_utils import session_lock
from reference_sampling_common import (
    DATASETS, FIELDS, METHODS, MODEL_SEED, REFERENCE_SEEDS, ROOT, ROUND_FILES, SHOTS,
    build_plan, evaluate, valid_metrics, verify_plan,
)
from rma_control_io import write_json
from rma_utils import cleanup, digest, run_child

ENTRY_POINTS = {'original_A': 'reference_sampling_a.py', 'K_dual': 'reference_sampling_k.py',
                'Q': 'reference_sampling_q.py'}
LABELS = {'original_A': '原A', 'K_dual': 'K双输出', 'Q': 'Q'}


def schedule(session, plan):
    """Finish both reference seeds for one method before advancing to the next."""
    for method in plan['methods']:
        number = 0
        for ref_seed in plan['reference_seeds']:
            for dataset in DATASETS:
                for shot in SHOTS:
                    number += 1
                    yield dict(method=method, reference_seed=ref_seed, dataset=dataset, shot=shot,
                               round=number, output=str(session / method / f'reference_seed{ref_seed}'
                                                       / dataset / f'{shot}shot'))


def progress_text(task):
    return (f"{LABELS[task['method']]}，测试，模型seed=10，参考seed={task['reference_seed']}，"
            f"{task['dataset']} {task['shot']}-shot，第{task['round']}轮")


def show_status(session):
    state = read_json(session / 'run_status.json')
    print(f'总记录目录：{session}', flush=True)
    print(f"已完成 {state['completed_tasks']}/{state['total_tasks']} 轮测试。", flush=True)
    if state['current']:
        print(progress_text(state['current']), flush=True)
    elif state['complete']:
        print('全部完成。', flush=True)
    if state.get('error'):
        print('停止原因：' + state['error'], flush=True)


def verified_round(task, plan):
    output = Path(task['output'])
    receipt = read_json(output / 'run_status.json')
    expected = {key: task[key] for key in ('method', 'reference_seed', 'dataset', 'shot')}
    if (receipt.get('complete') is not True or receipt.get('model_seed') != MODEL_SEED
            or any(receipt.get(key) != value for key, value in expected.items())
            or set(receipt.get('artifact_sha256', {})) != set(ROUND_FILES)):
        raise ValueError('Incomplete or mismatched reference test receipt: ' + str(output))
    job = plan['jobs'][f"{task['dataset']}/{task['shot']}"]
    if receipt.get('queries') != len(job['manifest']):
        raise ValueError('Incomplete query coverage: ' + str(output))
    for name, sha in receipt['artifact_sha256'].items():
        if digest(output / name) != sha:
            raise ValueError('Saved reference result changed: ' + str(output / name))
    from reference_sampling_common import make_inputs

    inputs = make_inputs(job, task['reference_seed'], task['shot'])
    if (read_csv(output / 'references.csv') != inputs['reference_paths']
            or read_csv(output / 'sample_manifest.csv') != inputs['manifest']):
        raise ValueError('Reference or query ledger differs from the shared plan.')
    for name in ('metrics_combined.csv', 'common_metrics.csv'):
        valid_metrics(read_csv(output / name), job['classes'], task['method'])


def preserve_partial(session, output):
    """Keep a failed attempt in its session and retry at the original result path."""
    from run_seed_retraining import preserve_partial_output

    preserve_partial_output(session, output)


def run_round(session, plan, task):
    output = Path(task['output'])
    if output.exists():
        preserve_partial(session, output)
    output.mkdir(parents=True, exist_ok=False)
    number = list(schedule(session, plan)).index(task)
    entry = ROOT / 'models_test' / ENTRY_POINTS[task['method']]
    try:
        run_child([sys.executable, '-u', str(entry), '--_session', str(session), '--_task', str(number)])
    finally:
        cleanup()
    verified_round(task, plan)


def worker(session, number, method):
    plan = read_json(session / 'campaign_config.json')
    tasks = list(schedule(session, plan))
    if not 0 <= number < len(tasks):
        raise ValueError('Invalid worker task index.')
    task = tasks[number]
    state = read_json(session / 'run_status.json')
    if task != state['current'] or task['method'] != method:
        raise ValueError('Worker does not match the active campaign task.')
    output = Path(task['output'])
    with (output / 'worker_fault.log').open('a', encoding='utf-8') as fault_log:
        faulthandler.enable(file=fault_log, all_threads=True)
        try:
            verify_plan(plan)
            receipt = evaluate(task, plan)
            verify_plan(plan)
            write_json(output / 'run_status.json', receipt)
        except BaseException:
            with (output / 'worker_error.log').open('a', encoding='utf-8') as error_log:
                traceback.print_exc(file=error_log)
            raise
        finally:
            faulthandler.disable()


def summarize(session, plan, tasks):
    """Report each reference seed separately, with complete metrics and declines."""
    for protocol, filename in (('common', 'common_metrics.csv'),
                               ('historical', 'metrics_combined.csv')):
        metrics, categories, differences, reference_deltas = [], [], [], []
        index = {}
        ledgers = {}
        for task in tasks:
            output = Path(task['output'])
            context = dict(ModelSeed=MODEL_SEED, ReferenceSeed=task['reference_seed'],
                           Method=task['method'], Dataset=task['dataset'], Shot=task['shot'])
            rows = read_csv(output / filename)
            categories.extend(dict(context, **row) for row in rows if row['Category'] != 'Mean')
            mean = next(row for row in rows if row['Category'] == 'Mean')
            metrics.append(dict(context, **mean))
            scores = {field: float(mean[field]) for field in FIELDS}
            index[task['reference_seed'], task['dataset'], task['shot'], task['method']] = scores
            key = f"{task['dataset']}/{task['shot']}"
            old = next(row for row in plan['reference10_metrics'][key][protocol][task['method']]
                       if row['Category'] == 'Mean')
            reference_deltas.append(dict(context, Comparator='same_model_reference_seed10',
                **{field: scores[field] - float(old[field]) for field in FIELDS}))
            pair = (task['reference_seed'], task['dataset'], task['shot'])
            fingerprint = tuple(digest(output / name) for name in ('references.csv', 'sample_manifest.csv'))
            if pair in ledgers and ledgers[pair] != fingerprint:
                raise ValueError('Methods did not use identical references and queries.')
            ledgers[pair] = fingerprint
        for seed in plan['reference_seeds']:
            for dataset in DATASETS:
                for shot in SHOTS:
                    for method, comparator in (('K_dual', 'original_A'), ('Q', 'original_A'), ('Q', 'K_dual')):
                        if method not in plan['methods'] or comparator not in plan['methods']:
                            continue
                        a, b = index[seed, dataset, shot, method], index[seed, dataset, shot, comparator]
                        delta = {field: a[field] - b[field] for field in FIELDS}
                        differences.append(dict(ModelSeed=10, ReferenceSeed=seed, Dataset=dataset,
                            Shot=shot, Method=method, Comparator=comparator, **delta,
                            Net=math.fsum(delta.values()), AverageDeltaPP=math.fsum(delta.values()) / 6))
        summaries = []
        for seed in plan['reference_seeds']:
            for method, comparator in sorted({(r['Method'], r['Comparator']) for r in differences}):
                for shot in SHOTS:
                    matched = [r for r in differences if (r['ReferenceSeed'], r['Method'], r['Comparator'], r['Shot'])
                               == (seed, method, comparator, shot)]
                    total = math.fsum(r['Net'] for r in matched)
                    positive = sum(r['Net'] > 0 for r in matched)
                    summaries.append(dict(ReferenceSeed=seed, Method=method, Comparator=comparator, Shot=shot,
                        **{f: math.fsum(r[f] for r in matched) / len(DATASETS) for f in FIELDS},
                        AverageDeltaPP=total / (len(DATASETS) * len(FIELDS)), PositiveDatasets=positive,
                        Net=total, ShotPass=positive >= 3 and total > 0))
        for suffix, rows in (('metrics', metrics), ('metrics_by_category', categories),
                             ('reference_deltas', reference_deltas), ('deltas_by_dataset', differences),
                             ('deltas_by_shot', summaries)):
            if rows:
                write_csv(session / f'{protocol}_{suffix}.csv', list(rows[0]), rows)


def execute(session, methods, plan=None):
    """Validate the completed prefix and resume only the unfinished round."""
    with session_lock(session):
        status_path = session / 'run_status.json'
        if plan is None:
            plan = read_json(session / 'campaign_config.json')
            verify_plan(plan)
            state = read_json(status_path)
        else:
            state = dict(complete=False, current=None, completed_tasks=0,
                         total_tasks=len(list(schedule(session, plan))))
            write_json(session / 'campaign_config.json', plan)
            write_json(status_path, state)
        if plan['methods'] != list(methods):
            raise ValueError('Use the same method entry point to resume this campaign.')
        tasks = list(schedule(session, plan))
        first = state['completed_tasks']
        if (type(first) is not int or not 0 <= first <= len(tasks)
                or state['total_tasks'] != len(tasks)
                or (state['complete'] and first != len(tasks))):
            raise ValueError('Saved completed-task count is inconsistent.')
        if state['current'] is not None and state['current'] not in tasks[max(0, first - 1):first + 1]:
            raise ValueError('Saved active task differs from the scheduled prefix.')
        for task in tasks[:first]:
            verified_round(task, plan)
        if state['complete']:
            show_status(session)
            return
        try:
            for number, task in enumerate(tasks[first:], first):
                state.update(current=task)
                state.pop('error', None)
                write_json(status_path, state)
                receipt = Path(task['output']) / 'run_status.json'
                if receipt.is_file() and read_json(receipt).get('complete') is True:
                    verified_round(task, plan)
                    print('已核验并复用：' + progress_text(task), flush=True)
                else:
                    print(f'[{number + 1}/{len(tasks)}] ' + progress_text(task), flush=True)
                    run_round(session, plan, task)
                state.update(completed_tasks=number + 1)
                write_json(status_path, state)
            state.update(current=None)
            write_json(status_path, state)
            summarize(session, plan, tasks)
            verify_plan(plan)
            state.update(complete=True)
            state.pop('error', None)
            write_json(status_path, state)
            show_status(session)
        except BaseException as error:
            state.update(complete=False, error=str(error) or type(error).__name__)
            write_json(status_path, state)
            show_status(session)
            raise


def main(method, entry_stem, argv=None):
    methods = METHODS if method is None else (method,)
    parser = argparse.ArgumentParser(description='固定seed10权重，仅改变正常参考图抽样。', allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--status', metavar='SESSION', help='只读最后保存进度')
    mode.add_argument('--resume_from', metavar='SESSION', help='复用已完成轮次，从中断轮次继续')
    mode.add_argument('--dry_run', action='store_true', help='核验权重、台账和108/36轮计划，不执行模型')
    mode.add_argument('--_session', type=Path, help=argparse.SUPPRESS)
    parser.add_argument('--_task', type=int, help=argparse.SUPPRESS)
    parser.add_argument('--reference_seeds', nargs='+', type=int, choices=REFERENCE_SEEDS,
                        default=list(REFERENCE_SEEDS), help='参考抽样种子，默认20 30；模型seed始终10')
    args = parser.parse_args(argv)
    if args.reference_seeds != sorted(set(args.reference_seeds)):
        parser.error('reference_seeds必须升序且无重复。')
    if args._session:
        session = args._session.resolve()
        session.relative_to(ROOT / 'results')
        if method is None or args._task is None:
            parser.error('Worker requires a method and a task index.')
        return worker(session, args._task, method)
    if args._task is not None:
        parser.error('Task index requires worker session.')
    output_root = ROOT / 'results' / entry_stem
    if args.status or args.resume_from:
        tokens = sys.argv[1:] if argv is None else argv
        if any(t == '--reference_seeds' or t.startswith('--reference_seeds=') for t in tokens):
            parser.error('进度查询和续跑使用已保存设置，不再传reference_seeds。')
        raw = Path(args.status or args.resume_from)
        session = (raw if raw.is_absolute() else ROOT / raw).resolve()
        if session.parent != output_root.resolve():
            parser.error('请选择当前入口对应的历史结果目录。')
        return show_status(session) if args.status else execute(session, methods)
    print('正在核验固定seed10权重、历史测试清单与正常参考图抽样计划……', flush=True)
    plan = build_plan(methods, args.reference_seeds)
    label = 'model10_ref' + '_'.join(map(str, args.reference_seeds))
    if args.dry_run:
        tasks = list(schedule(output_root / label, plan))
        for task in tasks:
            print(progress_text(task))
        print(f'预检通过，共{len(tasks)}轮测试；固定模型seed10，参考种子{args.reference_seeds}。')
        return
    execute(new_directory(output_root, label), methods, plan)
