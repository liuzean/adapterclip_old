r"""Run A, K dual output and Q for seed20, then seed30.

    python .\models_test\run_seed_retraining.py
    python .\models_test\run_seed_retraining.py --status
    python .\models_test\run_seed_retraining.py --resume_from .\results\run_seed_retraining\seed20_30

Each seed runs A training and 18 tests, D + K training and 18 K tests,
then O + P training and 18 Q tests. D is shared by K and Q within the seed.
"""

import argparse
import faulthandler
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fusion_ablation_utils import new_directory, read_csv, read_json, write_csv
from pqa_cra_joint_utils import session_lock
from rma_control_io import write_json
from rma_utils import FIELDS, cleanup, digest, run_child
from seed_retraining_common import (
    DATASETS, EPOCHS, METHODS, OUTPUT_ROOT, SEEDS, SHOTS, STAGES, make_plan, training_dir, training_weight,
)

STAGE_LABELS = {'A': '原A', 'D': '新D底座', 'K': 'K的CRA', 'O': 'O评分分支', 'P': 'P定位分支'}
METHOD_LABELS = {'original_A': '原A', 'K_dual': 'K双输出', 'Q': 'Q'}


def schedule(session):
    for seed in SEEDS:
        for method in METHODS:
            for stage in STAGES[method]:
                yield dict(seed=seed, method=method, phase='train', stage=stage,
                           output=str(training_dir(session, seed, stage)))
            for index, (dataset, shot) in enumerate(((d, s) for d in DATASETS for s in SHOTS), 1):
                output = session/f'seed{seed}'/method/dataset/f'{shot}shot'
                yield dict(seed=seed, method=method, phase='test', round=index,
                           dataset=dataset, shot=shot, output=str(output))


def progress_text(task):
    label = METHOD_LABELS[task['method']]
    if task['phase'] == 'train':
        output = Path(task['output'])
        progress = output/'training_progress.json'
        epoch = read_json(progress).get('epoch', 0) if progress.is_file() else 0
        marker = f'第 {epoch}/{EPOCHS} 轮' if epoch else '初始化／第0轮检查'
        return f"seed={task['seed']}，{label}，训练（{STAGE_LABELS[task['stage']]}），{marker}"
    return (f"seed={task['seed']}，{label}，测试，{task['dataset']} {task['shot']}-shot，"
            f"第 {task['round']}/18 轮")


def show_status(session):
    state = read_json(session/'run_status.json')
    print(f'总记录目录：{session}', flush=True)
    if state['complete']:
        print('seed=20、30 的原A、K双输出、Q训练与测试全部完成。', flush=True)
    elif state['current']:
        print(progress_text(state['current']), flush=True)
    else:
        print('准备运行。', flush=True)
    if state.get('error'):
        print(f"停止原因：{state['error']}", flush=True)


def verified_test(task):
    output = Path(task['output'])
    state = read_json(output/'run_status.json')
    if not state['complete'] or any(state[key] != task[key] for key in ('seed', 'method', 'dataset', 'shot')):
        raise ValueError(f'Missing completed test receipt at {output}')
    for name, expected in state['artifact_sha256'].items():
        if digest(output/name) != expected:
            raise ValueError(f'Test output changed: {output/name}')


def verify_task(session, task):
    if task['phase'] == 'train':
        training_weight(session, task['seed'], task['stage'])
    else:
        verified_test(task)


def verify_resume(session, tasks, state):
    """Verify the committed prefix before reusing any training or test output."""
    count = state['completed_tasks']
    if (type(count) is not int or not 0 <= count <= len(tasks)
            or state['total_tasks'] != len(tasks)
            or (state['complete'] and count != len(tasks))):
        raise ValueError('Saved progress does not match the scheduled A/K/Q run.')
    current = state['current']
    candidates = tasks[max(0, count-1):count+1]
    if current is not None and current not in candidates:
        raise ValueError('Saved active task does not match the completed prefix.')
    for task in tasks[:count]:
        verify_task(session, task)
    return count


def preserve_partial_output(session, output):
    """Move the failed attempt aside within its own session before a retry."""
    if not output.exists():
        return
    session = session.resolve()
    if not output.is_dir() or output.is_symlink() or output.resolve() != output:
        raise ValueError(f'Cannot safely preserve interrupted output: {output}')
    output.relative_to(session)
    attempt = 1
    while True:
        archived = output.with_name(f'{output.name}_interrupted{attempt:02d}')
        if not archived.exists() and not archived.is_symlink():
            break
        attempt += 1
    archived.resolve().relative_to(session)
    output.rename(archived)
    print(f'已保留中断产物：{archived}', flush=True)


def summarize(session, tasks):
    """Compare methods only under the same seed, product set and evaluation."""
    index = {(t['seed'], t['method'], t['dataset'], t['shot']): Path(t['output'])
             for t in tasks if t['phase'] == 'test'}
    for protocol, filename in [('common', 'common_metrics.csv'), ('historical', 'metrics_combined.csv')]:
        results, differences, summaries = [], [], []
        for seed in SEEDS:
            for dataset in DATASETS:
                for shot in SHOTS:
                    folders = {method: index[seed, method, dataset, shot] for method in METHODS}
                    for name in ('references.csv', 'sample_manifest.csv'):
                        if len({digest(folder/name) for folder in folders.values()}) != 1:
                            raise ValueError(f'Paired ledger mismatch: {seed}/{dataset}/{shot}/{name}')
                    scores = {}
                    for method, folder in folders.items():
                        averages = [row for row in read_csv(folder/filename) if row['Category'] == 'Mean']
                        if len(averages) != 1 or averages[0]['Condition'] != method:
                            raise ValueError(f'Missing unique overall result: {folder/filename}')
                        scores[method] = {field: float(averages[0][field]) for field in FIELDS}
                        if any(not math.isfinite(value) or not -1e-6 <= value <= 100+1e-6
                               for value in scores[method].values()):
                            raise ValueError(f'Invalid six metrics: {folder/filename}')
                        results.append(dict(Seed=seed, Dataset=dataset, Shot=shot, Method=method, **scores[method]))
                    for reference in ('original_A', 'K_dual'):
                        changes = {field: scores['Q'][field] - scores[reference][field] for field in FIELDS}
                        differences.append(dict(Seed=seed, Dataset=dataset, Shot=shot, Reference=reference,
                                                **changes, Net=math.fsum(changes.values())))
            for reference in ('original_A', 'K_dual'):
                for shot in SHOTS:
                    matched = [row for row in differences if (row['Seed'], row['Reference'], row['Shot'])
                               == (seed, reference, shot)]
                    positive = sum(row['Net'] > 0 for row in matched)
                    total = math.fsum(row['Net'] for row in matched)
                    summaries.append(dict(Seed=seed, Reference=reference, Shot=shot,
                                          **{f: math.fsum(row[f] for row in matched)/len(DATASETS) for f in FIELDS},
                                          AverageDeltaPP=total/(len(DATASETS)*len(FIELDS)), PositiveDatasets=positive,
                                          Net=total, ShotPass=positive >= 3 and total > 0))
        for name, rows in [('metrics', results), ('Q_deltas_by_dataset', differences), ('Q_deltas_by_shot', summaries)]:
            write_csv(session/f'{protocol}_{name}.csv', list(rows[0]), rows)


def worker(session, number):
    config = read_json(session/'campaign_config.json')
    task = list(schedule(session))[number]
    state = read_json(session/'run_status.json')
    if task != state['current']:
        raise ValueError('Worker job does not match active pipeline stage.')
    output = Path(task['output'])
    with (output/'worker_fault.log').open('a', encoding='utf-8') as fault_log:
        faulthandler.enable(file=fault_log, all_threads=True)
        try:
            execute_task(session, task, output, config)
        finally:
            faulthandler.disable()


def execute_task(session, task, output, config):
    if task['phase'] == 'train':
        from seed_retraining_train import run_training

        run_training(session, output, task['seed'], task['stage'], config)
    else:
        from seed_retraining_test import run_test

        job = config['jobs'][f"{task['dataset']}/{task['shot']}"]
        run_test(session, output, task['seed'], task['method'], task['dataset'], task['shot'], job)


def run(session, config=None):
    with session_lock(session):
        return run_locked(session, config)


def run_locked(session, config):
    tasks = list(schedule(session))
    path = session/'run_status.json'
    resuming = config is None
    if resuming:
        plan = read_json(session/'campaign_config.json')
        if (plan['seeds'] != list(SEEDS) or plan['epochs'] != EPOCHS
                or plan['stages'] != {name: list(stages) for name, stages in STAGES.items()}
                or set(plan['jobs']) != {f'{dataset}/{shot}' for dataset in DATASETS for shot in SHOTS}):
            raise ValueError('Saved campaign configuration does not match the current schedule.')
        state = read_json(path)
        first = verify_resume(session, tasks, state)
        if state['complete']:
            show_status(session)
            return
        print(f'已核验并复用 {first}/{len(tasks)} 项已完成任务。', flush=True)
        if first < len(tasks):
            print(f"续跑起点：{progress_text(tasks[first])}；结果目录：{tasks[first]['output']}", flush=True)
    else:
        write_json(session/'campaign_config.json', config)
        state = dict(complete=False, current=None, completed_tasks=0, total_tasks=len(tasks))
        first = 0
        write_json(path, state)
    try:
        for number, task in enumerate(tasks[first:], first):
            state.update(current=task)
            state.pop('error', None)
            write_json(path, state)
            output = Path(task['output'])
            if resuming and number == first:
                receipt = output/'run_status.json'
                if receipt.is_file() and read_json(receipt).get('complete') is True:
                    verify_task(session, task)
                    state.update(completed_tasks=number+1)
                    write_json(path, state)
                    print(f'已核验此前完成的子任务：{progress_text(task)}', flush=True)
                    continue
                preserve_partial_output(session, output)
            output.mkdir(parents=True, exist_ok=False)
            print(f"[{number+1}/{len(tasks)}] {progress_text(task)}", flush=True)
            try:
                run_child([sys.executable, '-u', str(Path(__file__).resolve()),
                           '--_session', str(session), '--_task', str(number)])
            finally:
                cleanup()
            verify_task(session, task)
            state.update(completed_tasks=number+1)
            write_json(path, state)
        state.update(current=None)
        state.pop('error', None)
        write_json(path, state)
        summarize(session, tasks)
        state.update(complete=True)
        write_json(path, state)
        show_status(session)
    except BaseException as error:
        state.update(error=str(error) or type(error).__name__)
        write_json(path, state)
        show_status(session)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--status', nargs='?', const='', metavar='SESSION', help='显示最后保存的进度')
    mode.add_argument('--resume_from', metavar='SESSION', help='校验已完成项，并从中断任务继续')
    mode.add_argument('--dry_run', action='store_true', help='核对输入并列出任务，不启动模型')
    mode.add_argument('--_session', type=Path, help=argparse.SUPPRESS)
    parser.add_argument('--_task', type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args._session is not None:
        session = args._session.resolve()
        session.relative_to(OUTPUT_ROOT)
        if args._task is None or not 0 <= args._task < len(list(schedule(session))):
            parser.error('Invalid worker task.')
        return worker(session, args._task)
    if args._task is not None:
        parser.error('Worker task requires a session.')
    if args.status is not None or args.resume_from:
        requested_session = args.resume_from or args.status
        if requested_session:
            session = Path(requested_session)
            session = session if session.is_absolute() else ROOT/session
            session = session.resolve()
            if session.parent != OUTPUT_ROOT.resolve() or not (session/'run_status.json').is_file():
                parser.error('请选择结果根目录下已记录的运行目录。')
        else:
            sessions = list(OUTPUT_ROOT.glob('*/run_status.json'))
            if not sessions:
                parser.error('暂无运行记录。')
            session = max(sessions, key=lambda path: path.stat().st_mtime_ns).parent
        return run(session) if args.resume_from else show_status(session)
    config = make_plan()
    if args.dry_run:
        for task in schedule(OUTPUT_ROOT/'seed20_30'):
            print(progress_text(task))
        print('预检通过：2组种子、10个训练阶段、108个测试轮次。')
        return
    run(new_directory(OUTPUT_ROOT, 'seed20_30'), config)


if __name__ == '__main__':
    main()
