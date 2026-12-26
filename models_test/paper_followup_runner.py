"""AB 与 Q/T 共用的子进程调度、完整 shot 续跑和中断记录。"""
import argparse
from collections import defaultdict
import gc
from pathlib import Path
import subprocess
import sys

from paper_validation import worker_command
from paper_validation_metrics import DATASETS, ROOT, SHOTS, load, new_run, save


def run_shots(session, share, entry, receipt, summarize):
    cmd, env = worker_command('CARD')
    state = dict(status='running', total=len(DATASETS)*len(SHOTS), completed=0)
    status = session/'run_status.json'
    try:
        pending = defaultdict(list)
        for ds in DATASETS:
            for k in SHOTS:
                state.update(dataset=ds, shots=[k], stage='verify')
                out = session/ds/f'{k}shot'
                if out.exists():
                    receipt(out, ds, k)
                    state['completed'] += 1
                else:
                    pending[ds].append(k)
        for ds, missing in pending.items():
            for shots in ([missing] if share else [[k] for k in missing]):
                state.update(dataset=ds, shots=shots, stage='inference')
                save(session/'worker_progress.json', dict(dataset=ds, shots=shots))
                save(status, state)
                print(session, state, flush=True)
                subprocess.run([*cmd[:-1], str(Path(entry).resolve()), '--worker', str(session),
                                ds, *map(str, shots)], cwd=ROOT, env=env, check=True)
                for k in shots:
                    receipt(session/ds/f'{k}shot', ds, k)
                    state['completed'] += 1
        state.update(stage='summary', dataset=None, shots=[])
        save(status, state)
        summarize(session)
        state.update(status='completed')
    except BaseException as exc:
        state.update(status='stopped', error=repr(exc))
        if state.get('stage') == 'inference' and (session/'worker_progress.json').exists():
            state['worker'] = load(session/'worker_progress.json')
        print(session, state, flush=True)
        raise
    finally:
        save(status, state)


def cli(entry, description, dest, plan_config, check_inputs, worker, execute):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument('--share_shots', action='store_true')
    parser.add_argument('--_receipt', type=Path, help=argparse.SUPPRESS)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--check', action='store_true')
    modes.add_argument('--status', type=Path)
    modes.add_argument('--resume_from', type=Path)
    modes.add_argument('--worker', nargs='+', help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        folder, ds, *ks = args.worker
        try:
            worker(Path(folder), ds, list(map(int, ks)))
        finally:
            gc.collect()
            if 'torch' in sys.modules:
                sys.modules['torch'].cuda.empty_cache()
        return
    if args.status:
        state = load(args.status/'run_status.json')
        print(state)
        if state['stage'] == 'inference':
            print(load(args.status/'worker_progress.json'))
        return
    if args.check:
        check_inputs()
        return
    if args.resume_from:
        session = args.resume_from.resolve()
        cfg = load(session/'campaign_config.json')
        if session.parent != dest or cfg != plan_config(cfg['share_shots']):
            raise ValueError('Expected the original campaign and configuration for this entry.')
    else:
        check_inputs()
        cfg = plan_config(args.share_shots)
        session = new_run(dest)
        save(session/'campaign_config.json', cfg)
    if args._receipt:
        save(args._receipt, dict(session=str(session)))
    execute(session, cfg['share_shots'])
