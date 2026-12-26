"""每十分钟检查其他 Python 进程，空闲后依次运行 AB、Q/T 统一重评。"""
import argparse
from contextlib import contextmanager
import os
from pathlib import Path
import re
import subprocess
import sys
import time

import psutil
from paper_validation_metrics import BASE, ROOT, load, new_run, save


DEST = BASE / 'wait_for_card_ab'
STAGES = [('AB', ROOT/'models_test/eval_card_module_ablation.py'),
          ('QT', ROOT/'models_test/eval_paper_qt.py')]
INTERVAL = 600
PYTHON = re.compile(r'(?:pythonw?|pypy)(?:\d+(?:\.\d+)*)?(?:\.exe)?', re.I)


def other_python():
    """只读进程名和 PID。保留实验主进程，防止更换子进程时误判。"""
    own = os.getpid()
    return sorted(p.pid for p in psutil.process_iter(['name'])
                  if p.pid != own and PYTHON.fullmatch(p.info['name'] or ''))


@contextmanager
def single_waiter():
    """Windows 会话内只允许一个等待器，进程退出时系统自动释放互斥量。"""
    if os.name != 'nt':
        yield
        return
    import ctypes
    from ctypes import wintypes
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    create = kernel.CreateMutexW
    create.argtypes = (wintypes.LPVOID, wintypes.BOOL, wintypes.LPCWSTR)
    create.restype = wintypes.HANDLE
    kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
    ctypes.set_last_error(0)
    handle = create(None, False, r'Local\AdaptCLIP_CARD_AB_Waiter')
    error = ctypes.get_last_error()
    if not handle:
        raise ctypes.WinError(error)
    try:
        if error == 183:  # ERROR_ALREADY_EXISTS
            raise SystemExit('已有 AB 等待器在运行，请勿重复启动。')
        yield
    finally:
        kernel.CloseHandle(handle)


def wait_until_idle():
    """启动时立即检查，空闲五秒后二次确认。"""
    while True:
        pids = other_python()
        if not pids:
            time.sleep(5)
            pids = other_python()
        if not pids:
            return
        print(time.strftime('%Y-%m-%d %H:%M:%S'), '其他 Python 进程 PID', pids,
              '，10 分钟后再检查。', flush=True)
        time.sleep(INTERVAL)


def snapshot(session, state):
    """读取子任务最后写盘的进度，断电后也能用 --status 找到最后的产品和 shot。"""
    record = session / (state['stage'] + '.json')
    info = {}
    if record.is_file():
        folder = Path(load(record)['session'])
        info['folder'] = str(folder)
        status = folder/'run_status.json'
        if status.exists():
            info['progress'] = load(status)
            worker = folder/'worker_progress.json'
            if info['progress'].get('stage') == 'inference' and worker.exists():
                info['worker'] = load(worker)
    return info


def persist(session, state):
    state['updated'] = time.strftime('%Y-%m-%d %H:%M:%S')
    save(session/'run_status.json', state)


def show(session):
    state = load(session/'run_status.json')
    print('最后保存的进度（不代表进程仍在运行）', session)
    print({**state, 'child': snapshot(session,state)})


def run_sequence(session):
    """子任务单独写入目录回执。复用完整阶段，未完成的阶段交给子脚本续跑。"""
    state = dict(status='waiting', stage='AB', completed=[])
    print('总记录目录',session,flush=True)
    try:
        for stage, script in STAGES:
            state.update(stage=stage, status='waiting')
            persist(session,state)
            record = session/(stage+'.json')
            child = snapshot(session,state)
            cmd = [sys.executable, '-u', str(script), '--share_shots', '--_receipt', str(record)]
            if child:
                cmd.extend(['--resume_from',child['folder']])
            if child.get('progress',{}).get('status') != 'completed':
                wait_until_idle()
                state['status'] = 'running'
                persist(session,state)
                print('正在运行',stage,script.name,flush=True)
                subprocess.run(cmd, cwd=ROOT, check=True)
                child = snapshot(session,state)
            progress = child.get('progress',{})
            if (progress.get('status') != 'completed' or progress.get('completed') != 24
                    or progress.get('total') != 24 or not all((Path(child['folder'])/f).is_file()
                        for f in ('summary_metrics.csv','paired_deltas.csv'))):
                raise RuntimeError(f'{stage} 未完整结束。')
            state['completed'].append(stage)
            persist(session,state)
        state['status'] = 'completed'
    except BaseException as exc:
        state.update(status='stopped', error=repr(exc), child=snapshot(session,state))
        persist(session,state)
        show(session)
        raise
    persist(session,state)
    print('AB、Q/T 已全部完成。',session,flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--check', action='store_true', help='仅检查一次，不启动实验')
    modes.add_argument('--status', type=Path, help='仅查看总记录目录的最后进度')
    modes.add_argument('--resume_from', type=Path, help='从总记录目录接着运行')
    args = parser.parse_args()
    if args.status:
        show(args.status)
        return
    for _, script in STAGES:
        if not script.is_file():
            raise FileNotFoundError(script)
    if args.check:
        start = time.perf_counter()
        pids = other_python()
        elapsed = time.perf_counter() - start
        mem = psutil.Process().memory_info().rss / 1024**2
        print(f'其他 Python 进程 PID {pids}，检查耗时 {elapsed*1000:.1f} ms，'
              f'当前工作集 {mem:.1f} MiB。仅检查，不启动实验。')
        return
    with single_waiter():
        if args.resume_from:
            session = args.resume_from.resolve()
            if session.parent != DEST or not (session/'run_status.json').is_file():
                parser.error('请传入 wait_for_card_ab 的总记录目录。')
        else:
            session = new_run(DEST)
        run_sequence(session)


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
