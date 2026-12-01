"""Sequential pipeline runner: Direction 1 (Experiment W) -> Option 2A (Experiment X).

Invokes the two standalone experiment scripts in isolated child subprocesses:
  Stage 1: models_test/q_refaug_tta_dino_calib.py   (Direction 1: k=3 + reference self-calibration)
  Stage 2: models_test/p14_single_refaug_tta_dino.py (Option 2A: single-weight P14 + DINOv2, no O15)

Each stage runs in its own Python process (and each stage itself isolates every
dataset/shot round in a child process with full CUDA cache release), so GPU memory
is completely freed between stages. Both scripts also remain 100% standalone.
"""
from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / 'models_test') not in sys.path:
    sys.path.insert(0, str(ROOT / 'models_test'))

from rma_align_ablation_utils import DATASETS
from rma_control_io import write_json
from pqa_training_routes_utils import SHOTS


SCRIPT_W = ROOT / 'models_test' / 'q_refaug_tta_dino_calib.py'
SCRIPT_X = ROOT / 'models_test' / 'p14_single_refaug_tta_dino.py'
RESULT_W_ROOT = ROOT / 'results' / 'q_refaug_tta_dino_calib'
RESULT_X_ROOT = ROOT / 'results' / 'p14_single_refaug_tta_dino'
PIPELINE_LOG_ROOT = ROOT / 'results' / 'wx_pipeline'


def build_stage_command(
    script_path: Path,
    *,
    python_exe: str | None = None,
    resume_from: str | None = None,
    datasets: list[str] | None = None,
    shots: list[int] | None = None,
    extra_args: list[str] | None = None,
) -> list[str]:
    """Build exact CLI invocation for a stage script."""
    exe = python_exe or sys.executable
    cmd = [exe, '-u', str(Path(script_path).resolve())]
    if resume_from:
        # Resume restores the saved campaign contract; no extra flags allowed.
        cmd.extend(['--resume_from', str(resume_from)])
        return cmd
    if datasets:
        cmd.extend(['--datasets', *[str(d) for d in datasets]])
    if shots:
        cmd.extend(['--shots', *[str(int(s)) for s in shots]])
    if extra_args:
        cmd.extend(extra_args)
    return cmd


def _snapshot_dirs(parent: Path) -> set[Path]:
    if not parent.is_dir():
        return set()
    return {p.resolve() for p in parent.iterdir() if p.is_dir()}


def _detect_session_dir(parent: Path, before: set[Path], resume_from: str | None) -> str | None:
    if resume_from:
        return str((ROOT / resume_from).resolve() if not Path(resume_from).is_absolute() else Path(resume_from).resolve())
    after = _snapshot_dirs(parent)
    created = sorted(after - before, key=lambda p: p.stat().st_mtime, reverse=True)
    if created:
        return str(created[0])
    return None


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument(
        '--datasets', nargs='+', default=None, choices=list(DATASETS),
        help='Optional dataset subset forwarded to both stages (default: all six).',
    )
    parser.add_argument(
        '--shots', type=int, nargs='+', default=None, choices=list(SHOTS),
        help='Optional shot subset forwarded to both stages (default: 1 2 4).',
    )
    parser.add_argument('--skip_w', action='store_true', help='Skip Stage 1 (Direction 1 / Experiment W).')
    parser.add_argument('--skip_x', action='store_true', help='Skip Stage 2 (Option 2A / Experiment X).')
    parser.add_argument('--resume_w', default=None, help='Resume an existing Experiment W session directory.')
    parser.add_argument('--resume_x', default=None, help='Resume an existing Experiment X session directory.')
    parser.add_argument(
        '--continue_on_error', action='store_true',
        help='Still run Stage 2 (Experiment X) even if Stage 1 (Experiment W) fails.',
    )
    parser.add_argument(
        '--dry_run', action='store_true',
        help='Print planned commands and write no run state without launching subprocesses.',
    )
    args = parser.parse_args(argv)
    if args.skip_w and args.skip_x:
        parser.error('Cannot skip both Stage 1 (W) and Stage 2 (X).')
    return args


def run_pipeline(args, *, runner=subprocess.run) -> dict:
    stages = []
    if not args.skip_w:
        stages.append(dict(
            name='direction1_experiment_W',
            label='阶段 1 / 方向 1（实验 W：k=3 + 参考图自校准融合）',
            script=SCRIPT_W,
            result_root=RESULT_W_ROOT,
            resume_from=args.resume_w,
            cmd=build_stage_command(
                SCRIPT_W,
                resume_from=args.resume_w,
                datasets=args.datasets,
                shots=args.shots,
            ),
        ))
    if not args.skip_x:
        stages.append(dict(
            name='option2a_experiment_X',
            label='阶段 2 / 选项 2A（实验 X：单权重 P14 + DINOv2 去 O15 消融）',
            script=SCRIPT_X,
            result_root=RESULT_X_ROOT,
            resume_from=args.resume_x,
            cmd=build_stage_command(
                SCRIPT_X,
                resume_from=args.resume_x,
                datasets=args.datasets,
                shots=args.shots,
            ),
        ))

    started_at = datetime.now().isoformat(timespec='seconds')
    summary = dict(
        started_at=started_at,
        finished_at=None,
        dry_run=bool(args.dry_run),
        overall_ok=True,
        stages=[],
    )

    if args.dry_run:
        for st in stages:
            print(f"[DRY RUN] {st['label']}", flush=True)
            print('  CMD:', ' '.join(st['cmd']), flush=True)
            summary['stages'].append(dict(
                name=st['name'],
                label=st['label'],
                command=st['cmd'],
                returncode=0,
                elapsed_seconds=0.0,
                session_dir=None,
            ))
        summary['finished_at'] = datetime.now().isoformat(timespec='seconds')
        return summary

    PIPELINE_LOG_ROOT.mkdir(parents=True, exist_ok=True)
    log_path = PIPELINE_LOG_ROOT / f"pipeline_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    write_json(log_path, summary)

    for st in stages:
        print('=' * 72, flush=True)
        print(f"开始运行：{st['label']}", flush=True)
        print('命令：', ' '.join(st['cmd']), flush=True)
        print('=' * 72, flush=True)

        before_dirs = _snapshot_dirs(st['result_root'])
        t0 = time.perf_counter()
        proc = runner(st['cmd'], cwd=str(ROOT), check=False)
        elapsed = time.perf_counter() - t0
        session_dir = _detect_session_dir(st['result_root'], before_dirs, st['resume_from'])

        rec = dict(
            name=st['name'],
            label=st['label'],
            command=st['cmd'],
            returncode=int(proc.returncode),
            elapsed_seconds=round(elapsed, 2),
            session_dir=session_dir,
        )
        summary['stages'].append(rec)

        if proc.returncode != 0:
            summary['overall_ok'] = False
            summary['finished_at'] = datetime.now().isoformat(timespec='seconds')
            write_json(log_path, summary)
            print(
                f"阶段失败：{st['label']}（退出码 {proc.returncode}，耗时 {elapsed:.1f}s）",
                flush=True,
            )
            if not args.continue_on_error:
                print(f'已停止后续阶段。串联日志：{log_path}', flush=True)
                raise SystemExit(proc.returncode)
        else:
            write_json(log_path, summary)
            print(
                f"阶段完成：{st['label']}（耗时 {elapsed:.1f}s，结果目录：{session_dir}）",
                flush=True,
            )

    summary['finished_at'] = datetime.now().isoformat(timespec='seconds')
    write_json(log_path, summary)
    print('=' * 72, flush=True)
    print(f'串联流程结束（overall_ok={summary["overall_ok"]}），日志：{log_path}', flush=True)
    print('=' * 72, flush=True)
    return summary


def main(argv=None):
    args = parse_args(argv)
    run_pipeline(args)


if __name__ == '__main__':
    main()
