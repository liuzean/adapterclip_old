r"""Master sequential orchestrator for the 4 CARD thesis supplementary experiments.

Runs all 4 supplementary experiments sequentially in isolated subprocesses with
clean GPU memory reclamation, persistent progress tracking, and resume support:
  1. efficiency   -> models_test/benchmark_efficiency.py
       6 algorithms (WinCLIP+, AdaptCLIP, AnomalyDINO, FoundAD, CARD, CARD-Lite)
       latency (ms/img), FPS, peak VRAM (GB), total & trainable params, FoundAD train cost.
  2. heatmaps     -> models_test/generate_qualitative_heatmaps.py
       7 flagship categories (1 per dataset across 7 datasets), ALL test images per
       selected category, 7-column PNG comparison panels only (0 MB raw matrices kept).
  3. fusion_sweep -> models_test/sweep_fusion_weights.py
       Cross-backbone fusion weight sensitivity sweep (w in [0.0, 1.0], 14 points)
       across 7 datasets x 1/2/4-shot (seed=10) + automatic 300-DPI curve plotting.
  4. card_lite    -> models_test/eval_comparison_card_lite.py
       CARD-Lite (single-weight P14 ONLY + DINOv2, wi=0.35, wp=0.20) full
       7 datasets x 1/2/4-shot x 3 seeds (10/20/30) evaluation + CARD comparison table.

All outputs are saved under:
  E:\projects\FSAD\AdaptCLIP_old\Reference\comparison-algorithm_results\

Usage:
  python models_test/run_four_supplementary_experiments.py
  python models_test/run_four_supplementary_experiments.py --dry-run
  python models_test/run_four_supplementary_experiments.py --status
  python models_test/run_four_supplementary_experiments.py --steps efficiency heatmaps
"""
from __future__ import annotations

import argparse
import datetime
import gc
import json
import os
import subprocess
import sys
import time
from pathlib import Path

WORKSPACE_ROOT = Path(r"E:\projects\FSAD\AdaptCLIP_old")
MODELS_TEST = WORKSPACE_ROOT / "models_test"
RESULTS_ROOT = WORKSPACE_ROOT / "Reference" / "comparison-algorithm_results"
STATE_PATH = RESULTS_ROOT / "supplementary_run_state.json"
LOG_PATH = RESULTS_ROOT / "supplementary_run_log.txt"

ADAPTCLIP_PYTHON = Path(r"E:\env\miniconda\Hold_temporarily\envs\Adaptclip\python.exe")

STEP_ORDER = ["efficiency", "heatmaps", "fusion_sweep", "card_lite"]


def now_str() -> str:
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def build_conda_env(python_exe: Path) -> dict[str, str]:
    env = os.environ.copy()
    env_root = python_exe.parent
    prepend = [
        str(env_root),
        str(env_root / "Scripts"),
        str(env_root / "Library" / "bin"),
        str(env_root / "Library" / "usr" / "bin"),
    ]
    env["PATH"] = os.pathsep.join(prepend + [env.get("PATH", "")])
    env["CONDA_PREFIX"] = str(env_root)
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    return env


def build_steps(py_exe: Path, args) -> dict[str, dict]:
    return {
        "efficiency": {
            "title": "Exp 1/4: Six-Algorithm Efficiency, Peak VRAM & Params Benchmark",
            "script": MODELS_TEST / "benchmark_efficiency.py",
            "cmd": [
                str(py_exe),
                str(MODELS_TEST / "benchmark_efficiency.py"),
                "--shots",
                *[str(k) for k in args.eff_shots],
                "--warmup",
                str(args.eff_warmup),
                "--runs",
                str(args.eff_runs),
            ],
            "expected_output": RESULTS_ROOT / "efficiency_benchmark" / "efficiency_summary.md",
        },
        "heatmaps": {
            "title": "Exp 2/4: Targeted 7-Category Qualitative Heatmap Panels (PNG Only)",
            "script": MODELS_TEST / "generate_qualitative_heatmaps.py",
            "cmd": [
                str(py_exe),
                str(MODELS_TEST / "generate_qualitative_heatmaps.py"),
                "--k_shot",
                str(args.heatmap_shot),
                "--seed",
                str(args.heatmap_seed),
                "--tile_size",
                str(args.heatmap_tile_size),
                *([] if args.resume else ["--no_resume"]),
            ],
            "expected_output": RESULTS_ROOT / "qualitative_heatmaps" / "all_7ds_top1_showcase.png",
        },
        "fusion_sweep": {
            "title": "Exp 3/4: Cross-Backbone Fusion Weight Sensitivity Sweep (w in [0, 1])",
            "script": MODELS_TEST / "sweep_fusion_weights.py",
            "cmd": [
                str(py_exe),
                str(MODELS_TEST / "sweep_fusion_weights.py"),
                "--shots",
                "1",
                "2",
                "4",
                "--seed",
                "10",
                *([] if args.resume else ["--no_resume"]),
            ],
            "expected_output": RESULTS_ROOT / "fusion_weight_sensitivity" / "fusion_weight_sensitivity_curve.png",
        },
        "card_lite": {
            "title": "Exp 4/4: CARD-Lite 7-Dataset x 1/2/4-Shot x 3-Seed Full Evaluation",
            "script": MODELS_TEST / "eval_comparison_card_lite.py",
            "cmd": [
                str(py_exe),
                str(MODELS_TEST / "eval_comparison_card_lite.py"),
                "--shots",
                "1",
                "2",
                "4",
                "--seeds",
                "10",
                "20",
                "30",
                *([] if args.resume else ["--no_resume"]),
            ],
            "expected_output": RESULTS_ROOT / "CARD-Lite" / "card_lite_7ds_summary.md",
        },
    }


def load_state() -> dict:
    if STATE_PATH.is_file():
        try:
            return json.loads(STATE_PATH.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {"created_at": now_str(), "updated_at": now_str(), "steps": {}}


def save_state(state: dict):
    RESULTS_ROOT.mkdir(parents=True, exist_ok=True)
    state["updated_at"] = now_str()
    tmp = STATE_PATH.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, STATE_PATH)


def append_log(msg: str):
    RESULTS_ROOT.mkdir(parents=True, exist_ok=True)
    line = f"[{now_str()}] {msg}\n"
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(line)
    print(line, end="", flush=True)


def print_status(steps_def: dict):
    state = load_state()
    print(f"Supplementary Experiments State ({STATE_PATH}):")
    for key in STEP_ORDER:
        info = state.get("steps", {}).get(key, {})
        st = info.get("status", "pending")
        sec = info.get("elapsed_sec", "-")
        out_exists = steps_def[key]["expected_output"].is_file()
        print(f"  - {key:14s} | status={st:10s} | elapsed={str(sec):>8s}s | artifact_exists={out_exists}")


def main():
    parser = argparse.ArgumentParser("Sequentially run all 4 supplementary CARD experiments")
    parser.add_argument("--steps", nargs="+", default=STEP_ORDER, choices=STEP_ORDER)
    parser.add_argument("--resume", action="store_true", default=True)
    parser.add_argument("--no_resume", dest="resume", action="store_false")
    parser.add_argument("--force", action="store_true", help="Re-run even if step already succeeded in state")
    parser.add_argument("--stop_on_error", action="store_true", default=False)
    parser.add_argument("--dry_run", "--dry-run", dest="dry_run", action="store_true")
    parser.add_argument("--status", action="store_true")
    # Pass-through tunables
    parser.add_argument("--eff_shots", type=int, nargs="+", default=[1, 4])
    parser.add_argument("--eff_warmup", type=int, default=10)
    parser.add_argument("--eff_runs", type=int, default=50)
    parser.add_argument("--heatmap_shot", type=int, default=4)
    parser.add_argument("--heatmap_seed", type=int, default=10)
    parser.add_argument("--heatmap_tile_size", type=int, default=256)
    args = parser.parse_args()

    py_exe = ADAPTCLIP_PYTHON if ADAPTCLIP_PYTHON.is_file() else Path(sys.executable)
    steps_def = build_steps(py_exe, args)

    if args.status:
        print_status(steps_def)
        return

    if args.dry_run:
        print(f"Dry-run using Python: {py_exe}")
        for key in args.steps:
            cfg = steps_def[key]
            print(f"\n[{key}] {cfg['title']}")
            print(f"  script exists : {cfg['script'].is_file()} ({cfg['script']})")
            print(f"  expected out  : {cfg['expected_output']}")
            print(f"  command       : {' '.join(cfg['cmd'])}")
        return

    state = load_state()
    env = build_conda_env(py_exe)
    t_total = time.time()
    append_log(f"=== Starting 4-Experiment Supplementary Pipeline | steps={args.steps} ===")

    failed = []
    for key in args.steps:
        cfg = steps_def[key]
        prev = state.get("steps", {}).get(key, {})
        if (
            args.resume
            and not args.force
            and prev.get("status") == "completed"
            and cfg["expected_output"].is_file()
        ):
            append_log(f"[SKIP] {cfg['title']} already completed ({cfg['expected_output']})")
            continue

        if not cfg["script"].is_file():
            append_log(f"[ERROR] Missing script: {cfg['script']}")
            failed.append(key)
            if args.stop_on_error:
                sys.exit(1)
            continue

        append_log(f"--- Launching {cfg['title']} ---")
        state.setdefault("steps", {})[key] = {
            "status": "running",
            "started_at": now_str(),
            "cmd": cfg["cmd"],
        }
        save_state(state)

        t0 = time.time()
        proc = subprocess.run(
            cfg["cmd"],
            cwd=str(WORKSPACE_ROOT),
            env=env,
        )
        elapsed = round(time.time() - t0, 2)

        if proc.returncode == 0:
            state["steps"][key].update(
                {
                    "status": "completed",
                    "finished_at": now_str(),
                    "elapsed_sec": elapsed,
                    "expected_output": str(cfg["expected_output"]),
                    "artifact_exists": cfg["expected_output"].is_file(),
                }
            )
            save_state(state)
            append_log(f"[OK] {cfg['title']} finished in {elapsed:.1f}s")
        else:
            state["steps"][key].update(
                {
                    "status": "failed",
                    "finished_at": now_str(),
                    "elapsed_sec": elapsed,
                    "returncode": proc.returncode,
                }
            )
            save_state(state)
            append_log(f"[FAIL] {cfg['title']} exited with code {proc.returncode} after {elapsed:.1f}s")
            failed.append(key)
            if args.stop_on_error:
                sys.exit(proc.returncode)

        gc.collect()

    total_min = (time.time() - t_total) / 60.0
    if failed:
        append_log(f"=== Pipeline finished in {total_min:.1f} min with failures: {failed} ===")
        sys.exit(1)
    else:
        append_log(f"=== All requested supplementary experiments completed cleanly in {total_min:.1f} min! ===")


if __name__ == "__main__":
    main()
