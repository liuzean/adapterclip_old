r"""Sequential unattended batch runner for:
  Step 1 [powerbox_cardlite]:
      python models_test/eval_comparison_card_lite.py --datasets Power_box --shots 1 2 4 --seeds 10 20 30
  Step 2 [error_rates] (Plan B: 6 algorithms x 7 datasets x 1/2/4-shot x 3 seeds):
      python models_test/eval_comparison_error_rates.py --datasets mvtec Visa BTAD MPDD SDD DTD part_glass --shots 1 2 4 --seeds 10 20 30

Features:
  - Auto-invokes the Adaptclip Conda Python (and Plan B internally dispatches each
    algorithm to its own Conda environment: winclip+ / Adaptclip / DictAS_SubspaceAD_AnomalyDINO).
  - Full subprocess isolation per step -> 100% GPU VRAM release between steps.
  - Built-in resume checkpointing inside both child scripts (safe to Ctrl+C & re-run!).
  - Persists JSON state & timestamped run log under:
      E:\projects\FSAD\AdaptCLIP_old\Reference\comparison-algorithm_results\
        - powerbox_and_error_rates_state.json
        - powerbox_and_error_rates_log.txt

Usage:
  python models_test/run_powerbox_cardlite_and_error_rates.py --dry-run
  python models_test/run_powerbox_cardlite_and_error_rates.py --status
  python models_test/run_powerbox_cardlite_and_error_rates.py
  python models_test/run_powerbox_cardlite_and_error_rates.py --steps error_rates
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
RESULTS_ROOT = WORKSPACE_ROOT / "Reference" / "comparison-algorithm_results"
ADAPTCLIP_PYTHON = Path(r"E:\env\miniconda\Hold_temporarily\envs\Adaptclip\python.exe")

STATE_PATH = RESULTS_ROOT / "powerbox_and_error_rates_state.json"
LOG_PATH = RESULTS_ROOT / "powerbox_and_error_rates_log.txt"

ALL_STEPS = ["powerbox_cardlite", "error_rates"]
SEVEN_DATASETS = ["mvtec", "Visa", "BTAD", "MPDD", "SDD", "DTD", "part_glass"]
ALL_ALGORITHMS = ["WinCLIP+", "AdaptCLIP", "AnomalyDINO", "FoundAD", "CARD", "CARD-Lite"]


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
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    return env


def load_state() -> dict:
    if STATE_PATH.is_file():
        try:
            return json.loads(STATE_PATH.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {"created_at": now_str(), "updated_at": now_str(), "overall_status": "idle", "steps": {}}


def save_state(state: dict):
    RESULTS_ROOT.mkdir(parents=True, exist_ok=True)
    state["updated_at"] = now_str()
    tmp = STATE_PATH.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, STATE_PATH)


def append_log(line: str):
    RESULTS_ROOT.mkdir(parents=True, exist_ok=True)
    msg = f"[{now_str()}] {line}"
    print(msg, flush=True)
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(msg + "\n")


def build_step_specs(args) -> list[dict]:
    py_exe = ADAPTCLIP_PYTHON if ADAPTCLIP_PYTHON.is_file() else Path(sys.executable)
    resume_flag = [] if args.resume else ["--no_resume"]

    specs = {
        "powerbox_cardlite": {
            "key": "powerbox_cardlite",
            "title": "Step 1: CARD-Lite on Power_box (1/2/4-shot x seeds 10/20/30)",
            "cmd": [
                str(py_exe),
                str(WORKSPACE_ROOT / "models_test" / "eval_comparison_card_lite.py"),
                "--datasets",
                "Power_box",
                "--shots",
                *[str(k) for k in args.shots],
                "--seeds",
                *[str(s) for s in args.seeds],
                *resume_flag,
            ],
            "expected_outputs": [
                str(RESULTS_ROOT / "CARD-Lite" / "Power_box" / f"{k}shot" / "metrics.json")
                for k in args.shots
            ]
            + [str(RESULTS_ROOT / "CARD-Lite" / "card_lite_Power_box_summary.md")],
        },
        "error_rates": {
            "key": "error_rates",
            "title": "Step 2: Plan B 6-Algorithm x 7-Dataset x 3-Shot x 3-Seed FPR/FNR",
            "cmd": [
                str(py_exe),
                str(WORKSPACE_ROOT / "models_test" / "eval_comparison_error_rates.py"),
                "--algorithms",
                *args.error_algorithms,
                "--datasets",
                *args.error_datasets,
                "--shots",
                *[str(k) for k in args.shots],
                "--seeds",
                *[str(s) for s in args.seeds],
                *resume_flag,
            ],
            "expected_outputs": [
                str(RESULTS_ROOT / "error_rates_3seed" / "error_rates_3seed_summary.md"),
                str(RESULTS_ROOT / "error_rates_3seed" / "error_rates_3seed_summary.csv"),
                str(RESULTS_ROOT / "error_rates_3seed" / "error_rates_3seed_summary.json"),
            ],
        },
    }
    return [specs[s] for s in args.steps]


def print_status():
    state = load_state()
    print("=" * 76)
    print(f"Batch Runner Status | Updated: {state.get('updated_at')} | Overall: {state.get('overall_status')}")
    print("=" * 76)
    for key in ALL_STEPS:
        st = state.get("steps", {}).get(key, {})
        print(
            f"  {key:20s} : status={st.get('status', 'pending'):10s} | "
            f"elapsed={st.get('elapsed_min', '-')} min | updated={st.get('finished_at', st.get('started_at', '-'))}"
        )
        if st.get("error"):
            print(f"     error: {st['error']}")
    print("=" * 76)


def main():
    parser = argparse.ArgumentParser(
        "Sequential batch runner: CARD-Lite (Power_box) -> Plan B (6-algo 3-seed FPR/FNR)"
    )
    parser.add_argument("--steps", nargs="+", default=ALL_STEPS, choices=ALL_STEPS)
    parser.add_argument("--shots", type=int, nargs="+", default=[1, 2, 4])
    parser.add_argument("--seeds", type=int, nargs="+", default=[10, 20, 30])
    parser.add_argument("--error_datasets", nargs="+", default=SEVEN_DATASETS)
    parser.add_argument("--error_algorithms", nargs="+", default=ALL_ALGORITHMS, choices=ALL_ALGORITHMS)
    parser.add_argument("--resume", action="store_true", default=True)
    parser.add_argument("--no_resume", dest="resume", action="store_false")
    parser.add_argument("--continue_on_error", action="store_true", default=False)
    parser.add_argument("--dry-run", action="store_true", default=False)
    parser.add_argument("--status", action="store_true", default=False)
    args = parser.parse_args()

    if args.status:
        print_status()
        return

    step_specs = build_step_specs(args)
    if args.dry_run:
        print("=" * 76)
        print("DRY-RUN PLAN (Sequential Execution)")
        print("=" * 76)
        for i, sp in enumerate(step_specs, 1):
            print(f"\n[{i}/{len(step_specs)}] {sp['title']}")
            print("  CMD :", " ".join(sp["cmd"]))
            print("  OUT :")
            for out_p in sp["expected_outputs"]:
                print(f"    - {out_p}")
        print("\n" + "=" * 76)
        return

    py_exe = ADAPTCLIP_PYTHON if ADAPTCLIP_PYTHON.is_file() else Path(sys.executable)
    env = build_conda_env(py_exe)
    state = load_state()
    state["overall_status"] = "running"
    save_state(state)

    t_all = time.time()
    append_log("=" * 72)
    append_log(f"Starting sequential batch runner: steps={args.steps}, shots={args.shots}, seeds={args.seeds}")

    failed_any = False
    try:
        for i, sp in enumerate(step_specs, 1):
            key = sp["key"]
            append_log(f"[{i}/{len(step_specs)}] >>> {sp['title']}")
            append_log(f"    CMD: {' '.join(sp['cmd'])}")

            state["steps"][key] = {
                "status": "running",
                "started_at": now_str(),
                "cmd": sp["cmd"],
            }
            save_state(state)

            t_step = time.time()
            proc = subprocess.run(
                sp["cmd"],
                cwd=str(WORKSPACE_ROOT),
                env=env,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            elapsed_min = round((time.time() - t_step) / 60.0, 2)

            if proc.returncode == 0:
                state["steps"][key].update(
                    {
                        "status": "done",
                        "finished_at": now_str(),
                        "elapsed_min": elapsed_min,
                        "returncode": 0,
                    }
                )
                save_state(state)
                append_log(f"[{i}/{len(step_specs)}] <<< DONE {key} in {elapsed_min:.2f} min.")
            else:
                failed_any = True
                err_msg = f"Process exited with returncode={proc.returncode}"
                state["steps"][key].update(
                    {
                        "status": "failed",
                        "finished_at": now_str(),
                        "elapsed_min": elapsed_min,
                        "returncode": proc.returncode,
                        "error": err_msg,
                    }
                )
                save_state(state)
                append_log(f"[{i}/{len(step_specs)}] !!! FAILED {key} ({err_msg}) after {elapsed_min:.2f} min.")
                if not args.continue_on_error:
                    state["overall_status"] = "failed"
                    save_state(state)
                    sys.exit(proc.returncode)

            gc.collect()
    except KeyboardInterrupt:
        state["overall_status"] = "interrupted"
        save_state(state)
        append_log("Interrupted by user (Ctrl+C). Re-run the same command to resume cleanly.")
        sys.exit(130)

    total_min = round((time.time() - t_all) / 60.0, 2)
    state["overall_status"] = "completed_with_errors" if failed_any else "done"
    state["total_elapsed_min"] = total_min
    save_state(state)
    append_log(f"ALL REQUESTED STEPS FINISHED (status={state['overall_status']}) in {total_min:.2f} min.")


if __name__ == "__main__":
    main()
