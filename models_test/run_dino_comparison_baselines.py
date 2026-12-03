r"""Dual-algorithm orchestrator for AnomalyDINO & SubspaceAD (Scheme B, 3-seed mean ± std).

Designed to be launched directly from the current Adaptclip (3.10.20) VSCode
environment WITHOUT manual environment switching. Internally invokes each
algorithm in isolated subprocesses using the unified Conda environment:
  E:\env\miniconda\Hold_temporarily\envs\DictAS_SubspaceAD_AnomalyDINO\python.exe

Protocol:
  - 2 training-free DINOv2-based comparison algorithms:
      1. AnomalyDINO (dinov2_vits14, E:\projects\FSAD\AnomalyDINO\checkpoints\dinov2_vits14_pretrain.pth)
      2. SubspaceAD  (dinov2-with-registers-giant, E:\projects\FSAD\SubspaceAD\checkpoints)
  - 8 datasets under E:\projects\datasets (read via meta.json):
      mvtec, Visa, BTAD, MPDD, SDD, DTD, part_glass, Power_box
  - 1 / 2 / 4-shot × 3 seeds (10 / 20 / 30) -> 6 metrics mean ± std (ddof=1)
  - Results saved under the shared comparison directory:
      E:\projects\FSAD\AdaptCLIP_old\Reference\comparison-algorithm_results\AnomalyDINO
      E:\projects\FSAD\AdaptCLIP_old\Reference\comparison-algorithm_results\SubspaceAD
  - Safely merges progress & summary tables into the shared:
      * run_state.json
      * run_status.txt
      * summary_metrics.csv
      * summary_metrics.md
    preserving all existing entries for AdaptCLIP, WinCLIP+, AnomalyCLIP+, and InCTRL!
    (IMPORTANT: Wait for run_comparison_baselines.py to finish before launching
     this script so GPU VRAM is dedicated and shared state files have no race.)

Usage examples:
  python models_test/run_dino_comparison_baselines.py --status
  python models_test/run_dino_comparison_baselines.py --dry-run
  python models_test/run_dino_comparison_baselines.py
"""

import argparse
import csv
import datetime
import gc
import json
import os
import subprocess
import sys
import time
from pathlib import Path

# =============================================================================
# Paths & Environment Configuration
# =============================================================================

DATASETS_ROOT = Path(r"E:\projects\datasets")
RESULTS_ROOT = Path(r"E:\projects\FSAD\AdaptCLIP_old\Reference\comparison-algorithm_results")

ALL_DATASETS = [
    "mvtec",
    "Visa",
    "BTAD",
    "MPDD",
    "SDD",
    "DTD",
    "part_glass",
    "Power_box",
]
ALL_SHOTS = [1, 2, 4]
ALL_SEEDS = [10, 20, 30]

DINO_ALGORITHMS = ["AnomalyDINO", "SubspaceAD"]
PREFERRED_ALGO_ORDER = [
    "AdaptCLIP",
    "WinCLIP+",
    "AnomalyCLIP+",
    "InCTRL",
    "ExperimentV",
    "AdaptCLIP_old",
    "AnomalyDINO",
    "SubspaceAD",
]
METRICS_ORDER = ["I-AUROC", "I-AP", "I-F1max", "P-AUROC", "P-AP", "P-F1max"]

SHARED_DINO_PYTHON = Path(
    r"E:\env\miniconda\Hold_temporarily\envs\DictAS_SubspaceAD_AnomalyDINO\python.exe"
)

ENV_PYTHON = {
    "AnomalyDINO": SHARED_DINO_PYTHON,
    "SubspaceAD": SHARED_DINO_PYTHON,
}

REPO_DIR = {
    "AnomalyDINO": Path(r"E:\projects\FSAD\AnomalyDINO"),
    "SubspaceAD": Path(r"E:\projects\FSAD\SubspaceAD"),
}

WEIGHTS = {
    "AnomalyDINO": {
        "checkpoint": Path(
            r"E:\projects\FSAD\AnomalyDINO\checkpoints\dinov2_vits14_pretrain.pth"
        ),
    },
    "SubspaceAD": {
        "checkpoint_dir": Path(r"E:\projects\FSAD\SubspaceAD\checkpoints"),
        "required_files": [
            Path(r"E:\projects\FSAD\SubspaceAD\checkpoints\model.safetensors"),
            Path(r"E:\projects\FSAD\SubspaceAD\checkpoints\config.json"),
            Path(r"E:\projects\FSAD\SubspaceAD\checkpoints\preprocessor_config.json"),
        ],
    },
}

STATE_JSON_PATH = RESULTS_ROOT / "run_state.json"
STATUS_TXT_PATH = RESULTS_ROOT / "run_status.txt"
SUMMARY_CSV_PATH = RESULTS_ROOT / "summary_metrics.csv"
SUMMARY_MD_PATH = RESULTS_ROOT / "summary_metrics.md"


# =============================================================================
# Helpers: Environment, Safe State Merging, Artifact Validation, Summary
# =============================================================================

def now_str():
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def build_conda_subprocess_env(python_exe: Path):
    env = os.environ.copy()
    env_root = python_exe.parent
    prepend_dirs = [
        str(env_root),
        str(env_root / "Scripts"),
        str(env_root / "Library" / "bin"),
        str(env_root / "Library" / "usr" / "bin"),
        str(env_root / "Library" / "mingw-w64" / "bin"),
    ]
    env["PATH"] = os.pathsep.join(prepend_dirs + [env.get("PATH", "")])
    env["CONDA_PREFIX"] = str(env_root)
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    return env


def clear_caches():
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
    except Exception:
        pass


def metrics_artifact_valid(path: Path, expected_seeds):
    if not path.is_file():
        return False
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        saved_seeds = data.get("seeds")
        if saved_seeds is None:
            return False
        return set(int(s) for s in expected_seeds).issubset(set(int(s) for s in saved_seeds))
    except Exception:
        return False


def step_artifacts_complete(step, expected_seeds):
    return all(metrics_artifact_valid(Path(p), expected_seeds) for p in step["output_artifacts"])


def load_shared_state():
    if STATE_JSON_PATH.is_file():
        try:
            with open(STATE_JSON_PATH, "r", encoding="utf-8") as f:
                state = json.load(f)
            state.setdefault("algorithm_status", {})
            state.setdefault("tasks", {})
            return state
        except Exception:
            pass
    return {
        "created_at": now_str(),
        "updated_at": now_str(),
        "status": "idle",
        "current_step": None,
        "last_interrupted": None,
        "algorithm_status": {},
        "tasks": {},
    }


def merge_and_save_shared_state(local_updates: dict):
    """Read latest run_state.json from disk, merge only our updates, and write atomically."""
    RESULTS_ROOT.mkdir(parents=True, exist_ok=True)
    disk_state = load_shared_state()

    for k in ("status", "current_step", "last_interrupted"):
        if k in local_updates:
            disk_state[k] = local_updates[k]

    for algo, ast in local_updates.get("algorithm_status", {}).items():
        disk_state["algorithm_status"][algo] = ast

    for tkey, tval in local_updates.get("tasks", {}).items():
        disk_state["tasks"][tkey] = tval

    disk_state["updated_at"] = now_str()
    tmp_path = STATE_JSON_PATH.with_suffix(".json.tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(disk_state, f, indent=2, ensure_ascii=False)
    os.replace(tmp_path, STATE_JSON_PATH)
    write_human_status(disk_state)
    return disk_state


def ordered_algorithm_names(extra_names):
    seen = set()
    ordered = []
    for name in list(PREFERRED_ALGO_ORDER) + sorted(extra_names):
        if name and name not in seen:
            seen.add(name)
            ordered.append(name)
    return ordered


def format_human_status(state):
    discovered_algos = set(state.get("algorithm_status", {}).keys())
    for t in state.get("tasks", {}).values():
        if t.get("algorithm"):
            discovered_algos.add(t["algorithm"])
    if RESULTS_ROOT.is_dir():
        for d in RESULTS_ROOT.iterdir():
            if d.is_dir() and not d.name.startswith("."):
                discovered_algos.add(d.name)
    algo_list = [
        a for a in ordered_algorithm_names(discovered_algos)
        if a in state.get("algorithm_status", {}) or a in DINO_ALGORITHMS or any(
            t.get("algorithm") == a for t in state.get("tasks", {}).values()
        )
    ]

    lines = [
        "========================================================================",
        f"Comparison Baselines Run Status (All Algorithms, 3-seed) | Updated: {state.get('updated_at')}",
        "========================================================================",
        f"Overall Status   : {state.get('status')}",
    ]
    cur = state.get("current_step")
    if cur:
        lines.append(
            f"Current Step     : algo={cur.get('algorithm')} | stage={cur.get('stage')} | "
            f"dataset={cur.get('dataset')} | shots={cur.get('shots_label')} | since={cur.get('started_at')}"
        )
    inter = state.get("last_interrupted")
    if inter:
        lines.append(
            f"Last Interrupted : algo={inter.get('algorithm')} | stage={inter.get('stage')} | "
            f"dataset={inter.get('dataset')} | shots={inter.get('shots_label')} | "
            f"at={inter.get('time')} | reason={inter.get('reason')}"
        )
    lines.append("")
    lines.append("--- Per-Algorithm Summary ---")
    for algo in algo_list:
        ast = state.get("algorithm_status", {}).get(algo, {})
        tasks_for_algo = [t for t in state.get("tasks", {}).values() if t.get("algorithm") == algo]
        n_done = sum(1 for t in tasks_for_algo if t.get("status") == "done")
        n_fail = sum(1 for t in tasks_for_algo if t.get("status") == "failed")
        n_skip = sum(1 for t in tasks_for_algo if t.get("status") == "skipped")
        lines.append(
            f"  {algo:14s} : status={ast.get('status', 'pending'):10s} | "
            f"done={n_done}, failed={n_fail}, skipped={n_skip}"
            + (f" | error={ast.get('error')}" if ast.get("error") else "")
        )

    failed_tasks = [
        t for t in state.get("tasks", {}).values() if t.get("status") in ("failed", "interrupted")
    ]
    if failed_tasks:
        lines.append("")
        lines.append("--- Failed / Interrupted Steps ---")
        for t in failed_tasks:
            lines.append(
                f"  [{t.get('status').upper()}] {t.get('algorithm')} | stage={t.get('stage')} | "
                f"dataset={t.get('dataset')} | shots={t.get('shots_label')} | err={t.get('error', '')}"
            )
    return "\n".join(lines) + "\n"


def write_human_status(state):
    text = format_human_status(state)
    tmp_txt = STATUS_TXT_PATH.with_suffix(".txt.tmp")
    with open(tmp_txt, "w", encoding="utf-8") as f:
        f.write(text)
    os.replace(tmp_txt, STATUS_TXT_PATH)


def print_status_report(state):
    # Pure read-only print so --status never touches disk while another script runs
    print(format_human_status(state), end="")


def rebuild_summary_tables():
    """Dynamically scan ALL algorithm directories under RESULTS_ROOT and preserve any extra CSV rows."""
    fieldnames = (
        ["algorithm", "dataset", "k_shot", "seeds"]
        + METRICS_ORDER
        + [f"{m}_mean" for m in METRICS_ORDER]
        + [f"{m}_std" for m in METRICS_ORDER]
    )

    # 1) Read any pre-existing non-DINO rows from summary_metrics.csv as a safety net
    preserved_rows = {}
    if SUMMARY_CSV_PATH.is_file():
        try:
            with open(SUMMARY_CSV_PATH, "r", encoding="utf-8", newline="") as f:
                for old_r in csv.DictReader(f):
                    algo_name = old_r.get("algorithm", "")
                    if algo_name and algo_name not in DINO_ALGORITHMS:
                        key = (algo_name, old_r.get("dataset", ""), str(old_r.get("k_shot", "")))
                        preserved_rows[key] = {k: old_r.get(k, "") for k in fieldnames}
        except Exception:
            pass

    # 2) Dynamically scan every algorithm directory under RESULTS_ROOT (including ExperimentV, AdaptCLIP_old, etc.)
    dir_names = []
    if RESULTS_ROOT.is_dir():
        dir_names = [d.name for d in RESULTS_ROOT.iterdir() if d.is_dir() and not d.name.startswith(".")]
    algo_dirs = ordered_algorithm_names(dir_names)

    rows = []
    seen_keys = set()
    for algo_dir_name in algo_dirs:
        algo_dir = RESULTS_ROOT / algo_dir_name
        if not algo_dir.is_dir():
            continue
        # Discover datasets in preferred order + any extra dataset folders
        ds_folders = [d.name for d in algo_dir.iterdir() if d.is_dir() and not d.name.startswith("_")]
        ordered_ds = []
        ds_seen = set()
        for ds in list(ALL_DATASETS) + sorted(ds_folders):
            if ds in ds_folders and ds not in ds_seen:
                ds_seen.add(ds)
                ordered_ds.append(ds)

        for ds in ordered_ds:
            for shot in ALL_SHOTS:
                mpath = algo_dir / ds / f"{shot}shot" / "metrics.json"
                if not mpath.is_file():
                    continue
                try:
                    with open(mpath, "r", encoding="utf-8") as f:
                        data = json.load(f)
                    algo_label = data.get("algorithm") or algo_dir_name
                    mean_m = data.get("mean", {})
                    std_m = data.get("std", {})
                    fmt_m = data.get("mean_std", {})
                    seeds = data.get("seeds", [data.get("seed", 10)])
                    row = {
                        "algorithm": algo_label,
                        "dataset": ds,
                        "k_shot": shot,
                        "seeds": ",".join(str(s) for s in seeds),
                    }
                    for m in METRICS_ORDER:
                        mv = mean_m.get(m, "")
                        sv = std_m.get(m, "")
                        fv = fmt_m.get(m, "")
                        if not fv and isinstance(mv, (int, float)):
                            fv = f"{mv:.1f} ± {float(sv):.1f}" if isinstance(sv, (int, float)) else f"{mv:.1f}"
                        row[m] = fv
                        row[f"{m}_mean"] = mv
                        row[f"{m}_std"] = sv
                    rows.append(row)
                    seen_keys.add((str(algo_label), str(ds), str(shot)))
                except Exception:
                    continue

    # 3) Append any preserved rows not covered by directory scan so nothing is ever lost
    for key, old_row in preserved_rows.items():
        if key not in seen_keys:
            rows.append(old_row)

    RESULTS_ROOT.mkdir(parents=True, exist_ok=True)
    tmp_csv = SUMMARY_CSV_PATH.with_suffix(".csv.tmp")
    with open(tmp_csv, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp_csv, SUMMARY_CSV_PATH)

    md_lines = [
        "# Comparison Algorithms Evaluation Summary (Mean ± Std)",
        "",
        f"- Updated: `{now_str()}`",
        f"- Completed `(algorithm, dataset, k_shot)` entries across all algorithms: **{len(rows)}**",
        "",
        "| Algorithm | Dataset | Shot | Seeds | I-AUROC | I-AP | I-F1max | P-AUROC | P-AP | P-F1max |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in rows:
        vals = [str(r.get(m, "-") or "-") for m in METRICS_ORDER]
        md_lines.append(
            f"| {r['algorithm']} | {r['dataset']} | {r['k_shot']} | {r['seeds']} | "
            + " | ".join(vals)
            + " |"
        )
    tmp_md = SUMMARY_MD_PATH.with_suffix(".md.tmp")
    with open(tmp_md, "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines) + "\n")
    os.replace(tmp_md, SUMMARY_MD_PATH)


# =============================================================================
# Task Plan Builder
# =============================================================================

def make_task_key(algorithm, stage, dataset, shots_label):
    return f"{algorithm}::{stage}::{dataset}::{shots_label}"


def build_algorithm_plan(algorithm, datasets, shots, seeds, anomalydino_res, subspacead_res, subspacead_bs):
    py_exe = ENV_PYTHON[algorithm]
    cwd = REPO_DIR[algorithm]
    algo_out_root = RESULTS_ROOT / algorithm
    plan = []

    shots_str_list = [str(k) for k in shots]
    seeds_str_list = [str(s) for s in seeds]
    shots_label_multi = "shots_" + "_".join(shots_str_list)

    if algorithm == "AnomalyDINO":
        script = cwd / "eval_comparison_anomalydino.py"
        ckpt = WEIGHTS["AnomalyDINO"]["checkpoint"]
        for ds in datasets:
            ds_save_root = algo_out_root / ds
            cmd = [
                str(py_exe),
                str(script),
                "--dataset",
                ds,
                "--data_path",
                str(DATASETS_ROOT / ds),
                "--save_root",
                str(ds_save_root),
                "--model_name",
                "dinov2_vits14",
                "--checkpoint_path",
                str(ckpt),
                "--resolution",
                str(anomalydino_res),
                "--preprocess",
                "agnostic",
                "--shots",
                *shots_str_list,
                "--seeds",
                *seeds_str_list,
            ]
            plan.append(
                {
                    "key": make_task_key(algorithm, "test", ds, shots_label_multi),
                    "algorithm": algorithm,
                    "stage": "test",
                    "dataset": ds,
                    "shots_label": ",".join(shots_str_list),
                    "cmd": cmd,
                    "cwd": str(cwd),
                    "python_exe": py_exe,
                    "required_files": [script, ckpt, DATASETS_ROOT / ds / "meta.json"],
                    "output_artifacts": [ds_save_root / f"{k}shot" / "metrics.json" for k in shots],
                    "error_log": ds_save_root / "error.log",
                }
            )

    elif algorithm == "SubspaceAD":
        script = cwd / "eval_comparison_subspacead.py"
        ckpt_dir = WEIGHTS["SubspaceAD"]["checkpoint_dir"]
        for ds in datasets:
            ds_save_root = algo_out_root / ds
            cmd = [
                str(py_exe),
                str(script),
                "--dataset",
                ds,
                "--data_path",
                str(DATASETS_ROOT / ds),
                "--save_root",
                str(ds_save_root),
                "--checkpoint_dir",
                str(ckpt_dir),
                "--image_res",
                str(subspacead_res),
                "--layers=-12,-13,-14,-15,-16,-17,-18",
                "--aug_count",
                "30",
                "--pca_ev",
                "0.99",
                "--img_score_agg",
                "mtop1p",
                "--batch_size",
                str(subspacead_bs),
                "--shots",
                *shots_str_list,
                "--seeds",
                *seeds_str_list,
            ]
            plan.append(
                {
                    "key": make_task_key(algorithm, "test", ds, shots_label_multi),
                    "algorithm": algorithm,
                    "stage": "test",
                    "dataset": ds,
                    "shots_label": ",".join(shots_str_list),
                    "cmd": cmd,
                    "cwd": str(cwd),
                    "python_exe": py_exe,
                    "required_files": [
                        script,
                        *WEIGHTS["SubspaceAD"]["required_files"],
                        DATASETS_ROOT / ds / "meta.json",
                    ],
                    "output_artifacts": [ds_save_root / f"{k}shot" / "metrics.json" for k in shots],
                    "error_log": ds_save_root / "error.log",
                }
            )
    else:
        raise ValueError(f"Unknown algorithm: {algorithm}")

    return plan


# =============================================================================
# Subprocess Execution Engine
# =============================================================================

def run_subprocess_step(step, expected_seeds):
    py_exe = step["python_exe"]
    if not py_exe.is_file():
        return -1, f"Conda python executable not found: {py_exe}"

    for req in step.get("required_files", []):
        if not Path(req).is_file():
            return -1, f"Required file missing: {req}"

    env = build_conda_subprocess_env(py_exe)
    tail_lines = []

    proc = subprocess.Popen(
        step["cmd"],
        cwd=step["cwd"],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
    )

    try:
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            tail_lines.append(line.rstrip())
            if len(tail_lines) > 60:
                tail_lines.pop(0)
        rc = proc.wait()
    except KeyboardInterrupt:
        try:
            proc.terminate()
            proc.wait(timeout=10)
        except Exception:
            proc.kill()
        raise

    if rc != 0:
        err_log = Path(step["error_log"])
        err_log.parent.mkdir(parents=True, exist_ok=True)
        err_log.write_text("\n".join(tail_lines) + "\n", encoding="utf-8")
        last_err = tail_lines[-1] if tail_lines else f"Exit code {rc}"
        return rc, f"exit_code={rc} | last_line={last_err} | log={err_log}"

    if not step_artifacts_complete(step, expected_seeds):
        missing = [str(p) for p in step["output_artifacts"] if not Path(p).is_file()]
        return -2, f"Process exited 0 but expected artifacts missing/incomplete: {missing or step['output_artifacts']}"

    return 0, ""


def main():
    parser = argparse.ArgumentParser(
        "Run AnomalyDINO & SubspaceAD (Scheme B, 3-seed mean ± std) and merge into shared summary"
    )
    parser.add_argument(
        "--algorithms",
        type=str,
        nargs="+",
        default=DINO_ALGORITHMS,
        choices=DINO_ALGORITHMS,
    )
    parser.add_argument(
        "--datasets",
        type=str,
        nargs="+",
        default=ALL_DATASETS,
        choices=ALL_DATASETS,
    )
    parser.add_argument("--shots", type=int, nargs="+", default=ALL_SHOTS, choices=[1, 2, 4])
    parser.add_argument("--seeds", type=int, nargs="+", default=ALL_SEEDS)
    parser.add_argument("--anomalydino_res", type=int, default=448)
    parser.add_argument("--subspacead_res", type=int, default=672)
    parser.add_argument("--subspacead_bs", type=int, default=2)
    parser.add_argument("--force", action="store_true", help="Re-run even if valid artifacts exist")
    parser.add_argument("--status", action="store_true", help="Print unified 6-algorithm status and exit")
    parser.add_argument("--dry-run", action="store_true", help="Show planned steps without executing")
    args = parser.parse_args()

    RESULTS_ROOT.mkdir(parents=True, exist_ok=True)
    for algo in DINO_ALGORITHMS:
        (RESULTS_ROOT / algo).mkdir(parents=True, exist_ok=True)

    state = load_shared_state()

    if args.status:
        print_status_report(state)
        return

    if args.dry_run:
        print(f"==================== DINO BASELINES DRY RUN PLAN (seeds={args.seeds}) ====================")
        total_steps = 0
        for algo in args.algorithms:
            plan = build_algorithm_plan(
                algo,
                args.datasets,
                args.shots,
                args.seeds,
                args.anomalydino_res,
                args.subspacead_res,
                args.subspacead_bs,
            )
            total_steps += len(plan)
            py_ok = ENV_PYTHON[algo].is_file()
            print(f"\n[{algo}] env={ENV_PYTHON[algo]} (exists={py_ok}) | subprocess_steps={len(plan)}")
            for idx, step in enumerate(plan, 1):
                done_ok = step_artifacts_complete(step, args.seeds)
                tag = "SKIP(done)" if (done_ok and not args.force) else "RUN"
                req_ok = all(Path(r).is_file() for r in step["required_files"])
                print(
                    f"  {idx:02d}. [{tag:10s}] stage={step['stage']:5s} | "
                    f"dataset={step['dataset']:12s} | shots={step['shots_label']:5s} | "
                    f"req_ok={req_ok} | artifacts={len(step['output_artifacts'])}"
                )
        print(f"\nTotal isolated subprocess steps: {total_steps}")
        return

    # Check if previous run of AnomalyDINO / SubspaceAD was interrupted
    cur_prev = state.get("current_step") or {}
    if state.get("status") == "running" and cur_prev.get("algorithm") in DINO_ALGORITHMS:
        prev_key = cur_prev.get("key")
        updates = {
            "last_interrupted": {
                "algorithm": cur_prev.get("algorithm"),
                "stage": cur_prev.get("stage"),
                "dataset": cur_prev.get("dataset"),
                "shots_label": cur_prev.get("shots_label"),
                "time": state.get("updated_at"),
                "reason": "Unexpected crash/termination during previous run",
            }
        }
        if prev_key and prev_key in state["tasks"]:
            t_copy = dict(state["tasks"][prev_key])
            t_copy["status"] = "interrupted"
            updates["tasks"] = {prev_key: t_copy}
        state = merge_and_save_shared_state(updates)
        print(
            f"[RESUME] Previous interruption detected at: {cur_prev.get('algorithm')} | "
            f"dataset={cur_prev.get('dataset')} | shots={cur_prev.get('shots_label')}"
        )

    state = merge_and_save_shared_state({"status": "running"})
    current_step_ref = None

    try:
        for algo in args.algorithms:
            print("\n" + "=" * 76)
            print(f"Starting Algorithm: {algo} (env: {ENV_PYTHON[algo]} | seeds={args.seeds})")
            print("=" * 76)

            if not ENV_PYTHON[algo].is_file():
                err_msg = f"Conda python missing: {ENV_PYTHON[algo]}"
                print(f"[ERROR] {algo}: {err_msg} -> Skipping {algo}, continuing next algorithm.")
                merge_and_save_shared_state(
                    {
                        "algorithm_status": {
                            algo: {"status": "failed", "error": err_msg, "updated_at": now_str()}
                        }
                    }
                )
                continue

            plan = build_algorithm_plan(
                algo,
                args.datasets,
                args.shots,
                args.seeds,
                args.anomalydino_res,
                args.subspacead_res,
                args.subspacead_bs,
            )
            merge_and_save_shared_state(
                {
                    "algorithm_status": {
                        algo: {"status": "running", "error": "", "updated_at": now_str()}
                    }
                }
            )

            algo_failed = False
            for step_idx, step in enumerate(plan):
                key = step["key"]
                if not args.force and step_artifacts_complete(step, args.seeds):
                    merge_and_save_shared_state(
                        {
                            "tasks": {
                                key: {
                                    "algorithm": algo,
                                    "stage": step["stage"],
                                    "dataset": step["dataset"],
                                    "shots_label": step["shots_label"],
                                    "seeds": args.seeds,
                                    "status": "done",
                                    "output_artifacts": [str(p) for p in step["output_artifacts"]],
                                    "updated_at": now_str(),
                                    "note": "Valid artifacts already existed",
                                }
                            }
                        }
                    )
                    print(
                        f"[SKIP] {algo} | dataset={step['dataset']} | "
                        f"shots={step['shots_label']} (already completed for seeds={args.seeds})"
                    )
                    continue

                print(
                    f"\n>>> [{now_str()}] Running {algo} | dataset={step['dataset']} | "
                    f"shots={step['shots_label']} | seeds={args.seeds}"
                )
                current_step_ref = {
                    "key": key,
                    "algorithm": algo,
                    "stage": step["stage"],
                    "dataset": step["dataset"],
                    "shots_label": step["shots_label"],
                    "seeds": args.seeds,
                    "started_at": now_str(),
                }
                task_rec = {
                    "algorithm": algo,
                    "stage": step["stage"],
                    "dataset": step["dataset"],
                    "shots_label": step["shots_label"],
                    "seeds": args.seeds,
                    "status": "running",
                    "started_at": now_str(),
                    "output_artifacts": [str(p) for p in step["output_artifacts"]],
                }
                merge_and_save_shared_state(
                    {"current_step": current_step_ref, "tasks": {key: task_rec}}
                )

                t0 = time.time()
                rc, err_msg = run_subprocess_step(step, args.seeds)
                elapsed = round(time.time() - t0, 2)
                clear_caches()

                if rc == 0:
                    task_rec.update(
                        {
                            "status": "done",
                            "elapsed_sec": elapsed,
                            "finished_at": now_str(),
                            "error": "",
                        }
                    )
                    current_step_ref = None
                    merge_and_save_shared_state({"current_step": None, "tasks": {key: task_rec}})
                    rebuild_summary_tables()
                    print(
                        f"[DONE] {algo} | dataset={step['dataset']} | "
                        f"shots={step['shots_label']} ({elapsed}s) [cache cleared]"
                    )
                else:
                    task_rec.update(
                        {
                            "status": "failed",
                            "elapsed_sec": elapsed,
                            "finished_at": now_str(),
                            "error": err_msg,
                        }
                    )
                    skipped_tasks = {key: task_rec}
                    for rem in plan[step_idx + 1 :]:
                        rem_key = rem["key"]
                        skipped_tasks[rem_key] = {
                            "algorithm": algo,
                            "stage": rem["stage"],
                            "dataset": rem["dataset"],
                            "shots_label": rem["shots_label"],
                            "seeds": args.seeds,
                            "status": "skipped",
                            "updated_at": now_str(),
                            "error": f"Skipped because prior step failed: {key}",
                        }
                    current_step_ref = None
                    merge_and_save_shared_state(
                        {
                            "current_step": None,
                            "tasks": skipped_tasks,
                            "algorithm_status": {
                                algo: {
                                    "status": "failed",
                                    "error": f"Failed at dataset={step['dataset']}, "
                                    f"shots={step['shots_label']}: {err_msg}",
                                    "updated_at": now_str(),
                                }
                            },
                        }
                    )
                    print(
                        f"\n[ALGORITHM SKIPPED] {algo} failed at dataset={step['dataset']}, "
                        f"shots={step['shots_label']}.\n"
                        f"  Detail: {err_msg}\n"
                        f"  Skipping remaining steps of {algo} and continuing to next algorithm...\n"
                    )
                    algo_failed = True
                    break

            if not algo_failed:
                merge_and_save_shared_state(
                    {
                        "algorithm_status": {
                            algo: {"status": "done", "error": "", "updated_at": now_str()}
                        }
                    }
                )

        latest = load_shared_state()
        any_failed = any(
            v.get("status") == "failed" for v in latest.get("algorithm_status", {}).values()
        )
        final_state = merge_and_save_shared_state(
            {"status": "completed_with_errors" if any_failed else "completed", "current_step": None}
        )
        rebuild_summary_tables()
        print("\nAnomalyDINO & SubspaceAD pipeline finished.")
        print_status_report(final_state)

    except KeyboardInterrupt:
        cur = current_step_ref or {}
        updates = {
            "status": "interrupted",
            "current_step": None,
            "last_interrupted": {
                "algorithm": cur.get("algorithm"),
                "stage": cur.get("stage"),
                "dataset": cur.get("dataset"),
                "shots_label": cur.get("shots_label"),
                "time": now_str(),
                "reason": "KeyboardInterrupt (Ctrl+C)",
            },
        }
        if cur.get("key"):
            updates["tasks"] = {
                cur["key"]: {
                    "algorithm": cur.get("algorithm"),
                    "stage": cur.get("stage"),
                    "dataset": cur.get("dataset"),
                    "shots_label": cur.get("shots_label"),
                    "seeds": args.seeds,
                    "status": "interrupted",
                    "error": "KeyboardInterrupt",
                    "updated_at": now_str(),
                }
            }
        final_state = merge_and_save_shared_state(updates)
        rebuild_summary_tables()
        print("\n[INTERRUPTED BY USER]")
        print_status_report(final_state)
        sys.exit(130)


if __name__ == "__main__":
    main()
