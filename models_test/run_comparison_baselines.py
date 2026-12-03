r"""Scheme-B multi-environment orchestrator for 4 comparison FSAD baselines (3-seed mean ± std).

Runs all 4 comparison algorithms sequentially in their respective Conda
environments via subprocess (no manual VSCode environment switching needed):
  1. AdaptCLIP    -> E:\env\miniconda\Hold_temporarily\envs\Adaptclip\python.exe
  2. WinCLIP+     -> E:\env\miniconda\envs\winclip+\python.exe
  3. AnomalyCLIP+ -> E:\env\miniconda\envs\AnomalyCLIP\python.exe
  4. InCTRL       -> E:\env\miniconda\envs\InCTRL\python.exe

Protocol (Scheme B - 100% mathematically exact feature reuse):
  - 8 datasets under E:\projects\datasets:
      mvtec, Visa, BTAD, MPDD, SDD, DTD, part_glass, Power_box
  - Few-shot settings: 1 / 2 / 4-shot × 3 seeds (10 / 20 / 30) -> mean ± std (ddof=1)
  - 6 metrics: I-AUROC, I-AP, I-F1max, P-AUROC, P-AP, P-F1max
  - Cross-dataset weight rule:
      * mvtec -> checkpoint trained on VisA (except training-free WinCLIP+)
      * other 7 datasets -> checkpoint trained on MVTec
  - Streaming reuse granularity:
      * AdaptCLIP / WinCLIP+ / AnomalyCLIP+: 1 child process per dataset
        (1 query-feature pass reused across all 9 (1/2/4-shot × 10/20/30) combos)
      * InCTRL: trains missing 1-shot checkpoints first (MVTec & VisA), then
        1 child process per (dataset, k_shot) reusing query features across 3 seeds
  - Cache cleanup: every step runs in an isolated child process so GPU VRAM &
    RAM are 100% reclaimed upon exit.
  - Fault tolerance & resume:
      * Persists exact progress to run_state.json + run_status.txt after every step.
      * If interrupted (Ctrl+C / crash), re-running shows the exact stopping point
        and resumes cleanly from completed artifacts.
      * If a single algorithm fails, records the failure and skips the rest of
        that algorithm so remaining algorithms still finish.

Usage examples:
  python models_test/run_comparison_baselines.py --status
  python models_test/run_comparison_baselines.py --dry-run
  python models_test/run_comparison_baselines.py
  python models_test/run_comparison_baselines.py --datasets part_glass --shots 1 2 4 --seeds 10 20 30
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
ALL_ALGORITHMS = ["AdaptCLIP", "WinCLIP+", "AnomalyCLIP+", "InCTRL", "ExperimentV"]
METRICS_ORDER = ["I-AUROC", "I-AP", "I-F1max", "P-AUROC", "P-AP", "P-F1max"]

ENV_PYTHON = {
    "AdaptCLIP": Path(r"E:\env\miniconda\Hold_temporarily\envs\Adaptclip\python.exe"),
    "WinCLIP+": Path(r"E:\env\miniconda\envs\winclip+\python.exe"),
    "AnomalyCLIP+": Path(r"E:\env\miniconda\envs\AnomalyCLIP\python.exe"),
    "InCTRL": Path(r"E:\env\miniconda\envs\InCTRL\python.exe"),
    "ExperimentV": Path(r"E:\env\miniconda\Hold_temporarily\envs\Adaptclip\python.exe"),
}

REPO_DIR = {
    "AdaptCLIP": Path(r"E:\projects\FSAD\AdaptCLIP_old"),
    "WinCLIP+": Path(r"E:\projects\FSAD\WinCLIP+"),
    "AnomalyCLIP+": Path(r"E:\projects\FSAD\AnomalyCLIP"),
    "InCTRL": Path(r"E:\projects\FSAD\InCTRL"),
    "ExperimentV": Path(r"E:\projects\FSAD\AdaptCLIP_old"),
}

WEIGHTS = {
    "AdaptCLIP": {
        "train_on_visa": Path(r"E:\projects\FSAD\AdaptCLIP\checkpoint\Visa\epoch_15.pth"),
        "train_on_mvtec": Path(
            r"E:\projects\FSAD\AdaptCLIP_old\checkpoint\mvtec_three_adapters_ctx_seed10\epoch_15.pth"
        ),
        "pretrained_backbone": Path(
            r"E:\projects\FSAD\AdaptCLIP\checkpoint\train_base\ViT-L-14-336px.pt"
        ),
    },
    "WinCLIP+": {
        "pretrained": Path(
            r"E:\projects\FSAD\WinCLIP+\weights\vit_b_16_plus_240-laion400m_e31-8fb26589.pt"
        ),
    },
    "AnomalyCLIP+": {
        "train_on_visa": Path(
            r"E:\projects\FSAD\AnomalyCLIP\checkpoints\9_12_4_multiscale\epoch_15.pth"
        ),
        "train_on_mvtec": Path(
            r"E:\projects\FSAD\AnomalyCLIP\checkpoints\9_12_4_multiscale_visa\epoch_15.pth"
        ),
    },
    "InCTRL": {
        "train_on_visa": {
            1: Path(r"E:\projects\FSAD\InCTRL\weight\trained_on_visa\1\checkpoint.pyth"),
            2: Path(r"E:\projects\FSAD\InCTRL\weight\trained_on_visa\2\checkpoint.pyth"),
            4: Path(r"E:\projects\FSAD\InCTRL\weight\trained_on_visa\4\checkpoint.pyth"),
        },
        "train_on_mvtec": {
            1: Path(
                r"E:\projects\FSAD\InCTRL\weight\trained_on_mvtecad\checkpoints\1\checkpoint.pyth"
            ),
            2: Path(
                r"E:\projects\FSAD\InCTRL\weight\trained_on_mvtecad\checkpoints\2\checkpoint.pyth"
            ),
            4: Path(
                r"E:\projects\FSAD\InCTRL\weight\trained_on_mvtecad\checkpoints\4\checkpoint.pyth"
            ),
        },
        "backbone": Path(
            r"E:\projects\FSAD\InCTRL\weight\vit_b_16_plus_240-laion400m_e32-699c4b84.pt"
        ),
        "fallback_backbone_ckpt": Path(
            r"E:\projects\FSAD\InCTRL\weight\trained_on_mvtecad\checkpoints\2\checkpoint.pyth"
        ),
    },
    "ExperimentV": {
        "pretrained_backbone": Path(
            r"E:\projects\FSAD\AdaptCLIP\checkpoint\train_base\ViT-L-14-336px.pt"
        ),
        "dino_checkpoint": Path(
            r"E:\projects\FSAD\AdaptCLIP_old\checkpoint\DINOV2\dinov2_vitl14_reg4_pretrain.pth"
        ),
        "train_on_mvtec": {
            "H": Path(r"E:\projects\FSAD\AdaptCLIP_old\results\train_rma_scratch_new\mvtec_seed10\best.pth"),
            "O": Path(r"E:\projects\FSAD\AdaptCLIP_old\results\train_pqa_cra_fresh\mvtec_seed10\best.pth"),
            "P": Path(r"E:\projects\FSAD\AdaptCLIP_old\results\train_five_adapters_scratch\mvtec_seed10\best.pth"),
        },
        "train_on_visa": {
            "H": Path(r"E:\projects\FSAD\AdaptCLIP_old\results\train_rma_scratch_new\visa_seed10\best.pth"),
            "O": Path(r"E:\projects\FSAD\AdaptCLIP_old\results\train_pqa_cra_fresh\visa_seed10\best.pth"),
            "P": Path(r"E:\projects\FSAD\AdaptCLIP_old\results\train_five_adapters_scratch\visa_seed10\best.pth"),
        },
    },
}

STATE_JSON_PATH = RESULTS_ROOT / "run_state.json"
STATUS_TXT_PATH = RESULTS_ROOT / "run_status.txt"
SUMMARY_CSV_PATH = RESULTS_ROOT / "summary_metrics.csv"
SUMMARY_MD_PATH = RESULTS_ROOT / "summary_metrics.md"


# =============================================================================
# Helpers: Environment, Artifact Validation, State Persistence, Summary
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
    """Verify a test metrics.json exists and covers all requested seeds."""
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
    if step["stage"] == "train":
        return all(Path(p).is_file() for p in step["output_artifacts"])
    return all(metrics_artifact_valid(Path(p), expected_seeds) for p in step["output_artifacts"])


def load_state():
    if STATE_JSON_PATH.is_file():
        try:
            with open(STATE_JSON_PATH, "r", encoding="utf-8") as f:
                return json.load(f)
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


def save_state(state):
    RESULTS_ROOT.mkdir(parents=True, exist_ok=True)
    state["updated_at"] = now_str()
    tmp_path = STATE_JSON_PATH.with_suffix(".json.tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2, ensure_ascii=False)
    os.replace(tmp_path, STATE_JSON_PATH)
    write_human_status(state)


def write_human_status(state):
    lines = [
        "========================================================================",
        f"Comparison Baselines Run Status (Scheme B, 3-seed) | Updated: {state.get('updated_at')}",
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
    for algo in ALL_ALGORITHMS:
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

    with open(STATUS_TXT_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def print_status_report(state):
    write_human_status(state)
    print(STATUS_TXT_PATH.read_text(encoding="utf-8"))


def rebuild_summary_tables():
    """Collect all metrics.json files and write CSV (mean/std/formatted) + Markdown (mean ± std)."""
    rows = []
    for algo in ALL_ALGORITHMS:
        algo_dir = RESULTS_ROOT / algo
        if not algo_dir.is_dir():
            continue
        for ds in ALL_DATASETS:
            for shot in ALL_SHOTS:
                mpath = algo_dir / ds / f"{shot}shot" / "metrics.json"
                if not mpath.is_file():
                    continue
                try:
                    with open(mpath, "r", encoding="utf-8") as f:
                        data = json.load(f)
                    mean_m = data.get("mean", {})
                    std_m = data.get("std", {})
                    fmt_m = data.get("mean_std", {})
                    seeds = data.get("seeds", [data.get("seed", 10)])
                    row = {
                        "algorithm": algo,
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
                except Exception:
                    continue

    RESULTS_ROOT.mkdir(parents=True, exist_ok=True)
    fieldnames = (
        ["algorithm", "dataset", "k_shot", "seeds"]
        + METRICS_ORDER
        + [f"{m}_mean" for m in METRICS_ORDER]
        + [f"{m}_std" for m in METRICS_ORDER]
    )
    with open(SUMMARY_CSV_PATH, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    md_lines = [
        "# Comparison Algorithms Evaluation Summary (Mean ± Std)",
        "",
        f"- Updated: `{now_str()}`",
        f"- Completed `(algorithm, dataset, k_shot)` entries: **{len(rows)}**",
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
    with open(SUMMARY_MD_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines) + "\n")


# =============================================================================
# Task Plan Builder (Scheme B)
# =============================================================================

def make_task_key(algorithm, stage, dataset, shots_label):
    return f"{algorithm}::{stage}::{dataset}::{shots_label}"


def build_algorithm_plan(algorithm, datasets, shots, seeds, train_seed, inctrl_epochs, inctrl_steps):
    py_exe = ENV_PYTHON[algorithm]
    cwd = REPO_DIR[algorithm]
    algo_out_root = RESULTS_ROOT / algorithm
    plan = []

    shots_str_list = [str(k) for k in shots]
    seeds_str_list = [str(s) for s in seeds]
    shots_label_multi = "shots_" + "_".join(shots_str_list)

    if algorithm == "AdaptCLIP":
        script = cwd / "eval_comparison_adaptclip.py"
        for ds in datasets:
            ckpt = (
                WEIGHTS["AdaptCLIP"]["train_on_visa"]
                if ds.lower() == "mvtec"
                else WEIGHTS["AdaptCLIP"]["train_on_mvtec"]
            )
            ds_save_root = algo_out_root / ds
            cmd = [
                str(py_exe),
                str(script),
                "--dataset",
                ds,
                "--test_data_path",
                str(DATASETS_ROOT / ds),
                "--save_root",
                str(ds_save_root),
                "--checkpoint_path",
                str(ckpt),
                "--pretrained_model",
                str(WEIGHTS["AdaptCLIP"]["pretrained_backbone"]),
                "--shots",
                *shots_str_list,
                "--seeds",
                *seeds_str_list,
                "--batch_size",
                "8",
                "--pq_context",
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
                        ckpt,
                        WEIGHTS["AdaptCLIP"]["pretrained_backbone"],
                        DATASETS_ROOT / ds / "meta.json",
                    ],
                    "output_artifacts": [ds_save_root / f"{k}shot" / "metrics.json" for k in shots],
                    "error_log": ds_save_root / "error.log",
                }
            )

    elif algorithm == "WinCLIP+":
        script = cwd / "eval_comparison_winclip.py"
        pretrained = WEIGHTS["WinCLIP+"]["pretrained"]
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
                "--pretrained",
                str(pretrained),
                "--shots",
                *shots_str_list,
                "--seeds",
                *seeds_str_list,
                "--batch_size",
                "16",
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
                    "required_files": [script, pretrained, DATASETS_ROOT / ds / "meta.json"],
                    "output_artifacts": [ds_save_root / f"{k}shot" / "metrics.json" for k in shots],
                    "error_log": ds_save_root / "error.log",
                }
            )

    elif algorithm == "AnomalyCLIP+":
        script = cwd / "eval_comparison_anomalyclip_plus.py"
        for ds in datasets:
            ckpt = (
                WEIGHTS["AnomalyCLIP+"]["train_on_visa"]
                if ds.lower() == "mvtec"
                else WEIGHTS["AnomalyCLIP+"]["train_on_mvtec"]
            )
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
                "--checkpoint_path",
                str(ckpt),
                "--shots",
                *shots_str_list,
                "--seeds",
                *seeds_str_list,
                "--batch_size",
                "8",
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

    elif algorithm == "InCTRL":
        script = cwd / "train_and_eval_comparison_inctrl.py"
        need_mvtec_source = any(ds.lower() != "mvtec" for ds in datasets)
        need_visa_source = any(ds.lower() == "mvtec" for ds in datasets)

        # 1) Train any missing shot checkpoints first
        for k in shots:
            if need_mvtec_source:
                ckpt_mvtec = WEIGHTS["InCTRL"]["train_on_mvtec"][k]
                if not ckpt_mvtec.is_file():
                    train_log_dir = algo_out_root / "_train_logs" / f"trained_on_mvtec_{k}shot"
                    cmd = [
                        str(py_exe),
                        str(script),
                        "--mode",
                        "train",
                        "--train_dataset",
                        "mvtec",
                        "--train_data_path",
                        str(DATASETS_ROOT / "mvtec"),
                        "--k_shot",
                        str(k),
                        "--seed",
                        str(train_seed),
                        "--epochs",
                        str(inctrl_epochs),
                        "--steps_per_epoch",
                        str(inctrl_steps),
                        "--backbone_path",
                        str(WEIGHTS["InCTRL"]["backbone"]),
                        "--fallback_backbone_ckpt",
                        str(WEIGHTS["InCTRL"]["fallback_backbone_ckpt"]),
                        "--output_ckpt",
                        str(ckpt_mvtec),
                        "--save_dir",
                        str(train_log_dir),
                    ]
                    plan.append(
                        {
                            "key": make_task_key(algorithm, "train", "mvtec_source", f"{k}shot"),
                            "algorithm": algorithm,
                            "stage": "train",
                            "dataset": "mvtec_source",
                            "shots_label": str(k),
                            "cmd": cmd,
                            "cwd": str(cwd),
                            "python_exe": py_exe,
                            "required_files": [script, DATASETS_ROOT / "mvtec" / "meta.json"],
                            "output_artifacts": [ckpt_mvtec],
                            "error_log": train_log_dir / "error.log",
                        }
                    )

            if need_visa_source:
                ckpt_visa = WEIGHTS["InCTRL"]["train_on_visa"][k]
                if not ckpt_visa.is_file():
                    train_log_dir = algo_out_root / "_train_logs" / f"trained_on_visa_{k}shot"
                    cmd = [
                        str(py_exe),
                        str(script),
                        "--mode",
                        "train",
                        "--train_dataset",
                        "Visa",
                        "--train_data_path",
                        str(DATASETS_ROOT / "Visa"),
                        "--k_shot",
                        str(k),
                        "--seed",
                        str(train_seed),
                        "--epochs",
                        str(inctrl_epochs),
                        "--steps_per_epoch",
                        str(inctrl_steps),
                        "--backbone_path",
                        str(WEIGHTS["InCTRL"]["backbone"]),
                        "--fallback_backbone_ckpt",
                        str(WEIGHTS["InCTRL"]["fallback_backbone_ckpt"]),
                        "--output_ckpt",
                        str(ckpt_visa),
                        "--save_dir",
                        str(train_log_dir),
                    ]
                    plan.append(
                        {
                            "key": make_task_key(algorithm, "train", "Visa_source", f"{k}shot"),
                            "algorithm": algorithm,
                            "stage": "train",
                            "dataset": "Visa_source",
                            "shots_label": str(k),
                            "cmd": cmd,
                            "cwd": str(cwd),
                            "python_exe": py_exe,
                            "required_files": [script, DATASETS_ROOT / "Visa" / "meta.json"],
                            "output_artifacts": [ckpt_visa],
                            "error_log": train_log_dir / "error.log",
                        }
                    )

        # 2) Test steps: per (dataset, k_shot), reusing query features across all 3 seeds
        for ds in datasets:
            for k in shots:
                ckpt = (
                    WEIGHTS["InCTRL"]["train_on_visa"][k]
                    if ds.lower() == "mvtec"
                    else WEIGHTS["InCTRL"]["train_on_mvtec"][k]
                )
                save_dir = algo_out_root / ds / f"{k}shot"
                cmd = [
                    str(py_exe),
                    str(script),
                    "--mode",
                    "test",
                    "--dataset",
                    ds,
                    "--data_path",
                    str(DATASETS_ROOT / ds),
                    "--save_dir",
                    str(save_dir),
                    "--checkpoint_path",
                    str(ckpt),
                    "--k_shot",
                    str(k),
                    "--seeds",
                    *seeds_str_list,
                    "--batch_size",
                    "16",
                ]
                plan.append(
                    {
                        "key": make_task_key(algorithm, "test", ds, f"{k}shot"),
                        "algorithm": algorithm,
                        "stage": "test",
                        "dataset": ds,
                        "shots_label": str(k),
                        "cmd": cmd,
                        "cwd": str(cwd),
                        "python_exe": py_exe,
                        "required_files": [script, DATASETS_ROOT / ds / "meta.json"],
                        "required_runtime_ckpt": ckpt,
                        "output_artifacts": [save_dir / "metrics.json"],
                        "error_log": save_dir / "error.log",
                    }
                )

    elif algorithm == "ExperimentV":
        train_script = cwd / "models_test" / "train_experiment_v_visa.py"
        eval_script = cwd / "models_test" / "eval_comparison_experiment_v.py"
        backbone = WEIGHTS["ExperimentV"]["pretrained_backbone"]
        dino_ckpt = WEIGHTS["ExperimentV"]["dino_checkpoint"]
        need_visa_source = any(ds.lower() == "mvtec" for ds in datasets)

        # 1) Train VisA-source H -> O -> P weights first (each in an isolated subprocess)
        if need_visa_source:
            for st in ("H", "O", "P"):
                ckpt_visa = WEIGHTS["ExperimentV"]["train_on_visa"][st]
                complete_flag = ckpt_visa.parent / "train_complete.flag"
                train_log_dir = algo_out_root / "_train_logs" / f"visa_stage_{st}"
                cmd = [
                    str(py_exe),
                    str(train_script),
                    "--stage",
                    st,
                    "--visa_data_path",
                    str(DATASETS_ROOT / "Visa"),
                    "--pretrained_model",
                    str(backbone),
                    "--seed",
                    str(train_seed),
                ]
                plan.append(
                    {
                        "key": make_task_key(algorithm, "train", "Visa_source", f"stage_{st}"),
                        "algorithm": algorithm,
                        "stage": "train",
                        "dataset": "Visa_source",
                        "shots_label": f"stage_{st}",
                        "cmd": cmd,
                        "cwd": str(cwd),
                        "python_exe": py_exe,
                        "required_files": [train_script, backbone, DATASETS_ROOT / "Visa" / "meta.json"],
                        "output_artifacts": [ckpt_visa, complete_flag],
                        "error_log": train_log_dir / "error.log",
                    }
                )

        # 2) Test steps: mvtec first (VisA-trained weights), then other datasets (MVTec-trained weights)
        ordered_datasets = sorted(datasets, key=lambda d: (0 if d.lower() == "mvtec" else 1))
        for ds in ordered_datasets:
            is_mvtec = ds.lower() == "mvtec"
            ckpts = (
                WEIGHTS["ExperimentV"]["train_on_visa"]
                if is_mvtec
                else WEIGHTS["ExperimentV"]["train_on_mvtec"]
            )
            ds_save_root = algo_out_root / ds
            cmd = [
                str(py_exe),
                str(eval_script),
                "--dataset",
                ds,
                "--test_data_path",
                str(DATASETS_ROOT / ds),
                "--save_root",
                str(ds_save_root),
                "--h_checkpoint",
                str(ckpts["H"]),
                "--o_checkpoint",
                str(ckpts["O"]),
                "--p_checkpoint",
                str(ckpts["P"]),
                "--pretrained_model",
                str(backbone),
                "--dino_checkpoint",
                str(dino_ckpt),
                "--shots",
                *shots_str_list,
                "--seeds",
                *seeds_str_list,
                "--batch_size",
                "8",
                "--query_chunk_size",
                "16",
            ]
            req_files = [eval_script, backbone, dino_ckpt, DATASETS_ROOT / ds / "meta.json"]
            step_dict = {
                "key": make_task_key(algorithm, "test", ds, shots_label_multi),
                "algorithm": algorithm,
                "stage": "test",
                "dataset": ds,
                "shots_label": ",".join(shots_str_list),
                "cmd": cmd,
                "cwd": str(cwd),
                "python_exe": py_exe,
                "required_files": req_files if is_mvtec else [*req_files, ckpts["H"], ckpts["O"], ckpts["P"]],
                "output_artifacts": [ds_save_root / f"{k}shot" / "metrics.json" for k in shots],
                "error_log": ds_save_root / "error.log",
            }
            if is_mvtec:
                step_dict["required_runtime_ckpts"] = [ckpts["H"], ckpts["O"], ckpts["P"]]
            plan.append(step_dict)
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

    runtime_ckpt = step.get("required_runtime_ckpt")
    if runtime_ckpt and not Path(runtime_ckpt).is_file():
        return -1, f"Required checkpoint missing before test: {runtime_ckpt}"

    for runtime_c in step.get("required_runtime_ckpts", []):
        if not Path(runtime_c).is_file():
            return -1, f"Required checkpoint missing before test: {runtime_c}"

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
        return -2, f"Process exited 0 but expected artifacts missing or seed-incomplete: {missing or step['output_artifacts']}"

    return 0, ""


def main():
    parser = argparse.ArgumentParser("Run 4 FSAD comparison baselines (Scheme B, 3-seed mean ± std)")
    parser.add_argument(
        "--algorithms",
        type=str,
        nargs="+",
        default=ALL_ALGORITHMS,
        choices=ALL_ALGORITHMS,
    )
    parser.add_argument(
        "--datasets",
        type=str,
        nargs="+",
        default=ALL_DATASETS,
        choices=ALL_DATASETS,
    )
    parser.add_argument(
        "--shots",
        type=int,
        nargs="+",
        default=ALL_SHOTS,
        choices=[1, 2, 4],
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=ALL_SEEDS,
        help="Evaluation seeds for k-shot normal prompt sampling (default: 10 20 30)",
    )
    parser.add_argument("--train_seed", type=int, default=10, help="Training seed for InCTRL 1-shot")
    parser.add_argument("--inctrl_epochs", type=int, default=10)
    parser.add_argument("--inctrl_steps", type=int, default=100)
    parser.add_argument("--force", action="store_true", help="Re-run even if valid artifacts exist")
    parser.add_argument("--status", action="store_true", help="Show progress / interruption point and exit")
    parser.add_argument("--dry-run", action="store_true", help="Show planned steps without executing")
    args = parser.parse_args()

    RESULTS_ROOT.mkdir(parents=True, exist_ok=True)
    for algo in ALL_ALGORITHMS:
        (RESULTS_ROOT / algo).mkdir(parents=True, exist_ok=True)

    state = load_state()

    if args.status:
        print_status_report(state)
        return

    if state.get("status") == "running" and state.get("current_step"):
        prev = state["current_step"]
        state["last_interrupted"] = {
            "algorithm": prev.get("algorithm"),
            "stage": prev.get("stage"),
            "dataset": prev.get("dataset"),
            "shots_label": prev.get("shots_label"),
            "time": state.get("updated_at"),
            "reason": "Unexpected crash/termination during previous run",
        }
        prev_key = prev.get("key")
        if prev_key and prev_key in state["tasks"]:
            state["tasks"][prev_key]["status"] = "interrupted"
        print(
            f"[RESUME] Detected previous unexpected interruption at: "
            f"{prev.get('algorithm')} | stage={prev.get('stage')} | "
            f"dataset={prev.get('dataset')} | shots={prev.get('shots_label')}"
        )
    elif state.get("last_interrupted"):
        inter = state["last_interrupted"]
        print(
            f"[RESUME] Last interrupted at: {inter.get('algorithm')} | stage={inter.get('stage')} | "
            f"dataset={inter.get('dataset')} | shots={inter.get('shots_label')} ({inter.get('reason')})"
        )

    if args.dry_run:
        print(f"==================== SCHEME-B DRY RUN PLAN (seeds={args.seeds}) ====================")
        total_steps = 0
        for algo in args.algorithms:
            plan = build_algorithm_plan(
                algo,
                args.datasets,
                args.shots,
                args.seeds,
                args.train_seed,
                args.inctrl_epochs,
                args.inctrl_steps,
            )
            total_steps += len(plan)
            py_ok = ENV_PYTHON[algo].is_file()
            print(f"\n[{algo}] env={ENV_PYTHON[algo]} (exists={py_ok}) | subprocess_steps={len(plan)}")
            for idx, step in enumerate(plan, 1):
                done_ok = step_artifacts_complete(step, args.seeds)
                tag = "SKIP(done)" if (done_ok and not args.force) else "RUN"
                print(
                    f"  {idx:02d}. [{tag:10s}] stage={step['stage']:5s} | "
                    f"dataset={step['dataset']:12s} | shots={step['shots_label']:5s} | "
                    f"artifacts={len(step['output_artifacts'])}"
                )
        print(f"\nTotal isolated subprocess steps: {total_steps}")
        return

    state["status"] = "running"
    save_state(state)

    try:
        for algo in args.algorithms:
            print("\n" + "=" * 76)
            print(f"Starting Algorithm: {algo} (env: {ENV_PYTHON[algo]} | seeds={args.seeds})")
            print("=" * 76)

            if not ENV_PYTHON[algo].is_file():
                err_msg = f"Conda python missing: {ENV_PYTHON[algo]}"
                print(f"[ERROR] {algo}: {err_msg} -> Skipping {algo}, continuing next algorithm.")
                state["algorithm_status"][algo] = {
                    "status": "failed",
                    "error": err_msg,
                    "updated_at": now_str(),
                }
                save_state(state)
                continue

            plan = build_algorithm_plan(
                algo,
                args.datasets,
                args.shots,
                args.seeds,
                args.train_seed,
                args.inctrl_epochs,
                args.inctrl_steps,
            )
            state["algorithm_status"][algo] = {
                "status": "running",
                "error": "",
                "updated_at": now_str(),
            }
            save_state(state)

            algo_failed = False
            for step_idx, step in enumerate(plan):
                key = step["key"]
                if not args.force and step_artifacts_complete(step, args.seeds):
                    if state["tasks"].get(key, {}).get("status") != "done":
                        state["tasks"][key] = {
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
                        save_state(state)
                    print(
                        f"[SKIP] {algo} | stage={step['stage']} | dataset={step['dataset']} | "
                        f"shots={step['shots_label']} (already completed for seeds={args.seeds})"
                    )
                    continue

                print(
                    f"\n>>> [{now_str()}] Running {algo} | stage={step['stage']} | "
                    f"dataset={step['dataset']} | shots={step['shots_label']} | seeds={args.seeds}"
                )
                state["current_step"] = {
                    "key": key,
                    "algorithm": algo,
                    "stage": step["stage"],
                    "dataset": step["dataset"],
                    "shots_label": step["shots_label"],
                    "seeds": args.seeds,
                    "started_at": now_str(),
                }
                state["tasks"][key] = {
                    "algorithm": algo,
                    "stage": step["stage"],
                    "dataset": step["dataset"],
                    "shots_label": step["shots_label"],
                    "seeds": args.seeds,
                    "status": "running",
                    "started_at": now_str(),
                    "output_artifacts": [str(p) for p in step["output_artifacts"]],
                }
                save_state(state)

                t0 = time.time()
                rc, err_msg = run_subprocess_step(step, args.seeds)
                elapsed = round(time.time() - t0, 2)
                clear_caches()

                if rc == 0:
                    state["tasks"][key].update(
                        {
                            "status": "done",
                            "elapsed_sec": elapsed,
                            "finished_at": now_str(),
                            "error": "",
                        }
                    )
                    state["current_step"] = None
                    save_state(state)
                    if step["stage"] == "test":
                        rebuild_summary_tables()
                    print(
                        f"[DONE] {algo} | stage={step['stage']} | dataset={step['dataset']} | "
                        f"shots={step['shots_label']} ({elapsed}s) [cache cleared]"
                    )
                else:
                    state["tasks"][key].update(
                        {
                            "status": "failed",
                            "elapsed_sec": elapsed,
                            "finished_at": now_str(),
                            "error": err_msg,
                        }
                    )
                    for rem in plan[step_idx + 1 :]:
                        rem_key = rem["key"]
                        if state["tasks"].get(rem_key, {}).get("status") != "done":
                            state["tasks"][rem_key] = {
                                "algorithm": algo,
                                "stage": rem["stage"],
                                "dataset": rem["dataset"],
                                "shots_label": rem["shots_label"],
                                "seeds": args.seeds,
                                "status": "skipped",
                                "updated_at": now_str(),
                                "error": f"Skipped because prior step failed: {key}",
                            }
                    state["algorithm_status"][algo] = {
                        "status": "failed",
                        "error": f"Failed at stage={step['stage']}, dataset={step['dataset']}, "
                        f"shots={step['shots_label']}: {err_msg}",
                        "updated_at": now_str(),
                    }
                    state["current_step"] = None
                    save_state(state)
                    print(
                        f"\n[ALGORITHM SKIPPED] {algo} failed at stage={step['stage']}, "
                        f"dataset={step['dataset']}, shots={step['shots_label']}.\n"
                        f"  Detail: {err_msg}\n"
                        f"  Skipping remaining steps of {algo} and continuing to next algorithm...\n"
                    )
                    algo_failed = True
                    break

            if not algo_failed:
                state["algorithm_status"][algo] = {
                    "status": "done",
                    "error": "",
                    "updated_at": now_str(),
                }
                save_state(state)

        any_failed = any(
            v.get("status") == "failed" for v in state.get("algorithm_status", {}).values()
        )
        state["status"] = "completed_with_errors" if any_failed else "completed"
        state["current_step"] = None
        save_state(state)
        rebuild_summary_tables()
        print("\nAll scheduled algorithms finished.")
        print_status_report(state)

    except KeyboardInterrupt:
        cur = state.get("current_step") or {}
        if cur.get("key") and cur["key"] in state["tasks"]:
            state["tasks"][cur["key"]]["status"] = "interrupted"
            state["tasks"][cur["key"]]["error"] = "KeyboardInterrupt"
        state["last_interrupted"] = {
            "algorithm": cur.get("algorithm"),
            "stage": cur.get("stage"),
            "dataset": cur.get("dataset"),
            "shots_label": cur.get("shots_label"),
            "time": now_str(),
            "reason": "KeyboardInterrupt (Ctrl+C)",
        }
        state["status"] = "interrupted"
        state["current_step"] = None
        save_state(state)
        rebuild_summary_tables()
        print("\n[INTERRUPTED BY USER]")
        print_status_report(state)
        sys.exit(130)


if __name__ == "__main__":
    main()
