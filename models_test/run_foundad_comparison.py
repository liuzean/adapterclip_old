r"""Unified train+eval orchestrator for FoundAD (ICLR 2026, 3-seed mean ± std).

Designed to be launched directly from the workspace root (E:\projects\FSAD\AdaptCLIP_old)
under the current Adaptclip (3.10.20) VSCode environment WITHOUT manual environment
switching. Internally invokes FoundAD training & evaluation in isolated subprocesses
using the Conda environment:
  E:\env\miniconda\Hold_temporarily\envs\DictAS_SubspaceAD_AnomalyDINO\python.exe

Protocol:
  - Algorithm: FoundAD (frozen DINOv2-ViT-L/14 + 6-layer ViT Manifold Predictor)
      * Backbone weight: E:\projects\FSAD\FoundAD\checkpoints\dinov2_vitl14_pretrain.pth
      * Predictor ckpts: E:\projects\FSAD\FoundAD\checkpoints\comparison_predictors\<dataset>\<k>shot_seed<s>\
  - 8 datasets under E:\projects\datasets (read via meta.json):
      mvtec, Visa, BTAD, MPDD, SDD, DTD, part_glass, Power_box
  - 1 / 2 / 4-shot × 3 seeds (10 / 20 / 30) -> 6 metrics mean ± std (ddof=1)
  - Per dataset, runs sequentially:
      Stage 1 (train): trains all (k_shot, seed) manifold predictors (resume-safe)
      Stage 2 (test) : Scheme-B single-pass test feature extraction reused across
                       all 9 trained predictors -> saves 1shot/2shot/4shot metrics
  - Results saved under the shared comparison directory:
      E:\projects\FSAD\AdaptCLIP_old\Reference\comparison-algorithm_results\FoundAD
  - Safely merges progress & summary tables into the shared:
      * run_state.json
      * run_status.txt
      * summary_metrics.csv
      * summary_metrics.md
    preserving ALL existing algorithms (AdaptCLIP, WinCLIP+, AnomalyCLIP+, InCTRL,
    ExperimentV, AdaptCLIP_old, AnomalyDINO, SubspaceAD, etc.)!

Usage examples:
  python models_test/run_foundad_comparison.py --status
  python models_test/run_foundad_comparison.py --dry-run
  python models_test/run_foundad_comparison.py
  python models_test/run_foundad_comparison.py --datasets part_glass --shots 1 2 4 --seeds 10 20 30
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

ALGORITHM_NAME = "FoundAD"
MANAGED_ALGORITHMS = [ALGORITHM_NAME]

PREFERRED_ALGO_ORDER = [
    "AdaptCLIP",
    "WinCLIP+",
    "AnomalyCLIP+",
    "InCTRL",
    "ExperimentV",
    "AdaptCLIP_old",
    "AnomalyDINO",
    "SubspaceAD",
    "FoundAD",
]
METRICS_ORDER = ["I-AUROC", "I-AP", "I-F1max", "P-AUROC", "P-AP", "P-F1max"]

TARGET_PYTHON = Path(
    r"E:\env\miniconda\Hold_temporarily\envs\DictAS_SubspaceAD_AnomalyDINO\python.exe"
)
FOUNDAD_REPO_DIR = Path(r"E:\projects\FSAD\FoundAD")
FOUNDAD_BACKBONE_CKPT = FOUNDAD_REPO_DIR / "checkpoints" / "dinov2_vitl14_pretrain.pth"
FOUNDAD_PREDICTOR_ROOT = FOUNDAD_REPO_DIR / "checkpoints" / "comparison_predictors"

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


def train_artifact_valid(path: Path):
    return path.is_file() and path.stat().st_size > 1024


def step_artifacts_complete(step, expected_seeds):
    if step["stage"] == "train":
        return all(train_artifact_valid(Path(p)) for p in step["output_artifacts"])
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
        a
        for a in ordered_algorithm_names(discovered_algos)
        if a in state.get("algorithm_status", {})
        or a in MANAGED_ALGORITHMS
        or any(t.get("algorithm") == a for t in state.get("tasks", {}).values())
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
    # Pure read-only print so --status never touches disk
    print(format_human_status(state), end="")


def rebuild_summary_tables():
    """Dynamically scan ALL algorithm directories under RESULTS_ROOT and preserve any extra CSV rows."""
    fieldnames = (
        ["algorithm", "dataset", "k_shot", "seeds"]
        + METRICS_ORDER
        + [f"{m}_mean" for m in METRICS_ORDER]
        + [f"{m}_std" for m in METRICS_ORDER]
    )

    # 1) Safety net: preserve all non-FoundAD rows from existing summary_metrics.csv
    preserved_rows = {}
    if SUMMARY_CSV_PATH.is_file():
        try:
            with open(SUMMARY_CSV_PATH, "r", encoding="utf-8", newline="") as f:
                for old_r in csv.DictReader(f):
                    algo_name = old_r.get("algorithm", "")
                    if algo_name and algo_name not in MANAGED_ALGORITHMS:
                        key = (algo_name, old_r.get("dataset", ""), str(old_r.get("k_shot", "")))
                        preserved_rows[key] = {k: old_r.get(k, "") for k in fieldnames}
        except Exception:
            pass

    # 2) Dynamically scan every algorithm folder under RESULTS_ROOT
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
# Task Plan Builder (Train -> Test per dataset)
# =============================================================================

def make_task_key(algorithm, stage, dataset, shots_label):
    return f"{algorithm}::{stage}::{dataset}::{shots_label}"


def build_foundad_plan(args):
    train_script = FOUNDAD_REPO_DIR / "train_comparison_foundad.py"
    eval_script = FOUNDAD_REPO_DIR / "eval_comparison_foundad.py"
    algo_out_root = RESULTS_ROOT / ALGORITHM_NAME

    shots_str_list = [str(k) for k in args.shots]
    seeds_str_list = [str(s) for s in args.seeds]
    shots_label_multi = "shots_" + "_".join(shots_str_list)
    shots_label_disp = ",".join(shots_str_list)

    plan = []
    for ds in args.datasets:
        ds_save_root = algo_out_root / ds
        ckpt_artifacts = [
            FOUNDAD_PREDICTOR_ROOT / ds / f"{k}shot_seed{s}" / f"predictor_step{args.max_steps}.pth"
            for k in args.shots
            for s in args.seeds
        ]

        if not args.skip_train:
            train_cmd = [
                str(TARGET_PYTHON),
                str(train_script),
                "--dataset",
                ds,
                "--data_path",
                str(DATASETS_ROOT / ds),
                "--checkpoint_path",
                str(FOUNDAD_BACKBONE_CKPT),
                "--ckpt_save_root",
                str(FOUNDAD_PREDICTOR_ROOT),
                "--crop_size",
                str(args.crop_size),
                "--n_layer",
                str(args.n_layer),
                "--pred_depth",
                str(args.pred_depth),
                "--pred_emb_dim",
                str(args.pred_emb_dim),
                "--batch_size",
                str(args.batch_size),
                "--enc_batch_size",
                str(args.enc_batch_size),
                "--max_steps",
                str(args.max_steps),
                "--lr",
                str(args.lr),
                "--weight_decay",
                str(args.weight_decay),
                "--cache_pairs",
                str(args.cache_pairs),
                "--shots",
                *shots_str_list,
                "--seeds",
                *seeds_str_list,
            ]
            if args.no_bf16:
                train_cmd.append("--no_bf16")
            if args.force:
                train_cmd.append("--force")

            plan.append(
                {
                    "key": make_task_key(ALGORITHM_NAME, "train", ds, shots_label_multi),
                    "algorithm": ALGORITHM_NAME,
                    "stage": "train",
                    "dataset": ds,
                    "shots_label": shots_label_disp,
                    "cmd": train_cmd,
                    "cwd": str(FOUNDAD_REPO_DIR),
                    "python_exe": TARGET_PYTHON,
                    "required_files": [
                        train_script,
                        FOUNDAD_BACKBONE_CKPT,
                        DATASETS_ROOT / ds / "meta.json",
                    ],
                    "output_artifacts": ckpt_artifacts,
                    "error_log": ds_save_root / "train_error.log",
                }
            )

        if not args.skip_test:
            eval_cmd = [
                str(TARGET_PYTHON),
                str(eval_script),
                "--dataset",
                ds,
                "--data_path",
                str(DATASETS_ROOT / ds),
                "--save_root",
                str(ds_save_root),
                "--checkpoint_path",
                str(FOUNDAD_BACKBONE_CKPT),
                "--ckpt_save_root",
                str(FOUNDAD_PREDICTOR_ROOT),
                "--max_steps",
                str(args.max_steps),
                "--eval_mask_size",
                str(args.eval_mask_size),
                "--batch_size",
                str(args.eval_batch_size),
                "--pred_batch_size",
                str(args.pred_batch_size),
                "--k_top_mvtec",
                str(args.k_top_mvtec),
                "--k_top_visa",
                str(args.k_top_visa),
                "--shots",
                *shots_str_list,
                "--seeds",
                *seeds_str_list,
            ]
            if args.no_bf16:
                eval_cmd.append("--no_bf16")

            plan.append(
                {
                    "key": make_task_key(ALGORITHM_NAME, "test", ds, shots_label_multi),
                    "algorithm": ALGORITHM_NAME,
                    "stage": "test",
                    "dataset": ds,
                    "shots_label": shots_label_disp,
                    "cmd": eval_cmd,
                    "cwd": str(FOUNDAD_REPO_DIR),
                    "python_exe": TARGET_PYTHON,
                    "required_files": [
                        eval_script,
                        FOUNDAD_BACKBONE_CKPT,
                        DATASETS_ROOT / ds / "meta.json",
                    ],
                    "output_artifacts": [ds_save_root / f"{k}shot" / "metrics.json" for k in args.shots],
                    "error_log": ds_save_root / "eval_error.log",
                }
            )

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
        "Run FoundAD (train + eval, 3-seed mean ± std) and merge into shared summary"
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
    parser.add_argument("--crop_size", type=int, default=518)
    parser.add_argument("--eval_mask_size", type=int, default=448)
    parser.add_argument("--n_layer", type=int, default=3)
    parser.add_argument("--pred_depth", type=int, default=6)
    parser.add_argument("--pred_emb_dim", type=int, default=384)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--enc_batch_size", type=int, default=8)
    parser.add_argument("--eval_batch_size", type=int, default=8)
    parser.add_argument("--pred_batch_size", type=int, default=16)
    parser.add_argument("--max_steps", type=int, default=2000)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--cache_pairs", type=int, default=384)
    parser.add_argument("--k_top_mvtec", type=int, default=10)
    parser.add_argument("--k_top_visa", type=int, default=6)
    parser.add_argument("--no_bf16", action="store_true")
    parser.add_argument("--skip-train", action="store_true", help="Skip training stage (eval only)")
    parser.add_argument("--skip-test", action="store_true", help="Skip eval stage (train only)")
    parser.add_argument("--force", action="store_true", help="Re-run even if valid artifacts exist")
    parser.add_argument("--status", action="store_true", help="Print unified status and exit (read-only)")
    parser.add_argument("--dry-run", action="store_true", help="Show planned steps without executing")
    args = parser.parse_args()

    RESULTS_ROOT.mkdir(parents=True, exist_ok=True)
    state = load_shared_state()

    if args.status:
        print_status_report(state)
        return

    plan = build_foundad_plan(args)

    if args.dry_run:
        print(f"==================== FOUNDAD DRY RUN PLAN (seeds={args.seeds}) ====================")
        print(f"[FoundAD] env={TARGET_PYTHON} (exists={TARGET_PYTHON.is_file()})")
        print(f"          backbone={FOUNDAD_BACKBONE_CKPT} (exists={FOUNDAD_BACKBONE_CKPT.is_file()})")
        print(f"          predictors_root={FOUNDAD_PREDICTOR_ROOT}")
        print(f"          subprocess_steps={len(plan)}")
        for idx, step in enumerate(plan, 1):
            done_ok = step_artifacts_complete(step, args.seeds)
            tag = "SKIP(done)" if (done_ok and not args.force) else "RUN"
            req_ok = all(Path(r).is_file() for r in step["required_files"])
            print(
                f"  {idx:02d}. [{tag:10s}] stage={step['stage']:5s} | "
                f"dataset={step['dataset']:12s} | shots={step['shots_label']:5s} | "
                f"req_ok={req_ok} | artifacts={len(step['output_artifacts'])}"
            )
        return

    (RESULTS_ROOT / ALGORITHM_NAME).mkdir(parents=True, exist_ok=True)
    FOUNDAD_PREDICTOR_ROOT.mkdir(parents=True, exist_ok=True)

    cur_prev = state.get("current_step") or {}
    if state.get("status") == "running" and cur_prev.get("algorithm") == ALGORITHM_NAME:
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
            f"stage={cur_prev.get('stage')} | dataset={cur_prev.get('dataset')} | "
            f"shots={cur_prev.get('shots_label')}"
        )

    merge_and_save_shared_state(
        {
            "status": "running",
            "algorithm_status": {
                ALGORITHM_NAME: {"status": "running", "error": "", "updated_at": now_str()}
            },
        }
    )

    print("\n" + "=" * 76)
    print(f"Starting Algorithm: {ALGORITHM_NAME} (env: {TARGET_PYTHON} | seeds={args.seeds})")
    print("=" * 76)

    current_step_ref = None
    algo_failed = False

    try:
        if not TARGET_PYTHON.is_file():
            err_msg = f"Conda python missing: {TARGET_PYTHON}"
            merge_and_save_shared_state(
                {
                    "status": "completed_with_errors",
                    "algorithm_status": {
                        ALGORITHM_NAME: {"status": "failed", "error": err_msg, "updated_at": now_str()}
                    },
                }
            )
            print(f"[ERROR] {err_msg}")
            sys.exit(1)

        for step_idx, step in enumerate(plan):
            key = step["key"]
            if not args.force and step_artifacts_complete(step, args.seeds):
                merge_and_save_shared_state(
                    {
                        "tasks": {
                            key: {
                                "algorithm": ALGORITHM_NAME,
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
                    f"[SKIP] {ALGORITHM_NAME} | stage={step['stage']} | dataset={step['dataset']} | "
                    f"shots={step['shots_label']} (already completed)"
                )
                continue

            print(
                f"\n>>> [{now_str()}] Running {ALGORITHM_NAME} | stage={step['stage']} | "
                f"dataset={step['dataset']} | shots={step['shots_label']} | seeds={args.seeds}"
            )
            current_step_ref = {
                "key": key,
                "algorithm": ALGORITHM_NAME,
                "stage": step["stage"],
                "dataset": step["dataset"],
                "shots_label": step["shots_label"],
                "seeds": args.seeds,
                "started_at": now_str(),
            }
            task_rec = {
                "algorithm": ALGORITHM_NAME,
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
                if step["stage"] == "test":
                    rebuild_summary_tables()
                print(
                    f"[DONE] {ALGORITHM_NAME} | stage={step['stage']} | dataset={step['dataset']} | "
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
                        "algorithm": ALGORITHM_NAME,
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
                            ALGORITHM_NAME: {
                                "status": "failed",
                                "error": f"Failed at stage={step['stage']}, dataset={step['dataset']}: {err_msg}",
                                "updated_at": now_str(),
                            }
                        },
                    }
                )
                print(
                    f"\n[FAILED] {ALGORITHM_NAME} failed at stage={step['stage']} | "
                    f"dataset={step['dataset']}.\n  Detail: {err_msg}\n"
                )
                algo_failed = True
                break

        if not algo_failed:
            merge_and_save_shared_state(
                {
                    "algorithm_status": {
                        ALGORITHM_NAME: {"status": "done", "error": "", "updated_at": now_str()}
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
        print("\nFoundAD pipeline finished.")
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
