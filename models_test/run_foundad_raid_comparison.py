r"""Combined train+eval orchestrator for FoundAD (ICLR 2026) & RAID (CVPR 2026).

Designed to be launched directly from the workspace root (E:\projects\FSAD\AdaptCLIP_old)
under the current Adaptclip (3.10.20) VSCode environment WITHOUT manual environment
switching. Internally invokes both algorithms in isolated subprocesses using:
  E:\env\miniconda\Hold_temporarily\envs\DictAS_SubspaceAD_AnomalyDINO\python.exe

Algorithms & Official Hyperparameter Settings:
  1. FoundAD (ICLR 2026):
     - Backbone      : frozen DINOv2-ViT-L/14 (E:\projects\FSAD\FoundAD\checkpoints\dinov2_vitl14_pretrain.pth)
     - Predictor     : 6-layer ViT (pred_emb_dim=384, if_pred_pe=False, feat_normed=False, Dropout=0.2)
     - Feature layer : n_layer=3 (3rd-last block + norm), crop_size=518 (37x37=1369 patches)
     - Training      : AdamW lr=1e-3, wd=1e-4, const LR, MSE loss, bs=8, max_steps=2000, CutPasteUnion(0.5)
     - Inference     : MSE patch error, image score top-K mean (VisA K=6, MVTec/others K=10), Scheme-B 9-combo reuse
     - Predictor dir : E:\projects\FSAD\FoundAD\checkpoints\comparison_predictors\<dataset>\<k>shot_seed<s>\

  2. RAID (CVPR 2026):
     - Backbone      : frozen DINOv2-ViT-S/14 (E:\projects\FSAD\AnomalyDINO\checkpoints\dinov2_vits14_pretrain.pth)
     - MoE Network   : NonlinearMixtureRes(expert_num1=3, expert_num2=3, 768->384, knn_neighbors=150, att_dim=1024)
     - Retrieval     : 448x448 (32x32=1024 patches), nlist=50 KMeans semantic centroids, k=150 cosine matching cost
     - Training      : Cross-dataset auxiliary models (MVTec & VisA), epochs=100 (router2 activates at ep>=30),
                       bs=16, Adam lr=1e-4, resolution=256, BinaryFocalLoss(alpha=0.5, gamma=4) + 0.005*balance,
                       DTD texture source at E:\projects\FSAD\RAID\checkpoints\dtd\images
     - MoE ckpts     : E:\projects\FSAD\RAID\checkpoints\raid_moe_mvtec_ep100.pth (for testing Visa)
                       E:\projects\FSAD\RAID\checkpoints\raid_moe_visa_ep100.pth  (for testing mvtec & other 6 datasets)
     - Inference     : outputs = net(feat, cost, epoch=100) + matching; image score mean_top1p; gaussian(sigma=4);
                       Scheme-B 9-combo test feature reuse

Shared Output Directory & Non-Destructive Merging:
  - Results saved under:
      E:\projects\FSAD\AdaptCLIP_old\Reference\comparison-algorithm_results\FoundAD
      E:\projects\FSAD\AdaptCLIP_old\Reference\comparison-algorithm_results\RAID
  - Safely merges into shared run_state.json, run_status.txt, summary_metrics.csv,
    summary_metrics.md preserving ALL existing algorithms (AdaptCLIP, WinCLIP+,
    AnomalyCLIP+, InCTRL, ExperimentV, AdaptCLIP_old, AnomalyDINO, SubspaceAD, etc.).

Usage examples:
  python models_test/run_foundad_raid_comparison.py --status
  python models_test/run_foundad_raid_comparison.py --dry-run
  python models_test/run_foundad_raid_comparison.py
  python models_test/run_foundad_raid_comparison.py --algorithms RAID --datasets mvtec Visa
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

MANAGED_ALGORITHMS = ["FoundAD", "RAID"]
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
    "RAID",
]
METRICS_ORDER = ["I-AUROC", "I-AP", "I-F1max", "P-AUROC", "P-AP", "P-F1max"]

TARGET_PYTHON = Path(
    r"E:\env\miniconda\Hold_temporarily\envs\DictAS_SubspaceAD_AnomalyDINO\python.exe"
)

FOUNDAD_REPO_DIR = Path(r"E:\projects\FSAD\FoundAD")
FOUNDAD_BACKBONE_CKPT = FOUNDAD_REPO_DIR / "checkpoints" / "dinov2_vitl14_pretrain.pth"
FOUNDAD_PREDICTOR_ROOT = FOUNDAD_REPO_DIR / "checkpoints" / "comparison_predictors"

RAID_REPO_DIR = Path(r"E:\projects\FSAD\RAID")
RAID_CKPT_DIR = RAID_REPO_DIR / "checkpoints"
RAID_DTD_IMAGES_DIR = RAID_CKPT_DIR / "dtd" / "images"
RAID_BACKBONE_CKPT = Path(
    r"E:\projects\FSAD\AnomalyDINO\checkpoints\dinov2_vits14_pretrain.pth"
)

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
    env["KMP_DUPLICATE_LIB_OK"] = "TRUE"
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
    if not path.is_file():
        return False
    min_bytes = 1024 if path.suffix in (".pth", ".pt", ".tar") else 10
    return path.stat().st_size > min_bytes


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
# Task Plan Builders (FoundAD & RAID)
# =============================================================================

def make_task_key(algorithm, stage, dataset, shots_label):
    return f"{algorithm}::{stage}::{dataset}::{shots_label}"


def build_foundad_plan(args):
    train_script = FOUNDAD_REPO_DIR / "train_comparison_foundad.py"
    eval_script = FOUNDAD_REPO_DIR / "eval_comparison_foundad.py"
    algo_out_root = RESULTS_ROOT / "FoundAD"

    shots_str_list = [str(k) for k in args.shots]
    seeds_str_list = [str(s) for s in args.seeds]
    shots_label_multi = "shots_" + "_".join(shots_str_list)
    shots_label_disp = ",".join(shots_str_list)

    plan = []
    for ds in args.datasets:
        ds_save_root = algo_out_root / ds
        ckpt_artifacts = [
            FOUNDAD_PREDICTOR_ROOT / ds / f"{k}shot_seed{s}" / f"predictor_step{args.foundad_max_steps}.pth"
            for k in args.shots
            for s in args.seeds
        ]

        if not args.skip_train:
            train_cmd = [
                str(TARGET_PYTHON),
                str(train_script),
                "--dataset", ds,
                "--data_path", str(DATASETS_ROOT / ds),
                "--checkpoint_path", str(FOUNDAD_BACKBONE_CKPT),
                "--ckpt_save_root", str(FOUNDAD_PREDICTOR_ROOT),
                "--crop_size", str(args.foundad_crop_size),
                "--n_layer", "3",
                "--pred_depth", "6",
                "--pred_emb_dim", "384",
                "--batch_size", "8",
                "--enc_batch_size", "8",
                "--max_steps", str(args.foundad_max_steps),
                "--lr", "0.001",
                "--weight_decay", "0.0001",
                "--lr_config", "const",
                "--loss_mode", "l2",
                "--cache_pairs", str(args.foundad_cache_pairs),
                "--shots", *shots_str_list,
                "--seeds", *seeds_str_list,
            ]
            if args.no_bf16:
                train_cmd.append("--no_bf16")
            if args.force:
                train_cmd.append("--force")

            plan.append(
                {
                    "key": make_task_key("FoundAD", "train", ds, shots_label_multi),
                    "algorithm": "FoundAD",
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
                "--dataset", ds,
                "--data_path", str(DATASETS_ROOT / ds),
                "--save_root", str(ds_save_root),
                "--checkpoint_path", str(FOUNDAD_BACKBONE_CKPT),
                "--ckpt_save_root", str(FOUNDAD_PREDICTOR_ROOT),
                "--max_steps", str(args.foundad_max_steps),
                "--eval_mask_size", "448",
                "--batch_size", "8",
                "--pred_batch_size", "16",
                "--k_top_mvtec", "10",
                "--k_top_visa", "6",
                "--shots", *shots_str_list,
                "--seeds", *seeds_str_list,
            ]
            if args.no_bf16:
                eval_cmd.append("--no_bf16")

            plan.append(
                {
                    "key": make_task_key("FoundAD", "test", ds, shots_label_multi),
                    "algorithm": "FoundAD",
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


def build_raid_plan(args):
    train_script = RAID_REPO_DIR / "train_comparison_raid.py"
    eval_script = RAID_REPO_DIR / "eval_comparison_raid.py"
    algo_out_root = RESULTS_ROOT / "RAID"

    shots_str_list = [str(k) for k in args.shots]
    seeds_str_list = [str(s) for s in args.seeds]
    shots_label_multi = "shots_" + "_".join(shots_str_list)
    shots_label_disp = ",".join(shots_str_list)

    ckpt_mvtec = RAID_CKPT_DIR / f"raid_moe_mvtec_ep{args.raid_epochs}.pth"
    ckpt_visa = RAID_CKPT_DIR / f"raid_moe_visa_ep{args.raid_epochs}.pth"

    # Cross-dataset rule (aligned with AdaptCLIP / InCTRL):
    #   - Visa -> trained on mvtec
    #   - mvtec & other 6 datasets -> trained on Visa
    need_visa_ckpt = any(ds != "Visa" for ds in args.datasets)
    need_mvtec_ckpt = any(ds == "Visa" for ds in args.datasets)

    plan = []

    if not args.skip_train:
        train_targets = []
        if need_visa_ckpt:
            train_targets.append(("Visa", ckpt_visa))
        if need_mvtec_ckpt:
            train_targets.append(("mvtec", ckpt_mvtec))

        for src_ds, dst_ckpt in train_targets:
            train_cmd = [
                str(TARGET_PYTHON),
                str(train_script),
                "--train_dataset", src_ds,
                "--data_path", str(DATASETS_ROOT / src_ds),
                "--backbone_ckpt", str(RAID_BACKBONE_CKPT),
                "--dtd_images_dir", str(RAID_DTD_IMAGES_DIR),
                "--save_ckpt_path", str(dst_ckpt),
                "--epochs", str(args.raid_epochs),
                "--batch_size", "16",
                "--lr", "0.0001",
                "--resolution", "256",
                "--nlist", "50",
                "--knn_neighbors", "150",
                "--max_ref_per_class", "80",
                "--expert_num1", "3",
                "--expert_num2", "3",
                "--att_dim", "1024",
                "--num_workers", str(args.raid_num_workers),
                "--seed", "0",
            ]
            if args.no_bf16:
                train_cmd.append("--no_bf16")
            if args.force:
                train_cmd.append("--force")

            plan.append(
                {
                    "key": make_task_key("RAID", "train", src_ds, f"ep{args.raid_epochs}"),
                    "algorithm": "RAID",
                    "stage": "train",
                    "dataset": src_ds,
                    "shots_label": f"ep{args.raid_epochs}",
                    "cmd": train_cmd,
                    "cwd": str(RAID_REPO_DIR),
                    "python_exe": TARGET_PYTHON,
                    "required_files": [
                        train_script,
                        RAID_BACKBONE_CKPT,
                        DATASETS_ROOT / src_ds / "meta.json",
                    ],
                    "required_dirs": [RAID_DTD_IMAGES_DIR],
                    "output_artifacts": [dst_ckpt, dst_ckpt.with_suffix(".meta.json")],
                    "error_log": algo_out_root / f"train_{src_ds}_error.log",
                }
            )

    if not args.skip_test:
        for ds in args.datasets:
            ds_save_root = algo_out_root / ds
            moe_ckpt = ckpt_mvtec if ds == "Visa" else ckpt_visa
            eval_cmd = [
                str(TARGET_PYTHON),
                str(eval_script),
                "--dataset", ds,
                "--data_path", str(DATASETS_ROOT / ds),
                "--save_root", str(ds_save_root),
                "--backbone_ckpt", str(RAID_BACKBONE_CKPT),
                "--moe_ckpt_path", str(moe_ckpt),
                "--eval_mask_size", "448",
                "--batch_size", "16",
                "--eval_moe_bs", "16",
                "--shots", *shots_str_list,
                "--seeds", *seeds_str_list,
            ]
            if args.no_bf16:
                eval_cmd.append("--no_bf16")

            plan.append(
                {
                    "key": make_task_key("RAID", "test", ds, shots_label_multi),
                    "algorithm": "RAID",
                    "stage": "test",
                    "dataset": ds,
                    "shots_label": shots_label_disp,
                    "cmd": eval_cmd,
                    "cwd": str(RAID_REPO_DIR),
                    "python_exe": TARGET_PYTHON,
                    "required_files": [
                        eval_script,
                        RAID_BACKBONE_CKPT,
                        DATASETS_ROOT / ds / "meta.json",
                    ],
                    "output_artifacts": [ds_save_root / f"{k}shot" / "metrics.json" for k in args.shots],
                    "error_log": ds_save_root / "eval_error.log",
                }
            )

    return plan


def build_algorithm_plan(algo, args):
    if algo == "FoundAD":
        return build_foundad_plan(args)
    if algo == "RAID":
        return build_raid_plan(args)
    raise ValueError(f"Unsupported algorithm: {algo}")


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
    for req_d in step.get("required_dirs", []):
        if not Path(req_d).is_dir():
            return -1, f"Required directory missing: {req_d}"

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
        "Sequentially run FoundAD & RAID (train + eval, 3-seed mean ± std) and merge into shared summary"
    )
    parser.add_argument(
        "--algorithms",
        type=str,
        nargs="+",
        default=MANAGED_ALGORITHMS,
        choices=MANAGED_ALGORITHMS,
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
    # FoundAD official defaults
    parser.add_argument("--foundad_crop_size", type=int, default=518)
    parser.add_argument("--foundad_max_steps", type=int, default=2000)
    parser.add_argument("--foundad_cache_pairs", type=int, default=384)
    # RAID official defaults
    parser.add_argument("--raid_epochs", type=int, default=100)
    parser.add_argument("--raid_num_workers", type=int, default=4)
    # Common flags
    parser.add_argument("--no_bf16", action="store_true")
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument("--skip-test", action="store_true")
    parser.add_argument("--force", action="store_true", help="Re-run even if valid artifacts exist")
    parser.add_argument("--status", action="store_true", help="Print unified status and exit (read-only)")
    parser.add_argument("--dry-run", action="store_true", help="Show planned steps without executing")
    args = parser.parse_args()

    RESULTS_ROOT.mkdir(parents=True, exist_ok=True)
    state = load_shared_state()

    if args.status:
        print_status_report(state)
        return

    if args.dry_run:
        print(f"================ FOUNDAD + RAID DRY RUN PLAN (seeds={args.seeds}) ================")
        print(f"Target env : {TARGET_PYTHON} (exists={TARGET_PYTHON.is_file()})")
        print(f"FoundAD    : backbone={FOUNDAD_BACKBONE_CKPT} (exists={FOUNDAD_BACKBONE_CKPT.is_file()})")
        print(f"             predictors={FOUNDAD_PREDICTOR_ROOT}")
        print(f"RAID       : backbone={RAID_BACKBONE_CKPT} (exists={RAID_BACKBONE_CKPT.is_file()})")
        print(f"             dtd={RAID_DTD_IMAGES_DIR} (exists={RAID_DTD_IMAGES_DIR.is_dir()})")
        print(f"             moe_ckpts={RAID_CKPT_DIR}")
        total = 0
        for algo in args.algorithms:
            plan = build_algorithm_plan(algo, args)
            total += len(plan)
            print(f"\n[{algo}] subprocess_steps={len(plan)}")
            for idx, step in enumerate(plan, 1):
                done_ok = step_artifacts_complete(step, args.seeds)
                tag = "SKIP(done)" if (done_ok and not args.force) else "RUN"
                req_ok = all(Path(r).is_file() for r in step.get("required_files", [])) and all(
                    Path(d).is_dir() for d in step.get("required_dirs", [])
                )
                print(
                    f"  {idx:02d}. [{tag:10s}] stage={step['stage']:5s} | "
                    f"dataset={step['dataset']:12s} | shots={step['shots_label']:6s} | "
                    f"req_ok={req_ok} | artifacts={len(step['output_artifacts'])}"
                )
        print(f"\nTotal isolated subprocess steps: {total}")
        return

    for algo in args.algorithms:
        (RESULTS_ROOT / algo).mkdir(parents=True, exist_ok=True)
    FOUNDAD_PREDICTOR_ROOT.mkdir(parents=True, exist_ok=True)
    RAID_CKPT_DIR.mkdir(parents=True, exist_ok=True)

    cur_prev = state.get("current_step") or {}
    if state.get("status") == "running" and cur_prev.get("algorithm") in MANAGED_ALGORITHMS:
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

    merge_and_save_shared_state({"status": "running"})
    current_step_ref = None

    try:
        for algo in args.algorithms:
            print("\n" + "=" * 76)
            print(f"Starting Algorithm: {algo} (env: {TARGET_PYTHON} | seeds={args.seeds})")
            print("=" * 76)

            if not TARGET_PYTHON.is_file():
                err_msg = f"Conda python missing: {TARGET_PYTHON}"
                print(f"[ERROR] {algo}: {err_msg}")
                merge_and_save_shared_state(
                    {
                        "algorithm_status": {
                            algo: {"status": "failed", "error": err_msg, "updated_at": now_str()}
                        }
                    }
                )
                continue

            plan = build_algorithm_plan(algo, args)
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
                        f"[SKIP] {algo} | stage={step['stage']} | dataset={step['dataset']} | "
                        f"shots={step['shots_label']} (already completed)"
                    )
                    continue

                print(
                    f"\n>>> [{now_str()}] Running {algo} | stage={step['stage']} | "
                    f"dataset={step['dataset']} | shots={step['shots_label']} | seeds={args.seeds}"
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
                    if step["stage"] == "test":
                        rebuild_summary_tables()
                    print(
                        f"[DONE] {algo} | stage={step['stage']} | dataset={step['dataset']} | "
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
                                    "error": f"Failed at stage={step['stage']}, dataset={step['dataset']}: {err_msg}",
                                    "updated_at": now_str(),
                                }
                            },
                        }
                    )
                    print(
                        f"\n[ALGORITHM SKIPPED] {algo} failed at stage={step['stage']} | "
                        f"dataset={step['dataset']}.\n  Detail: {err_msg}\n"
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
        print("\nFoundAD & RAID pipeline finished.")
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
