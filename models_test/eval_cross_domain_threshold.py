r"""Protocol A Cross-Domain Fixed-Threshold Blind Transfer Evaluator (Zero Label Leakage).

Reads per-image raw anomaly scores (`scores_seed{10,20,30}.csv`) saved by
`models_test/eval_comparison_error_rates.py` under:
  E:\projects\FSAD\AdaptCLIP_old\Reference\comparison-algorithm_results\error_rates_3seed\

Protocol A:
  - Calibrates ONE global fixed threshold per (algorithm, k_shot, seed) using ONLY
    `mvtec` (mean of per-class optimal F1max thresholds on `mvtec`).
  - Applies that fixed threshold BLINDLY (zero target-domain label peeking) to every
    target dataset:
      Visa, BTAD, MPDD, SDD, DTD, part_glass, Power_box
  - Reports BOTH:
      1. Macro average across ALL target datasets (7 targets incl. Power_box when complete,
         plus 6-target thesis macro average without Power_box for reference)
      2. Per-dataset detailed breakdown for EVERY single target dataset (3-seed mean ± std)

Outputs saved to:
  E:\projects\FSAD\AdaptCLIP_old\Reference\comparison-algorithm_results\error_rates_3seed\
    - cross_domain_threshold_protocol_A.{md,csv,json}

Usage:
  python models_test/eval_cross_domain_threshold.py
"""
from __future__ import annotations

import csv
import datetime
import json
from collections import defaultdict
from pathlib import Path
import numpy as np

ERR_ROOT = Path(r"E:\projects\FSAD\AdaptCLIP_old\Reference\comparison-algorithm_results\error_rates_3seed")
ALGORITHMS = ["WinCLIP+", "AdaptCLIP", "AnomalyDINO", "FoundAD", "CARD", "CARD-Lite"]
SOURCE_DS = "mvtec"
TARGET_DATASETS_6 = ["Visa", "BTAD", "MPDD", "SDD", "DTD", "part_glass"]
TARGET_DATASETS_7 = ["Visa", "BTAD", "MPDD", "SDD", "DTD", "part_glass", "Power_box"]
SHOTS = [1, 2, 4]
SEEDS = [10, 20, 30]


def load_scores(algo: str, ds: str, k: int, s: int) -> dict[str, tuple[np.ndarray, np.ndarray]] | None:
    p = ERR_ROOT / algo / ds / f"{k}shot" / f"scores_seed{s}.csv"
    if not p.is_file():
        return None
    by_cls = defaultdict(lambda: ([], []))
    with open(p, "r", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            by_cls[row["Category"]][0].append(int(row["Label"]))
            by_cls[row["Category"]][1].append(float(row["Score"]))
    return {c: (np.asarray(ys, dtype=np.int64), np.asarray(ss, dtype=np.float64)) for c, (ys, ss) in by_cls.items()}


def algo_has_dataset(algo: str, ds: str) -> bool:
    return all((ERR_ROOT / algo / ds / f"{k}shot" / f"scores_seed{s}.csv").is_file() for k in SHOTS for s in SEEDS)


def best_f1_threshold(y: np.ndarray, s: np.ndarray) -> tuple[float, float, float]:
    order = np.argsort(-s, kind="mergesort")
    s_s, y_s = s[order], y[order]
    n_pos, n_neg = int((y == 1).sum()), int((y == 0).sum())
    tps, fps = np.cumsum(y_s), np.cumsum(1 - y_s)
    end = np.r_[np.where(s_s[:-1] != s_s[1:])[0], len(s_s) - 1]
    tp = np.r_[0, tps[end]]
    fp = np.r_[0, fps[end]]
    fn = n_pos - tp
    tpr, fpr, fnr = tp / n_pos, fp / n_neg, fn / n_pos
    prec = np.where((tp + fp) > 0, tp / np.maximum(tp + fp, 1), 0.0)
    f1 = np.where((prec + tpr) > 0, 2.0 * prec * tpr / np.maximum(prec + tpr, 1e-12), 0.0)
    idx = int(np.lexsort((fpr, fnr, -f1))[0])
    thr = float(s_s[0] + 1e-9) if idx == 0 else float(s_s[end[idx - 1]])
    return thr, float(fpr[idx] * 100.0), float(fnr[idx] * 100.0)


def eval_fixed_thr(by_cls: dict, thr: float) -> tuple[float, float]:
    fprs, fnrs = [], []
    for _, (y, s) in by_cls.items():
        pred = s >= thr
        n_pos, n_neg = int((y == 1).sum()), int((y == 0).sum())
        fprs.append(int((pred & (y == 0)).sum()) / n_neg * 100.0)
        fnrs.append(int(((~pred) & (y == 1)).sum()) / n_pos * 100.0)
    return float(np.mean(fprs)), float(np.mean(fnrs))


def fmt_mean_std(vals: list[float]) -> dict:
    m = float(np.mean(vals))
    sd = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
    return {"mean": round(m, 2), "std": round(sd, 2), "fmt": f"{m:.1f} ± {sd:.1f}"}


def evaluate_protocol_a():
    pb_ready = {a: algo_has_dataset(a, "Power_box") for a in ALGORITHMS}
    all_pb_ready = all(pb_ready.values())

    # Store per-(k, algo, ds, seed) exact metrics first
    per_seed_records = {}  # (k, algo, ds, s) -> dict
    src_thrs = {}  # (k, algo, s) -> float

    for k in SHOTS:
        for algo in ALGORITHMS:
            for s in SEEDS:
                src = load_scores(algo, SOURCE_DS, k, s)
                if src is None:
                    continue
                thr = float(np.mean([best_f1_threshold(y, sc)[0] for y, sc in src.values()]))
                src_thrs[(k, algo, s)] = thr
                for ds in TARGET_DATASETS_7:
                    tgt = load_scores(algo, ds, k, s)
                    if tgt is None:
                        continue
                    o_fpr = float(np.mean([best_f1_threshold(y, sc)[1] for y, sc in tgt.values()]))
                    o_fnr = float(np.mean([best_f1_threshold(y, sc)[2] for y, sc in tgt.values()]))
                    f_fpr, f_fnr = eval_fixed_thr(tgt, thr)
                    f_w = 0.2 * f_fpr + 0.8 * f_fnr
                    per_seed_records[(k, algo, ds, s)] = {
                        "thr": thr,
                        "o_fpr": o_fpr,
                        "o_fnr": o_fnr,
                        "f_fpr": f_fpr,
                        "f_fnr": f_fnr,
                        "f_w02": f_w,
                    }

    def summarize_scope(ds_list: list[str]) -> dict:
        res = {}
        for k in SHOTS:
            res[str(k)] = {}
            for algo in ALGORITHMS:
                # Require all datasets in ds_list present for all seeds
                if not all((k, algo, ds, s) in per_seed_records for ds in ds_list for s in SEEDS):
                    continue
                thrs = [src_thrs[(k, algo, s)] for s in SEEDS]
                o_f = [float(np.mean([per_seed_records[(k, algo, ds, s)]["o_fpr"] for ds in ds_list])) for s in SEEDS]
                o_n = [float(np.mean([per_seed_records[(k, algo, ds, s)]["o_fnr"] for ds in ds_list])) for s in SEEDS]
                f_f = [float(np.mean([per_seed_records[(k, algo, ds, s)]["f_fpr"] for ds in ds_list])) for s in SEEDS]
                f_n = [float(np.mean([per_seed_records[(k, algo, ds, s)]["f_fnr"] for ds in ds_list])) for s in SEEDS]
                f_w = [float(np.mean([per_seed_records[(k, algo, ds, s)]["f_w02"] for ds in ds_list])) for s in SEEDS]
                res[str(k)][algo] = {
                    "n_targets": len(ds_list),
                    "src_thr": round(float(np.mean(thrs)), 4),
                    "oracle_FPR": fmt_mean_std(o_f),
                    "oracle_FNR": fmt_mean_std(o_n),
                    "fixed_FPR": fmt_mean_std(f_f),
                    "fixed_FNR": fmt_mean_std(f_n),
                    "fixed_W0.2": fmt_mean_std(f_w),
                    "delta_FPR": round(float(np.mean(f_f) - np.mean(o_f)), 1),
                    "delta_FNR": round(float(np.mean(f_n) - np.mean(o_n)), 1),
                }
        return res

    macro_7 = summarize_scope(TARGET_DATASETS_7)
    macro_6 = summarize_scope(TARGET_DATASETS_6)
    per_ds = {ds: summarize_scope([ds]) for ds in TARGET_DATASETS_7}

    ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    payload = {
        "updated_at": ts,
        "protocol": "Protocol A (MVTec F1max fixed threshold -> blind test on target datasets)",
        "source_dataset": SOURCE_DS,
        "power_box_ready_by_algo": pb_ready,
        "all_power_box_ready": all_pb_ready,
        "macro_7_targets_with_power_box": macro_7,
        "macro_6_targets_without_power_box": macro_6,
        "per_dataset": per_ds,
    }
    json_path = ERR_ROOT / "cross_domain_threshold_protocol_A.json"
    csv_path = ERR_ROOT / "cross_domain_threshold_protocol_A.csv"
    md_path = ERR_ROOT / "cross_domain_threshold_protocol_A.md"
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    # Build CSV rows (Macro-7, Macro-6, and every single dataset)
    csv_rows = []
    def add_csv_rows(scope_name: str, data_dict: dict):
        for k in SHOTS:
            for algo in ALGORITHMS:
                r = data_dict.get(str(k), {}).get(algo)
                if not r:
                    continue
                csv_rows.append({
                    "scope": scope_name,
                    "shot": k,
                    "algorithm": algo,
                    "mvtec_thr": r["src_thr"],
                    "oracle_FPR": r["oracle_FPR"]["fmt"],
                    "oracle_FNR": r["oracle_FNR"]["fmt"],
                    "fixed_FPR": r["fixed_FPR"]["fmt"],
                    "fixed_FNR": r["fixed_FNR"]["fmt"],
                    "fixed_W0.2": r["fixed_W0.2"]["fmt"],
                    "delta_FPR": r["delta_FPR"],
                    "delta_FNR": r["delta_FNR"],
                    "fixed_FPR_mean": r["fixed_FPR"]["mean"],
                    "fixed_FNR_mean": r["fixed_FNR"]["mean"],
                    "fixed_W0.2_mean": r["fixed_W0.2"]["mean"],
                })

    add_csv_rows("Macro-7ds(含Power_box)", macro_7)
    add_csv_rows("Macro-6ds(不含Power_box)", macro_6)
    for ds in TARGET_DATASETS_7:
        add_csv_rows(ds, per_ds[ds])

    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        w.writeheader()
        w.writerows(csv_rows)

    # Build Markdown report
    pb_done_list = [a for a, ok in pb_ready.items() if ok]
    pb_pend_list = [a for a, ok in pb_ready.items() if not ok]
    md = [
        "# 协议 A：以 MVTec F1max 定固定阈值 → 跨数据集盲测全部目标数据集（含 Power_box）",
        "",
        f"- 更新时间：`{ts}`",
        "- 口径说明：仅利用 `mvtec` 各类最优 `F1max` 阈值的均值作为**单一固定报警线**，完全不读取目标数据集标签，直接盲测其余目标数据集（3-seed `mean ± std`, %）。",
        f"- `Power_box` 就绪状态：已完成 **{len(pb_done_list)}/6**（已就绪：`{', '.join(pb_done_list) or '无'}`；运行中/待完成：`{', '.join(pb_pend_list) or '无'}`）。",
        "",
    ]

    def append_md_table(title: str, data_dict: dict):
        md.append(f"## {title}")
        md.append("")
        md.append("| Shot | 算法 | MVTec 固定阈值 | Oracle FPR | Oracle FNR | 固定阈值 FPR ↓ | 固定阈值 FNR ↓ | 固定阈值加权错(0.2/0.8) ↓ | ΔFPR | ΔFNR |")
        md.append("| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        has_row = False
        for k in SHOTS:
            for algo in ALGORITHMS:
                r = data_dict.get(str(k), {}).get(algo)
                if not r:
                    continue
                has_row = True
                md.append(
                    f"| {k}-shot | **{algo}** | {r['src_thr']:.4f} | {r['oracle_FPR']['fmt']} | {r['oracle_FNR']['fmt']} | "
                    f"{r['fixed_FPR']['fmt']} | {r['fixed_FNR']['fmt']} | {r['fixed_W0.2']['fmt']} | "
                    f"{r['delta_FPR']:+.1f} | {r['delta_FNR']:+.1f} |"
                )
        if not has_row:
            md.append("| — | （等待 `Power_box` 跑完后重跑本脚本即可自动填充） | — | — | — | — | — | — | — | — |")
        md.append("")

    append_md_table("一、全部 7 个目标数据集宏平均（Visa / BTAD / MPDD / SDD / DTD / part_glass / Power_box）", macro_7)
    append_md_table("二、论文 6 个目标数据集宏平均（不含 Power_box，便于对照）", macro_6)

    md.append("## 三、逐数据集详细盲测结果（3-seed mean ± std, %）")
    md.append("")
    for ds in TARGET_DATASETS_7:
        md.append(f"### {ds}")
        md.append("")
        md.append("| Shot | 算法 | MVTec 固定阈值 | Oracle FPR | Oracle FNR | 固定阈值 FPR ↓ | 固定阈值 FNR ↓ | 固定阈值加权错(0.2/0.8) ↓ | ΔFPR | ΔFNR |")
        md.append("| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        has_row = False
        for k in SHOTS:
            for algo in ALGORITHMS:
                r = per_ds[ds].get(str(k), {}).get(algo)
                if not r:
                    continue
                has_row = True
                md.append(
                    f"| {k}-shot | **{algo}** | {r['src_thr']:.4f} | {r['oracle_FPR']['fmt']} | {r['oracle_FNR']['fmt']} | "
                    f"{r['fixed_FPR']['fmt']} | {r['fixed_FNR']['fmt']} | {r['fixed_W0.2']['fmt']} | "
                    f"{r['delta_FPR']:+.1f} | {r['delta_FNR']:+.1f} |"
                )
        if not has_row:
            md.append("| — | （等待 `Power_box` 跑完后自动填充） | — | — | — | — | — | — | — | — |")
        md.append("")

    md_path.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"Power_box ready: {len(pb_done_list)}/6 ({pb_done_list}), pending: {pb_pend_list}")
    print(f"Saved:\n  - {md_path}\n  - {csv_path}\n  - {json_path}")


if __name__ == "__main__":
    evaluate_protocol_a()
