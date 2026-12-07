r"""Plan A: Zero-retrain offline FPR / FNR / FPR@95%TPR / Industrial Weighted Error calculator.

Reads existing per-image prediction ledgers (image_scores.csv) across the 6 core target
datasets (Visa, BTAD, MPDD, SDD, DTD, part_glass) x 1/2/4-shot (seed = 10) for:
  1. AdaptCLIP (A)
  2. +RMA/CRA/双输出 (Q)
  3. +D4/HFlip (T)
  4. 纯冻结 DINOv2 (DINO_only)
  5. CARD (Ours)
  6. CARD-Lite (Ours)

Computes per-category (then dataset macro-averaged, then 6-dataset macro-averaged):
  - FPR@F1max (%) : False Positive Rate (误检率) at the optimal F1max threshold
  - FNR@F1max (%) : False Negative Rate (漏检率) at the optimal F1max threshold
  - FPR@W0.2 (%)  : False Positive Rate at min(0.2*FPR + 0.8*FNR) industrial threshold
  - FNR@W0.2 (%)  : False Negative Rate at min(0.2*FPR + 0.8*FNR) industrial threshold
  - WeightedErr (%): min_t (0.2*FPR(t) + 0.8*FNR(t))
  - FPR@95%TPR (%): Minimum False Positive Rate while keeping Recall >= 95% (FNR <= 5%)
  - part_glass exact confusion counts (TP, FN, FP, TN out of 29 abnormal + 100 normal)

Outputs saved to:
  E:\projects\FSAD\AdaptCLIP_old\Reference\comparison-algorithm_results\error_rates_offline\
"""
from __future__ import annotations

import csv
import datetime
import json
from collections import defaultdict
from pathlib import Path
import numpy as np

RES_ROOT = Path(r"E:\projects\FSAD\AdaptCLIP_old\results")
OUT_ROOT = Path(r"E:\projects\FSAD\AdaptCLIP_old\Reference\comparison-algorithm_results\error_rates_offline")

SIX_DATASETS = ["Visa", "BTAD", "MPDD", "SDD", "DTD", "part_glass"]
SHOTS = [1, 2, 4]


def resolve_ds_dir(base: Path, ds: str) -> Path:
    for cand in (ds, ds.lower(), "VisA" if ds == "Visa" else ds):
        p = base / cand
        if p.is_dir():
            return p
    raise FileNotFoundError(f"Dataset dir '{ds}' not found under {base}")


def compute_binary_error_metrics(labels: np.ndarray, scores: np.ndarray) -> dict:
    """Compute exact threshold-based FPR, FNR, WeightedErr, and FPR@95%TPR for one class."""
    y = np.asarray(labels, dtype=np.int64)
    s = np.nan_to_num(np.asarray(scores, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return {}

    # Candidate thresholds: all distinct score values + (+inf so all predicted 0)
    uniq = np.unique(s)
    thresholds = np.concatenate([uniq, [uniq[-1] + 1e-9]])

    # Vectorized sweep over thresholds: pred = (s >= thr)
    order = np.argsort(-s)
    s_sorted = s[order]
    y_sorted = y[order]

    # Prefix sums at distinct score boundaries
    tps_all = np.cumsum(y_sorted)
    fps_all = np.cumsum(1 - y_sorted)
    # Keep last index of each distinct score value
    distinct_end = np.r_[np.where(s_sorted[:-1] != s_sorted[1:])[0], len(s_sorted) - 1]
    tp = np.r_[0, tps_all[distinct_end]]
    fp = np.r_[0, fps_all[distinct_end]]
    fn = n_pos - tp
    tn = n_neg - fp

    tpr = tp / n_pos
    fpr = fp / n_neg
    fnr = fn / n_pos
    prec = np.where((tp + fp) > 0, tp / np.maximum(tp + fp, 1), 0.0)
    f1 = np.where((prec + tpr) > 0, 2.0 * prec * tpr / np.maximum(prec + tpr, 1e-12), 0.0)
    w_err = 0.2 * fpr + 0.8 * fnr

    # 1) Optimal F1max operating point (tie-break: lower FNR, then lower FPR)
    best_f1_idx = int(np.lexsort((fpr, fnr, -f1))[0])
    # 2) Optimal industrial weighted error (0.2*FPR + 0.8*FNR) operating point
    best_w_idx = int(np.lexsort((fpr, fnr, w_err))[0])
    # 3) Minimum FPR with TPR >= 0.95 (FNR <= 5%)
    valid_95 = np.where(tpr >= 0.95 - 1e-12)[0]
    idx_95 = int(valid_95[np.argmin(fpr[valid_95])]) if len(valid_95) > 0 else int(np.argmax(tpr))

    return {
        "FPR@F1max": float(fpr[best_f1_idx] * 100.0),
        "FNR@F1max": float(fnr[best_f1_idx] * 100.0),
        "FPR@W0.2": float(fpr[best_w_idx] * 100.0),
        "FNR@W0.2": float(fnr[best_w_idx] * 100.0),
        "WeightedErr": float(w_err[best_w_idx] * 100.0),
        "FPR@95%TPR": float(fpr[idx_95] * 100.0),
        "cm_F1max": {"TP": int(tp[best_f1_idx]), "FN": int(fn[best_f1_idx]), "FP": int(fp[best_f1_idx]), "TN": int(tn[best_f1_idx])},
        "cm_W0.2": {"TP": int(tp[best_w_idx]), "FN": int(fn[best_w_idx]), "FP": int(fp[best_w_idx]), "TN": int(tn[best_w_idx])},
        "cm_95TPR": {"TP": int(tp[idx_95]), "FN": int(fn[idx_95]), "FP": int(fp[idx_95]), "TN": int(tn[idx_95])},
    }


def eval_csv(csv_path: Path, score_col: str) -> tuple[dict, dict]:
    by_cls = defaultdict(lambda: ([], []))
    with open(csv_path, "r", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            by_cls[row["Category"]][0].append(int(row["Label"]))
            by_cls[row["Category"]][1].append(float(row[score_col]))
    per_cls = {}
    for cls, (ys, ss) in by_cls.items():
        per_cls[cls] = compute_binary_error_metrics(np.asarray(ys), np.asarray(ss))
    metric_keys = ["FPR@F1max", "FNR@F1max", "FPR@W0.2", "FNR@W0.2", "WeightedErr", "FPR@95%TPR"]
    ds_mean = {m: float(np.mean([per_cls[c][m] for c in per_cls])) for m in metric_keys}
    return ds_mean, per_cls


def main():
    sources = [
        ("AdaptCLIP (A)", RES_ROOT / "baseline_error_rates" / "A_seed10", "Score"),
        ("Q (+双输出)", RES_ROOT / "pqa_cra_fresh_dual_output" / "O_fresh_dual_seed10", "O_fresh_dual"),
        ("T (+D4/HFlip)", RES_ROOT / "q_refaug_tta_dino" / "V_T_dino_midhigh4_linear_wi20_wp20_seed10_run02", "T_branch"),
        ("DINO_only", RES_ROOT / "q_refaug_tta_dino" / "V_T_dino_midhigh4_linear_wi20_wp20_seed10_run02", "DINO_only"),
        ("CARD (Ours)", RES_ROOT / "q_refaug_tta_dino" / "V_T_dino_midhigh4_linear_wi20_wp20_seed10_run02", "T_dino"),
        ("CARD-Lite (Ours)", RES_ROOT / "p14_single_refaug_tta_dino" / "X_P14_single_dino_midhigh4_linear_k1_wi20_wp20_seed10", "P14_dino_img35"),
    ]
    metric_keys = ["FPR@F1max", "FNR@F1max", "FPR@W0.2", "FNR@W0.2", "WeightedErr", "FPR@95%TPR"]

    results = {}
    part_glass_cm = {}
    for name, base_dir, col in sources:
        results[name] = {}
        part_glass_cm[name] = {}
        for k in SHOTS:
            ds_means = {}
            for ds in SIX_DATASETS:
                ds_dir = resolve_ds_dir(base_dir, ds)
                csv_p = ds_dir / f"{k}shot_seed10" / "image_scores.csv"
                dm, per_cls = eval_csv(csv_p, col)
                ds_means[ds] = dm
                if ds == "part_glass":
                    part_glass_cm[name][str(k)] = next(iter(per_cls.values()))
            macro = {m: round(float(np.mean([ds_means[ds][m] for ds in SIX_DATASETS])), 2) for m in metric_keys}
            results[name][str(k)] = {"macro": macro, "per_ds": {ds: {m: round(ds_means[ds][m], 2) for m in metric_keys} for ds in SIX_DATASETS}}

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    (OUT_ROOT / "offline_error_rates_seed10.json").write_text(
        json.dumps({"updated_at": ts, "datasets": SIX_DATASETS, "results": results, "part_glass_cm": part_glass_cm}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    csv_rows = []
    for k in SHOTS:
        for name, _, _ in sources:
            m = results[name][str(k)]["macro"]
            csv_rows.append({"shot": k, "method": name, **m})
    with open(OUT_ROOT / "offline_error_rates_seed10.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["shot", "method"] + metric_keys)
        w.writeheader()
        w.writerows(csv_rows)

    md = [
        "# 方案 A：六数据集（seed = 10）离线误检率（FPR）与漏检率（FNR）演进统计",
        "",
        f"- 统计时间：`{ts}`（纯离线基于已保存逐图打分 `image_scores.csv`，零重跑）",
        f"- 覆盖数据集（6）：`{', '.join(SIX_DATASETS)}`",
        "- 口径说明：",
        "  - `FPR@F1max` / `FNR@F1max`：最优 F1max 阈值下的误检率（正常判缺陷）与漏检率（缺陷判正常）；",
        "  - `FPR@W0.2` / `FNR@W0.2` / `WeightedErr`：工业加权错误率 $0.2 \\cdot \\text{FPR} + 0.8 \\cdot \\text{FNR}$ 最优阈值下的误检率与漏检率；",
        "  - `FPR@95%TPR`：强制漏检率 ≤ 5%（召回率 ≥ 95%）条件下的最低误检率。",
        "",
        "## 一、六数据集宏平均误检率与漏检率（%，越低越好）",
        "",
        "| Shot | 方法 | FPR@F1max | FNR@F1max | FPR@W0.2 | FNR@W0.2 | 加权错误率 | FPR@95%TPR |",
        "| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for k in SHOTS:
        for name, _, _ in sources:
            m = results[name][str(k)]["macro"]
            b = "**" if "CARD" in name else ""
            md.append(
                f"| {k}-shot | {b}{name}{b} | {m['FPR@F1max']:.2f} | {m['FNR@F1max']:.2f} | "
                f"{m['FPR@W0.2']:.2f} | {m['FNR@W0.2']:.2f} | {b}{m['WeightedErr']:.2f}{b} | {b}{m['FPR@95%TPR']:.2f}{b} |"
            )

    md += [
        "",
        "## 二、自建玻璃屏幕数据集 `part_glass` 混淆矩阵明细（100 张正常 + 29 张异常，最优 F1max / 95%TPR 阈值）",
        "",
        "| Shot | 方法 | F1max 下误检 (FP/100) | F1max 下漏检 (FN/29) | FPR@F1max (%) | FNR@F1max (%) | 95%TPR 下误检 (FP/100) | FPR@95%TPR (%) |",
        "| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for k in SHOTS:
        for name, _, _ in sources:
            info = part_glass_cm[name][str(k)]
            cm1 = info["cm_F1max"]
            cm95 = info["cm_95TPR"]
            md.append(
                f"| {k}-shot | {name} | {cm1['FP']}/100 | {cm1['FN']}/29 | {info['FPR@F1max']:.1f} | {info['FNR@F1max']:.1f} | "
                f"{cm95['FP']}/100 | {info['FPR@95%TPR']:.1f} |"
            )

    md_text = "\n".join(md) + "\n"
    (OUT_ROOT / "offline_error_rates_seed10.md").write_text(md_text, encoding="utf-8")
    print(md_text)


if __name__ == "__main__":
    main()
