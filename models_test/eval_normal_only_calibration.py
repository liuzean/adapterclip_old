r"""Zero-defect-label normal-only threshold calibration evaluator (strictly disjoint split).

Reads existing per-image raw scores (`scores_seed{10,20,30}.csv`) from:
  E:\projects\FSAD\AdaptCLIP_old\Reference\comparison-algorithm_results\error_rates_3seed\

For every (algorithm, dataset, class, k_shot, seed), splits ONLY the normal (label=0)
images disjointly into:
  - Calibration normals (n_cal normal images, ZERO abnormal images!) -> estimates threshold
  - Held-out evaluation normals (remaining normal images) + ALL abnormal images -> evaluates FPR & FNR

Evaluates across multiple realistic normal-sample budgets:
  - n_cal = 5   (extreme few-normal cold-start: only 5 normal samples)
  - n_cal = 10  (small first-article batch: 10 normal samples)
  - n_cal = 30  (standard first-article batch: up to 30 normal samples, capped at 50% of class normals)

And multiple zero-defect threshold rules:
  - Q95     : 95th percentile of calibration normal scores
  - Q99     : 99th percentile of calibration normal scores
  - mu+1.5s : mean + 1.5 * std (ddof=1) of calibration normal scores
  - mu+2.0s : mean + 2.0 * std (ddof=1)
  - mu+3.0s : mean + 3.0 * std (ddof=1)

Repeats R=20 random disjoint normal splits per (class, seed) to eliminate split variance.

Outputs saved to:
  E:\projects\FSAD\AdaptCLIP_old\Reference\comparison-algorithm_results\error_rates_3seed\
    - normal_only_threshold_calibration.{md,csv,json}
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
DATASETS_7 = ["mvtec", "Visa", "BTAD", "MPDD", "SDD", "DTD", "part_glass"]
DATASETS_8 = ["mvtec", "Visa", "BTAD", "MPDD", "SDD", "DTD", "part_glass", "Power_box"]
SHOTS = [1, 2, 4]
SEEDS = [10, 20, 30]
N_REPEATS = 20

RULES = [
    ("Q95", lambda arr: float(np.percentile(arr, 95))),
    ("Q99", lambda arr: float(np.percentile(arr, 99))),
    ("mu+1.5s", lambda arr: float(np.mean(arr) + 1.5 * np.std(arr, ddof=1))),
    ("mu+2.0s", lambda arr: float(np.mean(arr) + 2.0 * np.std(arr, ddof=1))),
    ("mu+3.0s", lambda arr: float(np.mean(arr) + 3.0 * np.std(arr, ddof=1))),
]


def load_scores(algo: str, ds: str, k: int, s: int) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    p = ERR_ROOT / algo / ds / f"{k}shot" / f"scores_seed{s}.csv"
    by_cls = defaultdict(lambda: ([], []))
    with open(p, "r", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            by_cls[row["Category"]][0].append(int(row["Label"]))
            by_cls[row["Category"]][1].append(float(row["Score"]))
    return {c: (np.asarray(ys, dtype=np.int64), np.asarray(ss, dtype=np.float64)) for c, (ys, ss) in by_cls.items()}


def eval_class_disjoint(y: np.ndarray, s: np.ndarray, n_cal_target: int, rng: np.random.Generator) -> dict[str, tuple[float, float]]:
    norm_s = s[y == 0]
    anom_s = s[y == 1]
    n_neg = len(norm_s)
    # Keep at least 4 held-out normals for evaluation and at least 2 calibration normals
    n_cal = max(2, min(n_cal_target, n_neg // 2))
    out = {rname: ([], []) for rname, _ in RULES}
    for _ in range(N_REPEATS):
        perm = rng.permutation(n_neg)
        cal_s = norm_s[perm[:n_cal]]
        ev_norm = norm_s[perm[n_cal:]]
        for rname, fn in RULES:
            thr = fn(cal_s)
            fpr = float((ev_norm >= thr).mean() * 100.0)
            fnr = float((anom_s < thr).mean() * 100.0)
            out[rname][0].append(fpr)
            out[rname][1].append(fnr)
    return {rname: (float(np.mean(v[0])), float(np.mean(v[1]))) for rname, v in out.items()}


def main():
    # First inspect min/median normal counts per dataset
    norm_stats = {}
    for ds in DATASETS_8:
        d = load_scores("CARD-Lite", ds, 4, 10)
        cnts = [int((y == 0).sum()) for y, _ in d.values()]
        norm_stats[ds] = {"classes": len(cnts), "min_normals": min(cnts), "median_normals": int(np.median(cnts)), "max_normals": max(cnts)}

    budgets = [5, 10, 30]
    results = {}  # (budget, k, algo, ds, seed, rule) -> (fpr, fnr)

    for b in budgets:
        for k in SHOTS:
            for algo in ALGORITHMS:
                for ds in DATASETS_8:
                    for s in SEEDS:
                        by_cls = load_scores(algo, ds, k, s)
                        rng = np.random.default_rng(1000 * b + 100 * k + s)
                        per_rule_f = {rname: [] for rname, _ in RULES}
                        per_rule_n = {rname: [] for rname, _ in RULES}
                        for c, (y, sc) in by_cls.items():
                            res_c = eval_class_disjoint(y, sc, b, rng)
                            for rname, (fp, fn) in res_c.items():
                                per_rule_f[rname].append(fp)
                                per_rule_n[rname].append(fn)
                        for rname, _ in RULES:
                            results[(b, k, algo, ds, s, rname)] = (
                                float(np.mean(per_rule_f[rname])),
                                float(np.mean(per_rule_n[rname])),
                            )

    def summarize(b: int, k: int, ds_list: list[str], rname: str) -> dict:
        out = {}
        for algo in ALGORITHMS:
            f_s = [float(np.mean([results[(b, k, algo, ds, s, rname)][0] for ds in ds_list])) for s in SEEDS]
            n_s = [float(np.mean([results[(b, k, algo, ds, s, rname)][1] for ds in ds_list])) for s in SEEDS]
            w_s = [0.2 * f + 0.8 * n for f, n in zip(f_s, n_s)]
            out[algo] = {
                "FPR": f"{np.mean(f_s):.1f} ± {np.std(f_s, ddof=1):.1f}",
                "FNR": f"{np.mean(n_s):.1f} ± {np.std(n_s, ddof=1):.1f}",
                "W0.2": f"{np.mean(w_s):.1f} ± {np.std(w_s, ddof=1):.1f}",
                "FPR_m": round(float(np.mean(f_s)), 2),
                "FNR_m": round(float(np.mean(n_s)), 2),
                "W0.2_m": round(float(np.mean(w_s)), 2),
            }
        return out

    ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    md = [
        "# 零缺陷样本在线标定评测（仅用目标类少量正常良品定阈值，严格切分防泄露）",
        "",
        f"- 更新时间：`{ts}`",
        "- 评测协议：每个类别的正常品严格随机切分为【标定正常品 `n_cal`】与【留出测试正常品】（零重叠，且完全不接触任何异常样本）；每类重复 20 次随机切分 × 3 种子取均值。",
        "- 说明：若某类正常品总数较少，实际 `n_cal = min(目标张数, 该类正常品总数 // 2)` 以保证至少留一半正常品独立测误检率。",
        "",
        "## 一、7 个论文数据集宏平均（4-shot，不同标定规则与正常品数量对比，%）",
        "",
        "| 标定正常品数 | 标定规则 | 算法 | FPR (误检) ↓ | FNR (漏检) ↓ | 工业加权错(0.2/0.8) ↓ |",
        "| :---: | :---: | :--- | :---: | :---: | :---: |",
    ]

    csv_rows = []
    for b in budgets:
        for rname, _ in RULES:
            s7 = summarize(b, 4, DATASETS_7, rname)
            s8 = summarize(b, 4, DATASETS_8, rname)
            for algo in ALGORITHMS:
                if rname in ("Q95", "Q99", "mu+1.5s", "mu+2.0s", "mu+3.0s"):
                    md.append(
                        f"| n_cal≤{b} | `{rname}` | **{algo}** | {s7[algo]['FPR']} | {s7[algo]['FNR']} | {s7[algo]['W0.2']} |"
                    )
                for scope, sd in [("7ds_thesis", s7), ("8ds_with_Power_box", s8)]:
                    csv_rows.append({
                        "scope": scope, "shot": 4, "n_cal_cap": b, "rule": rname, "algorithm": algo,
                        "FPR": sd[algo]["FPR"], "FNR": sd[algo]["FNR"], "W0.2": sd[algo]["W0.2"],
                        "FPR_mean": sd[algo]["FPR_m"], "FNR_mean": sd[algo]["FNR_m"], "W0.2_mean": sd[algo]["W0.2_m"],
                    })

    # Compact summary table for 4-shot across 7ds and 8ds for key rules
    md += [
        "",
        "## 二、8 个数据集含 Power_box 宏平均（4-shot，推荐规则 `Q95` / `mu+2.0s` / `Q99`，%）",
        "",
        "| 标定正常品数 | 标定规则 | 算法 | 7 集 FPR / FNR / W0.2 ↓ | 8 集(含Power_box) FPR / FNR / W0.2 ↓ |",
        "| :---: | :---: | :--- | :---: | :---: |",
    ]
    for b in budgets:
        for rname in ("Q95", "mu+2.0s", "Q99"):
            s7 = summarize(b, 4, DATASETS_7, rname)
            s8 = summarize(b, 4, DATASETS_8, rname)
            for algo in ALGORITHMS:
                md.append(
                    f"| n_cal≤{b} | `{rname}` | **{algo}** | "
                    f"{s7[algo]['FPR_m']:.1f} / {s7[algo]['FNR_m']:.1f} / **{s7[algo]['W0.2_m']:.1f}** | "
                    f"{s8[algo]['FPR_m']:.1f} / {s8[algo]['FNR_m']:.1f} / **{s8[algo]['W0.2_m']:.1f}** |"
                )

    # Also print 1-shot & 2-shot for mu+2.0s & Q95 at n_cal<=5, 10, 30
    md += [
        "",
        "## 三、全 Shot（1 / 2 / 4-shot）对比：`n_cal ≤ 10` 张良品 × `Q95` 与 `mu+2.0s`（7 集宏平均，%）",
        "",
        "| Shot | 标定规则 | 算法 | FPR (误检) ↓ | FNR (漏检) ↓ | 工业加权错(0.2/0.8) ↓ |",
        "| :---: | :---: | :--- | :---: | :---: | :---: |",
    ]
    for k in SHOTS:
        for rname in ("Q95", "mu+2.0s"):
            s7 = summarize(10, k, DATASETS_7, rname)
            for algo in ALGORITHMS:
                md.append(f"| {k}-shot | `{rname}` | **{algo}** | {s7[algo]['FPR']} | {s7[algo]['FNR']} | {s7[algo]['W0.2']} |")

    # Per-dataset at 4-shot, n_cal<=10, Q95 and mu+2.0s for CARD-Lite vs others
    md += [
        "",
        "## 四、逐数据集明细（4-shot，`n_cal ≤ 10` 张良品，`Q95` 标定，FPR / FNR，%）",
        "",
        "| 数据集 | 每类正常品数(min~max) | WinCLIP+ | AdaptCLIP | AnomalyDINO | FoundAD | CARD | CARD-Lite |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for ds in DATASETS_8:
        st = norm_stats[ds]
        row = [ds, f"{st['min_normals']}~{st['max_normals']}"]
        for algo in ALGORITHMS:
            f_m = np.mean([results[(10, 4, algo, ds, s, "Q95")][0] for s in SEEDS])
            n_m = np.mean([results[(10, 4, algo, ds, s, "Q95")][1] for s in SEEDS])
            row.append(f"{f_m:.1f} / {n_m:.1f}")
        md.append("| " + " | ".join(row) + " |")

    md_path = ERR_ROOT / "normal_only_threshold_calibration.md"
    csv_path = ERR_ROOT / "normal_only_threshold_calibration.csv"
    json_path = ERR_ROOT / "normal_only_threshold_calibration.json"
    md_path.write_text("\n".join(md) + "\n", encoding="utf-8")
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        w.writeheader()
        w.writerows(csv_rows)
    json_path.write_text(json.dumps({"updated_at": ts, "norm_stats": norm_stats, "rows": csv_rows}, indent=2, ensure_ascii=False), encoding="utf-8")

    # Print key tables to stdout
    print("\n".join(md[md.index("## 二、8 个数据集含 Power_box 宏平均（4-shot，推荐规则 `Q95` / `mu+2.0s` / `Q99`，%）"):]))


if __name__ == "__main__":
    main()
