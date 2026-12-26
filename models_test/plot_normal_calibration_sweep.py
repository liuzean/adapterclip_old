r"""Zero-defect normal-only calibration sweep up to n_cal = 100 (capped at N_neg - 1 via exact LOO).

Evaluates all 6 algorithms (WinCLIP+, AdaptCLIP, AnomalyDINO, FoundAD, CARD, CARD-Lite)
across n_cal in [5, 10, 15, 20, 30, 50, 75, 100] using strictly disjoint normal splits:
  - When target < N_neg - 1: R=40 random disjoint splits (n_cal calibration normals,
    N_neg - n_cal held-out evaluation normals, ALL abnormal images).
  - When target >= N_neg - 1: exact Leave-One-Out (n_cal_eff = N_neg - 1 across all
    N_neg folds -> 100% zero leakage, 0 Monte Carlo noise, uses max available normals).

Generates:
  - normal_calibration_sweep_100.md / .csv / .json
  - normal_calibration_curve_up_to_100.png (300-DPI 2x2 Chinese publication chart)
under:
  E:\projects\FSAD\AdaptCLIP_old\Reference\comparison-algorithm_results\error_rates_3seed\
"""
from __future__ import annotations

import csv
import datetime
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ERR_ROOT = Path(r"E:\projects\FSAD\AdaptCLIP_old\Reference\comparison-algorithm_results\error_rates_3seed")
ALGORITHMS = ["WinCLIP+", "AdaptCLIP", "AnomalyDINO", "FoundAD", "CARD", "CARD-Lite"]
DATASETS_7 = ["mvtec", "Visa", "BTAD", "MPDD", "SDD", "DTD", "part_glass"]
DATASETS_8 = ["mvtec", "Visa", "BTAD", "MPDD", "SDD", "DTD", "part_glass", "Power_box"]
DATASETS_HIGH_N = ["Visa", "BTAD", "SDD", "part_glass"]  # classes with up to 100~400 normals
SEEDS = [10, 20, 30]
NCAL_GRID = [5, 10, 15, 20, 30, 50, 75, 100]
N_REPEATS = 40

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


def eval_class_sweep(y: np.ndarray, s: np.ndarray, rng: np.random.Generator) -> dict[tuple[int, str], tuple[float, float]]:
    norm_s = s[y == 0]
    anom_s = s[y == 1]
    n_neg = len(norm_s)
    out = {}

    # Precompute exact LOO (n_cal = n_neg - 1) ONCE per class (reused for all targets >= n_neg - 1)
    loo_cache = {}
    if n_neg >= 3:
        for rname, fn in RULES:
            fp_cnt = 0
            fn_rates = []
            for i in range(n_neg):
                cal = np.delete(norm_s, i)
                thr = fn(cal)
                if norm_s[i] >= thr:
                    fp_cnt += 1
                fn_rates.append(float((anom_s < thr).mean() * 100.0))
            loo_cache[rname] = (fp_cnt / float(n_neg) * 100.0, float(np.mean(fn_rates)))

    for target in NCAL_GRID:
        if target >= n_neg - 1:
            for rname, _ in RULES:
                out[(target, rname)] = loo_cache[rname]
        else:
            acc_f = {rname: [] for rname, _ in RULES}
            acc_n = {rname: [] for rname, _ in RULES}
            for _ in range(N_REPEATS):
                perm = rng.permutation(n_neg)
                cal = norm_s[perm[:target]]
                ev = norm_s[perm[target:]]
                for rname, fn in RULES:
                    thr = fn(cal)
                    acc_f[rname].append(float((ev >= thr).mean() * 100.0))
                    acc_n[rname].append(float((anom_s < thr).mean() * 100.0))
            for rname, _ in RULES:
                out[(target, rname)] = (float(np.mean(acc_f[rname])), float(np.mean(acc_n[rname])))
    return out


def plot_chart(summary_7: dict, summary_8: dict, summary_high: dict, out_png: Path):
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.4), dpi=300)
    plt.subplots_adjust(left=0.07, right=0.97, top=0.90, bottom=0.09, wspace=0.22, hspace=0.30)

    colors = {
        "WinCLIP+": "#8C8C8C",
        "AdaptCLIP": "#E67E22",
        "AnomalyDINO": "#2E86AB",
        "FoundAD": "#9B59B6",
        "CARD": "#C0392B",
        "CARD-Lite": "#1E8449",
    }
    markers = {
        "WinCLIP+": "v",
        "AdaptCLIP": "s",
        "AnomalyDINO": "^",
        "FoundAD": "D",
        "CARD": "o",
        "CARD-Lite": "*",
    }
    lws = {a: (2.6 if a in ("CARD", "CARD-Lite") else 1.7) for a in ALGORITHMS}
    msz = {a: (8.5 if a == "CARD-Lite" else (6.5 if a == "CARD" else 5.5)) for a in ALGORITHMS}

    x_idx = np.arange(len(NCAL_GRID))
    x_labels = [str(n) for n in NCAL_GRID]

    # Panel (a): FPR vs n_cal (Q95, 7 thesis datasets, 6 algorithms)
    ax = axes[0, 0]
    for algo in ALGORITHMS:
        ys = [summary_7[("Q95", n, algo)]["FPR"] for n in NCAL_GRID]
        ax.plot(x_idx, ys, label=algo, color=colors[algo], marker=markers[algo],
                linewidth=lws[algo], markersize=msz[algo], alpha=0.92)
    ax.axhline(5.0, color="#444444", linestyle="--", linewidth=1.1, label="Q95 理论目标 (5%)")
    ax.set_title("(a) 误检率 FPR 随标定正常品数变化（Q95，7 集宏平均）", fontsize=11.5, fontweight="bold", pad=8)
    ax.set_xlabel("标定正常品上限 $n_{\\mathrm{cal}}$（张，不足则取该类最大可用数）", fontsize=10)
    ax.set_ylabel("误检率 FPR (%) ↓", fontsize=10.5)
    ax.set_xticks(x_idx)
    ax.set_xticklabels(x_labels)
    ax.set_ylim(0, 22)
    ax.grid(True, linestyle=":", alpha=0.55)
    ax.legend(fontsize=8.2, ncol=2, loc="upper right", framealpha=0.92)

    # Panel (b): FNR vs n_cal (Q95, 7 thesis datasets, 6 algorithms)
    ax = axes[0, 1]
    for algo in ALGORITHMS:
        ys = [summary_7[("Q95", n, algo)]["FNR"] for n in NCAL_GRID]
        ax.plot(x_idx, ys, label=algo, color=colors[algo], marker=markers[algo],
                linewidth=lws[algo], markersize=msz[algo], alpha=0.92)
    # Annotate CARD-Lite endpoints
    y_cl_5 = summary_7[("Q95", 5, "CARD-Lite")]["FNR"]
    y_cl_100 = summary_7[("Q95", 100, "CARD-Lite")]["FNR"]
    ax.annotate(f"CARD-Lite: {y_cl_5:.1f}%", xy=(0, y_cl_5), xytext=(0.4, y_cl_5 - 2.8),
                fontsize=8.5, fontweight="bold", color=colors["CARD-Lite"])
    ax.annotate(f"{y_cl_100:.1f}%", xy=(len(NCAL_GRID) - 1, y_cl_100),
                xytext=(len(NCAL_GRID) - 1.75, y_cl_100 - 2.7),
                fontsize=8.5, fontweight="bold", color=colors["CARD-Lite"])
    ax.set_title("(b) 漏检率 FNR 随标定正常品数变化（Q95，7 集宏平均）", fontsize=11.5, fontweight="bold", pad=8)
    ax.set_xlabel("标定正常品上限 $n_{\\mathrm{cal}}$（张）", fontsize=10)
    ax.set_ylabel("漏检率 FNR (%) ↓", fontsize=10.5)
    ax.set_xticks(x_idx)
    ax.set_xticklabels(x_labels)
    ax.set_ylim(4, 34)
    ax.grid(True, linestyle=":", alpha=0.55)
    ax.legend(fontsize=8.2, ncol=2, loc="upper left", framealpha=0.92)

    # Panel (c): Industrial Weighted Error (0.2*FPR + 0.8*FNR) vs n_cal (Q95, 7ds solid + 8ds dashed for CARD-Lite)
    ax = axes[1, 0]
    for algo in ALGORITHMS:
        ys = [summary_7[("Q95", n, algo)]["W0.2"] for n in NCAL_GRID]
        ax.plot(x_idx, ys, label=algo, color=colors[algo], marker=markers[algo],
                linewidth=lws[algo], markersize=msz[algo], alpha=0.92)
    ys8_cl = [summary_8[("Q95", n, "CARD-Lite")]["W0.2"] for n in NCAL_GRID]
    ax.plot(x_idx, ys8_cl, label="CARD-Lite (8集含Power_box)", color=colors["CARD-Lite"],
            linestyle="--", marker="*", linewidth=1.8, markersize=7.0, alpha=0.8)
    ax.set_title("(c) 工业加权错误率（0.2·FPR + 0.8·FNR）随 $n_{\\mathrm{cal}}$ 变化", fontsize=11.5, fontweight="bold", pad=8)
    ax.set_xlabel("标定正常品上限 $n_{\\mathrm{cal}}$（张）", fontsize=10)
    ax.set_ylabel("工业加权错误率 (%) ↓", fontsize=10.5)
    ax.set_xticks(x_idx)
    ax.set_xticklabels(x_labels)
    ax.set_ylim(8, 28)
    ax.grid(True, linestyle=":", alpha=0.55)
    ax.legend(fontsize=8.0, ncol=2, loc="upper left", framealpha=0.92)

    # Panel (d): CARD-Lite across 5 calibration rules (FPR dashed, FNR dotted? Better: W0.2 + FPR/FNR tradeoff on high-N datasets)
    ax = axes[1, 1]
    rule_styles = [
        ("Q95", "#1E8449", "o", "Q95（95%分位数）"),
        ("Q99", "#2980B9", "s", "Q99（99%分位数）"),
        ("mu+1.5s", "#D35400", "^", "μ + 1.5σ"),
        ("mu+2.0s", "#8E44AD", "D", "μ + 2.0σ"),
        ("mu+3.0s", "#7F8C8D", "v", "μ + 3.0σ"),
    ]
    for rname, col, mk, lbl in rule_styles:
        ys_w = [summary_7[(rname, n, "CARD-Lite")]["W0.2"] for n in NCAL_GRID]
        ys_f = [summary_7[(rname, n, "CARD-Lite")]["FPR"] for n in NCAL_GRID]
        ax.plot(x_idx, ys_w, label=f"{lbl} 加权错", color=col, marker=mk, linewidth=2.2, markersize=6.0)
        ax.plot(x_idx, ys_f, color=col, linestyle="--", linewidth=1.2, alpha=0.65)
    # Dummy handle to explain dashed lines
    ax.plot([], [], color="#333333", linestyle="-", linewidth=2.0, label="实线：工业加权错误率")
    ax.plot([], [], color="#333333", linestyle="--", linewidth=1.3, label="虚线：对应误检率 FPR")
    ax.set_title("(d) CARD-Lite 不同零缺陷标定规则对比（7 集宏平均）", fontsize=11.5, fontweight="bold", pad=8)
    ax.set_xlabel("标定正常品上限 $n_{\\mathrm{cal}}$（张）", fontsize=10)
    ax.set_ylabel("错误率 / 误检率 (%) ↓", fontsize=10.5)
    ax.set_xticks(x_idx)
    ax.set_xticklabels(x_labels)
    ax.set_ylim(0, 24)
    ax.grid(True, linestyle=":", alpha=0.55)
    ax.legend(fontsize=7.8, ncol=2, loc="upper right", framealpha=0.92)

    fig.suptitle(
        "零缺陷样本在线标定分析：标定正常品数量（5 → 100 张）对误检率、漏检率与工业加权错误率的影响（4-shot，3-seed 均值）",
        fontsize=13.2, fontweight="bold", y=0.965,
    )
    fig.savefig(out_png, dpi=300)
    plt.close(fig)
    print("Saved chart:", out_png)


def main():
    # Evaluate 4-shot across all 6 algos x 8 datasets x 3 seeds
    k = 4
    raw = {}  # (algo, ds, s, n_cal, rule) -> (fpr, fnr)
    for algo in ALGORITHMS:
        for ds in DATASETS_8:
            for s in SEEDS:
                by_cls = load_scores(algo, ds, k, s)
                rng = np.random.default_rng(7700 + s)
                acc_f = defaultdict(list)
                acc_n = defaultdict(list)
                for c, (y, sc) in by_cls.items():
                    res_c = eval_class_sweep(y, sc, rng)
                    for key, (fp, fn) in res_c.items():
                        acc_f[key].append(fp)
                        acc_n[key].append(fn)
                for key in acc_f:
                    n_cal, rname = key
                    raw[(algo, ds, s, n_cal, rname)] = (float(np.mean(acc_f[key])), float(np.mean(acc_n[key])))

    def agg_scope(ds_list: list[str]) -> dict:
        out = {}
        for rname, _ in RULES:
            for n in NCAL_GRID:
                for algo in ALGORITHMS:
                    fs = [float(np.mean([raw[(algo, ds, s, n, rname)][0] for ds in ds_list])) for s in SEEDS]
                    ns = [float(np.mean([raw[(algo, ds, s, n, rname)][1] for ds in ds_list])) for s in SEEDS]
                    ws = [0.2 * f + 0.8 * fn for f, fn in zip(fs, ns)]
                    out[(rname, n, algo)] = {
                        "FPR": round(float(np.mean(fs)), 2),
                        "FPR_std": round(float(np.std(fs, ddof=1)), 2),
                        "FNR": round(float(np.mean(ns)), 2),
                        "FNR_std": round(float(np.std(ns, ddof=1)), 2),
                        "W0.2": round(float(np.mean(ws)), 2),
                        "W0.2_std": round(float(np.std(ws, ddof=1)), 2),
                    }
        return out

    s7 = agg_scope(DATASETS_7)
    s8 = agg_scope(DATASETS_8)
    s_hi = agg_scope(DATASETS_HIGH_N)

    out_png = ERR_ROOT / "normal_calibration_curve_up_to_100.png"
    plot_chart(s7, s8, s_hi, out_png)

    # Write Markdown + CSV + JSON
    ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    md = [
        "# 零缺陷样本在线标定数量扫描（5 → 100 张正常良品，4-shot，3-seed 均值）",
        "",
        f"- 更新时间：`{ts}`",
        "- 无泄露协议：当目标张数小于该类正常品数 `N_neg - 1` 时，随机严格切分 40 次；当目标张数 ≥ `N_neg - 1` 时，采用该类最大可用正常品数 `N_neg - 1` 的精确留一法（LOO），保证 0 样本重叠、0 缺陷标签泄露。",
        f"- 图表路径：`{out_png}`",
        "",
        "## 一、CARD-Lite 在 `Q95` 与 `Q99` 与 `μ+2σ` 下随标定正常品数变化（7 集 / 8 集含 Power_box / 高正常量 4 集，%）",
        "",
        "| 标定规则 | n_cal 上限 | 7 集 FPR | 7 集 FNR | 7 集加权错 | 8 集(含PB) FPR | 8 集 FNR | 8 集加权错 | 高正常量4集(Visa/BTAD/SDD/glass) FPR / FNR / 加权错 |",
        "| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for rname in ("Q95", "Q99", "mu+2.0s"):
        for n in NCAL_GRID:
            a7 = s7[(rname, n, "CARD-Lite")]
            a8 = s8[(rname, n, "CARD-Lite")]
            ah = s_hi[(rname, n, "CARD-Lite")]
            md.append(
                f"| `{rname}` | {n} | {a7['FPR']:.1f} | {a7['FNR']:.1f} | **{a7['W0.2']:.1f}** | "
                f"{a8['FPR']:.1f} | {a8['FNR']:.1f} | **{a8['W0.2']:.1f}** | "
                f"{ah['FPR']:.1f} / {ah['FNR']:.1f} / **{ah['W0.2']:.1f}** |"
            )

    md += [
        "",
        "## 二、六对比算法在 `Q95` 规则下随标定正常品数变化（7 集宏平均：FPR / FNR / 工业加权错，%）",
        "",
        "| n_cal 上限 | WinCLIP+ | AdaptCLIP | AnomalyDINO | FoundAD | CARD | CARD-Lite |",
        "| :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for n in NCAL_GRID:
        cells = [str(n)]
        for algo in ALGORITHMS:
            a = s7[("Q95", n, algo)]
            cells.append(f"{a['FPR']:.1f} / {a['FNR']:.1f} / **{a['W0.2']:.1f}**")
        md.append("| " + " | ".join(cells) + " |")

    md_path = ERR_ROOT / "normal_calibration_sweep_100.md"
    csv_path = ERR_ROOT / "normal_calibration_sweep_100.csv"
    json_path = ERR_ROOT / "normal_calibration_sweep_100.json"
    md_path.write_text("\n".join(md) + "\n", encoding="utf-8")

    csv_rows = []
    for scope_name, sc_dict in [("7ds_thesis", s7), ("8ds_with_Power_box", s8), ("4ds_high_normals", s_hi)]:
        for rname, _ in RULES:
            for n in NCAL_GRID:
                for algo in ALGORITHMS:
                    d = sc_dict[(rname, n, algo)]
                    csv_rows.append({"scope": scope_name, "rule": rname, "n_cal_cap": n, "algorithm": algo, **d})
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        w.writeheader()
        w.writerows(csv_rows)
    json_path.write_text(json.dumps({"updated_at": ts, "rows": csv_rows}, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n".join(md))


if __name__ == "__main__":
    main()
