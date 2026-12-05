r"""Cross-backbone fusion weight sensitivity sweep (w in [0.0, 1.0]) for CARD.

Evaluates CARD across all 7 target datasets (mvtec, Visa, BTAD, MPDD, SDD, DTD,
part_glass) x 1/2/4-shot (seed=10) while sweeping the linear fusion weight
w in {0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 1.0}:
  - w = 0.00 : Pure CLIP dual-output + D4/HFlip branch (T only)
  - w = 0.20 : Locked CARD default operating point (chosen on source validation)
  - w = 1.00 : Pure frozen DINOv2 ViT-L/14-reg4 branch (DINO_only)

Mathematical efficiency (1-pass exact reuse):
  Per category, encodes CLIP (O15 + P14) and DINOv2 branch outputs ONCE per shot,
  then evaluates all 14 fusion weights directly from the cached (t_map, t_score,
  dino_map, dino_score) tensors — 14x faster with 0.0 numerical approximation!
  Because image metrics depend strictly on w_i and pixel metrics depend strictly
  on w_p, one sweep simultaneously yields the exact w_i sensitivity curve, the
  exact w_p sensitivity curve, and the coupled 6-metric mean curve.

Outputs saved to:
  E:\projects\FSAD\AdaptCLIP_old\Reference\comparison-algorithm_results\fusion_weight_sensitivity
    - per_dataset/<ds>.json            (resume-safe per-dataset cache)
    - fusion_weight_sweep.json / .csv / .md
    - fusion_weight_sensitivity_curve.png (300 DPI thesis-ready figure)
    - fusion_weight_sensitivity_curve.pdf (vector figure)

Usage:
  python models_test/sweep_fusion_weights.py
  python models_test/sweep_fusion_weights.py --shots 1 2 4 --seed 10
  python models_test/sweep_fusion_weights.py --datasets mvtec Visa part_glass --shots 4
"""
from __future__ import annotations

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

WORKSPACE_ROOT = Path(r"E:\projects\FSAD\AdaptCLIP_old")
DATASETS_ROOT = Path(r"E:\projects\datasets")
OUT_ROOT = (
    WORKSPACE_ROOT
    / "Reference"
    / "comparison-algorithm_results"
    / "fusion_weight_sensitivity"
)

ADAPTCLIP_PYTHON = Path(r"E:\env\miniconda\Hold_temporarily\envs\Adaptclip\python.exe")

SEVEN_DATASETS = ["mvtec", "Visa", "BTAD", "MPDD", "SDD", "DTD", "part_glass"]
DEFAULT_WEIGHTS = [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 1.0]
METRICS_ORDER = ["I-AUROC", "I-AP", "I-F1max", "P-AUROC", "P-AP", "P-F1max"]

CARD_WEIGHTS = {
    "pretrained_backbone": Path(r"E:\projects\FSAD\AdaptCLIP\checkpoint\train_base\ViT-L-14-336px.pt"),
    "dino_checkpoint": Path(r"E:\projects\FSAD\AdaptCLIP_old\checkpoint\DINOV2\dinov2_vitl14_reg4_pretrain.pth"),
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
}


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


def run_dataset_worker(dataset: str, shots: list[int], seed: int, weights: list[float], out_json: Path):
    import numpy as np
    import torch
    import torch.utils.data as data
    from tqdm import tqdm

    sys.path.insert(0, str(WORKSPACE_ROOT))
    sys.path.insert(0, str(WORKSPACE_ROOT / "models_test"))

    from dino_align_model import (
        fuse_values,
        grid_to_map_and_score,
        knn1_cosine_distance_grid,
        resolve_dino_layers,
    )
    from eval_comparison_experiment_v import (
        ExperimentVBundle,
        SingleClassTestDataset,
        assemble_combo_memories,
        encode_unique_refs_dual,
        evaluate_six_metrics_isolated,
        sample_indices_official,
    )
    from q_refaug_tta_model import apply_view, invert_view, resolve_query_views, resolve_ref_views
    from tools import get_transform, setup_seed

    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    setup_seed(seed)

    ref_views = resolve_ref_views("d4")
    query_views = resolve_query_views("hflip")
    dino_layers = resolve_dino_layers("midhigh4")
    src = CARD_WEIGHTS["train_on_visa"] if dataset.lower() == "mvtec" else CARD_WEIGHTS["train_on_mvtec"]

    bundle = ExperimentVBundle(
        h_checkpoint=src["H"],
        o_checkpoint=src["O"],
        p_checkpoint=src["P"],
        pretrained_model=CARD_WEIGHTS["pretrained_backbone"],
        dino_checkpoint=CARD_WEIGHTS["dino_checkpoint"],
        dino_layers=dino_layers,
        image_size=518,
        sigma=4,
        features_list=[6, 12, 18, 24],
        device=device,
    )
    preprocess, target_transform = get_transform(image_size=518)
    ds_dir = DATASETS_ROOT / dataset
    with open(ds_dir / "meta.json", "r", encoding="utf-8") as f:
        meta = json.load(f)
    meta_test = meta["test"]
    meta_train = meta.get("train") or meta_test
    obj_list = list(meta_test.keys())
    combos = [(k, seed) for k in shots]

    # results[shot][w_str][cls_name] = {metric: val}
    per_shot_weight_cls = {str(k): {f"{w:.2f}": {} for w in weights} for k in shots}

    try:
        for cls_name in obj_list:
            train_pool = [
                x for x in meta_train.get(cls_name, []) if int(x.get("anomaly", 0)) == 0
            ] or meta_train.get(cls_name, [])

            combo_rel_paths = {}
            unique_rps = []
            seen = set()
            for k, s in combos:
                idxs = sample_indices_official(len(train_pool), k, s)
                rps = [train_pool[i]["img_path"] for i in idxs]
                combo_rel_paths[(k, s)] = rps
                for rp in rps:
                    if rp not in seen:
                        seen.add(rp)
                        unique_rps.append(rp)

            ref_clip_map, ref_dino_map = encode_unique_refs_dual(
                bundle, str(ds_dir), unique_rps, preprocess, ref_views, batch_size=8
            )
            clip_mems, dino_mems = assemble_combo_memories(
                combo_rel_paths, ref_clip_map, ref_dino_map, len(ref_views), 4, len(dino_layers)
            )
            del ref_clip_map, ref_dino_map

            cls_ds = SingleClassTestDataset(str(ds_dir), meta_test[cls_name], preprocess, target_transform)
            cls_loader = data.DataLoader(cls_ds, batch_size=16, shuffle=False, num_workers=0)

            gt_masks_cls, gt_anoms_cls = [], []
            # Per combo store raw T and DINOv2 outputs on CPU (1 pass!)
            t_maps_by_c = {c: [] for c in combos}
            t_scores_by_c = {c: [] for c in combos}
            d_maps_by_c = {c: [] for c in combos}
            d_scores_by_c = {c: [] for c in combos}

            for items in tqdm(cls_loader, desc=f"Sweep {dataset}/{cls_name}", leave=False):
                chunk_images = items["img"]
                chunk_paths = list(items["img_path"])
                n_q = chunk_images.shape[0]
                gt_masks_cls.append((items["img_mask"][:, 0] > 0.5).int())
                gt_anoms_cls.append(items["anomaly"].int())

                # Encode CLIP + DINOv2 ONCE per query view
                encoded_views = {}
                for view in query_views:
                    transformed = apply_view(chunk_images, view)
                    c_img_p, c_pat_p, d_p = [], [[] for _ in range(4)], [[] for _ in range(len(dino_layers))]
                    for start in range(0, n_q, 8):
                        sub = transformed[start : start + 8]
                        cf, cp = bundle.encode_clip(sub)
                        c_img_p.append(cf.detach().cpu())
                        for li in range(4):
                            c_pat_p[li].append(cp[li].detach().cpu())
                        df = bundle.encode_dino(sub)
                        for li in range(len(dino_layers)):
                            d_p[li].append(df[li].detach().cpu())
                        del sub, cf, cp, df
                    encoded_views[view] = (
                        torch.cat(c_img_p, dim=0),
                        [torch.cat(p, dim=0) for p in c_pat_p],
                        [torch.cat(p, dim=0) for p in d_p],
                    )
                    del transformed

                for combo in combos:
                    img_mem_dev = clip_mems[combo][0].to(device)
                    pat_mems_dev = [p.to(device) for p in clip_mems[combo][1]]
                    dino_mems_dev = [d.to(device, dtype=torch.float32) for d in dino_mems[combo]]
                    s_aug = img_mem_dev.shape[0]
                    micro_bs = max(1, min(n_q, 32 // max(1, s_aug)))

                    tv_maps, tv_scores, dv_grids = [], [], []
                    for view in query_views:
                        qf_all, qp_all, qd_all = encoded_views[view]
                        pm_parts, os_parts = [], []
                        for start in range(0, n_q, micro_bs):
                            end = min(start + micro_bs, n_q)
                            b_sub = end - start
                            sf = qf_all[start:end].to(device)
                            sp = [p[start:end].to(device) for p in qp_all]
                            pf = img_mem_dev.unsqueeze(0).expand(b_sub, *img_mem_dev.shape).contiguous()
                            pp = [p.unsqueeze(0).expand(b_sub, *p.shape).contiguous() for p in pat_mems_dev]
                            os_parts.append(bundle.predict_o_score_encoded(sf, sp, pf, pp, chunk_paths[start:end]).detach().cpu())
                            pm_parts.append(bundle.predict_p_map_encoded(sf, sp, pf, pp, chunk_paths[start:end]).detach().cpu())
                            del sf, sp, pf, pp
                        tv_maps.append(invert_view(torch.cat(pm_parts, dim=0), view).contiguous())
                        tv_scores.append(torch.cat(os_parts, dim=0))

                        grids = [
                            knn1_cosine_distance_grid(qd_all[li].to(device), dino_mems_dev[li], chunk_size=512)
                            for li in range(len(dino_layers))
                        ]
                        avg_g = torch.stack(grids, dim=0).mean(dim=0).detach().cpu()
                        dv_grids.append(invert_view(avg_g, view).contiguous())
                        del grids, avg_g

                    t_map = torch.stack(tv_maps, dim=0).mean(dim=0)
                    t_score = torch.stack(tv_scores, dim=0).mean(dim=0)
                    d_grid = torch.stack(dv_grids, dim=0).mean(dim=0)
                    d_map, d_score = grid_to_map_and_score(d_grid, image_size=518, sigma=4.0, top_ratio=0.01)

                    t_maps_by_c[combo].append(t_map.float())
                    t_scores_by_c[combo].append(t_score.float())
                    d_maps_by_c[combo].append(d_map.float())
                    d_scores_by_c[combo].append(d_score.float())
                    del img_mem_dev, pat_mems_dev, dino_mems_dev, tv_maps, tv_scores, dv_grids

                del encoded_views

            # Sweep ALL weights instantly per combo for this category!
            gt_masks_cat = torch.cat(gt_masks_cls, dim=0).to(device)
            gt_anoms_cat = torch.cat(gt_anoms_cls, dim=0).to(device)
            cls_arr = np.array([cls_name] * gt_anoms_cat.shape[0])

            for combo in combos:
                k = combo[0]
                tm_cat = torch.cat(t_maps_by_c[combo], dim=0)
                ts_cat = torch.cat(t_scores_by_c[combo], dim=0)
                dm_cat = torch.cat(d_maps_by_c[combo], dim=0)
                ds_cat = torch.cat(d_scores_by_c[combo], dim=0)
                t_maps_by_c[combo].clear()
                t_scores_by_c[combo].clear()
                d_maps_by_c[combo].clear()
                d_scores_by_c[combo].clear()

                for w in weights:
                    f_map = torch.nan_to_num(
                        fuse_values(tm_cat, dm_cat, w, mode="linear"), nan=0.0, posinf=0.0, neginf=0.0
                    ).to(device)
                    f_score = torch.nan_to_num(
                        fuse_values(ts_cat, ds_cat, w, mode="linear"), nan=0.0, posinf=0.0, neginf=0.0
                    ).to(device)
                    res_dict = {
                        "cls_names": cls_arr,
                        "gt_masks": gt_masks_cat,
                        "pr_masks": f_map,
                        "gt_anomalys": gt_anoms_cat,
                        "pr_anomalys": f_score,
                    }
                    m_res = evaluate_six_metrics_isolated(res_dict, cls_name, device)
                    per_shot_weight_cls[str(k)][f"{w:.2f}"][cls_name] = {
                        m: round(float(m_res[m] * 100.0), 4) for m in METRICS_ORDER
                    }
                    del f_map, f_score, res_dict
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

                del tm_cat, ts_cat, dm_cat, ds_cat
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            del gt_masks_cat, gt_anoms_cat, gt_masks_cls, gt_anoms_cls, clip_mems, dino_mems
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    finally:
        bundle.close()

    # Aggregate dataset macro-mean per (shot, weight)
    ds_means = {}
    for k in shots:
        ds_means[str(k)] = {}
        for w in weights:
            wk = f"{w:.2f}"
            cls_map = per_shot_weight_cls[str(k)][wk]
            m_avg = {m: round(float(np.nanmean([cls_map[c][m] for c in obj_list])), 4) for m in METRICS_ORDER}
            m_avg["6-Mean"] = round(float(np.mean([m_avg[m] for m in METRICS_ORDER])), 4)
            ds_means[str(k)][wk] = m_avg

    payload = {
        "dataset": dataset,
        "seed": seed,
        "shots": shots,
        "weights": weights,
        "elapsed_sec": round(time.time() - t0, 2),
        "mean": ds_means,
        "per_class": per_shot_weight_cls,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[DONE] Sweep dataset={dataset} in {payload['elapsed_sec']:.1f}s -> {out_json}")


def aggregate_and_plot(datasets: list[str], shots: list[int], weights: list[float], out_root: Path):
    import numpy as np

    per_ds = {}
    for ds in datasets:
        p = out_root / "per_dataset" / f"{ds}.json"
        if p.is_file():
            per_ds[ds] = json.loads(p.read_text(encoding="utf-8"))
    if not per_ds:
        print("No per-dataset sweep files found.")
        return

    loaded_ds = list(per_ds.keys())
    rows = []
    macro = {}
    for k in shots:
        sk = str(k)
        macro[sk] = {}
        for w in weights:
            wk = f"{w:.2f}"
            rec = {"shot": k, "weight": w}
            for m in METRICS_ORDER + ["6-Mean"]:
                vals = [per_ds[ds]["mean"][sk][wk][m] for ds in loaded_ds if sk in per_ds[ds]["mean"] and wk in per_ds[ds]["mean"][sk]]
                rec[m] = round(float(np.mean(vals)), 3) if vals else float("nan")
            rec["Img-Mean"] = round(float(np.mean([rec["I-AUROC"], rec["I-AP"], rec["I-F1max"]])), 3)
            rec["Pix-Mean"] = round(float(np.mean([rec["P-AUROC"], rec["P-AP"], rec["P-F1max"]])), 3)
            macro[sk][wk] = rec
            rows.append(rec)

    ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    (out_root / "fusion_weight_sweep.json").write_text(
        json.dumps({"updated_at": ts, "datasets": loaded_ds, "shots": shots, "weights": weights, "macro": macro}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    fields = ["shot", "weight"] + METRICS_ORDER + ["Img-Mean", "Pix-Mean", "6-Mean"]
    with open(out_root / "fusion_weight_sweep.csv", "w", encoding="utf-8", newline="") as f:
        wtr = csv.DictWriter(f, fieldnames=fields)
        wtr.writeheader()
        wtr.writerows(rows)

    md_lines = [
        f"# 跨骨干融合权重敏感性扫描（{len(loaded_ds)} 数据集宏平均，seed=10）",
        "",
        f"- 更新时间：`{ts}`",
        f"- 覆盖数据集：`{', '.join(loaded_ds)}`",
        "",
        "| Shot | 融合权重 $w$ | I-AUROC | I-AP | I-F1max | P-AUROC | P-AP | P-F1max | 图像均值 | 像素均值 | 六项均值 |",
        "| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in rows:
        mark = " **(CARD)**" if abs(r["weight"] - 0.20) < 1e-6 else ""
        md_lines.append(
            f"| {r['shot']}-shot | {r['weight']:.2f}{mark} | "
            f"{r['I-AUROC']:.2f} | {r['I-AP']:.2f} | {r['I-F1max']:.2f} | "
            f"{r['P-AUROC']:.2f} | {r['P-AP']:.2f} | {r['P-F1max']:.2f} | "
            f"{r['Img-Mean']:.2f} | {r['Pix-Mean']:.2f} | **{r['6-Mean']:.2f}** |"
        )
    (out_root / "fusion_weight_sweep.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    # Plot thesis-ready high-DPI sensitivity figure (3 panels: Image Mean vs w_i, Pixel Mean vs w_p, 6-Metric Mean vs w)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
        plt.rcParams["axes.unicode_minus"] = False

        fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.3), dpi=300)
        colors = {1: "#1f77b4", 2: "#ff7f0e", 4: "#c00000"}
        markers = {1: "o", 2: "s", 4: "^"}
        panels = [
            ("Img-Mean", r"Image Fusion Weight $w_i$", "Image-Level 3-Metric Mean (%)"),
            ("Pix-Mean", r"Pixel Fusion Weight $w_p$", "Pixel-Level 3-Metric Mean (%)"),
            ("6-Mean", r"Coupled Fusion Weight $w = w_i = w_p$", "Overall 6-Metric Mean (%)"),
        ]

        ws = sorted(weights)
        for ax, (metric_key, xlabel, ylabel) in zip(axes, panels):
            for k in shots:
                ys = [macro[str(k)][f"{w:.2f}"][metric_key] for w in ws]
                ax.plot(
                    ws, ys, label=f"{k}-shot",
                    color=colors.get(k, "#333333"), marker=markers.get(k, "o"),
                    linewidth=2.0, markersize=4.8,
                )
            ax.axvline(0.20, color="#2ca02c", linestyle="--", linewidth=1.4, label="CARD ($w=0.20$)")
            ax.set_xlabel(xlabel, fontsize=10.5)
            ax.set_ylabel(ylabel, fontsize=10.5)
            ax.set_xlim(-0.03, 1.03)
            ax.grid(True, linestyle=":", alpha=0.55)
            ax.legend(frameon=True, fontsize=8.8, loc="lower left")

        fig.suptitle(
            f"CARD Cross-Backbone Fusion Weight Sensitivity ({len(loaded_ds)}-Dataset Macro Avg, seed=10)",
            fontsize=12, fontweight="bold", y=1.02,
        )
        fig.tight_layout()
        fig.savefig(out_root / "fusion_weight_sensitivity_curve.png", dpi=300, bbox_inches="tight")
        fig.savefig(out_root / "fusion_weight_sensitivity_curve.pdf", bbox_inches="tight")
        plt.close(fig)
        print(f"Saved sensitivity curves:\n  - {out_root / 'fusion_weight_sensitivity_curve.png'}\n  - {out_root / 'fusion_weight_sensitivity_curve.pdf'}")
    except Exception as e:
        print(f"[WARN] Could not plot figure (CSV/MD/JSON were saved cleanly): {e}")


def run_orchestrator(args):
    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    script_path = Path(__file__).resolve()
    py_exe = ADAPTCLIP_PYTHON if ADAPTCLIP_PYTHON.is_file() else Path(sys.executable)

    for ds in args.datasets:
        ds_json = out_root / "per_dataset" / f"{ds}.json"
        if args.resume and ds_json.is_file():
            print(f"[SKIP-RESUME] {ds} already completed -> {ds_json}")
            continue
        cmd = [
            str(py_exe),
            str(script_path),
            "--worker_dataset",
            ds,
            "--worker_out",
            str(ds_json),
            "--shots",
            *[str(k) for k in args.shots],
            "--seed",
            str(args.seed),
            "--weights",
            *[str(w) for w in args.weights],
        ]
        print(f"\n>>> Sweeping fusion weights on {ds} (shots={args.shots}, seed={args.seed}) ...")
        proc = subprocess.run(
            cmd,
            cwd=str(WORKSPACE_ROOT),
            env=build_conda_env(py_exe),
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if proc.returncode != 0:
            raise RuntimeError(f"Fusion weight sweep failed on {ds} with exit code {proc.returncode}")
        gc.collect()

    # Plot & aggregate inside Adaptclip python (which has matplotlib & numpy)
    plot_cmd = [
        str(py_exe),
        str(script_path),
        "--aggregate_only",
        "--out_root",
        str(out_root),
        "--datasets",
        *args.datasets,
        "--shots",
        *[str(k) for k in args.shots],
        "--weights",
        *[str(w) for w in args.weights],
    ]
    subprocess.run(plot_cmd, cwd=str(WORKSPACE_ROOT), env=build_conda_env(py_exe), check=True)


def main():
    parser = argparse.ArgumentParser("Sweep CARD cross-backbone fusion weights w in [0, 1]")
    parser.add_argument("--datasets", nargs="+", default=SEVEN_DATASETS)
    parser.add_argument("--shots", type=int, nargs="+", default=[1, 2, 4])
    parser.add_argument("--seed", type=int, default=10)
    parser.add_argument("--weights", type=float, nargs="+", default=DEFAULT_WEIGHTS)
    parser.add_argument("--out_root", type=str, default=str(OUT_ROOT))
    parser.add_argument("--resume", action="store_true", default=True)
    parser.add_argument("--no_resume", dest="resume", action="store_false")
    parser.add_argument("--worker_dataset", type=str, default=None)
    parser.add_argument("--worker_out", type=str, default=None)
    parser.add_argument("--aggregate_only", action="store_true")
    args = parser.parse_args()

    if args.worker_dataset is not None:
        run_dataset_worker(args.worker_dataset, args.shots, args.seed, args.weights, Path(args.worker_out))
    elif args.aggregate_only:
        aggregate_and_plot(args.datasets, args.shots, args.weights, Path(args.out_root))
    else:
        run_orchestrator(args)


if __name__ == "__main__":
    main()
