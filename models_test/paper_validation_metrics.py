"""Identical 518-grid metrics for the paper and an image-only, offline I-AP audit."""
from __future__ import annotations

import csv
import json
import math
import os
import statistics
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'Reference' / 'comparison-algorithm_results'
OUTPUT = BASE / 'paper_validation'
PAPER_SEVEN = ('mvtec', 'Visa', 'BTAD', 'MPDD', 'SDD', 'DTD', 'part_glass')
DATASETS = PAPER_SEVEN + ('Power_box',)
SEEDS = (10, 20, 30)
SHOTS = (1, 2, 4)
GRID = 518
SIX = ('I-AUROC', 'I-AP', 'I-F1max', 'P-AUROC', 'P-AP', 'P-F1max')
FIELDS = SIX + ('I-AUPR', 'P-AUPR', 'FPR@W0.2', 'FNR@W0.2', 'WeightedErr')


def load(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def save(path, data):
    """Publish only complete JSON. Retry transient Windows file sharing errors."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(f'.{os.getpid()}.tmp')
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    for attempt in range(9):
        try:
            temp.replace(path)
            return
        except PermissionError:
            if attempt == 8:
                raise
            time.sleep(0.08 * (attempt + 1))


def table(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def new_run(parent, prefix='run'):
    parent.mkdir(parents=True, exist_ok=True)
    for i in range(1, 100000):
        path = parent / f'{prefix}_{i:03d}'
        try:
            path.mkdir()
            return path
        except FileExistsError:
            continue
    raise FileExistsError(parent)


def checked(value):
    value = float(value)
    if not math.isfinite(value) or not -1e-6 <= value <= 100 + 1e-6:
        raise ValueError(f'Invalid metric (%): {value}')
    return min(100., max(0., value))


def mean(rows, fields=FIELDS):
    return {m: statistics.mean(checked(r[m]) for r in rows) for m in fields}


def aggregate(rows, fields=FIELDS):
    return {**mean(rows, fields), **{m + '_std': statistics.stdev(r[m] for r in rows) for m in fields}}


def binary(truth, scores, *, image=False):
    """Exact threshold metrics with ties grouped once. Avoid sorting 90M pixels three times.

    AP integrates the precision at each recall increment. The separate AUPR
    follows AdaptCLIP's reversed PR order and stable recall sort (reorder=True).
    """
    import numpy as np
    y = np.asarray(truth).ravel()
    s = np.asarray(scores).ravel()
    if not y.size or y.size != s.size or not np.isfinite(s).all() or not ((y == 0) | (y == 1)).all():
        raise ValueError('Invalid binary observations')
    pos = int(y.sum())
    neg = y.size - pos
    if not pos or not neg:
        raise ValueError('Both labels are required for AUROC')
    # Only groups containing positives change recall or can improve F1.
    values, counts = np.unique(s[y.astype(bool, copy=False)], return_counts=True)
    ranked = np.sort(s)
    # Find first and last ranks at each positive score, including tied negatives.
    end = (y.size - np.searchsorted(ranked, values, side='left'))[::-1]
    start = (y.size - np.searchsorted(ranked, values, side='right'))[::-1]
    del ranked, values
    tp = counts[::-1].cumsum()
    prev = np.r_[0, tp[:-1]]
    dp = tp - prev
    fp = end - tp
    before = start - prev
    auc = 1 - np.dot(dp.astype(float), fp + before) / (2. * pos * neg)
    precision = tp / end
    ap = np.dot(dp.astype(float), precision) / pos
    f1 = (2. * tp / (pos + end)).max()
    # At recall r, stable sorting places the largest rank first and smallest last.
    left = np.r_[1., precision[:-1]]
    right = tp / np.r_[start[1:], y.size]
    aupr = np.dot(dp.astype(float), left + right) / (2. * pos)
    if image:
        from sklearn.metrics import average_precision_score
        ap = average_precision_score(y, s)
    return tuple(checked(100 * v) for v in (auc, ap, f1, aupr))


def masks(root, items):
    """Render all labels directly from original masks, never from model-sized GT."""
    import numpy as np
    from PIL import Image
    out = np.zeros((len(items), GRID, GRID), dtype=bool)
    for i, row in enumerate(items):
        if int(row['anomaly']):
            if not row.get('mask_path'):
                raise ValueError(f"Missing GT for {row['img_path']}")
            with Image.open(root / row['mask_path']) as im:
                binary_mask = Image.fromarray((np.asarray(im.convert('L')) > 0).astype('uint8') * 255)
            out[i] = np.asarray(binary_mask.resize((GRID, GRID), Image.Resampling.BILINEAR)) > 127
    return out


def pixel_metrics(gt, raw):
    """Bilinearly map final continuous [N,H,W] maps, preserving native image scores."""
    import numpy as np
    import torch
    raw = torch.as_tensor(raw).detach().cpu().float()
    if raw.ndim != 3 or len(raw) != len(gt):
        raise ValueError(f'Unexpected anomaly map {raw.shape} for {gt.shape}')
    if raw.shape[-2:] != (GRID, GRID):
        raw = torch.nn.functional.interpolate(raw[:, None], (GRID, GRID),
                                               mode='bilinear', align_corners=False)[:, 0]
    return binary(gt, raw.numpy())


def category_metrics(labels, scores, pixel, image_metrics=None):
    from eval_comparison_error_rates import compute_binary_error_metrics
    img = binary(labels, scores, image=True) if image_metrics is None else image_metrics
    err = compute_binary_error_metrics(labels, scores)
    return {**dict(zip(SIX, img[:3] + pixel[:3])), 'I-AUPR': img[3], 'P-AUPR': pixel[3],
            **{k: checked(err[k]) for k in FIELDS[8:]}}


def offline_iap():
    """Recompute AP from archived FPR/FNR scores, equal-weight classes then seeds."""
    from sklearn.metrics import average_precision_score
    source = BASE / 'error_rates_3seed'
    classes, seeds, summary = [], [], []
    for ds in DATASETS:
        for shot in SHOTS:
            paired = {}
            for algo in ('AdaptCLIP', 'CARD'):
                vals = []
                for seed in SEEDS:
                    key = dict(dataset=ds, shot=shot, algorithm=algo, seed=seed)
                    path = source / algo / ds / f'{shot}shot' / f'scores_seed{seed}.csv'
                    groups, identities = defaultdict(list), set()
                    with path.open(encoding='utf-8-sig', newline='') as f:
                        for r in csv.DictReader(f):
                            name, y, score = r['Category'], int(r['Label']), float(r['Score'])
                            identity = (name, r['Image Path'])
                            if identity in identities or y not in (0, 1) or not math.isfinite(score):
                                raise ValueError((path, r))
                            identities.add(identity)
                            groups[name].append((r['Image Path'], y, score))
                    signature = {(c, p, y) for c, group in groups.items() for p, y, _ in group}
                    if paired.setdefault(ds, signature) != signature:
                        raise ValueError(f'Unpaired queries: {path}')
                    aps = []
                    for name, group in groups.items():
                        _, y, scores = zip(*group)
                        if len(set(y)) != 2:
                            raise ValueError((path, name))
                        ap = checked(average_precision_score(y, scores) * 100)
                        aps.append(ap)
                        classes.append(dict(**key, category=name, count=len(y), I_AP=ap))
                    vals.append(statistics.mean(aps))
                    seeds.append(dict(**key, count=len(signature), I_AP=vals[-1], source=str(path)))
                summary.append(dict(dataset=ds, shot=shot, algorithm=algo, I_AP=statistics.mean(vals),
                                    std=statistics.stdev(vals)))
    out = new_run(OUTPUT / 'offline_iap')
    for name, rows in [('by_category', classes), ('by_seed', seeds), ('summary_metrics', summary)]:
        table(out / (name + '.csv'), rows)
    lines = ['# 已保存逐图分数的非插值 I-AP（%）', '',
             '按类别等权，再统计三个参考种子的均值和样本标准差。此结果不替代像素重评。', '',
             '| 数据集 | Shot | AdaptCLIP | CARD | 差值（百分点） |', '|---|---:|---:|---:|---:|']
    for a, b in zip(summary[::2], summary[1::2]):
        lines.append(f"| {a['dataset']} | {a['shot']} | {a['I_AP']:.3f} ± {a['std']:.3f} | "
                     f"{b['I_AP']:.3f} ± {b['std']:.3f} | {b['I_AP']-a['I_AP']:+.3f} |")
    (out/'summary_metrics.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    print(out, len(seeds), 'score files', len(classes), 'class rows')


if __name__ == '__main__':
    offline_iap()
