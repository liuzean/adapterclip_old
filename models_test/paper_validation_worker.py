"""Isolated evaluation of a dataset, with either one shot or multiple paired shots."""
from __future__ import annotations

import ast
import gc
import importlib
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

from paper_validation_metrics import (BASE, ROOT, GRID, SEEDS, SIX, FIELDS, load, save, table,
                                      masks, pixel_metrics, category_metrics, mean, aggregate)
from run_comparison_baselines import DATASETS_ROOT, WEIGHTS

NATIVE = {'AdaptCLIP': 'eval_comparison_adaptclip', 'WinCLIP+': 'eval_comparison_winclip',
          'AnomalyDINO': 'eval_comparison_anomalydino', 'FoundAD': 'eval_comparison_foundad'}
SIZES = {'AdaptCLIP': 518, 'WinCLIP+': 240, 'AnomalyDINO': 448, 'FoundAD': 448}
DEFAULT = dict(preset='midhigh4', mode='linear', weight=.2)


def candidates():
    """Reproduce the V source grid. Skip the two duplicate geom endpoints."""
    return [dict(name=f'{p}_{m}_{w:.2f}', preset=p, mode=m, weight=w)
            for p in ('uniform4', 'midhigh4') for m in ('linear', 'geom')
            for w in (0., .20, .35, .50, .65, 1.) if m == 'linear' or 0 < w < 1]


def read_refs(path):
    refs = defaultdict(list)
    for line in path.read_text(encoding='utf-8-sig').splitlines():
        if not line.strip():
            continue
        if ': [' in line:
            cls, paths = line.split(': ', 1)
            refs[cls].extend(ast.literal_eval(paths))
        else:
            cls, path = line.split('\t', 1)
            refs[cls].append(path)
    return dict(refs)


def source_data():
    """Only frozen VisA-trained checkpoints and their shared, held-out validation queries."""
    splits = [load(p.parent/'source_split.json') for p in WEIGHTS['ExperimentV']['train_on_visa'].values()]
    data = splits[0]
    groups, refs = {}, {}
    for split in splits:
        for k in ('classes', 'validation_queries', 'validation_supports'):
            if split[k] != data[k]:
                raise ValueError(f'VisA H/O/P split mismatch: {k}')
        train = {r['img_path'] for r in split['train_queries']}
        if train.intersection(r['img_path'] for r in split['validation_queries']):
            raise ValueError('VisA training query overlaps validation')
    for cls in data['classes']:
        groups[cls] = [r for r in data['validation_queries'] if r['cls_name'] == cls]
        r = next(x for x in data['validation_supports'] if x['cls_name'] == cls)
        if int(r['anomaly']) or {int(x['anomaly']) for x in groups[cls]} != {0, 1}:
            raise ValueError(f'Invalid source labels: {cls}')
        refs[cls] = [r['img_path']]
    if sum(map(len, groups.values())) != 432 or len(groups) != 12:
        raise ValueError('Unexpected VisA source split')
    return groups, {10: refs}


def target_data(dataset, shot):
    """Preserve the exact, ordered K draws (including repeated draws) from the existing ledger."""
    meta = load(DATASETS_ROOT/dataset/'meta.json')
    refs = {}
    for seed in SEEDS:
        refs[seed] = read_refs(BASE/'ExperimentV'/dataset/f'{shot}shot'/f'prompts_seed{seed}.txt')
        if set(refs[seed]) != set(meta['test']):
            raise ValueError(f'Incomplete reference ledger for {dataset}')
        for cls, names in refs[seed].items():
            allowed = {r['img_path'] for r in meta['train'][cls] if int(r['anomaly']) == 0}
            if len(names) != shot or not set(names) <= allowed:
                raise ValueError((dataset, cls, seed, names))
    return meta['test'], refs


def native_command(method, dataset, shot, output):
    """Run the same local entry points and weights, changing only their metric callback."""
    home = ROOT if method == 'AdaptCLIP' else ROOT.parent/method
    shots = (shot,) if isinstance(shot, int) else shot
    cmd = [NATIVE[method]+'.py', '--dataset', dataset, '--save_root', str(output),
           '--shots', *map(str, shots), '--seeds', *map(str, SEEDS)]
    data = str(DATASETS_ROOT/dataset)
    if method == 'AdaptCLIP':
        source = 'train_on_visa' if dataset == 'mvtec' else 'train_on_mvtec'
        cmd += ['--test_data_path', data, '--checkpoint_path', str(WEIGHTS[method][source]),
                '--pretrained_model', str(WEIGHTS[method]['pretrained_backbone']), '--pq_context']
    else:
        cmd += ['--data_path', data]
    return home, cmd


def native_module(method, dataset, shot, output):
    home, cmd = native_command(method, dataset, shot, output)
    sys.path.insert(0, str(home))
    os.chdir(home)
    sys.argv = cmd
    mod = importlib.import_module(NATIVE[method])
    return home, cmd, mod


def check_interface(method):
    """Exercise the real CLI parser but stop before model construction or data loading."""
    import inspect
    from unittest.mock import patch
    import torch
    from eval_comparison_error_rates import compute_binary_error_metrics
    from sklearn.metrics import average_precision_score
    from PIL import Image
    if not hasattr(Image, 'Resampling'):
        raise RuntimeError(f'Pillow lacks Image.Resampling: {sys.executable}')
    if not torch.cuda.is_available():
        raise RuntimeError(f'CUDA unavailable: {sys.executable}')
    if method in NATIVE:
        _, _, mod = native_module(method, 'Power_box', (1, 2, 4), Path('.'))
        callback = 'evaluate_six_metrics_isolated' if method == 'AdaptCLIP' else 'compute_binary_metrics_exact'
        inspect.signature(getattr(mod, callback)).bind(*([None] * (3 if method == 'AdaptCLIP' else 2)))
        for shots in ([4], [1, 2, 4], [2, 4]):
            _, sys.argv = native_command(method, 'Power_box', shots, Path('.'))
            with patch.object(mod, 'run_eval', autospec=True) as probe:
                mod.main()
                probe.assert_called_once()
                args = probe.call_args.args[0]
                if args.dataset != 'Power_box' or args.shots != shots or args.seeds != list(SEEDS):
                    raise ValueError(f'Unexpected CLI arguments for {method}: {args}')
    else:
        sys.path.insert(0, str(ROOT))
        from paper_validation_models import v, CARDLiteBundle, OriginalA
        from adaptcliplib import TextualAdapter, VisualAdapter, PQAdapter, fusion_fun
        from eval_comparison_adaptclip import gpu_gaussian_filter
        from cra_model import PQAResidualHook
        from h_inference import select_score
        from rma_model import ReferenceMatchingAdapter
        from tools import get_transform
        inspect.signature(CARDLiteBundle.predict_p_map_and_score_encoded).bind(*([None]*5))
        for fn in (v.ExperimentVBundle.predict_o_score_encoded, v.ExperimentVBundle.predict_p_map_encoded):
            inspect.signature(fn).bind(*([None]*6))
        inspect.signature(OriginalA.predict).bind(*([None]*5))
    print(f'{method}: imports, arguments and CUDA OK', flush=True)


def run_native(job, out, groups, refs, collect):
    """Intercept final predictions inside this child only, before any metrics are computed."""
    import numpy as np
    from paper_validation_metrics import binary
    method = job['method']
    shots = tuple(dict.fromkeys(k for k, s in refs))
    home, cmd, mod = native_module(method, job['dataset'], shots, out/'native')
    sequence = [(c, s) for c in groups for s in refs]
    pending = None

    def capture(gt, pred):
        nonlocal pending
        cls, combo = sequence[0]
        if pending is None:
            labels = np.array([int(r['anomaly']) for r in groups[cls]])
            if not np.array_equal(labels, np.ravel(gt)) or pred.shape != labels.shape:
                raise ValueError(f'Query labels/order mismatch: {method} {cls} {combo}')
            pending = pred, binary(labels, pred, image=True)
            return pending[1][:3]
        if pred.shape != (len(groups[cls]), SIZES[method], SIZES[method]):
            raise ValueError(f'Native map shape mismatch: {pred.shape}')
        values = collect(method, cls, combo, pending[0], pred, image_metrics=pending[1])
        sequence.pop(0)
        pending = None
        return values[:3]

    def adapt_callback(results, cls, device):
        if cls != sequence[0][0]:
            raise ValueError(f'Unexpected class: {cls}')
        values = []
        for kind in ('anomalys', 'masks'):
            values.extend(capture(results['gt_'+kind].cpu().numpy(), results['pr_'+kind].cpu().numpy()))
        return dict(zip(SIX, [x/100. for x in values]))

    # Only the module instance in this isolated worker is changed, never its files.
    if method == 'AdaptCLIP':
        mod.evaluate_six_metrics_isolated = adapt_callback
    else:
        mod.compute_binary_metrics_exact = capture
    mod.main()
    if sequence or pending is not None:
        raise RuntimeError('Missing prediction callbacks')
    for (shot, seed), expected in refs.items():
        native = out/'native'/f'{shot}shot'
        if read_refs(native/f'prompts_seed{seed}.txt') != expected:
            raise ValueError(f'Reference mismatch: {method} {shot}-shot {seed}')
    return dict(command=cmd, cwd=str(home), native_map_size=SIZES[method])


def execute(job, out, others=()):
    """Evaluate a single shot or compatible shots in one pass, keeping each result separate."""
    import numpy as np
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError(f'CUDA unavailable: {sys.executable}')
    ds, method = job['dataset'], job['method']
    selecting = method == 'select'
    tasks = [(job, out), *others]
    shots = [j['shot'] for j, _ in tasks]
    if len(set(shots)) != len(shots) or (selecting and len(shots) != 1):
        raise ValueError(f'Invalid shot group: {shots}')
    refs, groups = {}, None
    for spec, _ in tasks:
        shot = spec['shot']
        if spec != dict(job, shot=shot):
            raise ValueError('Only the shot may differ inside one worker')
        queries, prompts = source_data() if selecting else target_data(ds, shot)
        if groups is not None and queries != groups:
            raise ValueError('Query order differs between shots')
        groups = queries
        refs.update({(shot, s): prompts[s] for s in spec['seeds']})
    data = DATASETS_ROOT/ds
    metrics, scores = defaultdict(dict), defaultdict(list)
    last, gt_masks = None, None
    empty = {}
    configs = job['configs']

    def collect(name, cls, combo, native, maps, shared=None, image_metrics=None):
        """Per-category continuous image scores and the original-mask pixel metrics."""
        nonlocal last, gt_masks
        items = groups[cls]
        if last != cls:
            print(f'[{ds} shots={shots}] {cls} ({len(items)})', flush=True)
            gt_masks = masks(data, items)
            empty[cls] = [r['img_path'] for r, gt in zip(items, gt_masks)
                          if int(r['anomaly']) and not gt.any()]
            last = cls
        key = (name, combo)
        if len(shots) > 1 and name == job['outputs'][0] and combo[1] == job['seeds'][0]:
            print(f'Evaluating {ds} {cls} {combo[0]}-shot', flush=True)
        if cls in metrics[key] or native.shape != (len(items),):
            raise ValueError(f'Duplicate or incomplete predictions: {key} {cls}')
        labels = [int(r['anomaly']) for r in items]
        px = pixel_metrics(gt_masks, maps) if shared is None else shared
        metrics[key][cls] = category_metrics(labels, native, px, image_metrics)
        for item, y, v in zip(items, labels, native):
            scores[key].append({'Category': cls, 'Image Path': item['img_path'], 'Label': y, 'Score': float(v)})
        return px

    if method in NATIVE:
        cfg = run_native(job, out, groups, refs, collect)
    else:
        sys.path.insert(0, str(ROOT))
        from paper_validation_models import run_models
        cfg = run_models(job, data, groups, refs, configs, collect)
    for spec, folder in tasks:
        publish(spec, folder, groups, refs, cfg, empty, metrics, scores, shots)


def publish(job, out, groups, refs, cfg, empty, metrics, scores, shots):
    """Keep published files and seed identities identical to isolated evaluation."""
    import numpy as np
    ds, shot = job['dataset'], job['shot']
    selecting = job['method'] == 'select'
    configs = job['configs']
    save(out/'experiment_config.json', dict(job=job, grid=GRID, python=sys.executable, worker_shots=shots,
         model=json.loads(json.dumps(cfg, default=str)), empty_masks=empty,
         metrics='AP=non-interpolated; AUPR=AdaptCLIP stable recall reorder; weighted costs FPR=.2 FNR=.8'))
    for seed in job['seeds']:
        by_class = refs[shot, seed]
        (out/f'prompts_seed{seed}.txt').write_text(
            ''.join(f'{cls}\t{path}\n' for cls, paths in by_class.items() for path in paths), encoding='utf8')
    rows = []
    for name in job['outputs']:
        directory = out/name
        by_seed = []
        for seed in job['seeds']:
            key = name, (shot, seed)
            if set(metrics[key]) != set(groups):
                raise ValueError(f'Incomplete category coverage: {key}')
            vals = mean(metrics[key].values())
            by_seed.append(vals)
            table(directory/f'scores_seed{seed}.csv', scores[key])
            save(directory/f'metrics_seed{seed}.json', dict(algorithm=name, dataset=ds, k_shots=shot,
                 seed=seed, mean=vals, per_class=metrics[key]))
            table(directory/f'by_category_seed{seed}.csv',
                  [dict(category=c, **r) for c, r in metrics[key].items()])
        result = by_seed[0] if selecting else aggregate(by_seed)
        row = dict(algorithm=name, dataset=ds, shot=shot, **result,
                   six_mean=float(np.mean([result[m] for m in SIX])))
        rows.append(row)
        save(directory/'metrics.json', dict(seeds=job['seeds'], **row))
        if not selecting:
            print(f'[{name} {ds} {shot}-shot] ' +
                  ' | '.join(f"{m}={result[m]:.3f} ± {result[m+'_std']:.3f}" for m in SIX),
                  flush=True)
    table(out/'summary_metrics.csv', rows)
    if selecting:
        grid = [dict(**config, **{m: r[m] for m in SIX}, six_mean=r['six_mean'])
                for config, r in zip(configs, rows)]
        table(out/'source_val_grid.csv', grid)
        # First in predeclared order breaks an exact tie. No target score is read.
        best = max(grid, key=lambda r: r['six_mean'])
        save(out/'locked_config.json', best)
        print('VisA selection:', best, flush=True)
    save(out/'completed.json', dict(job=job, rows=rows, count=sum(map(len, groups.values()))))


if __name__ == '__main__':
    if sys.argv[1] == '--check_interface':
        check_interface(sys.argv[2])
        sys.exit(0)
    directories = [Path(arg).resolve() for arg in sys.argv[1:]]
    tasks = [(load(path/'job.json'), path) for path in directories]
    try:
        execute(*tasks[0], others=tasks[1:])
    finally:
        gc.collect()
        if 'torch' in sys.modules and sys.modules['torch'].cuda.is_available():
            sys.modules['torch'].cuda.empty_cache()
