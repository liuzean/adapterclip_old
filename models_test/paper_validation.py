"""Sequential paper checks. Optionally share one encoder pass across shots per dataset."""
from __future__ import annotations

import argparse
import gc
from itertools import groupby
from pathlib import Path
import statistics
import subprocess
import time

from paper_validation_metrics import (BASE, ROOT, OUTPUT, DATASETS, PAPER_SEVEN, SEEDS, SHOTS, SIX, FIELDS, save,
                                      load, table, new_run, checked, mean, aggregate)
from paper_validation_worker import (NATIVE, DEFAULT, candidates, native_command, source_data, target_data,
                                     read_refs, WEIGHTS, DATASETS_ROOT)
from run_comparison_baselines import ENV_PYTHON, build_conda_subprocess_env, now_str
from run_dino_comparison_baselines import SHARED_DINO_PYTHON

STAGES = {1: '01_unified', 2: '02_visa_selection', 3: '03_adaptclip_geo_dino'}
WORKER = Path(__file__).resolve().with_name('paper_validation_worker.py')
PYTHONS = {'WinCLIP+': ENV_PYTHON['WinCLIP+'], 'AnomalyDINO': SHARED_DINO_PYTHON,
           'FoundAD': SHARED_DINO_PYTHON}


def worker_command(method):
    """Launch the selected interpreter with its own Conda DLL search path."""
    python = PYTHONS.get(method, ENV_PYTHON['AdaptCLIP'])
    env = build_conda_subprocess_env(python)
    env.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', PYTHONDONTWRITEBYTECODE='1',
               CONDA_DEFAULT_ENV=python.parent.name)
    return [str(python), '-X', 'utf8', '-u', str(WORKER)], env


def plan(stages, datasets):
    """P2 mirrors the original 1-shot source search, then tests all three target shots."""
    jobs = []
    for stage in stages:
        if stage == 1:
            methods = [*NATIVE, 'CARD_pair']
        elif stage == 2:
            jobs.append((2, 'select', 'Visa', 1))
            methods = ['CARD_selected']
        else:
            methods = ['A_geo_dino']
            if 1 not in stages:
                methods.insert(0, 'CARD')
        for method in methods:
            for ds in (['mvtec'] if stage == 2 else datasets):
                jobs.extend((stage, method, ds, shot) for shot in SHOTS)
    return jobs


def destination(session, key):
    stage, method, ds, shot = key
    return session/STAGES[stage]/method/ds/f'{shot}shot'


def job_spec(session, key):
    stage, method, ds, shot = key
    configs = []
    outputs = [method]
    if method == 'select':
        configs = candidates()
    elif method == 'CARD_pair':
        configs = [dict(name='CARD', **DEFAULT)]
        outputs = ['CARD', 'CARD-Lite']
    elif method not in NATIVE:
        if method != 'CARD_selected':
            configs = [dict(name=method, **DEFAULT)]
        if method == 'CARD_selected' or (method == 'A_geo_dino' and ds == 'mvtec' and
                                         (session/STAGES[2]).exists()):
            locked = load(destination(session, (2, 'select', 'Visa', 1))/'locked_config.json')
            if not any(all(c[k] == locked[k] for k in c) for c in candidates()):
                raise ValueError('Unrecognized source selection')
            selected = {k: locked[k] for k in DEFAULT}
            if method == 'CARD_selected' or selected != DEFAULT:
                configs.append(dict(name=method if method == 'CARD_selected' else 'A_geo_dino_selected',
                                    **selected))
    if configs and method != 'CARD_pair':
        outputs = [c['name'] for c in configs]
    return dict(stage=stage, method=method, dataset=ds, shot=shot, configs=configs, outputs=outputs,
                seeds=[10] if method == 'select' else list(SEEDS))


def preflight(jobs):
    """Read-only weight, mask, support and predictor checks before spending GPU hours."""
    paths = {WORKER, WEIGHTS['ExperimentV']['pretrained_backbone'], WEIGHTS['ExperimentV']['dino_checkpoint']}
    for src in ('train_on_visa', 'train_on_mvtec'):
        if src == 'train_on_mvtec' and all(stage == 2 for stage, *_ in jobs):
            continue
        paths.update(WEIGHTS['ExperimentV'][src].values())
        if any(stage != 2 for stage, *_ in jobs):
            paths.add(WEIGHTS['AdaptCLIP'][src])
    for _, method, ds, shot in jobs:
        paths.add(PYTHONS.get(method, ENV_PYTHON['AdaptCLIP']))
        if method == 'select':
            groups, refs = source_data()
            for cls, items in groups.items():
                paths.add(DATASETS_ROOT/ds/refs[10][cls][0])
                for row in items:
                    paths.add(DATASETS_ROOT/ds/row['img_path'])
                    if int(row['anomaly']):
                        paths.add(DATASETS_ROOT/ds/row['mask_path'])
        elif method in NATIVE:
            paths.add(native_command(method, ds, shot, Path('.'))[0]/(NATIVE[method]+'.py'))
            if method == 'WinCLIP+':
                paths.add(WEIGHTS[method]['pretrained'])
            if method == 'AnomalyDINO':
                paths.add(ROOT.parent/'AnomalyDINO/checkpoints/dinov2_vits14_pretrain.pth')
            if method == 'FoundAD':
                paths.add(ROOT.parent/'FoundAD/checkpoints/dinov2_vitl14_pretrain.pth')
                for s in SEEDS:
                    folder = ROOT.parent/'FoundAD/checkpoints/comparison_predictors'/ds/f'{shot}shot_seed{s}'
                    paths.add(folder/'predictor_step2000.pth')
                    if read_refs(folder/f'prompts_seed{s}.txt') != read_refs(
                            BASE/'ExperimentV'/ds/f'{shot}shot'/f'prompts_seed{s}.txt'):
                        raise ValueError(f'FoundAD reference mismatch: {folder}')
    for ds, shot in sorted({(ds, k) for _, m, ds, k in jobs if m != 'select'}):
        groups, refs = target_data(ds, shot)
        for seed in SEEDS:
            for cls, names in refs[seed].items():
                paths.update(DATASETS_ROOT/ds/n for n in names)
            for stage, m, d, k in jobs:
                if d == ds and k == shot and m in NATIVE:
                    if read_refs(BASE/m/ds/f'{shot}shot'/f'prompts_seed{seed}.txt') != refs[seed]:
                        raise ValueError(f'Historical ledger mismatch: {m} {ds} {shot} {seed}')
        for items in groups.values():
            for row in items:
                paths.add(DATASETS_ROOT/ds/row['img_path'])
                if int(row['anomaly']):
                    paths.add(DATASETS_ROOT/ds/row['mask_path'])
    missing = [str(p) for p in paths if not p.is_file()]
    if missing:
        raise FileNotFoundError('\n'.join(sorted(missing)[:12]))
    # Verify entry points once up front, including imports in the other environments.
    for method in dict.fromkeys(m if m in NATIVE else 'CARD' for _, m, _, _ in jobs):
        cmd, env = worker_command(method)
        print(f'Checking {method} -> {cmd[0]}', flush=True)
        subprocess.run([*cmd, '--check_interface', method], env=env, cwd=ROOT, check=True)
    print(f'Preflight OK: {len(paths)} files, {len(jobs)} jobs', flush=True)


def verify(out, job):
    """Resume only after all expected per-seed results have been published."""
    receipt = load(out/'completed.json')
    if (receipt['job'] != job or [r['algorithm'] for r in receipt['rows']] != job['outputs']
            or not (out/'experiment_config.json').is_file()):
        raise ValueError(f'Incompatible results: {out}')
    for row in receipt['rows']:
        folder = out/row['algorithm']
        for field in FIELDS:
            checked(row[field])
        if not (folder/'metrics.json').is_file():
            raise FileNotFoundError(folder)
        for s in job['seeds']:
            scores = folder/f'scores_seed{s}.csv'
            if not scores.is_file() or not scores.stat().st_size or not (out/f'prompts_seed{s}.txt').is_file():
                raise ValueError(f'Incomplete result: {scores}')
            record = load(folder/f'metrics_seed{s}.json')
            if record['seed'] != s or record['dataset'] != job['dataset'] or record['k_shots'] != job['shot']:
                raise ValueError(f'Mismatched seed result: {folder}')
            for field in FIELDS:
                checked(record['mean'][field])
    if job['method'] == 'select':
        winner = max(receipt['rows'], key=lambda x: x['six_mean'])
        if load(out/'locked_config.json')['name'] != winner['algorithm']:
            raise ValueError('Validation winner changed')
    return receipt['rows']


def batches(keys, share_shots):
    """Never group different methods, datasets, or validation and target jobs."""
    return [list(group) for _, group in groupby(keys, key=lambda k: k[:3] if share_shots else k)]


def run_one(out, job):
    return run_batch([(out, job)])[0]


def run_batch(tasks):
    """Skip verified shots on resume, and publish each remaining shot independently."""
    results, pending = {}, []
    for out, job in tasks:
        if out.exists():
            results[out] = verify(out, job)
            continue
        attempt = new_run(out.parent, out.name+'_attempt')
        save(attempt/'job.json', job)
        pending.append((attempt, out, job))
    if not pending:
        return [results[out] for out, _ in tasks]
    attempt = pending[0][0]
    cmd, env = worker_command(pending[0][2]['method'])
    cmd.extend(str(folder) for folder, _, _ in pending)
    with (attempt/'log.txt').open('w', encoding='utf8') as log:
        proc = subprocess.Popen(cmd, env=env, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, encoding='utf8', errors='replace')
        try:
            for line in proc.stdout:
                if line.strip():
                    print(line, end='', flush=True)
                    log.write(line)
                    log.flush()
            code = proc.wait()
        except BaseException:
            if proc.poll() is None:
                proc.terminate()
            proc.wait()
            raise
        finally:
            proc.stdout.close()
            gc.collect()
    if code:
        raise RuntimeError(f'Exit {code}, see {attempt/"log.txt"}')
    for folder, out, job in pending:
        results[out] = verify(folder, job)
    # The native CLI writes all shot folders to a single save_root. Split only
    # this attempt's fresh outputs after the child has closed its Windows handles.
    for folder, out, job in pending[1:]:
        (folder/'log.txt').write_bytes((attempt/'log.txt').read_bytes())
        if job['method'] in NATIVE:
            (folder/'native').mkdir()
            move_result(attempt/'native'/out.name, folder/'native'/out.name)
    for folder, out, _ in pending:
        move_result(folder, out)
    return [results[out] for out, _ in tasks]


def move_result(attempt, out):
    if out.exists():
        raise FileExistsError(out)
    for attempt_no in range(8):
        try:
            attempt.rename(out)
            break
        except PermissionError:
            if attempt_no == 7:
                raise
            time.sleep(.2 * (attempt_no + 1))


def scopes(datasets):
    """Keep the optional industrial set separate from the original seven-set average."""
    names = set(datasets)
    if names == set(DATASETS):
        return [('AVG_7', PAPER_SEVEN), ('AVG_8', DATASETS)]
    return [('AVG', sorted(names))]


def summarize(session, stage, keys):
    """Compute macro means separately for each paired seed, then the sample SD across seeds."""
    base = session/STAGES[stage]
    rows, records = [], {}
    for key in keys:
        if key[0] != stage or key[1] == 'select':
            continue
        out = destination(session, key)
        for row in load(out/'completed.json')['rows']:
            rows.append(row)
            name, ds, k = row['algorithm'], row['dataset'], row['shot']
            records[name, ds, k] = [load(out/name/f'metrics_seed{s}.json')['mean'] for s in SEEDS]
    seed_rows = [dict(algorithm=a, dataset=d, shot=k, seed=s, **{m: row[m] for m in SIX})
                 for (a, d, k), results in records.items() for s, row in zip(SEEDS, results)]
    table(base/'six_metrics_by_seed.csv', seed_rows)
    columns = ('algorithm', 'dataset', 'shot', *SIX, *(m+'_std' for m in SIX))
    table(base/'six_metrics_by_dataset.csv', [{c: r[c] for c in columns} for r in rows])
    macro = []
    for name, k in sorted({(a, k) for a, d, k in records}):
        datasets = [ds for a, ds, shot in records if (a, shot) == (name, k)]
        for label, subset in scopes(datasets):
            sub = [records[name, ds, k] for ds in subset]
            avg = aggregate([mean(values) for values in zip(*sub)])
            macro.append(dict(algorithm=name, dataset=label, shot=k, **avg,
                              six_mean=statistics.mean(avg[f] for f in SIX)))
    table(base/'summary_metrics.csv', rows + macro)
    lines = ['# 同协议评价结果（%）', '', 'AP 为非插值平均精确率。AUPR 单列。仅六项主指标参与综合均值。',
             '八集任务中 AVG_7 不含 Power_box，AVG_8 包含 Power_box。单一范围任务的 AVG 仅汇总该范围。',
             '误检漏检按类别在已知标签上最小化 0.2 FPR + 0.8 FNR，仅供事后诊断。', '',
             '| 方法 | 数据集 | shot | '+' | '.join(FIELDS)+' | 六项均值 |',
             '|---|---|---:|'+'---:|'*(len(FIELDS)+1)]
    for r in macro + rows:
        cells = [f"{r[m]:.3f} ± {r[m+'_std']:.3f}" for m in FIELDS]
        lines.append(f"| {r['algorithm']} | {r['dataset']} | {r['shot']} | "+' | '.join(cells)+f" | {r['six_mean']:.3f} |")
    (base/'summary_metrics.md').write_text('\n'.join(lines)+'\n', encoding='utf8')
    pairs = []
    for r in rows:
        name, ds, k = r['algorithm'], r['dataset'], r['shot']
        if stage == 1 and name != 'AdaptCLIP':
            ref = records['AdaptCLIP', ds, k]
            label = 'AdaptCLIP'
        elif stage == 2 and (session/STAGES[1]).exists():
            src = destination(session, (1, 'CARD_pair', ds, k))/'CARD'
            ref = [load(src/f'metrics_seed{s}.json')['mean'] for s in SEEDS]
            label = 'CARD'
        elif name in ('A_geo_dino', 'A_geo_dino_selected'):
            label = 'CARD_selected' if name.endswith('_selected') else 'CARD'
            if (label, ds, k) in records:
                ref = records[label, ds, k]
            else:
                src = destination(session, (2, label, ds, k) if name.endswith('_selected')
                                  else (1, 'CARD_pair', ds, k))/label
                ref = [load(src/f'metrics_seed{s}.json')['mean'] for s in SEEDS]
        else:
            continue
        left, right = mean(records[name, ds, k]), mean(ref)
        if stage == 3:
            left, right = right, left
            name, label = label, name
        changes = {m: left[m]-right[m] for m in FIELDS}
        pairs.append(dict(comparison=f'{name} minus {label}', dataset=ds, shot=k, **changes,
                          six_mean=statistics.mean(changes[f] for f in SIX)))
    if pairs:
        for comp, k in sorted({(r['comparison'], r['shot']) for r in pairs}):
            matched = [r for r in pairs if r['comparison']==comp and r['shot']==k]
            for label, subset in scopes(r['dataset'] for r in matched):
                sub = [r for r in matched if r['dataset'] in subset]
                pairs.append(dict(comparison=comp, dataset=label, shot=k,
                                  **{m:statistics.mean(r[m] for r in sub) for m in (*FIELDS, 'six_mean')}))
        table(base/'paired_deltas.csv', pairs)


def print_state(state):
    print(f"{state['status']} {state['completed']}/{state['total']} | {state['current']} | "
          f"{state.get('error', '')}", flush=True)


def main(stages):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--resume_from', type=Path)
    modes.add_argument('--status', type=Path)
    modes.add_argument('--check', action='store_true', help='Check files, environments and interfaces without inference')
    parser.add_argument('--share_shots', action='store_true',
                        help='Share encoders across 1/2/4 shots, releasing the worker after each dataset')
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument('--include_power_box', action='store_true', help='Include Power_box (default)')
    scope.add_argument('--exclude_power_box', action='store_true', help='Use the original seven datasets')
    args = parser.parse_args()
    if args.status:
        print_state(load(args.status/'run_status.json'))
        print('仅显示最后保存的记录，不检测进程是否仍在运行。')
        return
    config = dict(stages=list(stages), datasets=list(PAPER_SEVEN if args.exclude_power_box else DATASETS),
                  shots=list(SHOTS), seeds=list(SEEDS), grid=518, validation='VisA 1-shot seed10',
                  primary='non-interpolated AP', secondary='AUPR stable recall reorder', version=1)
    if args.share_shots:
        config['share_shots'] = True
    if args.resume_from:
        session = args.resume_from.resolve()
        saved = load(session/'campaign_config.json')
        config['datasets'] = saved['datasets']
        if saved.get('share_shots'):
            config['share_shots'] = True
        if (saved != config or (args.include_power_box and 'Power_box' not in saved['datasets'])
                or (args.exclude_power_box and 'Power_box' in saved['datasets'])):
            raise ValueError('Use the original entry point and data scope to resume')
    keys = plan(stages, config['datasets'])
    groups = batches(keys, config.get('share_shots', False))
    print(f"{len(keys)} shot tasks in {len(groups)} worker groups", flush=True)
    if args.check:
        preflight(keys)
        return
    if not args.resume_from:
        session = new_run(OUTPUT)
        save(session/'campaign_config.json', config)
    print(f'总记录目录 {session}', flush=True)
    status = session/'run_status.json'
    state = dict(status='running', completed=0, total=len(keys), current='preflight', updated=now_str())
    save(status, state)
    try:
        preflight(keys)
        index = 0
        for group in groups:
            stage, method, ds, _ = group[0]
            pending = [k[3] for k in group if not destination(session, k).exists()]
            shots = pending or [k[3] for k in group]
            shot = shots[0] if len(shots) == 1 else shots
            current = f'P{stage} {method} {ds} {"/".join(map(str, shots))}-shot'
            state.update(current=current, dataset=ds, shot=shot, method=method, stage=stage, updated=now_str())
            save(status, state)
            print(f'[{index+1}/{len(keys)}] {current}' + ('' if pending else ' 核对已完成结果'), flush=True)
            started = time.monotonic()
            tasks = [(destination(session, k), job_spec(session, k)) for k in group]
            if len(tasks) == 1:
                run_one(*tasks[0])
            else:
                run_batch(tasks)
            index += len(group)
            state.update(completed=index, updated=now_str())
            save(status, state)
            with (session/'run_history.log').open('a', encoding='utf-8') as f:
                print(now_str(), current, f'{time.monotonic()-started:.1f}s', file=f)
            if index == len(keys) or keys[index][0] != stage:
                state['current'] = f'P{stage} summary'
                save(status, state)
                summarize(session, stage, keys)
        state.update(status='completed', updated=now_str(), current='all completed')
        save(status, state)
        print_state(state)
    except BaseException as exc:
        state.update(status='stopped', error=f'{type(exc).__name__}: {exc}', updated=now_str())
        save(status, state)
        print_state(state)
        raise
