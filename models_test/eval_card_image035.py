"""CARD vs CARD-Lite at matched DINO image/pixel weights 0.35/0.20.

Default: evaluate full CARD on eight datasets, reuse completed P1 Lite results.
--share_shots shares reference and query encodings for all shots per dataset.
--offline_six separately replays archived V/X scores (six datasets, seed 10).
"""
import argparse
import csv
import gc
import statistics
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

from paper_validation_metrics import (BASE, ROOT, OUTPUT, DATASETS, PAPER_SEVEN, SHOTS, SEEDS, SIX,
                                      FIELDS, aggregate, category_metrics, load, masks, mean, new_run,
                                      pixel_metrics, save, table)
from paper_validation_worker import DEFAULT, WEIGHTS, DATASETS_ROOT, read_refs, target_data
from paper_validation import verify, move_result, job_spec, worker_command

FULL, LITE = 'CARD_image035', 'CARD-Lite'
DEST = BASE / 'card_image035'
V = ROOT/'results/q_refaug_tta_dino/V_T_dino_midhigh4_linear_wi20_wp20_seed10_run02'
X = ROOT/'results/p14_single_refaug_tta_dino/X_P14_single_dino_midhigh4_linear_k1_wi20_wp20_seed10'


def read(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def identity(row):
    return row['Category'], row['Image Path'], int(row['Label'])


def offline(ds, shot):
    """Pair the original V and X tables exactly; never estimate scores from adjacent weights."""
    import numpy as np
    a, b = [p/ds/f'{shot}shot_seed10' for p in (V, X)]
    left, right = [read(p/'image_scores.csv') for p in (a, b)]
    ids = list(map(identity, left))
    if (not ids or ids != list(map(identity, right)) or len(set(ids)) != len(ids)
            or read(a/'references.csv') != read(b/'references.csv')):
        raise ValueError(f'V/X images or references differ: {ds} {shot}')
    def values(rows, field):
        return np.array([r[field] for r in rows], dtype=np.float32)
    dino = values(left, 'DINO_only')
    np.testing.assert_array_equal(dino, values(right, 'DINO_branch'))
    t = values(left, 'T_branch')
    lite = values(right, 'P14_dino_img35')
    np.testing.assert_allclose(.8*t+.2*dino, values(left, 'T_dino'), rtol=0, atol=1e-6)
    np.testing.assert_allclose(.65*values(right,'P14_branch')+.35*dino, lite, rtol=0, atol=1e-6)
    full = .65*t + .35*dino
    by_class = defaultdict(list)
    for i, (cls, path, y) in enumerate(ids):
        by_class[cls].append(dict(Category=cls, Label=y, **{'Image Path':path},
                                  T=float(t[i]), DINO=float(dino[i]), **{FULL:float(full[i]), LITE:float(lite[i])}))
    def common(folder, method):
        return {r['Category']: r for r in read(folder/'common_metrics.csv')
                if r['Condition'] == method and r['Category'] != 'Mean'}
    orig, single = common(a,'T_dino'), common(b,'P14_dino_img35')
    for cls, rows in by_class.items():
        pixel = tuple(float(orig[cls][m]) for m in SIX[3:])
        np.testing.assert_allclose(pixel, [float(single[cls][m]) for m in SIX[3:]], atol=1e-6, rtol=0)
        yield (shot,10), cls, rows, pixel


def baseline(folder, ds, k):
    """Validate P1 metadata, references, weights and per-image identity before reuse."""
    src = folder/'01_unified/CARD_pair'/ds/f'{k}shot'
    verify(src, job_spec(folder, (1, 'CARD_pair', ds, k)))
    cfg = load(src/'experiment_config.json')
    model = cfg['model']
    source = 'train_on_visa' if ds == 'mvtec' else 'train_on_mvtec'
    weights = WEIGHTS['ExperimentV']
    required = dict(source=source, ref_aug='d4', query_tta='hflip', sigma=4,
                    layers_zero_based=[11,15,19,23], lite_weights=dict(image=.35,pixel=.2),
                    weights={key:str(p) for key,p in weights[source].items()},
                    dino=str(weights['dino_checkpoint']), clip=str(weights['pretrained_backbone']))
    if cfg['grid'] != 518 or any(model[key] != val for key,val in required.items()):
        raise ValueError(f'Incompatible P1 configuration: {src}')
    groups, refs = target_data(ds,k)
    expected = [(c,r['img_path'],int(r['anomaly'])) for c,items in groups.items() for r in items]
    cache = {}
    for s in SEEDS:
        if refs[s] != read_refs(src/f'prompts_seed{s}.txt'):
            raise ValueError(f'Changed references: {src} {s}')
        for method in ('CARD', LITE):
            rows = read(src/method/f'scores_seed{s}.csv')
            if list(map(identity,rows)) != expected:
                raise ValueError(f'Changed query list: {src} {s}')
            by_class = defaultdict(list)
            for row in rows:
                by_class[row['Category']].append(float(row['Score']))
            cache[s,method] = (by_class,load(src/method/f'metrics_seed{s}.json')['per_class'])
    return groups, refs, cache


def infer(folder, ds, shots):
    """Run O and P with unchanged P1 encoders; verify the 0.20 image control and P map metrics."""
    import numpy as np
    import torch
    from paper_validation_models import v, predict_category, fuse_values, DINO_LAYER_PRESETS
    from tools import get_transform, setup_seed
    setup_seed(10)
    inputs = {k:baseline(folder,ds,k) for k in shots}
    weights = WEIGHTS['ExperimentV']
    ck = weights['train_on_visa' if ds=='mvtec' else 'train_on_mvtec']
    preset = DEFAULT['preset']
    model = v.ExperimentVBundle(h_checkpoint=ck['H'],o_checkpoint=ck['O'],p_checkpoint=ck['P'],
                               pretrained_model=weights['pretrained_backbone'],
                               dino_checkpoint=weights['dino_checkpoint'],
                               dino_layers=DINO_LAYER_PRESETS[preset],device='cuda')
    try:
        transform,_ = get_transform(image_size=518)
        data = DATASETS_ROOT/ds
        for cls, items in inputs[shots[0]][0].items():
            refs = {(k,s):inputs[k][1][s][cls] for k in shots for s in SEEDS}
            gt = masks(data,items)
            print(ds,cls,shots,flush=True)
            for combo,_,clip,t,_,dm,d in predict_category(model,data,items,refs,[preset],transform,False):
                k,s = combo
                cache = inputs[k][2]
                ref = cache[s,'CARD'][0][cls]
                np.testing.assert_allclose(fuse_values(t,d,.20).numpy(),ref,rtol=0,atol=1e-5,
                                           err_msg=f'P1 reference score mismatch {ds} {cls} {combo}')
                full = fuse_values(t,d,.35)
                px = pixel_metrics(gt,fuse_values(clip,dm,.20))
                lite_scores, lite_metrics = cache[s,LITE]
                np.testing.assert_allclose(px[:3],[lite_metrics[cls][m] for m in SIX[3:]],
                                           rtol=0,atol=1e-4,err_msg=f'P1 pixel mismatch {ds} {cls} {combo}')
                rows = [dict(Category=cls,Label=int(r['anomaly']),**{'Image Path':r['img_path']},
                             T=float(t[i]),DINO=float(d[i]),**{FULL:float(full[i]), LITE:lite_scores[cls][i]})
                        for i,r in enumerate(items)]
                yield combo, cls, rows, px[:3]
            del gt
            torch.cuda.empty_cache()
    finally:
        model.close()


def worker(session,ds,shots):
    import torch
    cfg = load(session/'campaign_config.json')
    old = cfg['offline_six']
    results, scores = defaultdict(list), defaultdict(list)
    with torch.no_grad():
        stream = offline(ds,shots[0]) if old else infer(Path(cfg['p1_run']),ds,shots)
        for combo,cls,rows,px in stream:
            scores[combo].extend(rows)
            for name in (FULL,LITE):
                # Historical common_metrics has no P-AUPR. Only export six metrics and error rates.
                metrics = category_metrics([r['Label'] for r in rows],[r[name] for r in rows],(*px,None))
                results[combo].append(dict(algorithm=name,category=cls,**{m:metrics[m] for m in REPORT}))
    for k in shots:
        out = new_run(session/ds,f'{k}shot_attempt')
        means = []
        for s in cfg['seeds']:
            rows = results[k,s]
            table(out/f'scores_seed{s}.csv', scores[k,s])
            table(out/f'by_category_seed{s}.csv', rows)
            for name in (FULL,LITE):
                vals = mean([r for r in rows if r['algorithm']==name], REPORT)
                means.append(dict(dataset=ds,shot=k,seed=s,algorithm=name,**vals))
        table(out/'six_metrics_by_seed.csv',means)
        save(out/'completed.json',dict(rows=means,dataset=ds,shot=k))
        move_result(out,session/ds/f'{k}shot')


REPORT = (*SIX,*FIELDS[8:])


def summarize(session,cfg):
    """Macro average classes, then datasets within each seed. Never pool shots."""
    all_rows, summary, paired = [], [], []
    scopes = {ds:[ds] for ds in cfg['datasets']}
    if cfg['offline_six']:
        scopes['AVG_6'] = cfg['datasets']
    else:
        scopes.update(AVG_7=PAPER_SEVEN,AVG_8=DATASETS)
    for k in SHOTS:
        for ds in cfg['datasets']:
            all_rows.extend(load(session/ds/f'{k}shot/completed.json')['rows'])
        for label,subset in scopes.items():
            pair = []
            for name in (FULL,LITE):
                per_seed = [mean([r for r in all_rows if r['algorithm']==name and r['dataset'] in subset
                                  and r['shot']==k and r['seed']==s], REPORT) for s in cfg['seeds']]
                vals = aggregate(per_seed,REPORT) if len(per_seed)>1 else per_seed[0]
                result = dict(dataset=label,shot=k,algorithm=name,**vals,
                              image_mean=statistics.mean(vals[m] for m in SIX[:3]),
                              six_mean=statistics.mean(vals[m] for m in SIX))
                summary.append(result)
                pair.append(result)
            paired.append(dict(dataset=label,shot=k,comparison=f'{FULL} minus {LITE}',
                               **{m:pair[0][m]-pair[1][m] for m in (*REPORT,'image_mean','six_mean')}))
    table(session/'six_metrics_by_seed.csv',all_rows)
    table(session/'summary_metrics.csv',summary)
    table(session/'paired_deltas.csv',paired)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--offline_six',action='store_true')
    parser.add_argument('--share_shots',action='store_true')
    parser.add_argument('--p1_run',type=Path,default=OUTPUT/'run_001')
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--check',action='store_true')
    modes.add_argument('--status',type=Path)
    modes.add_argument('--resume_from',type=Path)
    modes.add_argument('--worker',nargs='+',help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        session, ds, *shots = args.worker
        try:
            worker(Path(session),ds,list(map(int,shots)))
        finally:
            gc.collect()
            if 'torch' in sys.modules and not load(Path(session)/'campaign_config.json')['offline_six']:
                sys.modules['torch'].cuda.empty_cache()
        return
    if args.status:
        print(load(args.status/'run_status.json'))
        return
    if args.resume_from:
        session = args.resume_from.resolve()
        cfg = load(session/'campaign_config.json')
        if session.parent != DEST or cfg['experiment'] != 'card_image035':
            raise ValueError('Use a card_image035 session to resume')
    else:
        cfg = dict(experiment='card_image035',offline_six=args.offline_six,
                   share_shots=args.share_shots and not args.offline_six,
                   datasets=list(PAPER_SEVEN[1:] if args.offline_six else DATASETS),
                   shots=list(SHOTS),seeds=[10] if args.offline_six else list(SEEDS),
                   w_image=.35,w_pixel=.20,ap='non-interpolated',image_sources=['O','P'],
                   p1_run=None if args.offline_six else str(args.p1_run.resolve()),
                   archives=[str(V),str(X)] if args.offline_six else None)
        session = None
    cmd, env = worker_command('CARD')
    if not cfg['offline_six']:
        missing = []
        p1 = Path(cfg['p1_run'])
        for ds in cfg['datasets']:
            for k in SHOTS:
                if (p1/'01_unified/CARD_pair'/ds/f'{k}shot/completed.json').is_file():
                    baseline(p1,ds,k)
                else:
                    missing.append(f'{ds} {k}-shot')
        if missing:
            print('Waiting for P1 CARD_pair results. Missing:', ', '.join(missing))
            if not args.check:
                raise SystemExit('Please run again after P1 finishes.')
        if args.check:
            subprocess.run([*cmd,'--check_interface','CARD'],cwd=ROOT,env=env,check=True)
            print(f'P1 verified {len(DATASETS)*3-len(missing)}/24')
            return
    elif args.check:
        for ds in cfg['datasets']:
            for k in SHOTS:
                list(offline(ds,k))
        print('V/X offline pairs verified')
        return
    if session is None:
        session = new_run(DEST,'offline_six' if cfg['offline_six'] else 'run')
        save(session/'campaign_config.json',cfg)
    print(session,flush=True)
    state = dict(status='running',completed=0,total=len(cfg['datasets'])*3)
    try:
        for ds in cfg['datasets']:
            pending = []
            for k in SHOTS:
                state.update(dataset=ds,shots=[k])
                folder = session/ds/f'{k}shot'
                if folder.exists():
                    done = load(folder/'completed.json')
                    if (done['dataset']!=ds or done['shot']!=k or
                        [(r['seed'],r['algorithm']) for r in done['rows']] !=
                        [(s,n) for s in cfg['seeds'] for n in (FULL,LITE)] or
                        any(not (folder/f'{prefix}_seed{s}.csv').is_file() for s in cfg['seeds']
                            for prefix in ('scores','by_category'))):
                        raise ValueError(f'Incomplete receipt {folder}')
                    state['completed'] += 1
                else:
                    pending.append(k)
            for shots in ([pending] if pending and cfg['share_shots'] else [[k] for k in pending]):
                state.update(shots=shots)
                save(session/'run_status.json',state)
                print(state,flush=True)
                if cfg['offline_six']:
                    worker(session,ds,shots)
                else:
                    subprocess.run([*cmd[:-1],str(Path(__file__).resolve()),'--worker',str(session),ds,
                                    *map(str,shots)],cwd=ROOT,env=env,check=True)
                state['completed'] += len(shots)
                save(session/'run_status.json',state)
        summarize(session,cfg)
        state.update(status='completed')
    except BaseException as exc:
        state.update(status='stopped',error=repr(exc))
        raise
    finally:
        save(session/'run_status.json',state)
    print(session/'paired_deltas.csv')


if __name__ == '__main__':
    main()
