"""Q/T 同协议重评。共享 CLIP 查询与参考编码，无训练、不加载 DINO。
按产品类别、数据集等权汇总，逐 seed 与 Z 的原 A、CARD、Lite 组成阶梯表。
"""
from collections import defaultdict
import csv
import statistics
import sys
from types import SimpleNamespace

from paper_followup_runner import cli, run_shots
from paper_validation import job_spec, verify, move_result, scopes
from paper_validation_metrics import (
    BASE, ROOT, OUTPUT, DATASETS, SHOTS, SEEDS, SIX, FIELDS, aggregate,
    category_metrics, load, masks, mean, new_run, pixel_metrics, save, table,
)
from paper_validation_worker import DATASETS_ROOT, WEIGHTS, publish, read_refs, target_data

Z = OUTPUT/'run_001'
DEST = BASE/'paper_qt_unified'
STEPS = ('AdaptCLIP', 'Q', 'T', 'CARD', 'CARD-Lite')


def weights(ds):
    return WEIGHTS['ExperimentV']['train_on_visa' if ds == 'mvtec' else 'train_on_mvtec']


def plan_config(share):
    return dict(experiment='Q_T_unified', dataset_order=list(DATASETS), seeds=list(SEEDS),
                shots=list(SHOTS), share_shots=share, z=str(Z), image_size=518, sigma=4,
                clip=str(WEIGHTS['ExperimentV']['pretrained_backbone']), dino_used=False,
                weights={d: {k:str(p) for k,p in weights(d).items()} for d in DATASETS},
                Q=dict(ref_aug='none', query_tta='none'), T=dict(ref_aug='d4', query_tta='hflip'),
                AP='non-interpolated', score='O', localization='P')


def spec(ds, k):
    return dict(method='QT', dataset=ds, shot=k, seeds=list(SEEDS), outputs=['Q','T'], configs=[])


def checked_inputs(ds, k):
    """Verify identities and ordered references (including repeats) before reusing Z rows."""
    groups, refs = target_data(ds, k)
    expected = [(c, x['img_path'], int(x['anomaly'])) for c, items in groups.items() for x in items]
    for method in ('AdaptCLIP','CARD_pair'):
        src = Z/'01_unified'/method/ds/f'{k}shot'
        job = job_spec(Z, (1, method, ds, k))
        verify(src, job)
        cfg = load(src/'experiment_config.json')
        if cfg['grid'] != 518:
            raise ValueError(src)
        if method == 'CARD_pair':
            model = cfg['model']
            if (model['weights'] != {key:str(p) for key,p in weights(ds).items()} or
                    model['clip'] != str(WEIGHTS['ExperimentV']['pretrained_backbone']) or
                    (model['ref_aug'],model['query_tta'],model['sigma']) != ('d4','hflip',4)):
                raise ValueError(f'Z model mismatch: {ds} {k}')
        for s in SEEDS:
            if refs[s] != read_refs(src/f'prompts_seed{s}.txt'):
                raise ValueError(f'Reference mismatch: {src} {s}')
            for name in job['outputs']:
                with (src/name/f'scores_seed{s}.csv').open(encoding='utf-8-sig') as stream:
                    ids = [(r['Category'],r['Image Path'],int(r['Label'])) for r in csv.DictReader(stream)]
                if ids != expected:
                    raise ValueError(f'Query mismatch: {src} {name} {s}')
    return groups, refs


def check_inputs():
    if load(Z/'run_status.json')['status'] != 'completed':
        raise ValueError('Incomplete Z run')
    for ds in DATASETS:
        for p in [*weights(ds).values(), WEIGHTS['ExperimentV']['pretrained_backbone']]:
            if not p.is_file():
                raise FileNotFoundError(p)
        for k in SHOTS:
            checked_inputs(ds,k)
    print('Verified Z for 24 dataset/shot pairs and 3 seeds. No inference.')


def galleries(model, data, refs, transform):
    """Encode unique D4 views once. Q takes identity only. T preserves view-major order."""
    import torch
    from paper_validation_models import v
    paths = list(dict.fromkeys(p for draws in refs.values() for p in draws))
    images = [transform(v._load_rgb(str(data/p))) for p in paths]
    views = v.resolve_ref_views('d4')
    assert views[0] == 'id'
    batches = []
    for view in views:
        chunks = []
        for i in range(0, len(images), 8):
            f, patches = model.encode_clip(v.apply_view(torch.stack(images[i:i+8]), view))
            chunks.append([x.cpu() for x in [f,*patches]])
        batches.append([torch.cat(x) for x in zip(*chunks)])
    return paths, [torch.stack(x) for x in zip(*batches)]


def gallery_for(bank, draws, device):
    """Select all draws by index, including repeated images. First K entries are Q's gallery."""
    names, tensors = bank
    idx = [names.index(p) for p in draws]
    return [x[:,idx].flatten(0,1).to(device) for x in tensors]


def query_batch(model, batch, paths, bank, refs, parts):
    """Share two query views and per-microbatch VA/TA cache between Q, T and all draws."""
    import torch
    from paper_validation_models import v, predict_clip
    views = v.resolve_query_views('hflip')
    encoded = {view:model.encode_clip(v.apply_view(batch,view)) for view in views}
    caches = {view:{} for view in views}
    for combo, draws in refs.items():
        memory = gallery_for(bank, draws, model.device)
        for name in ('Q', 'T'):
            n = len(draws) if name == 'Q' else len(memory[0])
            gallery = memory[0][:n], [x[:n] for x in memory[1:]]
            maps, scores = [], []
            for view in (('id',) if name == 'Q' else views):
                pixel, score, _ = predict_clip(model, *encoded[view], gallery, paths, False, caches[view])
                maps.append(v.invert_view(pixel,view))
                scores.append(score)
            parts[name,combo][0].append(torch.stack(maps).mean(0))
            parts[name,combo][1].append(torch.stack(scores).mean(0))
            del gallery
        del memory


def evaluate_class(model, data, transform, cls, items, refs, gt, metrics, scores):
    """Collect the two stages on identical queries, computing Z metrics per product."""
    import torch
    from paper_validation_models import v
    parts = defaultdict(lambda: ([], []))
    for i in range(0,len(items),8):
        paths = [x['img_path'] for x in items[i:i+8]]
        batch = torch.stack([transform(v._load_rgb(str(data/p))) for p in paths])
        query_batch(model, batch, paths, refs[0], refs[1], parts)
    labels = [int(x['anomaly']) for x in items]
    for key, (maps, values) in parts.items():
        native = torch.cat(values).numpy()
        pixel = pixel_metrics(gt, torch.cat(maps))
        metrics[key][cls] = category_metrics(labels, native, pixel)
        scores[key].extend({'Category':cls, 'Image Path':x['img_path'], 'Label':y, 'Score':float(s)}
                           for x,y,s in zip(items,labels,native))
        maps.clear()
        values.clear()


def worker(session, ds, shots):
    import torch
    sys.path.insert(0, str(ROOT))
    from eval_milestone_ladder_qt import DualCLIPBundle
    from paper_validation_models import v
    from tools import get_transform, setup_seed

    class Bundle(DualCLIPBundle):
        # Z's exact scoring/smoothing without constructing or running its DINO branch.
        predict_o_score_encoded = v.ExperimentVBundle.predict_o_score_encoded
        predict_p_map_encoded = v.ExperimentVBundle.predict_p_map_encoded

    setup_seed(10)
    refs, metrics, scores, empty = {}, defaultdict(dict), defaultdict(list), {}
    for k in shots:
        groups, support = checked_inputs(ds,k)
        refs.update({(k,s):support[s] for s in SEEDS})
    cfg = load(session/'campaign_config.json')
    ck = weights(ds)
    data = DATASETS_ROOT/ds
    model = Bundle(h_checkpoint=ck['H'], o_checkpoint=ck['O'], p_checkpoint=ck['P'],
                   pretrained_model=WEIGHTS['ExperimentV']['pretrained_backbone'], device='cuda')
    model.config = SimpleNamespace(sigma=model.sigma)
    try:
        transform, _ = get_transform(image_size=518)
        with torch.no_grad():
            for cls,items in groups.items():
                draws = {key: val[cls] for key,val in refs.items()}
                gt = masks(data, items)
                empty[cls] = [x['img_path'] for x,g in zip(items,gt) if int(x['anomaly']) and not g.any()]
                progress = dict(dataset=ds, category=cls, shots=shots)
                save(session/'worker_progress.json', progress)
                bank = galleries(model,data,draws,transform)
                # Limit CPU memory for large products; still share the reference bank.
                width = max(1, 1800 // len(items))
                keys = list(draws)
                for offset in range(0,len(keys),width):
                    group = {key:draws[key] for key in keys[offset:offset+width]}
                    progress.update(shot_seed=list(group))
                    save(session/'worker_progress.json', progress)
                    print(progress,flush=True)
                    evaluate_class(model,data,transform,cls,items,(bank,group),gt,metrics,scores)
                del bank, gt
                torch.cuda.empty_cache()
    finally:
        model.close()
    for k in shots:
        out = new_run(session/ds,f'{k}shot_attempt')
        publish(spec(ds,k),out,groups,refs,cfg,empty,metrics,scores,shots)
        receipt(out,ds,k)
        move_result(out,session/ds/f'{k}shot')


def receipt(out,ds,k):
    verify(out,spec(ds,k))
    if load(out/'experiment_config.json')['model'] != load(out.parent.parent/'campaign_config.json'):
        raise ValueError(f'Configuration mismatch: {out}')
    for s in SEEDS:
        if read_refs(out/f'prompts_seed{s}.txt') != read_refs(
                Z/'01_unified'/'CARD_pair'/ds/f'{k}shot'/f'prompts_seed{s}.txt'):
            raise ValueError(f'Reference mismatch: {out} {s}')


def summarize(session):
    """Five stages, separated by shot. Paired deltas use actual matched reference seeds."""
    raw, summary, deltas = [], [], []
    for k in SHOTS:
        records = {}
        for ds in DATASETS:
            checked_inputs(ds,k)
            receipt(session/ds/f'{k}shot', ds, k)
            for name in STEPS:
                parent = (session if name in ('Q','T') else
                          Z/'01_unified'/('AdaptCLIP' if name=='AdaptCLIP' else 'CARD_pair'))
                for s in SEEDS:
                    record = load(parent/ds/f'{k}shot'/name/f'metrics_seed{s}.json')
                    vals = record['mean']
                    records[name,ds,s] = vals
                    raw.append(dict(algorithm=name,dataset=ds,shot=k,seed=s,**vals))
        for label,subset in [*((d,[d]) for d in DATASETS),*scopes(DATASETS)]:
            previous = None
            for name in STEPS:
                paired = [mean([records[name,d,s] for d in subset]) for s in SEEDS]
                vals = aggregate(paired)
                summary.append(dict(algorithm=name,dataset=label,shot=k,**vals,
                                    six_mean=statistics.mean(vals[m] for m in SIX)))
                if previous:
                    before, base = previous
                    diffs = {m:statistics.mean(x[m]-y[m] for x,y in zip(paired,base)) for m in FIELDS}
                    deltas.append(dict(comparison=f'{name} minus {before}',dataset=label,shot=k,
                                       **diffs,six_mean=statistics.mean(diffs[m] for m in SIX)))
                previous = name, paired
    table(session/'six_metrics_by_seed.csv',raw)
    table(session/'summary_metrics.csv',summary)
    table(session/'paired_deltas.csv',deltas)


def execute(session,share):
    run_shots(session,share,__file__,receipt,summarize)


if __name__ == '__main__':
    cli(__file__,__doc__,DEST,plan_config,check_inputs,worker,execute)
