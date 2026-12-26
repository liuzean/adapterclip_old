"""实验 AB：固定实验 Z 的完整 CARD，推理阶段同时切换 O/P 的 RMA 与 CRA。

默认一数据集一 shot 一子进程，三个参考种子共享编码。--share_shots 允许跨 shot
共享。--check 只核对输入，不占用模型。--resume_from 复用完整 shot。
"""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
import shutil
import statistics

from paper_validation import move_result
from paper_validation_metrics import (
    BASE, DATASETS, PAPER_SEVEN, ROOT, OUTPUT, SEEDS, SHOTS, SIX, FIELDS,
    aggregate, category_metrics, checked, load, masks, mean, new_run, pixel_metrics, save, table,
)
from paper_validation_worker import DATASETS_ROOT, WEIGHTS, DEFAULT
from eval_card_image035 import baseline

DEST = BASE / 'card_module_ablation'
# R/C 的开关顺序必须与 predict_arms 的输出一致。
ARMS = ('R0_C0', 'R1_C0', 'R0_C1', 'R1_C1')
EFFECTS = {
    'RMA_with_CRA': (0, 0, -1, 1),
    'CRA_with_RMA': (0, -1, 0, 1),
    'RMA_without_CRA': (-1, 1, 0, 0),
    'CRA_without_RMA': (-1, 0, 1, 0),
    'interaction': (1, -1, -1, 1),
    'both_minus_neither': (-1, 0, 0, 1),
}
P1 = OUTPUT / 'run_001'


def predict_arms(bundle, route, features, patches, pf, pp):
    """复用实验 V 的融合顺序。O 返回 [B,4] 分数，P 返回 [B,4,H,W] 图。

    每路只算一次 RMA 和两次 PQA。关闭 RMA 时恢复 VA/TA/PQA 等权平均，
    不将第四项置零。关闭 CRA 时跳过四层残差，保留已学习的头和 BN。
    """
    import torch
    from adaptcliplib import fusion_fun
    from branch_diagnostics_utils import smooth_maps
    from eval_comparison_experiment_v import _safe_harmonic_mean as harmonic
    from h_inference import select_score

    visual, textual, text, pq, rma, hook = (
        getattr(bundle, f'{route}_{key}') for key in ('visual', 'textual', 'text', 'pq', 'rma', 'hook'))
    vg, vm = visual(features, patches, textual.static_text_features)
    tg, tm = textual.compute_global_local_score(features, patches, text)
    rm = rma(patches, pp)[1].softmax(1)[:, 1]
    outputs = []
    for cra in (False, True):
        before = hook.calls
        with hook.active(cra):
            pg, pm, align = pq(features, patches, pf, pp)
        if hook.calls - before != 4 * int(cra) or len(pm) != 4 or len(align) != 4:
            raise RuntimeError(f'{route}: incorrect CRA/PQA layer coverage')
        pqa = torch.cat([p[:, 1].unsqueeze(1) for p in pm], dim=1).mean(dim=1)
        base = fusion_fun([vm[:, 1], tm[:, 1], pqa], fusion_type='average_mean')
        aligned = harmonic(align)[:, 0]
        if route == 'o':
            if isinstance(pg, list):
                pg_score = torch.stack([p.softmax(-1) for p in pg], -1).mean(-1)[:, 1]
            else:
                pg_score = pg.softmax(-1)[:, 1]
            global_score = fusion_fun([vg.softmax(-1)[:, 1], tg.softmax(-1)[:, 1], pg_score],
                                      fusion_type='average_mean')
            mixed = (3.0 * base + rm) / 4.0
        else:
            mixed = .875 * base + .125 * rm
        for local in (base, mixed):
            pixel = smooth_maps(harmonic([local, aligned]), bundle.config.sigma).cpu()
            if route == 'o':
                peak = pixel.flatten(1).max(1).values.to(global_score.device)
                outputs.append(select_score(harmonic([global_score, peak]).cpu(), global_score.cpu(), 'H'))
            else:
                outputs.append(pixel)
    return torch.stack(outputs, dim=1)


class FourArms:
    """仅替换实验 V 的 O/P 输出函数，共用原特征编码、匹配、翻转还原及 DINO。"""
    def predict_o_score_encoded(self, features, patches, pf, pp, paths):
        return predict_arms(self, 'o', features, patches, pf, pp)

    def predict_p_map_encoded(self, features, patches, pf, pp, paths):
        return predict_arms(self, 'p', features, patches, pf, pp)


def weights(ds):
    return WEIGHTS['ExperimentV']['train_on_visa' if ds == 'mvtec' else 'train_on_mvtec']


def inputs(ds, k):
    """沿用 0.35 测试入口的实验 Z 身份核验；仅取原 CARD 的 0.20/0.20 数据。"""
    groups, refs, cache = baseline(P1, ds, k)
    return groups, refs, {s: cache[s, 'CARD'] for s in SEEDS}


def ref_groups(refs, n):
    """限制每组常驻的四条件像素图数量，避免大类别九组同时驻留。"""
    entries = list(refs.items())
    size = max(1, 1050 // n)
    for i in range(0, len(entries), size):
        yield dict(entries[i:i+size])


def measure(items, cls, gt, images, pixels, ref):
    """各条件单独评价，完整 CARD 的逐图分数和六指标须与实验 Z 同类一致。"""
    import numpy as np
    labels = [int(r['anomaly']) for r in items]
    values = images.numpy()
    np.testing.assert_allclose(values[:, -1], ref[0][cls], rtol=0, atol=1e-5,
                               err_msg=f'Z image mismatch: {cls}')
    rows = []
    for i, arm in enumerate(ARMS):
        metrics = category_metrics(labels, values[:, i], pixel_metrics(gt, pixels[:, i]))
        if arm == 'R1_C1':
            np.testing.assert_allclose([metrics[m] for m in SIX], [ref[1][cls][m] for m in SIX],
                                       atol=1e-4, rtol=0, err_msg=f'Z metrics mismatch: {cls}')
        rows.append(dict(algorithm=arm, category=cls, **metrics))
    scores = [dict(Category=cls, Label=labels[i], **{'Image Path': r['img_path']},
                   **dict(zip(ARMS, values[i].tolist()))) for i, r in enumerate(items)]
    return rows, scores


def worker(session, ds, shots):
    import torch
    from paper_validation_models import (
        v, encode_category_refs, predict_category, fuse_values, DINO_LAYER_PRESETS,
    )
    from tools import get_transform, setup_seed

    class Bundle(FourArms, v.ExperimentVBundle):
        pass

    setup_seed(10)
    # Z encoded all three shots together. Even on a partial resume, preserve its
    # reference batches, but evaluate and publish only the requested shots.
    jobs = {k: inputs(ds, k) for k in SHOTS}
    ck = weights(ds)
    cfg = WEIGHTS['ExperimentV']
    preset = DEFAULT['preset']
    model = Bundle(h_checkpoint=ck['H'], o_checkpoint=ck['O'], p_checkpoint=ck['P'],
                   pretrained_model=cfg['pretrained_backbone'], dino_checkpoint=cfg['dino_checkpoint'],
                   dino_layers=DINO_LAYER_PRESETS[preset], device='cuda')
    results, scores = defaultdict(list), defaultdict(list)
    try:
        transform, _ = get_transform(image_size=518)
        data = DATASETS_ROOT / ds
        with torch.no_grad():
            for cls, items in jobs[shots[0]][0].items():
                all_refs = {(k, s): jobs[k][1][s][cls] for k in SHOTS for s in SEEDS}
                refs = {key: paths for key, paths in all_refs.items() if key[0] in shots}
                save(session / 'worker_progress.json',
                     dict(dataset=ds, category=cls, shots=shots, phase='reference_encoding'))
                gt = masks(data, items)
                encoded = encode_category_refs(model, data, all_refs, transform)
                for group in ref_groups(refs, len(items)):
                    progress = dict(dataset=ds, category=cls, shot_seed=list(group))
                    save(session / 'worker_progress.json', progress)
                    print(progress, flush=True)
                    stream = predict_category(model, data, items, group, [preset], transform, False,
                                              encoded_refs=encoded)
                    for combo, _, clip, t, _, dm, d in stream:
                        k, s = combo
                        try:
                            arm_rows, sample_rows = measure(
                                items, cls, gt, fuse_values(t, d[:, None], .20),
                                fuse_values(clip, dm[:, None], .20), jobs[k][2][s])
                        except Exception as exc:
                            progress.update(phase='evaluation', shot=k, seed=s, error=str(exc))
                            save(session / 'worker_progress.json', progress)
                            raise RuntimeError(f'AB {ds}/{cls} {k}-shot seed={s}: {exc}') from exc
                        results[combo].extend(arm_rows)
                        scores[combo].extend(sample_rows)
                        del clip, t, dm, d
                del encoded, gt
                torch.cuda.empty_cache()
    finally:
        model.close()
    for k in shots:
        publish(session, ds, k, results, scores, jobs[k][0])


def publish(session, ds, k, results, scores, groups):
    """先写临时目录，完整核验后一次性发布一个 shot。"""
    out = new_run(session / ds, f'{k}shot_attempt')
    source = P1 / '01_unified' / 'CARD_pair' / ds / f'{k}shot'
    rows = []
    for s in SEEDS:
        per_class = results[k, s]
        if ([(r['category'], r['algorithm']) for r in per_class] != [(c, a) for c in groups for a in ARMS]
                or len(scores[k, s]) != sum(map(len, groups.values()))):
            raise ValueError(f'Incomplete conditions {ds} {k} {s}')
        shutil.copyfile(source / f'prompts_seed{s}.txt', out / f'prompts_seed{s}.txt')
        table(out / f'scores_seed{s}.csv', scores[k, s])
        table(out / f'by_category_seed{s}.csv', per_class)
        for arm in ARMS:
            vals = mean([r for r in per_class if r['algorithm'] == arm])
            rows.append(dict(dataset=ds, shot=k, seed=s, algorithm=arm, **vals))
    table(out / 'six_metrics_by_seed.csv', rows)
    save(out / 'completed.json', dict(rows=rows, dataset=ds, shot=k, reference=str(source)))
    receipt(out, ds, k)
    move_result(out, session / ds / f'{k}shot')


def receipt(out, ds, k):
    done = load(out / 'completed.json')
    rows = done['rows']
    if (done['dataset'] != ds or done['shot'] != k or
            [(r['dataset'], r['shot'], r['seed'], r['algorithm']) for r in rows] !=
            [(ds, k, s, arm) for s in SEEDS for arm in ARMS]):
        raise ValueError(f'Invalid receipt {out}')
    for r in rows:
        for m in FIELDS:
            checked(r[m])
    for name in ['six_metrics_by_seed.csv', *(f'{p}_seed{s}.{ext}' for s in SEEDS
                 for p, ext in [('scores','csv'), ('by_category','csv'), ('prompts','txt')])]:
        if not (out/name).stat().st_size:
            raise ValueError(f'Empty {out/name}')
    return rows


def contrasts(arms):
    """按配对差值计算边际贡献及交互项，单位均为百分点。"""
    for name, coeffs in EFFECTS.items():
        delta = {m: sum(c * arms[arm][m] for arm, c in zip(ARMS, coeffs)) for m in FIELDS}
        yield dict(comparison=name, **delta, six_mean=statistics.mean(delta[m] for m in SIX))


def summarize(session):
    rows = [r for ds in DATASETS for k in SHOTS for r in receipt(session/ds/f'{k}shot', ds, k)]
    index = {(r['dataset'], r['shot'], r['seed'], r['algorithm']): r for r in rows}
    scopes = {ds: [ds] for ds in DATASETS}
    scopes.update(AVG_6=PAPER_SEVEN[1:], AVG_7=PAPER_SEVEN, AVG_8=DATASETS)
    summary, deltas, seed_deltas = [], [], []
    for label, subset in scopes.items():
        for k in SHOTS:
            arms = {}
            for s in SEEDS:
                arms[s] = {a: mean([index[d, k, s, a] for d in subset]) for a in ARMS}
                seed_deltas.extend(dict(dataset=label, shot=k, seed=s, **x)
                                   for x in contrasts(arms[s]))
            means = {}
            for a in ARMS:
                vals = aggregate([arms[s][a] for s in SEEDS])
                means[a] = vals
                summary.append(dict(dataset=label, shot=k, algorithm=a, **vals,
                                    six_mean=statistics.mean(vals[m] for m in SIX)))
            deltas.extend(dict(dataset=label, shot=k, **x) for x in contrasts(means))
    for name, data in [('six_metrics_by_seed', rows), ('summary_metrics', summary),
                       ('paired_deltas', deltas), ('paired_deltas_by_seed', seed_deltas)]:
        table(session/f'{name}.csv', data)


def plan_config(share):
    return dict(experiment='AB', dataset_order=list(DATASETS), seeds=list(SEEDS), shots=list(SHOTS),
                share_shots=share, p1_run=str(P1), arms=list(ARMS),
                contrasts={name: list(values) for name, values in EFFECTS.items()},
                rma_on=dict(O=.25, P=.125), cra_on='both routes, all four layers',
                fusion=dict(image=.20, pixel=.20, mode='linear', preset='midhigh4'),
                grid=518, ap='non-interpolated', ref_aug='d4', query_tta='hflip',
                weights={d: {k:str(p) for k,p in weights(d).items()} for d in DATASETS},
                clip=str(WEIGHTS['ExperimentV']['pretrained_backbone']),
                dino=str(WEIGHTS['ExperimentV']['dino_checkpoint']))


def check_inputs():
    cfg = plan_config(False)
    for path in [cfg['clip'], cfg['dino'], *(p for group in cfg['weights'].values() for p in group.values())]:
        if not Path(path).is_file():
            raise FileNotFoundError(path)
    for ds in DATASETS:
        for k in SHOTS:
            inputs(ds, k)
    print('Verified 24 CARD reference jobs, three seeds each. No model loaded.')


def execute(session, share):
    from paper_followup_runner import run_shots
    run_shots(session, share, __file__, receipt, summarize)


def main():
    from paper_followup_runner import cli
    cli(__file__, __doc__, DEST, plan_config, check_inputs, worker, execute)


if __name__ == '__main__':
    main()
