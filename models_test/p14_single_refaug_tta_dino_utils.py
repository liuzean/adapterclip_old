"""Contracts, multi-baseline comparisons, and summarization for Experiment X (Option 2A).

Option 2A: Single-weight P14 + RefAug(D4) + HFlip TTA + Frozen DINOv2 ViT-L/14 reg4
WITHOUT loading O15 donor (o15_donor_loaded=False).

Standard-library only so --status and preflight never import PyTorch.
Compares Experiment X's two single-pass conditions:
  - P14_dino:       pure O15-removal ablation at Experiment V's exact locked weights (0.20 / 0.20)
  - P14_dino_img35: higher DINO image weight (0.35 / 0.20) testing image-score compensation without O15
against locked baselines:
  - V (locked Experiment V: T_dino — primary retention comparator)
  - T (locked Experiment T: Q_refaug_tta)
  - U (locked Experiment U: single-weight P14_refaug_tta without DINOv2)
  - original_A (locked original AdaptCLIP baseline)
  - Q (locked two-weight Q)
"""
from __future__ import annotations

import math
from pathlib import Path

from baseline_error_utils import summarize_image_scores
from fusion_ablation_utils import path_key, read_csv, read_json, write_csv
from p14_single_refaug_tta_utils import T_RUN
from pqa_cra_joint_utils import TEST_EVALUATION, session_lock
from pqa_cra_p_dual_utils import (
    H_WEIGHT,
    NUMERICAL_TOLERANCES,
    P_RUN,
    preflight as q_preflight,
    verify_files as q_verify_files,
)
from pqa_training_routes_utils import ROOT, SHOTS, valid_metric
from q_refaug_tta_dino_calib_utils import V_RUN
from q_refaug_tta_dino_utils import DEFAULT_DINO_CKPT, U_RUN
from q_refaug_tta_utils import A_RUN, Q_RUN
from rma_align_ablation_utils import DATASETS
from rma_control_io import write_json
from rma_utils import FIELDS, digest


FORMAT = 'adaptclip-P14-single-dino-X-v1'
RESULT_ROOT = ROOT / 'results/p14_single_refaug_tta_dino'
CONDITIONS = ('P14_dino', 'P14_dino_img35')
PRIMARY_CONDITION = 'P14_dino'
COMPARATORS = ('V', 'T', 'U', 'original_A', 'Q')
PIXEL_FIELDS = FIELDS[3:]
PIXEL_PARITY_TOL_PP = 1e-4
OWN_FILES = (
    'models_test/p14_single_refaug_tta_dino_utils.py',
    'models_test/p14_single_refaug_tta_dino.py',
    'models_test/README_p14_single_refaug_tta_dino.md',
)
ROUND_FILES = (
    'experiment_config.json',
    'references.csv',
    'sample_manifest.csv',
    'metrics_combined.csv',
    'pixel_metrics.csv',
    'image_metrics.csv',
    'common_metrics.csv',
    'common_evaluation.json',
    'image_scores.csv',
    'u_score_checks.csv',
    'v_pixel_parity_checks.csv',
    'fpr_fnr_by_product.csv',
    'deltas.csv',
    'common_deltas.csv',
)
SUMMARY_FILES = (
    'metrics_summary.csv',
    'metrics_by_category.csv',
    'common_metrics_summary.csv',
    'common_metrics_by_category.csv',
    'deltas_by_category.csv',
    'common_deltas_by_category.csv',
    'retention_by_shot.csv',
    'retention_summary.json',
    'common_retention_by_shot.csv',
    'common_retention_summary.json',
    'six_dataset_avg_comparison.csv',
    'common_six_dataset_avg_comparison.csv',
    'fpr_fnr_by_product.csv',
    'evaluation_protocols.json',
)
FLAGS = (
    'complete',
    'u_score_parity_passed',
    'v_pixel_parity_passed',
    'dual_evaluation_passed',
    'frozen_integrity_passed',
    'candidate_state_unchanged_passed',
)


def own_hashes():
    return {str(ROOT / name): digest(ROOT / name) for name in OWN_FILES if (ROOT / name).is_file()}


def schedule(datasets=DATASETS, shots=SHOTS):
    return tuple(f'{dataset}/{shot}' for dataset in datasets for shot in shots)


def _ref_keys(rows):
    return [(r['Category'], path_key(r['Image Path'])) for r in rows]


def _manifest_keys(rows):
    return [(r['Category'], path_key(r['Image Path']), r['Sample Type']) for r in rows]


def _baseline_folder(root: Path, dataset: str, shot: int) -> Path:
    folder = (root / dataset / f'{shot}shot_seed10').resolve()
    folder.relative_to(root.resolve())
    if not folder.is_dir():
        raise FileNotFoundError(f'Missing baseline round folder: {folder}')
    return folder


def preflight(
    p_run: Path = P_RUN,
    v_run: Path = V_RUN,
    t_run: Path = T_RUN,
    u_run: Path = U_RUN,
    q_run: Path = Q_RUN,
    a_run: Path = A_RUN,
    dino_checkpoint: Path = DEFAULT_DINO_CKPT,
    *,
    ref_aug: str = 'd4',
    query_tta: str = 'hflip',
    dino_layers: str = 'midhigh4',
    fusion_mode: str = 'linear',
    knn_k: int = 1,
    w_image: float = 0.20,
    w_image_alt: float = 0.35,
    w_pixel: float = 0.20,
    top_ratio: float = 0.01,
    datasets=DATASETS,
    shots=SHOTS,
):
    """Verify locked V/T/U/Q/A/P contracts and local DINOv2 checkpoint (no O15 loaded)."""
    q_plan = q_preflight(p_run)
    dino_checkpoint = Path(dino_checkpoint).resolve()
    if not dino_checkpoint.is_file():
        raise FileNotFoundError(f'DINOv2 checkpoint not found: {dino_checkpoint}')
    dino_sha = digest(dino_checkpoint)

    if int(knn_k) < 1:
        raise ValueError(f'knn_k must be >= 1, got {knn_k}.')
    for name, val in (('w_image', w_image), ('w_image_alt', w_image_alt), ('w_pixel', w_pixel)):
        if not (0.0 <= float(val) <= 1.0):
            raise ValueError(f'{name} must be in [0, 1], got {val}.')

    v_run = Path(v_run).resolve()
    t_run = Path(t_run).resolve()
    u_run = Path(u_run).resolve()
    q_run = Path(q_run).resolve()
    a_run = Path(a_run).resolve()
    v_state = read_json(v_run / 'run_status.json')
    t_state = read_json(t_run / 'run_status.json')
    u_state = read_json(u_run / 'run_status.json')
    q_state = read_json(q_run / 'run_status.json')
    a_state = read_json(a_run / 'run_status.json')
    for name, st, path in (
        ('V', v_state, v_run), ('T', t_state, t_run), ('U', u_state, u_run),
        ('Q', q_state, q_run), ('A', a_state, a_run),
    ):
        if st.get('complete') is not True:
            raise ValueError(f'{name} baseline session is incomplete: {path}')

    datasets = tuple(datasets)
    shots = tuple(int(s) for s in shots)
    jobs = {}
    baseline_hashes = {
        str(v_run / 'run_status.json'): digest(v_run / 'run_status.json'),
        str(t_run / 'run_status.json'): digest(t_run / 'run_status.json'),
        str(u_run / 'run_status.json'): digest(u_run / 'run_status.json'),
        str(q_run / 'run_status.json'): digest(q_run / 'run_status.json'),
        str(a_run / 'run_status.json'): digest(a_run / 'run_status.json'),
    }
    for key in schedule(datasets, shots):
        dataset, shot_str = key.split('/')
        shot = int(shot_str)
        if key not in q_plan['jobs']:
            raise ValueError(f'Unknown dataset/shot: {key}')
        v_folder = Path(v_state['job_results'][key]).resolve()
        t_folder = Path(t_state['job_results'][key]).resolve()
        u_folder = Path(u_state['job_results'][key]).resolve()
        q_folder = Path(q_state['job_results'][key]).resolve()
        a_folder = _baseline_folder(a_run, dataset, shot)
        v_folder.relative_to(v_run)
        t_folder.relative_to(t_run)
        u_folder.relative_to(u_run)
        q_folder.relative_to(q_run)

        for folder, metric_files in (
            (v_folder, ('metrics_combined.csv', 'common_metrics.csv')),
            (t_folder, ('metrics_combined.csv', 'common_metrics.csv')),
            (u_folder, ('metrics_combined.csv', 'common_metrics.csv', 'image_scores.csv')),
            (q_folder, ('metrics_combined.csv', 'common_metrics.csv')),
            (a_folder, ('six_metrics.csv', 'common_metrics.csv')),
        ):
            for name in (*metric_files, 'references.csv', 'sample_manifest.csv'):
                path = folder / name
                if not path.is_file():
                    raise FileNotFoundError(path)
                baseline_hashes[str(path)] = digest(path)

        base_refs = _ref_keys(read_csv(v_folder / 'references.csv'))
        base_man = _manifest_keys(read_csv(v_folder / 'sample_manifest.csv'))
        for label, folder in (('T', t_folder), ('U', u_folder), ('Q', q_folder), ('A', a_folder)):
            if (_ref_keys(read_csv(folder / 'references.csv')) != base_refs
                    or _manifest_keys(read_csv(folder / 'sample_manifest.csv')) != base_man):
                raise ValueError(f'{label} and V reference/query ledgers differ: {key}')

        jobs[key] = dict(
            queries=q_plan['jobs'][key]['queries'],
            v_folder=str(v_folder),
            t_folder=str(t_folder),
            u_folder=str(u_folder),
            q_folder=str(q_folder),
            a_folder=str(a_folder),
        )

    wi_tag = int(round(w_image * 100))
    wp_tag = int(round(w_pixel * 100))
    exp_name = f'X_P14_single_dino_{dino_layers}_{fusion_mode}_k{int(knn_k)}_wi{wi_tag}_wp{wp_tag}'
    output_definition = dict(
        authoritative=True,
        single_weight_clip='P14 five_scratch epoch 14 ONLY (o15_donor_loaded=False)',
        extra_backbone='Frozen DINOv2 ViT-L/14 reg4 (local Meta checkpoint, DINO-ALIGN, D4 RefAug, HFlip TTA)',
        o15_donor_loaded=False,
        dino_layers=dino_layers,
        fusion_mode=fusion_mode,
        knn_k=int(knn_k),
        w_image=float(w_image),
        w_image_alt=float(w_image_alt),
        w_pixel=float(w_pixel),
        top_ratio=float(top_ratio),
        ref_aug=ref_aug,
        query_tta=query_tta,
        conditions=list(CONDITIONS),
        primary_condition=PRIMARY_CONDITION,
        comparators=list(COMPARATORS),
        primary_retention_comparator='V (T_dino)',
        training_free=True,
        retraining=False,
        extra_target_images=False,
        evaluation_size=518,
        seed=10,
    )
    plan = dict(
        format=FORMAT,
        experiment=exp_name,
        seed=10,
        datasets=list(datasets),
        shots=list(shots),
        ref_aug=ref_aug,
        query_tta=query_tta,
        dino_layers=dino_layers,
        fusion_mode=fusion_mode,
        knn_k=int(knn_k),
        w_image=float(w_image),
        w_image_alt=float(w_image_alt),
        w_pixel=float(w_pixel),
        top_ratio=float(top_ratio),
        dino_checkpoint=str(dino_checkpoint),
        dino_checkpoint_sha256=dino_sha,
        conditions=list(CONDITIONS),
        primary_condition=PRIMARY_CONDITION,
        output_definition=output_definition,
        numerical_tolerances=NUMERICAL_TOLERANCES,
        own_code_sha256=own_hashes(),
        q_plan=q_plan,
        v_run=str(v_run),
        t_run=str(t_run),
        u_run=str(u_run),
        q_run=str(q_run),
        a_run=str(a_run),
        jobs=jobs,
        baseline_sha256=baseline_hashes,
    )
    verify_plan(plan)
    return plan


def verify_plan(plan):
    if plan.get('format') != FORMAT or plan.get('seed') != 10:
        raise ValueError('Invalid Experiment X campaign plan format or seed.')
    if plan.get('own_code_sha256') != own_hashes():
        raise ValueError('Experiment X source files changed during campaign.')
    if digest(plan['dino_checkpoint']) != plan['dino_checkpoint_sha256']:
        raise ValueError('DINOv2 checkpoint changed during campaign.')
    q_verify_files(plan['q_plan'])
    for name, sha in plan['baseline_sha256'].items():
        if digest(name) != sha:
            raise ValueError('Locked baseline artifact changed: ' + name)


def _index_rows(rows, categories, condition=None):
    expected = set((*categories, 'Mean'))
    indexed = {}
    for row in rows:
        if condition is not None and row.get('Condition') != condition:
            continue
        cat = row['Category']
        if cat in indexed:
            raise ValueError(f'Duplicate category {cat!r} for condition {condition!r}.')
        if any(not valid_metric(row[field]) for field in FIELDS):
            raise ValueError(f'Invalid metric value for category {cat!r}.')
        indexed[cat] = {field: float(row[field]) for field in FIELDS}
    if set(indexed) != expected:
        raise ValueError(f'Category coverage mismatch for condition {condition!r}: {set(indexed)} vs {expected}')
    return indexed


def compare_round_metrics(current_rows, v_rows, t_rows, u_rows, a_rows, q_rows, categories, protocol):
    """Compare P14_dino and P14_dino_img35 against V, T, U, original_A, and Q."""
    if protocol not in ('historical', 'common'):
        raise ValueError(f'Unknown evaluation protocol: {protocol!r}')
    refs = {
        'V': _index_rows(v_rows, categories, condition='T_dino'),
        'T': _index_rows(t_rows, categories, condition='Q_refaug_tta'),
        'U': _index_rows(u_rows, categories, condition='P14_refaug_tta'),
        'original_A': _index_rows(a_rows, categories, condition=None if protocol == 'historical' else 'original_A'),
        'Q': _index_rows(q_rows, categories, condition='Q'),
    }
    deltas = []
    for cond in CONDITIONS:
        now = _index_rows(current_rows, categories, condition=cond)
        for category in (*categories, 'Mean'):
            for comparator in COMPARATORS:
                ref = refs[comparator][category]
                diff = {field: now[category][field] - ref[field] for field in FIELDS}
                deltas.append(dict(
                    Category=category,
                    Condition=cond,
                    Comparator=comparator,
                    **diff,
                    ImageNet=sum(diff[field] for field in FIELDS[:3]),
                    PixelNet=sum(diff[field] for field in FIELDS[3:]),
                    Net=sum(diff.values()),
                ))
    return deltas


def check_v_pixel_parity(
    current_rows, v_rows, categories, protocol, *,
    ref_aug: str, query_tta: str, dino_layers: str, fusion_mode: str, knn_k: int, w_pixel: float,
):
    """Verify P14_dino & P14_dino_img35 pixel metrics match locked Experiment V (T_dino)."""
    if not (ref_aug == 'd4' and query_tta == 'hflip' and dino_layers == 'midhigh4'
            and fusion_mode == 'linear' and int(knn_k) == 1 and abs(float(w_pixel) - 0.20) < 1e-9):
        return []
    v_idx = _index_rows(v_rows, categories, condition='T_dino')
    checks = []
    for cond in CONDITIONS:
        cur_idx = _index_rows(current_rows, categories, condition=cond)
        for category in (*categories, 'Mean'):
            for metric in PIXEL_FIELDS:
                delta_pp = cur_idx[category][metric] - v_idx[category][metric]
                checks.append(dict(
                    Protocol=protocol,
                    Category=category,
                    Condition=cond,
                    ReferenceCondition='T_dino',
                    Metric=metric,
                    DeltaPP=delta_pp,
                    Passed=abs(delta_pp) <= PIXEL_PARITY_TOL_PP,
                ))
    return checks


def compute_round_error_rates(score_rows, dataset: str, shot: int, seed: int = 10):
    product_rows = []
    for cond in CONDITIONS:
        cond_input = [
            dict(
                Dataset=dataset,
                Shot=shot,
                Seed=seed,
                Category=row['Category'],
                **{'Image Path': row['Image Path']},
                Label=row['Label'],
                Score=row[cond],
            )
            for row in score_rows
        ]
        _, prod = summarize_image_scores(cond_input, score_field='Score')
        for row in prod:
            product_rows.append(dict(Condition=cond, **row))
    return product_rows


def verified_complete(folder: Path, expected_queries: int):
    folder = Path(folder)
    state = read_json(folder / 'run_status.json')
    if not all(state.get(flag) is True for flag in FLAGS) or state.get('processed_queries') != expected_queries:
        raise ValueError(f'Incomplete or failed Experiment X round: {folder}')
    hashes = state.get('artifact_sha256', {})
    if set(hashes) != set(ROUND_FILES):
        raise ValueError(f'Missing artifact fingerprints in {folder}')
    for name, sha in hashes.items():
        if Path(name).name != name or digest(folder / name) != sha:
            raise ValueError(f'Modified round artifact {name} in {folder}')


def _write_retention(delta_rows, datasets, shots, session: Path, prefix: str):
    results, overall = [], []
    full_six = set(datasets) == set(DATASETS) and set(shots) == set(SHOTS)
    for cond in CONDITIONS:
        for comparator in COMPARATORS:
            passing = 0
            for shot in shots:
                selected = [
                    row for row in delta_rows
                    if row['Category'] == 'Mean'
                    and row['Condition'] == cond
                    and row['Comparator'] == comparator
                    and int(row['Shot']) == int(shot)
                ]
                if len(selected) != len(datasets):
                    raise ValueError(f'Incomplete dataset coverage for {cond} vs {comparator} shot {shot}.')
                values = [float(row['Net']) for row in selected]
                good = sum(v > 0 for v in values)
                net = sum(values)
                avg_pp = net / (len(datasets) * len(FIELDS))
                min_ds_avg = min(v / len(FIELDS) for v in values)
                passed = (good >= 3 and net > 0) if full_six else (good >= math.ceil(len(datasets) / 2) and net > 0)
                passing += int(passed)
                results.append(dict(
                    Condition=cond,
                    Comparator=comparator,
                    Shot=int(shot),
                    DatasetsCount=len(datasets),
                    PositiveDatasets=good,
                    NetPP=net,
                    SixMetricAvgDeltaPP=avg_pp,
                    MinDatasetAvgDeltaPP=min_ds_avg,
                    Pass=passed,
                ))
            overall.append(dict(
                Condition=cond,
                Comparator=comparator,
                PassingShots=passing,
                TotalShots=len(shots),
                Retain=passing >= (2 if len(shots) >= 2 else 1),
            ))
    write_csv(session / (prefix + 'retention_by_shot.csv'), list(results[0]), results)
    write_json(session / (prefix + 'retention_summary.json'), dict(
        results=overall,
        per_shot_results=results,
        full_six_datasets=full_six,
        primary_condition=PRIMARY_CONDITION,
        primary_comparator='V',
        across_shot_rule='At least two of three separately judged shots pass (each shot: >=3/6 datasets net>0 and sum>0)',
    ))


def _write_six_dataset_avg(metric_rows, plan, datasets, shots, session: Path, prefix: str, protocol: str):
    base_means = {(comp, s): [] for comp in COMPARATORS for s in shots}
    for key, job in plan['jobs'].items():
        _, shot_str = key.split('/')
        shot = int(shot_str)
        m_file = 'common_metrics.csv' if protocol == 'common' else 'metrics_combined.csv'
        a_file = 'common_metrics.csv' if protocol == 'common' else 'six_metrics.csv'
        sources = (
            ('V', Path(job['v_folder']) / m_file, 'T_dino'),
            ('T', Path(job['t_folder']) / m_file, 'Q_refaug_tta'),
            ('U', Path(job['u_folder']) / m_file, 'P14_refaug_tta'),
            ('original_A', Path(job['a_folder']) / a_file, 'original_A' if protocol == 'common' else None),
            ('Q', Path(job['q_folder']) / m_file, 'Q'),
        )
        for comp, path, cond_name in sources:
            rows = [
                r for r in read_csv(path)
                if r['Category'] == 'Mean' and (cond_name is None or r.get('Condition') == cond_name)
            ]
            base_means[(comp, shot)].append({f: float(rows[0][f]) for f in FIELDS})

    new_means = {(cond, s): [] for cond in CONDITIONS for s in shots}
    for row in metric_rows:
        if row['Category'] == 'Mean' and row['Condition'] in CONDITIONS:
            new_means[(row['Condition'], int(row['Shot']))].append({f: float(row[f]) for f in FIELDS})

    summary_rows = []
    for shot in shots:
        avgs = {
            comp: {f: sum(x[f] for x in base_means[(comp, shot)]) / len(datasets) for f in FIELDS}
            for comp in COMPARATORS
        }
        a_avg = avgs['original_A']
        for comp in ('original_A', 'Q', 'U', 'T', 'V'):
            summary_rows.append(dict(
                Shot=int(shot),
                Method=comp,
                RowType='value',
                **avgs[comp],
                SixMetricMean=sum(avgs[comp].values()) / len(FIELDS),
                AllSixBeatA=all(avgs[comp][f] > a_avg[f] for f in FIELDS) if comp != 'original_A' else '',
            ))
        for cond in CONDITIONS:
            c_avg = {f: sum(x[f] for x in new_means[(cond, shot)]) / len(datasets) for f in FIELDS}
            summary_rows.append(dict(
                Shot=int(shot),
                Method=cond,
                RowType='value',
                **c_avg,
                SixMetricMean=sum(c_avg.values()) / len(FIELDS),
                AllSixBeatA=all(c_avg[f] > a_avg[f] for f in FIELDS),
            ))
            for comp in COMPARATORS:
                diff = {f: c_avg[f] - avgs[comp][f] for f in FIELDS}
                summary_rows.append(dict(
                    Shot=int(shot),
                    Method=f'{cond}_minus_{comp}',
                    RowType='delta_pp',
                    **diff,
                    SixMetricMean=sum(diff.values()) / len(FIELDS),
                    AllSixBeatA=all(diff[f] > 0 for f in FIELDS),
                ))
    write_csv(session / (prefix + 'six_dataset_avg_comparison.csv'), list(summary_rows[0]), summary_rows)


def summarize(session: Path, plan: dict, state: dict):
    session = Path(session)
    collections = {
        name: [] for name in (
            'metrics_combined.csv', 'common_metrics.csv',
            'deltas.csv', 'common_deltas.csv', 'fpr_fnr_by_product.csv',
        )
    }
    for key, raw in state['job_results'].items():
        dataset, shot = key.split('/')
        folder = Path(raw)
        for name, rows in collections.items():
            for row in read_csv(folder / name):
                if name == 'fpr_fnr_by_product.csv':
                    rows.append(row)
                else:
                    rows.append(dict(Dataset=dataset, Shot=int(shot), **row))

    datasets = tuple(plan['datasets'])
    shots = tuple(int(s) for s in plan['shots'])
    for prefix, metric_file, delta_file, protocol in (
        ('', 'metrics_combined.csv', 'deltas.csv', 'historical'),
        ('common_', 'common_metrics.csv', 'common_deltas.csv', 'common'),
    ):
        for suffix, is_mean in (('metrics_summary.csv', True), ('metrics_by_category.csv', False)):
            rows = [r for r in collections[metric_file] if (r['Category'] == 'Mean') == is_mean]
            write_csv(session / (prefix + suffix), list(rows[0]), rows)
        deltas = collections[delta_file]
        write_csv(session / (prefix + 'deltas_by_category.csv'), list(deltas[0]), deltas)
        _write_retention(deltas, datasets, shots, session, prefix)
        _write_six_dataset_avg(collections[metric_file], plan, datasets, shots, session, prefix, protocol)

    write_csv(
        session / 'fpr_fnr_by_product.csv',
        list(collections['fpr_fnr_by_product.csv'][0]),
        collections['fpr_fnr_by_product.csv'],
    )
    write_json(session / 'evaluation_protocols.json', dict(
        TEST_EVALUATION,
        output_definition=plan['output_definition'],
    ))


def checked_session(session: Path, plan: dict, state: dict):
    session = Path(session).resolve()
    if (state.get('complete') is not True
            or set(state.get('completed_jobs', ())) != set(plan['jobs'])
            or len(state.get('completed_jobs', ())) != len(plan['jobs'])
            or set(state.get('job_results', {})) != set(plan['jobs'])):
        raise ValueError('Experiment X session has incomplete dataset/shot coverage.')
    for key, raw in state['job_results'].items():
        folder = Path(raw).resolve()
        folder.relative_to(session)
        verified_complete(folder, plan['jobs'][key]['queries'])
    hashes = state.get('summary_sha256', {})
    if set(hashes) != set(SUMMARY_FILES):
        raise ValueError('Experiment X session lacks required summary fingerprints.')
    for name, sha in hashes.items():
        if digest(session / name) != sha:
            raise ValueError('Changed Experiment X summary file: ' + name)


__all__ = [
    'A_RUN', 'COMPARATORS', 'CONDITIONS', 'DATASETS', 'DEFAULT_DINO_CKPT', 'FIELDS',
    'FLAGS', 'FORMAT', 'H_WEIGHT', 'PIXEL_FIELDS', 'PIXEL_PARITY_TOL_PP',
    'PRIMARY_CONDITION', 'P_RUN', 'Q_RUN', 'RESULT_ROOT', 'ROOT', 'ROUND_FILES',
    'SHOTS', 'SUMMARY_FILES', 'T_RUN', 'U_RUN', 'V_RUN',
    'check_v_pixel_parity', 'checked_session', 'compare_round_metrics',
    'compute_round_error_rates', 'own_hashes', 'preflight', 'schedule',
    'session_lock', 'summarize', 'verified_complete', 'verify_plan',
]
