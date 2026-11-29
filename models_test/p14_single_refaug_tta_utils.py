"""Contracts, multi-baseline comparisons, and summarization for Single-Weight P14 RefAug+TTA.

Standard-library only so --status and preflight never import PyTorch.
Compares single-weight P14 (+ RefAug / + Query TTA) against:
  - T (locked Experiment T: Q_refaug_tta, current best two-weight method)
  - original_A (locked original AdaptCLIP baseline)
  - P_full (locked P14 five_scratch without RefAug/TTA — pure ablation baseline)
  - Q (locked two-weight Q without RefAug/TTA)
Also verifies pixel-metric parity with locked T when running (d4, hflip).
"""
from __future__ import annotations

import math
from pathlib import Path

from baseline_error_utils import summarize_image_scores
from fusion_ablation_utils import path_key, read_csv, read_json, write_csv
from pqa_cra_joint_utils import TEST_EVALUATION, session_lock
from pqa_cra_p_dual_utils import (
    H_WEIGHT,
    NUMERICAL_TOLERANCES,
    P_RUN,
    preflight as q_preflight,
    verify_files as q_verify_files,
)
from pqa_training_routes_utils import ROOT, SHOTS, valid_metric
from q_refaug_tta_utils import A_RUN, Q_RUN
from rma_align_ablation_utils import DATASETS
from rma_control_io import write_json
from rma_utils import FIELDS, digest


FORMAT = 'adaptclip-P14-single-refaug-tta-v1'
RESULT_ROOT = ROOT / 'results/p14_single_refaug_tta'
T_RUN = ROOT / 'results/q_refaug_tta/Q_refaug_d4_tta_hflip_seed10_run02'
COMPARATORS = ('T', 'original_A', 'P_full', 'Q')
OWN_FILES = (
    'models_test/p14_single_refaug_tta_model.py',
    'models_test/p14_single_refaug_tta_utils.py',
    'models_test/p14_single_refaug_tta.py',
    'models_test/README_p14_single_refaug_tta.md',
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
    'fpr_fnr_by_product.csv',
    'deltas.csv',
    'common_deltas.csv',
    'pixel_parity_checks.csv',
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
    'single_weight_no_o15_donor',
    'pixel_parity_passed',
    'dual_evaluation_passed',
    'frozen_integrity_passed',
    'candidate_state_unchanged_passed',
)


def own_hashes():
    return {str(ROOT / name): digest(ROOT / name) for name in OWN_FILES if (ROOT / name).is_file()}


def schedule(datasets=DATASETS, shots=SHOTS):
    return tuple(f'{dataset}/{shot}' for dataset in datasets for shot in shots)


def conditions_for(query_tta: str) -> tuple[str, ...]:
    return ('P14_refaug',) if query_tta == 'none' else ('P14_refaug', 'P14_refaug_tta')


def primary_condition_for(query_tta: str) -> str:
    return 'P14_refaug' if query_tta == 'none' else 'P14_refaug_tta'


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
    t_run: Path = T_RUN,
    q_run: Path = Q_RUN,
    a_run: Path = A_RUN,
    *,
    ref_aug: str = 'd4',
    query_tta: str = 'hflip',
    datasets=DATASETS,
    shots=SHOTS,
):
    """Verify locked P14/T/Q/A contracts and lock all baseline artifacts."""
    q_plan = q_preflight(p_run)
    p_run = Path(p_run).resolve()
    t_run = Path(t_run).resolve()
    q_run = Path(q_run).resolve()
    a_run = Path(a_run).resolve()
    p_state = read_json(p_run / 'run_status.json')
    t_state = read_json(t_run / 'run_status.json')
    q_state = read_json(q_run / 'run_status.json')
    a_state = read_json(a_run / 'run_status.json')
    for name, st, path in (('P', p_state, p_run), ('T', t_state, t_run), ('Q', q_state, q_run), ('A', a_state, a_run)):
        if st.get('complete') is not True:
            raise ValueError(f'{name} baseline session is incomplete: {path}')

    datasets = tuple(datasets)
    shots = tuple(int(s) for s in shots)
    jobs = {}
    baseline_hashes = {
        str(p_run / 'run_status.json'): digest(p_run / 'run_status.json'),
        str(t_run / 'run_status.json'): digest(t_run / 'run_status.json'),
        str(q_run / 'run_status.json'): digest(q_run / 'run_status.json'),
        str(a_run / 'run_status.json'): digest(a_run / 'run_status.json'),
    }
    for key in schedule(datasets, shots):
        dataset, shot_str = key.split('/')
        shot = int(shot_str)
        if key not in q_plan['jobs']:
            raise ValueError(f'Unknown dataset/shot: {key}')
        p_folder = Path(p_state['job_results'][key]).resolve()
        t_folder = Path(t_state['job_results'][key]).resolve()
        q_folder = Path(q_state['job_results'][key]).resolve()
        a_folder = _baseline_folder(a_run, dataset, shot)
        p_folder.relative_to(p_run)
        t_folder.relative_to(t_run)
        q_folder.relative_to(q_run)

        for folder, metric_files in (
            (p_folder, ('metrics_combined.csv', 'common_metrics.csv')),
            (t_folder, ('metrics_combined.csv', 'common_metrics.csv')),
            (q_folder, ('metrics_combined.csv', 'common_metrics.csv')),
            (a_folder, ('six_metrics.csv', 'common_metrics.csv')),
        ):
            for name in (*metric_files, 'references.csv', 'sample_manifest.csv'):
                path = folder / name
                if not path.is_file():
                    raise FileNotFoundError(path)
                baseline_hashes[str(path)] = digest(path)

        base_refs = _ref_keys(read_csv(t_folder / 'references.csv'))
        base_man = _manifest_keys(read_csv(t_folder / 'sample_manifest.csv'))
        for label, folder in (('P', p_folder), ('Q', q_folder), ('A', a_folder)):
            if (_ref_keys(read_csv(folder / 'references.csv')) != base_refs
                    or _manifest_keys(read_csv(folder / 'sample_manifest.csv')) != base_man):
                raise ValueError(f'{label} and T reference/query ledgers differ: {key}')

        jobs[key] = dict(
            queries=q_plan['jobs'][key]['queries'],
            p_folder=str(p_folder),
            t_folder=str(t_folder),
            q_folder=str(q_folder),
            a_folder=str(a_folder),
        )

    conds = conditions_for(query_tta)
    output_definition = dict(
        authoritative=True,
        architecture='Single-weight P14 (five_scratch epoch14: VA+TA+PQA+RMA+CRA) on frozen CLIP ViT-L/14@336px',
        o15_donor_used=False,
        ref_aug=ref_aug,
        query_tta=query_tta,
        conditions=list(conds),
        primary_condition=primary_condition_for(query_tta),
        comparators=list(COMPARATORS),
        primary_retention_comparator='T (Q_refaug_tta)',
        training_free=True,
        retraining=False,
        extra_target_images=False,
        evaluation_size=518,
        seed=10,
    )
    plan = dict(
        format=FORMAT,
        experiment=f'P14_single_refaug_{ref_aug}_tta_{query_tta}',
        seed=10,
        datasets=list(datasets),
        shots=list(shots),
        ref_aug=ref_aug,
        query_tta=query_tta,
        conditions=list(conds),
        primary_condition=primary_condition_for(query_tta),
        output_definition=output_definition,
        numerical_tolerances=NUMERICAL_TOLERANCES,
        own_code_sha256=own_hashes(),
        q_plan=q_plan,
        p_run=str(p_run),
        t_run=str(t_run),
        q_run=str(q_run),
        a_run=str(a_run),
        jobs=jobs,
        baseline_sha256=baseline_hashes,
    )
    verify_plan(plan)
    return plan


def verify_plan(plan):
    if plan.get('format') != FORMAT or plan.get('seed') != 10:
        raise ValueError('Invalid p14_single_refaug_tta campaign plan format or seed.')
    if plan.get('own_code_sha256') != own_hashes():
        raise ValueError('p14_single_refaug_tta source files changed during campaign.')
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


def compare_round_metrics(current_rows, t_rows, a_rows, p_rows, q_rows, categories, conditions, protocol):
    """Compare each evaluated single-weight condition against T, original_A, P_full, and Q."""
    if protocol not in ('historical', 'common'):
        raise ValueError(f'Unknown evaluation protocol: {protocol!r}')
    refs = {
        'T': _index_rows(t_rows, categories, condition='Q_refaug_tta'),
        'original_A': _index_rows(a_rows, categories, condition=None if protocol == 'historical' else 'original_A'),
        'P_full': _index_rows(p_rows, categories, condition='route_full'),
        'Q': _index_rows(q_rows, categories, condition='Q'),
    }
    deltas = []
    for cond in conditions:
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


def check_pixel_parity(current_rows, t_rows, p_rows, categories, conditions, ref_aug, query_tta, protocol):
    """Verify pixel metrics match locked T (d4+hflip) or locked P_full (none+none)."""
    atol = NUMERICAL_TOLERANCES['historical_metric_atol_pp']
    checks = []
    if ref_aug == 'd4' and query_tta == 'hflip':
        mapping = (('P14_refaug', 'Q_refaug', t_rows, 'T'), ('P14_refaug_tta', 'Q_refaug_tta', t_rows, 'T'))
    elif ref_aug == 'none' and query_tta == 'none':
        mapping = (('P14_refaug', 'route_full', p_rows, 'P_full'),)
    else:
        return checks

    for cond, ref_cond, ref_rows, source in mapping:
        if cond not in conditions:
            continue
        now = _index_rows(current_rows, categories, condition=cond)
        ref = _index_rows(ref_rows, categories, condition=ref_cond)
        # When ref_aug=none and query_tta=none, BOTH image and pixel metrics must match P_full!
        checked_fields = FIELDS if source == 'P_full' else FIELDS[3:]
        for category in (*categories, 'Mean'):
            for field in checked_fields:
                delta = now[category][field] - ref[category][field]
                checks.append(dict(
                    Protocol=protocol,
                    Category=category,
                    Condition=cond,
                    ReferenceSource=source,
                    ReferenceCondition=ref_cond,
                    Metric=field,
                    DeltaPP=delta,
                    Passed=abs(delta) <= atol,
                ))
    return checks


def compute_round_error_rates(score_rows, conditions, dataset: str, shot: int, seed: int = 10):
    product_rows = []
    for cond in conditions:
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
        raise ValueError(f'Incomplete or failed p14_single_refaug_tta round: {folder}')
    hashes = state.get('artifact_sha256', {})
    if set(hashes) != set(ROUND_FILES):
        raise ValueError(f'Missing artifact fingerprints in {folder}')
    for name, sha in hashes.items():
        if Path(name).name != name or digest(folder / name) != sha:
            raise ValueError(f'Modified round artifact {name} in {folder}')


def _write_retention(delta_rows, conditions, datasets, shots, session: Path, prefix: str):
    results, overall = [], []
    full_six = set(datasets) == set(DATASETS) and set(shots) == set(SHOTS)
    for cond in conditions:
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
        primary_comparator='T',
        across_shot_rule='At least two of three separately judged shots pass (each shot: >=3/6 datasets net>0 and sum>0)',
    ))


def _write_six_dataset_avg(metric_rows, plan, conditions, datasets, shots, session: Path, prefix: str, protocol: str):
    base_means = {(comp, s): [] for comp in COMPARATORS for s in shots}
    for key, job in plan['jobs'].items():
        _, shot_str = key.split('/')
        shot = int(shot_str)
        m_file = 'common_metrics.csv' if protocol == 'common' else 'metrics_combined.csv'
        a_file = 'common_metrics.csv' if protocol == 'common' else 'six_metrics.csv'
        sources = (
            ('T', Path(job['t_folder']) / m_file, 'Q_refaug_tta'),
            ('original_A', Path(job['a_folder']) / a_file, 'original_A' if protocol == 'common' else None),
            ('P_full', Path(job['p_folder']) / m_file, 'route_full'),
            ('Q', Path(job['q_folder']) / m_file, 'Q'),
        )
        for comp, path, cond_name in sources:
            rows = [
                r for r in read_csv(path)
                if r['Category'] == 'Mean' and (cond_name is None or r.get('Condition') == cond_name)
            ]
            base_means[(comp, shot)].append({f: float(rows[0][f]) for f in FIELDS})

    new_means = {(cond, s): [] for cond in conditions for s in shots}
    for row in metric_rows:
        if row['Category'] == 'Mean' and row['Condition'] in conditions:
            new_means[(row['Condition'], int(row['Shot']))].append({f: float(row[f]) for f in FIELDS})

    summary_rows = []
    for shot in shots:
        avgs = {
            comp: {f: sum(x[f] for x in base_means[(comp, shot)]) / len(datasets) for f in FIELDS}
            for comp in COMPARATORS
        }
        a_avg = avgs['original_A']
        for comp in ('original_A', 'P_full', 'Q', 'T'):
            summary_rows.append(dict(
                Shot=int(shot),
                Method=comp,
                RowType='value',
                **avgs[comp],
                SixMetricMean=sum(avgs[comp].values()) / len(FIELDS),
                AllSixBeatA=all(avgs[comp][f] > a_avg[f] for f in FIELDS) if comp != 'original_A' else '',
            ))
        for cond in conditions:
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

    conditions = tuple(plan['conditions'])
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
        _write_retention(deltas, conditions, datasets, shots, session, prefix)
        _write_six_dataset_avg(
            collections[metric_file], plan, conditions, datasets, shots, session, prefix, protocol,
        )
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
        raise ValueError('p14_single_refaug_tta session has incomplete dataset/shot coverage.')
    for key, raw in state['job_results'].items():
        folder = Path(raw).resolve()
        folder.relative_to(session)
        verified_complete(folder, plan['jobs'][key]['queries'])
    hashes = state.get('summary_sha256', {})
    if set(hashes) != set(SUMMARY_FILES):
        raise ValueError('p14_single_refaug_tta session lacks required summary fingerprints.')
    for name, sha in hashes.items():
        if digest(session / name) != sha:
            raise ValueError('Changed p14_single_refaug_tta summary file: ' + name)


__all__ = [
    'A_RUN', 'COMPARATORS', 'DATASETS', 'FIELDS', 'FLAGS', 'FORMAT', 'H_WEIGHT',
    'P_RUN', 'Q_RUN', 'RESULT_ROOT', 'ROOT', 'ROUND_FILES', 'SHOTS', 'SUMMARY_FILES',
    'T_RUN', 'check_pixel_parity', 'checked_session', 'compare_round_metrics',
    'compute_round_error_rates', 'conditions_for', 'own_hashes', 'preflight',
    'primary_condition_for', 'schedule', 'session_lock', 'summarize',
    'verified_complete', 'verify_plan',
]
