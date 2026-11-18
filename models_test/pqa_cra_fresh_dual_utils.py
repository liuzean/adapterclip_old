"""Recorded inputs and metric checks for O's fresh-CRA dual-output supplement."""
import math
from pathlib import Path

from fusion_ablation_utils import read_csv, read_json, write_csv
from h_inference import WEIGHT_SHA
from pqa_cra_joint_utils import (
    ROOT, DATASETS, SHOTS, checked_testing, checked_training,
    retention, target_inputs, verify_plan,
)
from rma_control_io import write_json
from rma_utils import FIELDS, MetricsBuffer, digest


CONDITIONS = ('K_dual', 'O_full', 'O_fresh_dual')
FRESH_SHA = 'ff33b84d49c337147e585df925a1f09f7b6fe70ce352fbaa99214cf2d37791a5'
SOURCE_RUN = ROOT / 'results/test_pqa_cra_fresh/O_fresh_joint_seed10'
NEW_FILES = ('pqa_cra_fresh_dual_output.py', 'pqa_cra_fresh_dual_utils.py')
ROUND_FILES = (
    'experiment_config.json', 'references.csv', 'sample_manifest.csv',
    'metrics_combined.csv', 'common_metrics.csv', 'common_evaluation.json',
    'image_scores.csv', 'score_checks.csv', 'metric_checks.csv',
    'offline_metrics.csv', 'offline_common_metrics.csv', 'deltas.csv', 'common_deltas.csv',
)
SUMMARY_FILES = (
    'metrics_summary.csv', 'metrics_by_category.csv', 'common_metrics_summary.csv',
    'common_metrics_by_category.csv', 'deltas_by_category.csv', 'common_deltas_by_category.csv',
    'retention_by_shot.csv', 'retention_summary.json', 'common_retention_by_shot.csv',
    'common_retention_summary.json', 'parity_summary.json',
)


class FreshDualBuffer(MetricsBuffer):
    """Cache two unique donor maps/scores and verify their routed identities."""
    def __init__(self, category):
        super().__init__(category, conditions=('K_dual', 'O_full'))

    def append(self, mask, label, maps, scores, index):
        import torch
        if (not torch.equal(maps['O_fresh_dual'][index], maps['K_dual'][index])
            or not torch.equal(scores['O_fresh_dual'][index], scores['O_full'][index])):
            raise ValueError('Dual output differs from its actual H-map/O-score donors.')
        super().append(mask, label, maps, scores, index)

    def finish(self, device):
        pixels, images = super().finish(device)
        pixels.append(dict(next(row for row in pixels if row['Condition'] == 'K_dual'),
                           Condition='O_fresh_dual'))
        images.append(dict(next(row for row in images if row['Condition'] == 'O_full'),
                           Condition='O_fresh_dual'))
        return pixels, images


def own_hashes():
    return {str(ROOT / 'models_test' / name): digest(ROOT / 'models_test' / name) for name in NEW_FILES}


def preflight(source_run):
    """Lock the actual completed O15 run and its exact source-selected weight."""
    source_run = Path(source_run).resolve()
    previous, state = checked_testing(source_run, 'fresh_joint')
    _, _, weight = checked_training(previous['training_run'], 'fresh_joint')
    if weight['epoch'] != 15 or weight['sha256'] != FRESH_SHA or previous['h_checkpoint_sha256'] != WEIGHT_SHA:
        raise ValueError('This supplement requires the completed fresh CRA epoch15 and H epoch14.')
    files = [source_run / name for name in ('campaign_config.json', 'run_status.json')]
    source_jobs = {}
    for dataset in DATASETS:
        for shot in SHOTS:
            key = f'{dataset}/{shot}'
            folder = Path(state['job_results'][key]).resolve()
            inputs, _, _, _, _ = target_inputs(previous['reference_run'], previous['dual_run'], dataset, shot)
            for name in ('references.csv', 'sample_manifest.csv'):
                if read_csv(folder / name) != read_csv(inputs['history'] / name):
                    raise ValueError('Fresh O references or queries differ from the fixed H records.')
            files.extend(folder / name for name in (
                'run_status.json', 'experiment_config.json', 'references.csv', 'sample_manifest.csv',
                'metrics_combined.csv', 'common_metrics.csv', 'image_scores.csv', 'common_evaluation.json'))
            source_jobs[key] = str(folder)
    return dict(previous, experiment='O_fresh_dual_output', source_o_run=str(source_run),
                source_jobs=source_jobs, weight=weight, conditions=CONDITIONS,
                next_code_sha256=own_hashes(),
                input_sha256=dict(previous['input_sha256'], **{str(path): digest(path) for path in files}),
                output_rule=dict(image='fresh O_full actual final score',
                                 localization='H14 12.5% fusion, ALIGN, sigma4',
                                 image_score_recomputed_from_H_map=False))


def verify_files(plan):
    verify_plan(plan)
    if plan.get('next_code_sha256') != own_hashes():
        raise ValueError('The fresh dual-output implementation changed during this campaign.')
    if tuple(plan['jobs']) != tuple(f'{dataset}/{shot}' for dataset in DATASETS for shot in SHOTS):
        raise ValueError('The recorded six-dataset 1/2/4-shot schedule differs.')
    if plan['weight']['epoch'] != 15 or plan['weight']['sha256'] != FRESH_SHA:
        raise ValueError('The selected O15 weight differs from the fixed supplement.')


def metric_index(rows, categories, conditions=CONDITIONS):
    expected = {(category, condition) for category in (*categories, 'Mean') for condition in conditions}
    result = {(row['Category'], row['Condition']): row for row in rows}
    if len(result) != len(rows) or set(result) != expected:
        raise ValueError('Missing or duplicate output category/condition metrics.')
    if any(not math.isfinite(float(row[field])) or not -1e-8 <= float(row[field]) <= 100 + 1e-8
           for row in rows for field in FIELDS):
        raise ValueError('Nonfinite or out-of-range six-metric output.')
    return result


def compare_metrics(current, recorded, categories, protocol):
    """Check both fresh donors and the offline image/pixel combination."""
    fresh = metric_index(current, categories)
    old = metric_index(recorded, categories, ('K_dual', 'K_original_local', 'O_dual', 'O_full'))
    checks, offline, differences = [], [], []
    for category in (*categories, 'Mean'):
        expected = {field: float(old[category, 'O_full' if field in FIELDS[:3] else 'K_dual'][field])
                    for field in FIELDS}
        offline.append(dict(Category=category, Condition='offline_O_image_H_pixel', **expected))
        for condition in CONDITIONS:
            reference = expected if condition == 'O_fresh_dual' else old[category, condition]
            for field in FIELDS:
                change = float(fresh[category, condition][field]) - float(reference[field])
                checks.append(dict(Protocol=protocol, Category=category, Condition=condition,
                                   Metric=field, DeltaPP=change, Passed=abs(change) <= .001))
        for field in FIELDS:
            donor = 'O_full' if field in FIELDS[:3] else 'K_dual'
            if float(fresh[category, 'O_fresh_dual'][field]) != float(fresh[category, donor][field]):
                raise ValueError('The dual output differs from its same-inference donor metrics.')
        for comparator in ('K_dual', 'O_full'):
            change = {field: float(fresh[category, 'O_fresh_dual'][field])
                      - float(fresh[category, comparator][field]) for field in FIELDS}
            differences.append(dict(Category=category, Condition='O_fresh_dual', Comparator=comparator,
                **change, ImageNet=sum(change[field] for field in FIELDS[:3]),
                PixelNet=sum(change[field] for field in FIELDS[3:]), Net=sum(change.values())))
    return checks, offline, differences


def verified_complete(folder, query_count):
    folder = Path(folder)
    state = read_json(folder / 'run_status.json')
    flags = ('complete', 'same_H_map_passed', 'same_O_score_passed', 'historical_scores_passed',
             'offline_six_metric_parity_passed', 'dual_evaluation_passed', 'frozen_integrity_passed',
             'candidate_state_unchanged_passed')
    if not all(state.get(name) is True for name in flags) or state.get('processed_queries') != query_count:
        raise ValueError('Incomplete fresh dual-output round or failed identity checks.')
    fingerprints = state.get('artifact_sha256', {})
    if set(fingerprints) != set(ROUND_FILES):
        raise ValueError('Fresh dual-output round lacks required artifact fingerprints.')
    for name, expected in fingerprints.items():
        if Path(name).name != name or digest(folder / name) != expected:
            raise ValueError('Fresh dual-output artifact changed: ' + name)


def checked_session(session, plan, state):
    """Verify an entirely completed session before reusing its results."""
    session = Path(session).resolve()
    if (state.get('complete') is not True or len(state.get('completed_jobs', [])) != len(plan['jobs'])
        or set(state['completed_jobs']) != set(plan['jobs']) or set(state['job_results']) != set(plan['jobs'])):
        raise ValueError('Fresh dual-output session has incomplete target coverage.')
    for key, folder in state['job_results'].items():
        folder = Path(folder).resolve()
        folder.relative_to(session)
        verified_complete(folder, plan['jobs'][key]['queries'])
    fingerprints = state.get('summary_sha256', {})
    if set(fingerprints) != set(SUMMARY_FILES):
        raise ValueError('Fresh dual-output session lacks complete summary fingerprints.')
    for name, expected in fingerprints.items():
        if digest(session / name) != expected:
            raise ValueError('Fresh dual-output summary changed: ' + name)


def summarize(session, state):
    collections = {name: [] for name in ('metrics_combined.csv', 'common_metrics.csv', 'deltas.csv', 'common_deltas.csv')}
    parity_errors, score_errors = [], []
    for key, folder in state['job_results'].items():
        dataset, shot = key.split('/')
        for name, rows in collections.items():
            rows.extend(dict(Dataset=dataset, Shot=int(shot), **row) for row in read_csv(Path(folder) / name))
        parity_errors.extend(abs(float(row['DeltaPP'])) for row in read_csv(Path(folder) / 'metric_checks.csv'))
        score_errors.extend(abs(float(row['Delta'])) for row in read_csv(Path(folder) / 'score_checks.csv'))
    for prefix, source in (('', 'metrics_combined.csv'), ('common_', 'common_metrics.csv')):
        rows = collections[source]
        for suffix, is_mean in (('metrics_summary.csv', True), ('metrics_by_category.csv', False)):
            selected = [row for row in rows if (row['Category'] == 'Mean') == is_mean]
            write_csv(session / (prefix + suffix), list(selected[0]), selected)
        differences = collections['common_deltas.csv' if prefix else 'deltas.csv']
        write_csv(session / (prefix + 'deltas_by_category.csv'), list(differences[0]), differences)
        retention(differences, session, prefix=prefix)
    write_json(session / 'parity_summary.json', dict(
        conditions=18, queries=sum(read_json(Path(folder) / 'run_status.json')['processed_queries']
                                   for folder in state['job_results'].values()),
        max_metric_delta_pp=max(parity_errors), max_image_score_delta=max(score_errors),
        same_inference_H_map_checked=True, historical_full_pixel_arrays_compared=False,
        localization='H14 complete 12.5%-ALIGN-sigma4 map',
        image_score='fresh O15 complete final score; no H-map-max recomputation'))
