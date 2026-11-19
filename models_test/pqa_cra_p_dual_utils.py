"""Independent Q contracts: native O15 image scores and final P14 maps.

Historical implementations remain byte-for-byte fixed. The scheduler and all
contract checks import only the standard library; model imports stay in workers.
"""
from pathlib import Path

from fusion_ablation_utils import read_csv, read_json, write_csv
from h_inference import WEIGHT_SHA
from pqa_cra_fresh_dual_utils import (
    FRESH_SHA, checked_session as checked_o_dual, own_hashes as o_dual_hashes,
)
from pqa_cra_joint_utils import (
    checked_testing as checked_o_testing, checked_training as checked_o_training,
    code_hashes as o_code_hashes, TEST_EVALUATION, session_lock,
)
from pqa_training_routes_utils import (
    ROOT, H_WEIGHT, SHOTS, CONDITIONS as PREVIOUS_CONDITIONS,
    NUMERICAL_TOLERANCES, checked_testing as checked_p_testing,
    checked_training as checked_p_training, code_hashes as p_code_hashes,
    metric_close, prediction_close, target_inputs, valid_metric,
)
from rma_align_ablation_utils import DATASETS
from rma_control_io import write_json
from rma_utils import FIELDS, digest


FORMAT = 'adaptclip-O15-image-P14-localization-Q-v1'
P_RUN = ROOT / 'results/test_five_adapters_scratch/P_five_scratch_seed10'
RESULT_ROOT = ROOT / 'results/pqa_cra_p_dual_output'
P_SHA = '07c77a1125cab5dd6a79addc036b197fe3e867df116fb14f4c0b175a11099fbf'
CONDITIONS = (*PREVIOUS_CONDITIONS, 'Q')
ALIASES = {'O_fresh_dual': ('K_dual', 'O_full'),
           'route_dual': ('K_dual', 'route_full'), 'Q': ('route_full', 'O_full')}
OUTPUT_DEFINITION = dict(
    authoritative=True, image='O fresh epoch15 native complete O_full score: .75*SE25+.25*G0',
    localization='P five_scratch epoch14 complete final map: 12.5% local fusion, ALIGN, Gaussian sigma4',
    image_score_recomputed_from_localization=False, evaluation_size=518,
    condition_names=dict(route_full='P_full', route_dual='P_dual', Q='Q'),
    comparisons=['P_full', 'O_full', 'O_fresh_dual', 'K_dual', 'P_dual'],
    historical_additional_comparison='original_A',
    direct_localization_comparator='O_fresh_dual: identical O15 image scores, H14 versus P14 localization',
    historical_full_pixel_arrays_compared=False,
    legacy_config_fields='Inherited H/E output descriptions are superseded by this output_definition',
    interpretation='Post-observation output-combination candidate; not an independent CRA causal control',
)
NEW_FILES = ('models_test/pqa_cra_p_dual_output.py', 'models_test/pqa_cra_p_dual_utils.py',
             'models_test/README_pqa_cra_p_dual.md', 'tests/test_pqa_cra_p_dual_output.py')
ROUND_FILES = ('experiment_config.json', 'references.csv', 'sample_manifest.csv',
    'metrics_combined.csv', 'pixel_metrics.csv', 'image_metrics.csv',
    'common_metrics.csv', 'common_evaluation.json', 'image_scores.csv',
    'score_checks.csv', 'p_score_checks.csv', 'routing_checks.csv', 'metric_checks.csv',
    'offline_metrics.csv', 'offline_common_metrics.csv', 'deltas.csv', 'common_deltas.csv')
SUMMARY_FILES = ('metrics_summary.csv', 'metrics_by_category.csv', 'common_metrics_summary.csv',
    'common_metrics_by_category.csv', 'deltas_by_category.csv', 'common_deltas_by_category.csv',
    'retention_by_shot.csv', 'retention_summary.json', 'common_retention_by_shot.csv',
    'common_retention_summary.json', 'parity_summary.json', 'evaluation_protocols.json')
FLAGS = ('complete', 'history_scores_passed', 'p_scores_passed', 'same_P_map_passed',
    'same_O_score_passed', 'offline_six_metric_parity_passed', 'history_metrics_passed',
    'dual_evaluation_passed', 'frozen_integrity_passed', 'candidate_state_unchanged_passed')


def own_hashes():
    return {str(ROOT / name): digest(ROOT / name) for name in NEW_FILES}


def schedule():
    return tuple(f'{dataset}/{shot}' for dataset in DATASETS for shot in SHOTS)


def _fixed_weights(p_weight, o_weight):
    if (p_weight.get('epoch') != 14 or p_weight.get('sha256') != P_SHA
            or p_weight.get('route') != 'five_scratch'
            or o_weight.get('epoch') != 15 or o_weight.get('sha256') != FRESH_SHA
            or o_weight.get('arm') != 'fresh_joint'):
        raise ValueError('Q requires the exact source-selected P14 and fresh O15 checkpoints.')


def _add_hashes(target, values):
    for name, sha in values.items():
        if name in target and target[name] != sha:
            raise ValueError('Historical contracts disagree on an input fingerprint: ' + name)
        target[name] = sha


def _result_files(directory, state):
    """Include every saved JSON/CSV, including legacy unregistered metric tables."""
    folders = [directory, *(Path(value).resolve() for value in state['job_results'].values())]
    for folder in folders:
        folder.relative_to(directory)
        for path in sorted(folder.iterdir()):
            if path.is_file() and path.suffix in ('.json', '.csv'):
                yield path


def preflight(p_run):
    """Verify completed source sessions and lock their exact data/code/output bytes."""
    p_run = Path(p_run).resolve()
    p_plan, p_state = checked_p_testing(p_run, 'five_scratch')
    _, _, p_weight = checked_p_training(p_plan['training_run'], 'five_scratch')
    o_run, dual_run = Path(p_plan['o_run']).resolve(), Path(p_plan['o_dual_run']).resolve()
    o_plan, o_state = checked_o_testing(o_run, 'fresh_joint')
    _, _, o_weight = checked_o_training(o_plan['training_run'], 'fresh_joint')
    dual_plan, dual_state = read_json(dual_run / 'campaign_config.json'), read_json(dual_run / 'run_status.json')
    checked_o_dual(dual_run, dual_plan, dual_state)
    _fixed_weights(p_weight, o_weight)
    if (p_plan['weight'] != p_weight or p_plan['donor_weight'] != o_weight
            or o_plan['weight'] != o_weight or dual_plan['weight'] != o_weight
            or p_plan.get('h_checkpoint_sha256') != WEIGHT_SHA):
        raise ValueError('P/O source contracts disagree on their actual frozen weights.')
    jobs, locked = {}, {}
    for source in (p_plan, o_plan, dual_plan):
        _add_hashes(locked, source['input_sha256'])
    for directory, state in ((p_run, p_state), (o_run, o_state), (dual_run, dual_state)):
        _add_hashes(locked, {str(path): digest(path) for path in _result_files(directory, state)})
    for key in schedule():
        dataset, shot = key.split('/')
        inputs, _, _, _, _ = target_inputs(p_plan['reference_run'], p_plan['dual_run'], dataset, int(shot))
        folders = dict(p=Path(p_state['job_results'][key]).resolve(),
                       o=Path(o_state['job_results'][key]).resolve(),
                       dual=Path(dual_state['job_results'][key]).resolve())
        for name in ('references.csv', 'sample_manifest.csv'):
            expected = read_csv(inputs['history'] / name)
            if any(read_csv(folder / name) != expected for folder in folders.values()):
                raise ValueError('P/O/H reference or query ledgers differ: ' + key)
        for folder in folders.values():
            if len(read_csv(folder / 'image_scores.csv')) != len(inputs['manifest']):
                raise ValueError('Historical score coverage differs: ' + key)
        jobs[key] = dict(queries=len(inputs['manifest']),
                         **{name + '_folder': str(folder) for name, folder in folders.items()})
    plan = dict(format=FORMAT, experiment='Q_O15_image_P14_pixel', seed=10, shots=SHOTS,
        conditions=CONDITIONS, output_definition=OUTPUT_DEFINITION,
        numerical_tolerances=NUMERICAL_TOLERANCES, q_code_sha256=own_hashes(),
        source_p_run=str(p_run), source_o_run=str(o_run), source_o_dual_run=str(dual_run),
        source_plans=dict(p=p_plan, o=o_plan, dual=dual_plan),
        p_weight=p_weight, donor_weight=o_weight, h_checkpoint_sha256=WEIGHT_SHA,
        reference_run=p_plan['reference_run'], dual_run=p_plan['dual_run'],
        jobs=jobs, input_sha256=locked)
    verify_files(plan)
    return plan


def verify_files(plan):
    """Preserve old strict code dictionaries; keep new Q fingerprints separate."""
    if (plan.get('format') != FORMAT or plan.get('seed') != 10
            or tuple(plan.get('shots', ())) != SHOTS
            or tuple(plan.get('conditions', ())) != CONDITIONS
            or plan.get('output_definition') != OUTPUT_DEFINITION
            or plan.get('numerical_tolerances') != NUMERICAL_TOLERANCES
            or tuple(plan.get('jobs', {})) != schedule()
            or plan.get('h_checkpoint_sha256') != WEIGHT_SHA):
        raise ValueError('Q changed its fixed output, schedule, tolerances or H14 contract.')
    _fixed_weights(plan['p_weight'], plan['donor_weight'])
    if plan.get('q_code_sha256') != own_hashes():
        raise ValueError('Q implementation changed during this campaign.')
    p_plan, o_plan, dual_plan = (plan['source_plans'][name] for name in ('p', 'o', 'dual'))
    for name, path_key in (('p', 'source_p_run'), ('o', 'source_o_run'), ('dual', 'source_o_dual_run')):
        directory = Path(plan[path_key]).resolve()
        if read_json(directory / 'campaign_config.json') != plan['source_plans'][name]:
            raise ValueError('Q embedded source plan differs from its locked original: ' + name)
        source_state = read_json(directory / 'run_status.json')
        if source_state.get('complete') is not True or set(source_state.get('job_results', {})) != set(plan['jobs']):
            raise ValueError('Q source session is incomplete: ' + name)
        for key, job in plan['jobs'].items():
            folder = Path(job[name + '_folder']).resolve()
            folder.relative_to(directory)
            if folder != Path(source_state['job_results'][key]).resolve():
                raise ValueError('Q source job directory differs from its locked session: ' + key)
            if job['queries'] != p_plan['jobs'][key]['queries']:
                raise ValueError('Q source query count differs from P: ' + key)
    if (p_plan['code_sha256'] != p_code_hashes()
            or o_plan['code_sha256'] != o_code_hashes()
            or dual_plan['code_sha256'] != o_code_hashes()
            or dual_plan.get('next_code_sha256') != o_dual_hashes()):
        raise ValueError('Historical P/O implementation changed; do not edit its locked files.')
    if (p_plan['weight'] != plan['p_weight'] or o_plan['weight'] != plan['donor_weight']
            or dual_plan['weight'] != plan['donor_weight']):
        raise ValueError('Q weight metadata differs from its frozen source plans.')
    for name, sha in plan['input_sha256'].items():
        if digest(name) != sha:
            raise ValueError('Locked Q source/input artifact changed: ' + name)


def metric_index(rows, categories, conditions):
    expected = {(category, condition) for category in (*categories, 'Mean') for condition in conditions}
    result = {(row['Category'], row['Condition']): row for row in rows}
    if len(result) != len(rows) or set(result) != expected:
        raise ValueError('Missing or duplicate category/condition six-metric coverage.')
    if any(not valid_metric(row[field]) for row in rows for field in FIELDS):
        raise ValueError('Nonfinite or out-of-range six-metric output.')
    return result


def compare_metrics(current, historical_p, historical_o, historical_dual, categories, protocol,
                    original_A=None):
    """Check all legacy outputs and Q against separately recorded donor metrics."""
    now = metric_index(current, categories, CONDITIONS)
    old_p = metric_index(historical_p, categories, PREVIOUS_CONDITIONS)
    old_o = metric_index(historical_o, categories, ('K_dual', 'K_original_local', 'O_dual', 'O_full'))
    old_dual = metric_index(historical_dual, categories, ('K_dual', 'O_full', 'O_fresh_dual'))
    if protocol not in ('historical', 'common'):
        raise ValueError('Unknown Q evaluation protocol.')
    baseline = {}
    if protocol == 'historical':
        baseline = {row['Category']: row for row in (original_A or ()) if row['Condition'] == 'baseline'}
        if set(baseline) != set((*categories, 'Mean')):
            raise ValueError('Historical Q comparisons require original_A categories and Mean.')
        if any(not valid_metric(row[field]) for row in baseline.values() for field in FIELDS):
            raise ValueError('Invalid historical original_A six metrics.')
    checks, offline, deltas = [], [], []
    for category in (*categories, 'Mean'):
        expected = {field: float((old_o[category, 'O_full'] if field in FIELDS[:3]
                                  else old_p[category, 'route_full'])[field]) for field in FIELDS}
        offline.append(dict(Category=category, Condition='offline_Q', **expected))
        comparisons = [(condition, old_p[category, condition], 'P_completed') for condition in PREVIOUS_CONDITIONS]
        comparisons.extend((condition, old_dual[category, condition], 'O_dual_completed')
                           for condition in ('K_dual', 'O_fresh_dual'))
        comparisons.extend((('O_full', old_o[category, 'O_full'], 'O15_completed'),
                            ('Q', expected, 'offline_O15_image_P14_pixel')))
        for condition, reference, source in comparisons:
            for field in FIELDS:
                change = float(now[category, condition][field]) - float(reference[field])
                checks.append(dict(Protocol=protocol, Category=category, Condition=condition,
                    Source=source, Metric=field, DeltaPP=change,
                    Passed=abs(change) <= NUMERICAL_TOLERANCES['historical_metric_atol_pp']))
        for name, (pixel_source, image_source) in ALIASES.items():
            for field in FIELDS:
                donor = image_source if field in FIELDS[:3] else pixel_source
                if not metric_close(now[category, name][field], now[category, donor][field]):
                    raise ValueError('Same-inference routed metric differs from its donor: ' + name)
        references = [(public_name, condition, now[category, condition]) for public_name, condition in (
            ('P_full', 'route_full'), ('O_full', 'O_full'), ('O_fresh_dual', 'O_fresh_dual'),
            ('K_dual', 'K_dual'), ('P_dual', 'route_dual'))]
        if protocol == 'historical':
            references.append(('original_A', 'baseline', baseline[category]))
        for public_name, condition, reference in references:
            change = {field: float(now[category, 'Q'][field]) - float(reference[field]) for field in FIELDS}
            deltas.append(dict(Category=category, Condition='Q', Comparator=public_name,
                ComparatorCondition=condition, **change, ImageNet=sum(change[field] for field in FIELDS[:3]),
                PixelNet=sum(change[field] for field in FIELDS[3:]), Net=sum(change.values())))
    return checks, offline, deltas


def verified_complete(folder, count):
    folder = Path(folder)
    state = read_json(folder / 'run_status.json')
    if not all(state.get(name) is True for name in FLAGS) or state.get('processed_queries') != count:
        raise ValueError('Incomplete Q round or failed donor/parity checks.')
    hashes = state.get('artifact_sha256', {})
    if set(hashes) != set(ROUND_FILES):
        raise ValueError('Q round lacks the required artifact fingerprints.')
    for name, sha in hashes.items():
        if Path(name).name != name or digest(folder / name) != sha:
            raise ValueError('Changed Q round artifact: ' + name)


def checked_session(session, plan, state):
    session = Path(session).resolve()
    if (state.get('complete') is not True or set(state.get('completed_jobs', ())) != set(plan['jobs'])
            or len(state.get('completed_jobs', ())) != len(plan['jobs'])
            or set(state.get('job_results', {})) != set(plan['jobs'])):
        raise ValueError('Q session has incomplete dataset/shot coverage.')
    for key, raw in state['job_results'].items():
        folder = Path(raw).resolve()
        folder.relative_to(session)
        verified_complete(folder, plan['jobs'][key]['queries'])
    hashes = state.get('summary_sha256', {})
    if set(hashes) != set(SUMMARY_FILES):
        raise ValueError('Q session lacks the required summary fingerprints.')
    for name, sha in hashes.items():
        if digest(session / name) != sha:
            raise ValueError('Changed Q summary: ' + name)


def _retention(rows, session, prefix):
    results, overall = [], []
    comparators = list(OUTPUT_DEFINITION['comparisons'])
    if not prefix:
        comparators.append('original_A')
    for comparator in comparators:
        passing = 0
        for shot in SHOTS:
            selected = [row for row in rows if row['Category'] == 'Mean' and row['Comparator'] == comparator
                        and int(row['Shot']) == shot]
            if len(selected) != len(DATASETS) or {row['Dataset'] for row in selected} != set(DATASETS):
                raise ValueError('Cannot judge Q with incomplete six-dataset coverage.')
            values = [float(row['Net']) for row in selected]
            good, net = sum(value > 0 for value in values), sum(values)
            passed = good >= 3 and net > 0
            passing += int(passed)
            results.append(dict(Condition='Q', Comparator=comparator, Shot=shot,
                                PositiveDatasets=good, NetPP=net, Pass=passed))
        overall.append(dict(Condition='Q', Comparator=comparator, PassingShots=passing, Retain=passing >= 2))
    write_csv(session / (prefix + 'retention_by_shot.csv'), list(results[0]), results)
    write_json(session / (prefix + 'retention_summary.json'), dict(results=overall,
        per_shot_results=results, across_shot_rule='At least two of three separately judged shots pass',
        note='Each shot is judged separately; equal-weight signed six-metric percentage-point sums. '
             'Retain only when at least two shots pass. Keep every decline. '
             'No pooling metric values across shots and no per-dataset output selection.'))


def summarize(session, state):
    collections = {name: [] for name in ('metrics_combined.csv', 'common_metrics.csv', 'deltas.csv', 'common_deltas.csv')}
    errors, score_errors, p_errors, queries = [], [], [], 0
    for key, raw in state['job_results'].items():
        dataset, shot = key.split('/')
        folder = Path(raw)
        for name, rows in collections.items():
            rows.extend(dict(Dataset=dataset, Shot=int(shot), **row) for row in read_csv(folder / name))
        errors.extend(abs(float(row['DeltaPP'])) for row in read_csv(folder / 'metric_checks.csv'))
        score_errors.extend(abs(float(row['Delta'])) for row in read_csv(folder / 'score_checks.csv'))
        p_errors.extend(abs(float(row['Delta'])) for row in read_csv(folder / 'p_score_checks.csv'))
        queries += read_json(folder / 'run_status.json')['processed_queries']
    for prefix, name in (('', 'metrics_combined.csv'), ('common_', 'common_metrics.csv')):
        for suffix, mean in (('metrics_summary.csv', True), ('metrics_by_category.csv', False)):
            rows = [row for row in collections[name] if (row['Category'] == 'Mean') == mean]
            write_csv(session / (prefix + suffix), list(rows[0]), rows)
        deltas = collections['common_deltas.csv' if prefix else 'deltas.csv']
        write_csv(session / (prefix + 'deltas_by_category.csv'), list(deltas[0]), deltas)
        _retention(deltas, session, prefix)
    write_json(session / 'evaluation_protocols.json', dict(TEST_EVALUATION, output_definition=OUTPUT_DEFINITION))
    write_json(session / 'parity_summary.json', dict(jobs=len(state['job_results']), queries=queries,
        max_metric_delta_pp=max(errors), max_O_image_score_delta=max(score_errors),
        max_P_image_score_delta=max(p_errors), same_inference_P_map_checked=True,
        same_inference_O_score_checked=True, historical_full_pixel_arrays_compared=False,
        output_definition=OUTPUT_DEFINITION))
