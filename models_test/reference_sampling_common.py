"""Fixed seed10 A/K/Q inference with independently recorded normal references."""

from pathlib import Path
import math

from baseline_error_utils import summarize_image_scores
from fusion_ablation_utils import path_key, read_csv, read_json
from rma_control_io import write_json
from rma_utils import FIELDS, digest
from seed_retraining_common import (
    DATASETS, SHOTS, ROOT, TEST_DEPENDENCIES, bind_algorithm,
    make_plan as make_reference_plan,
)
from seed_retraining_test import (
    adapted_test, make_inputs as recorded_inputs, original_test, save_rows,
)

MODEL_SEED = 10
REFERENCE_SEEDS = (20, 30)
METHODS = ('original_A', 'K_dual', 'Q')
Q_RUN = ROOT / 'results/pqa_cra_p_dual_output/Q_seed10'
A_RUN = ROOT / 'results/baseline_error_rates/A_seed10'
FORMAT = 'adaptclip-fixed-model10-reference-sampling-v1'
ROUND_FILES = (
    'experiment_config.json', 'references.csv', 'sample_manifest.csv',
    'image_scores.csv', 'image_decisions.csv', 'fpr_fnr_by_product.csv',
    'metrics_combined.csv', 'common_metrics.csv', 'common_evaluation.json',
)
NEW_FILES = (
    'reference_sampling_common.py', 'reference_sampling_workflow.py',
    'reference_sampling_a.py', 'reference_sampling_k.py', 'reference_sampling_q.py',
    'run_reference_sampling.py',
)


def code_hashes():
    """Lock the new worker and the reused A/K/Q inference implementation."""
    from pqa_cra_p_dual_utils import own_hashes
    from pqa_cra_joint_utils import code_hashes as o_hashes
    from pqa_training_routes_utils import code_hashes as p_hashes

    files = (*NEW_FILES, 'run_seed_retraining.py', 'seed_retraining_test.py', 'seed_retraining_train.py',
             'seed_retraining_common.py', 'baseline_error_rates.py',
             'baseline_error_utils.py', 'pqa_common_metrics.py')
    return {**own_hashes(), **o_hashes(), **p_hashes(),
            **{str(ROOT / 'models_test' / name): digest(ROOT / 'models_test' / name)
               for name in files}}


def make_inputs(job, reference_seed, shot):
    """Select recorded TRAIN normals while keeping all model RNG settings at 10."""
    if reference_seed not in REFERENCE_SEEDS or shot not in SHOTS:
        raise ValueError('Requires reference_seed 20/30 and 1/2/4-shot.')
    inputs = recorded_inputs(job, reference_seed, shot)
    inputs['config']['seed'] = MODEL_SEED
    return inputs


def build_plan(methods=METHODS, reference_seeds=REFERENCE_SEEDS):
    """Verify seed10 donors, then lock paired normal TRAIN lists for every method."""
    from pqa_cra_p_dual_utils import P_RUN, preflight

    q = preflight(P_RUN)
    a = read_json(A_RUN / 'campaign_config.json')
    a_state = read_json(A_RUN / 'run_status.json')
    if a['seed'] != MODEL_SEED or a_state.get('complete') is not True:
        raise ValueError('Original seed10 A evaluation must be complete.')
    reference = make_reference_plan()
    locked = dict(q['input_sha256'])
    a_paths = {job['options']['checkpoint_path'] for job in a['jobs'].values()}
    if len(a_paths) != 1:
        raise ValueError('A history uses multiple checkpoints.')
    a_path = a_paths.pop()
    weights = dict(A=dict(path=a_path, sha256=a['input_sha256'][a_path], epoch=15))
    p = q['source_plans']['p']
    weights.update(
        D=dict(path=p['h_checkpoint'], sha256=p['h_checkpoint_sha256'], epoch=14),
        K=dict(path=p['cra_checkpoint'], sha256=p['cra_checkpoint_sha256'], epoch=9),
        O=q['donor_weight'], P=q['p_weight'])
    for weight in weights.values():
        locked[weight['path']] = weight['sha256']
    # The H loader also consumes this manifest; keep its original bytes locked.
    manifest = Path(weights['D']['path']).parent / 'model_manifest.json'
    locked[str(manifest)] = digest(manifest)
    history = {}
    for dataset in DATASETS:
        for shot in SHOTS:
            key = f'{dataset}/{shot}'
            baseline_folder = Path(a_state['job_results'][key])
            q_folder = Q_RUN / dataset / f'{shot}shot_seed10'
            def query_keys(rows):
                return [(row['Category'], path_key(row['Image Path']), row['Sample Type']) for row in rows]

            if query_keys(read_csv(baseline_folder / 'sample_manifest.csv')) != query_keys(reference['jobs'][key]['manifest']):
                raise ValueError('A and Q historical test queries differ: ' + key)
            tables = {}
            for protocol, filename in (('common', 'common_metrics.csv'),
                                       ('historical', 'metrics_combined.csv')):
                a_file = baseline_folder / ('six_metrics.csv' if protocol == 'historical' else filename)
                q_file = q_folder / filename
                tables[protocol] = {
                    'original_A': [dict(row, Condition='original_A') for row in read_csv(a_file)],
                    **{method: [row for row in read_csv(q_file) if row['Condition'] == method]
                       for method in ('K_dual', 'Q')},
                }
                locked[str(a_file)], locked[str(q_file)] = digest(a_file), digest(q_file)
                for method, rows in tables[protocol].items():
                    valid_metrics(rows, reference['jobs'][key]['classes'], method)
            history[key] = tables
    for path in (A_RUN / 'campaign_config.json', A_RUN / 'run_status.json',
                 Q_RUN / 'campaign_config.json', Q_RUN / 'run_status.json'):
        locked[str(path)] = digest(path)
    plan = dict(format=FORMAT, model_seed=MODEL_SEED, methods=list(methods),
                reference_seeds=list(reference_seeds), datasets=list(DATASETS), shots=list(SHOTS),
                jobs=reference['jobs'], weights=weights, reference10_metrics=history,
                pretrained_sha256=reference['pretrained_sha256'],
                sampling=reference['reference_sampling'], input_sha256=locked,
                code_sha256=code_hashes(),
                outputs={'original_A': 'original A native score and map',
                         'K_dual': 'K9 complete score and H14 final map',
                         'Q': 'O15 complete score and P14 final map'},
                evaluation=dict(common_ap='average_precision_score',
                                historical_ap='trapezoidal PR area',
                                error_rates='independent min(0.8 FNR + 0.2 FPR) per product'))
    verify_plan(plan)
    return plan


def verify_plan(plan):
    if (plan.get('format') != FORMAT or plan.get('model_seed') != MODEL_SEED
            or plan.get('datasets') != list(DATASETS) or plan.get('shots') != list(SHOTS)
            or not plan.get('methods') or any(m not in METHODS for m in plan['methods'])
            or not plan.get('reference_seeds')
            or any(s not in REFERENCE_SEEDS for s in plan['reference_seeds'])):
        raise ValueError('Fixed-model reference campaign settings changed.')
    if (plan['methods'] != sorted(set(plan['methods']), key=METHODS.index)
            or plan['reference_seeds'] != sorted(set(plan['reference_seeds']))
            or set(plan['jobs']) != {f'{dataset}/{shot}' for dataset in DATASETS for shot in SHOTS}):
        raise ValueError('Duplicate or incomplete reference campaign schedule.')
    if plan['code_sha256'] != code_hashes():
        raise ValueError('Inference code changed during the reference campaign.')
    for path, sha in plan['input_sha256'].items():
        if digest(path) != sha:
            raise ValueError('Fixed seed10 input changed: ' + path)


def valid_metrics(rows, categories, method):
    """Check full category coverage and tolerate percent-scale round-off."""
    expected = {(category, method) for category in (*categories, 'Mean')}
    if len(rows) != len(expected) or {(r['Category'], r['Condition']) for r in rows} != expected:
        raise ValueError('Missing or duplicate category/condition metrics.')
    if any(not math.isfinite(float(row[f])) or not -1e-6 <= float(row[f]) <= 100 + 1e-6
           for row in rows for f in FIELDS):
        raise ValueError('Invalid six-metric values.')


def evaluate(task, plan):
    """Run one fixed model using the paired reference list, with both evaluators."""
    output = Path(task['output'])
    method, dataset, shot = task['method'], task['dataset'], task['shot']
    ref_seed = task['reference_seed']
    job = plan['jobs'][f'{dataset}/{shot}']
    inputs = make_inputs(job, ref_seed, shot)
    weights = {stage: (Path(plan['weights'][stage]['path']),
                      dict(checkpoint_sha256=plan['weights'][stage]['sha256'],
                           best_epoch=plan['weights'][stage]['epoch']))
               for stage in TEST_DEPENDENCIES[method]}
    base = 'A' if method == 'original_A' else 'D'
    inputs['config']['checkpoint_path'] = str(weights[base][0])
    save_rows(output / 'references.csv', inputs['reference_paths'])
    save_rows(output / 'sample_manifest.csv', inputs['manifest'])
    write_json(output / 'experiment_config.json', dict(inputs['config'], model_seed=MODEL_SEED,
        reference_seed=ref_seed, experiment=method, weights=plan['weights'],
        output_definition=plan['outputs'][method], result_dir=str(output)))
    if method == 'original_A':
        scores = original_test(inputs, output, weights['A'][0], dataset, shot, MODEL_SEED)
    else:
        from pqa_training_routes_test import _evaluate
        from tqdm import tqdm

        def visible_evaluate(state, loader, *args, **kwargs):
            with tqdm(loader, desc=f'{method} ref{ref_seed} {dataset} {shot}-shot',
                      mininterval=1) as batches:
                return _evaluate(state, batches, *args, **kwargs)

        # Give the existing evaluator a progress bar in a private namespace.
        run_adapted = bind_algorithm(adapted_test,
            [('    from pqa_training_routes_test import _evaluate\n', '', 1)],
            _evaluate=visible_evaluate)
        scores = run_adapted(method, inputs, output, weights, MODEL_SEED, dataset, shot)
    for name in ('metrics_combined.csv', 'common_metrics.csv'):
        valid_metrics(read_csv(output / name), inputs['classes'], method)
    if len(scores) != len(inputs['manifest']):
        raise ValueError('Incomplete per-image scores.')
    scores = [dict(row, ModelSeed=MODEL_SEED, ReferenceSeed=ref_seed) for row in scores]
    decisions, products = summarize_image_scores(scores)
    decisions = [dict(row, ModelSeed=MODEL_SEED, ReferenceSeed=ref_seed) for row in decisions]
    products = [dict(row, ModelSeed=MODEL_SEED, ReferenceSeed=ref_seed) for row in products]
    for name, rows in (('image_scores.csv', scores), ('image_decisions.csv', decisions),
                       ('fpr_fnr_by_product.csv', products)):
        save_rows(output / name, rows)
    return dict(complete=True, model_seed=MODEL_SEED, reference_seed=ref_seed, method=method,
                dataset=dataset, shot=shot, queries=len(scores),
                artifact_sha256={name: digest(output / name) for name in ROUND_FILES})
