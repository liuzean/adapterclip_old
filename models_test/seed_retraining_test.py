"""One dataset/shot worker for the historical A, K and Q output formulas."""

from pathlib import Path
from types import SimpleNamespace

from baseline_error_utils import summarize_image_scores
from fusion_ablation_utils import read_csv, write_csv
from rma_control_io import write_json
from rma_utils import FIELDS, cleanup, digest
from seed_retraining_common import TEST_DEPENDENCIES, bind_algorithm, training_weight

ARTIFACTS = ('experiment_config.json', 'references.csv', 'sample_manifest.csv', 'image_scores.csv',
             'common_metrics.csv', 'metrics_combined.csv', 'fpr_fnr_by_product.csv')


def save_rows(path, rows):
    if not rows:
        raise ValueError(f'No rows for {path}')
    write_csv(path, list(rows[0]), rows)


def make_inputs(job, seed, shot):
    config = dict(job['config'], seed=seed, k_shots=shot)
    root = Path(config['test_data_path'])
    if digest(root/'meta.json') != job['metadata_sha256']:
        raise ValueError('Target metadata changed after plan creation.')
    references = job['references'][str(seed)]
    ledger = [{'Category': row['cls_name'], 'Image Path': str(root/row['img_path'])} for row in references]
    return dict(config=config, classes=job['classes'], references=references,
                reference_paths=ledger, manifest=job['manifest'])


def predict_k_encoded():
    from cra_utils import predict_pair

    return bind_algorithm(predict_pair, [
        ('def predict_pair(state, hook, images, classes, paths):',
         'def predict_pair(state, hook, features, patches, pf, pp, paths):', 1),
        ('    from test import prompt_association\n'
         '    features, patches = state.model.encode_image(images.to(state.device), state.config.features_list, DPAM_layer=20)\n'
         '    pf, pp = prompt_association(*state.memory, classes)\n'
         '    pf, pp = pf.to(state.device), [p.to(state.device) for p in pp]\n', '', 1),
    ])


def original_test(inputs, output, checkpoint, dataset, shot, seed):
    import test as original

    from baseline_error_rates import MODEL_KEYS, BaselineCapture, observed_test
    from fusion_ablation_utils import RecordedPromptDataset
    from pqa_common_metrics import CommonMetrics
    from pqa_training_routes_utils import valid_metric

    options = {key: inputs['config'][key] for key in MODEL_KEYS}
    options['checkpoint_path'] = str(checkpoint)
    args = SimpleNamespace(**options, save_path=str(output/'native'), eval_metrics=list(FIELDS), class_name=None)
    job = dict(history_folder=str(output), dataset=dataset, shot=shot,
               queries=len(inputs['manifest']), categories=inputs['classes'])
    common = CommonMetrics(args.test_data_path, output, ('original_A',), image_size=args.image_size)

    class LockedBaselineCapture(BaselineCapture):
        def prompt_factory(self, _):
            # Original test.py consumes the very same ordered references as K and Q.
            def factory(*, root, transform, target_transform, **unused):
                return RecordedPromptDataset(root, inputs['references'], inputs['classes'], transform, target_transform)
            return super().prompt_factory(factory)

    capture = LockedBaselineCapture(job, common=common)
    observed_test(original, args, capture)
    common.finish()
    if [row['Category'] for row in capture.metrics] != inputs['classes']:
        raise ValueError('Native A evaluator did not cover every saved category.')
    table = [dict(row, Condition='original_A') for row in capture.metrics]
    if any(not valid_metric(row[f]) for row in table for f in FIELDS):
        raise ValueError('A produced nonfinite or invalid native metrics.')
    table.append(dict(Category='Mean', Condition='original_A',
                      **{f: sum(row[f] for row in table)/len(table) for f in FIELDS}))
    save_rows(output/'metrics_combined.csv', table)
    return [dict(row, Seed=seed, Condition='original_A') for row in capture.scores]


def verify_dependencies(weights):
    for name, (_, status) in weights.items():
        for dependency, locked in status['training_dependencies'].items():
            if dependency in weights:
                current = weights[dependency][1]
                if locked['sha256'] != current['checkpoint_sha256']:
                    raise ValueError(f'{name} was trained using a different {dependency} donor.')


def adapted_test(method, inputs, output, weights, seed, dataset, shot):
    import torch

    from pqa_cra_joint_train import state_digest
    from pqa_training_routes_test import _evaluate
    from pqa_cra_joint_utils import FORMAT as O_FORMAT
    from pqa_training_routes_utils import FORMAT as P_FORMAT
    from seed_retraining_train import seeded_cra_attach, seeded_h_loader, seeded_o_engine, seeded_p_engine

    h_weight, h_status = weights['D']
    k_weight, _ = weights['K']
    load = seeded_h_loader(seed, h_weight, h_status)
    attach = seeded_cra_attach(seed, h_status)
    state = load(h_weight, inputs, output, 0)
    hook = o_engine = p_engine = None
    try:
        if method == 'K_dual':
            cra, hook = attach(state, k_weight)
            cra.eval().requires_grad_(False)
            predict_k = predict_k_encoded()

            def predict(features, patches, pf, pp, paths):
                maps, scores, _ = predict_k(state, hook, features, patches, pf, pp, paths)
                return {method: maps['H']}, {method: scores['K_CRA']}
        else:
            # Construct P before O installs hooks on the original D provider.
            p_engine = seeded_p_engine(seed)(state, 'five_scratch')
            o_engine = seeded_o_engine(seed, k_weight, attach)(state, 'fresh_joint')
            for stage, engine, format_name, role, key in (
                ('O', o_engine, O_FORMAT, 'fresh_joint', 'arm'),
                ('P', p_engine, P_FORMAT, 'five_scratch', 'route'),
            ):
                weight, status = weights[stage]
                payload = torch.load(weight, map_location='cpu', weights_only=True)
                if (payload['format'] != format_name or payload[key] != role
                        or payload['settings']['seed'] != seed or payload['epoch'] != status['best_epoch']):
                    raise ValueError(f'{stage} checkpoint does not match this seed and selected route.')
                engine.load_candidate(payload['candidate'])
                engine.set_training(False)
            initial_o = state_digest(o_engine.candidate_state())
            initial_p = state_digest(p_engine.candidate_state())

            def predict(features, patches, pf, pp, paths):
                _, o_scores = o_engine.predict(features, patches, pf, pp, paths)
                p_map, _ = p_engine.predict(features, patches, pf, pp, paths)
                return {method: p_map}, {method: o_scores['O_full']}

        _evaluate(state, state.loader, output, inputs['manifest'], predict, (method,), common_evaluation=True)
        if o_engine is not None:
            for engine, initial in ((o_engine, initial_o), (p_engine, initial_p)):
                engine.check_integrity()
                if state_digest(engine.candidate_state()) != initial:
                    raise ValueError('Inference changed a frozen O/P donor.')
        scores = read_csv(output/'image_scores.csv')
        return [dict(Dataset=dataset, Shot=shot, Seed=seed, Condition=method, Category=row['Category'],
                     **{'Image Path': row['Image Path']}, Label=int(row['Label']), Score=float(row[method])) for row in scores]
    finally:
        if hook is not None:
            hook.close()
        for engine in (o_engine, p_engine):
            if engine is not None:
                engine.close()


def run_test(session, output, seed, method, dataset, shot, job):
    weights = {stage: training_weight(session, seed, stage) for stage in TEST_DEPENDENCIES[method]}
    verify_dependencies(weights)
    inputs = make_inputs(job, seed, shot)
    base = 'A' if method == 'original_A' else 'D'
    inputs['config']['checkpoint_path'] = str(weights[base][0])
    save_rows(output/'references.csv', inputs['reference_paths'])
    save_rows(output/'sample_manifest.csv', inputs['manifest'])
    write_json(output/'experiment_config.json', dict(inputs['config'], experiment=method, seed=seed,
        checkpoints={stage: dict(path=str(weight), sha256=status['checkpoint_sha256'], epoch=status['best_epoch'])
                     for stage, (weight, status) in weights.items()}))
    try:
        if method == 'original_A':
            scores = original_test(inputs, output, weights['A'][0], dataset, shot, seed)
        else:
            scores = adapted_test(method, inputs, output, weights, seed, dataset, shot)
        if len(scores) != len(inputs['manifest']):
            raise ValueError('Inference did not cover the recorded test queries.')
        decisions, products = summarize_image_scores(scores)
        save_rows(output/'image_scores.csv', scores)
        save_rows(output/'image_decisions.csv', decisions)
        save_rows(output/'fpr_fnr_by_product.csv', products)
        write_json(output/'run_status.json', dict(complete=True, seed=seed, method=method, dataset=dataset,
            shot=shot, queries=len(scores), artifact_sha256={name: digest(output/name) for name in ARTIFACTS}))
    finally:
        cleanup()
