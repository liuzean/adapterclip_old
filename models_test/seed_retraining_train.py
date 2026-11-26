"""Training adapters for the existing A, new D, K, O-fresh and P recipes."""

import logging
from collections import Counter, defaultdict
from types import SimpleNamespace

from fusion_ablation_utils import path_key, read_csv, read_json
from rma_control_io import write_json, write_progress
from rma_utils import cleanup, digest
from seed_retraining_common import (
    CLIP, DEPENDENCIES, EPOCHS, SOURCE, best_epoch, bind_algorithm, training_weight,
)


def recorded_epoch(output, epoch, *, completed=False):
    write_progress(output/'training_progress.json', dict(epoch=epoch, epoch_complete=completed))


def original_trainer(output):
    import train as original

    return bind_algorithm(original.train, [
        ('for epoch in tqdm(range(args.epoch)):', 'for epoch in tqdm(range(args.epoch)):\n        report_epoch(epoch + 1)', 1),
        ('}, ckp_path)', '}, ckp_path)\n        finish_epoch(epoch + 1)', 1),
    ], report_epoch=lambda epoch: recorded_epoch(output, epoch),
        finish_epoch=lambda epoch: (cleanup(), recorded_epoch(output, epoch, completed=True)))


def scratch_trainer(output, seed):
    import rma_scratch_common as original

    protocol = bind_algorithm(original.protocol, [('seed=10', 'seed=run_seed', 1)], run_seed=seed)
    return bind_algorithm(original.train, [
        ('setup_seed(10)', 'setup_seed(run_seed)', 1),
        ('seed=10', 'seed=run_seed', 2),
        ('source_split(args.train_data_path, 10,', 'source_split(args.train_data_path, run_seed,', 1),
        ('random.Random(10)', 'random.Random(run_seed)', 1),
        ('for epoch in range(first_epoch, args.epochs+1):',
         'for epoch in range(first_epoch, args.epochs+1):\n        report_epoch(epoch)', 1),
        ('cleanup()\n        if args.matching_control:', 'cleanup()\n        finish_epoch(epoch)\n        if args.matching_control:', 1),
    ], protocol=protocol, run_seed=seed, report_epoch=lambda epoch: recorded_epoch(output, epoch),
        finish_epoch=lambda epoch: recorded_epoch(output, epoch, completed=True))


def seeded_h_loader(seed, weight, status):
    from h_inference import load_model

    load = bind_algorithm(load_model, [('setup_seed(10)', 'setup_seed(run_seed)', 1),
                                       ('seed=10)', 'seed=run_seed)', 1)], run_seed=seed)

    def load_locked(checkpoint, inputs, output, workers):
        if checkpoint != weight:
            raise ValueError('Requested H state differs from the current seed’s D checkpoint.')
        return load(weight, inputs, output, workers, expected_sha=status['checkpoint_sha256'],
                    expected_epoch=status['best_epoch'])
    return load_locked


def seeded_cra_attach(seed, h_status):
    from cra_utils import attach

    return bind_algorithm(attach, [('manual_seed(10)', 'manual_seed(run_seed)', 1)],
                          run_seed=seed, WEIGHT_SHA=h_status['checkpoint_sha256'])


def seeded_o_engine(seed, cra_weight, attach):
    from pqa_cra_joint_model import HeadCRAPaths

    class SeededHeads(HeadCRAPaths):
        pass

    SeededHeads.__init__ = bind_algorithm(HeadCRAPaths.__init__, [
        ('manual_seed(10)', 'manual_seed(run_seed)', 1),
        ("'fresh_zero_gated_seed10'", "f'fresh_zero_gated_seed{run_seed}'", 1),
        ("'selected_CRA9'", "'selected_same_seed_CRA'", 1),
    ], run_seed=seed, attach=attach, CRA_WEIGHT=cra_weight)
    return SeededHeads


def seeded_p_engine(seed):
    from pqa_training_routes_model import TrainingRouteEngine, _new_five_modules

    class SeededFiveModules(TrainingRouteEngine):
        pass

    initialize = bind_algorithm(_new_five_modules, [
        ('manual_seed(10)', 'manual_seed(run_seed)', 2),
    ], run_seed=seed)
    SeededFiveModules.__init__ = bind_algorithm(TrainingRouteEngine.__init__, [
        ('seed=10,', 'seed=run_seed,', 1),
        ('from local seed10', "from local seed{run_seed}", 1),
        ("else 'fresh TA VA PQA RMA CRA", "else f'fresh TA VA PQA RMA CRA", 1),
    ], run_seed=seed, _new_five_modules=initialize)
    return SeededFiveModules


def episodes_from_d(directory, seed):
    """Reproduce seed-specific source validation and replay D's actual episodes."""
    from rma_utils import source_split

    model = read_json(directory/'model_manifest.json')
    config = dict(model['base_protocol'], k_shots=4)
    split = read_json(directory/'source_split.json')
    if (model['seed'] != seed or config['seed'] != seed
            or split != source_split(SOURCE, seed, model['validation_fraction_used'])
            or split['train_queries'] != read_json(directory/'training_queries.json')
            or split['training_support_pool'] != read_json(directory/'training_reference_pool.json')):
        raise ValueError('D source configuration or saved split differs from this training seed.')
    queries = {path_key(SOURCE/row['img_path']): row for row in split['train_queries']}
    supports = {category: {row['img_path'] for row in pool}
                for category, pool in split['training_support_pool'].items()}
    grouped = defaultdict(list)
    for row in read_csv(directory/'training_episodes.csv'):
        epoch, step, shot = (int(row[name]) for name in ('epoch', 'step', 'shot'))
        path = path_key(row['query'])
        category = row['category']
        references = row['references'].split(' | ')
        if (epoch not in range(1, EPOCHS+1) or step < 1 or shot not in (1, 2, 4)
                or path not in queries or queries[path]['cls_name'] != category
                or len(set(references)) != shot or not set(references) <= supports[category]):
            raise ValueError('D source episode does not match its query or normal support pool.')
        grouped[epoch, step].append(row)
    expected_steps = len(queries)//2
    for epoch in range(1, EPOCHS+1):
        indices = sorted(step for current, step in grouped if current == epoch)
        batches = [grouped[epoch, step] for step in indices]
        if (len(queries) % 2 or indices != list(range(1, expected_steps+1))
                or Counter(path_key(row['query']) for batch in batches for row in batch) != Counter(queries.keys())
                or any(len(batch) != 2 or len({row['shot'] for row in batch}) != 1 for batch in batches)):
            raise ValueError(f'D source episode coverage or batch size differs in epoch {epoch}.')
    source = dict(config=config, classes=split['classes'], references=split['validation_supports'])
    return model, source, split, grouped


def dependent_trainer(stage, seed, h_weight, h_status, k_weight, verify):
    load = seeded_h_loader(seed, h_weight, h_status)
    attach = seeded_cra_attach(seed, h_status)
    batch_loop = ('for step in range(1, 691)', 'for step in sorted(s for e, s in grouped if e == epoch)', 1)
    if stage == 'K':
        import train_cra

        return bind_algorithm(train_cra.train, [
            batch_loop, ('random.Random(10)', 'random.Random(run_seed)', 1),
            ('seed=10, campaign_sha256', 'seed=run_seed, campaign_sha256', 1),
        ], run_seed=seed, load_model=load, attach=attach, verify_plan=verify)
    if stage == 'O':
        import pqa_cra_joint_train as original

        return bind_algorithm(original.train, [
            batch_loop,
            ('    from pqa_cra_joint_model import HeadCRAPaths\n', '', 1),
            ("head_initialization='H14'", "head_initialization='same_seed_D'", 4),
        ], H_WEIGHT=h_weight, load_model=load, HeadCRAPaths=seeded_o_engine(seed, k_weight, attach),
            SETTINGS=dict(original.SETTINGS, seed=seed), verify_plan=verify)
    if stage == 'P':
        import pqa_training_routes_train as original

        return bind_algorithm(original.train, [
            ('    from pqa_training_routes_model import TrainingRouteEngine\n', '', 1),
        ], H_WEIGHT=h_weight, load_model=load, TrainingRouteEngine=seeded_p_engine(seed),
            SETTINGS=dict(original.SETTINGS, seed=seed), verify_plan=verify)
    raise ValueError(f'Unknown dependent training stage {stage}')


def run_training(session, output, seed, stage, campaign):
    """Train exactly one component in the worker process and publish its receipt."""
    from seed_retraining_common import verify_pretrained

    verify_pretrained(campaign)
    recorded_epoch(output, 0)
    dependencies = {name: training_weight(session, seed, name) for name in DEPENDENCIES[stage]}
    logger = logging.getLogger(f'seed{seed}.{stage}')
    logger.setLevel(logging.INFO)
    handler = logging.FileHandler(output/'train.log', encoding='utf-8')
    logger.addHandler(handler)
    plan = dict(seed=seed, stage=stage, epochs=EPOCHS,
                dependencies={name: dict(path=str(weight), sha256=status['checkpoint_sha256'])
                              for name, (weight, status) in dependencies.items()})
    try:
        if stage == 'A':
            from tools import setup_seed

            options = dict(train_data_path=str(SOURCE), save_path=str(output), dataset='mvtec',
                           pretrained_model=str(CLIP), n_ctx=12, features_list=[6, 12, 18, 24],
                           epoch=EPOCHS, learning_rate=.001, batch_size=8, image_size=518,
                           print_freq=1, save_freq=1, seed=seed, k_shots=0, visual_learner=True,
                           textual_learner=True, pq_learner=True, vl_reduction=4, pq_mid_dim=128,
                           pq_context=True)
            write_json(output/'campaign_config.json', dict(plan, training_settings=options))
            setup_seed(seed)
            original_trainer(output)(SimpleNamespace(**options))
            for epoch in range(1, EPOCHS+1):
                if (output/f'epoch_{epoch}.pth').stat().st_size <= 0:
                    raise ValueError('Empty original A checkpoint.')
            status = dict(complete=True, best_epoch=EPOCHS, selection='original A uses final epoch')
            weight = output/f'epoch_{EPOCHS}.pth'
        elif stage == 'D':
            from rma_scratch_common import parse_training

            args = parse_training('new', ['--baseline_checkpoint', str(dependencies['A'][0])])
            args.train_data_path, args.pretrained_model, args.seed = SOURCE, CLIP, seed
            options = {key: str(value) if hasattr(value, '__fspath__') else value for key, value in vars(args).items()}
            write_json(output/'campaign_config.json', dict(plan, training_settings=options))
            status = scratch_trainer(output, seed)(args, output, logger)
            weight = output/'best.pth'
        else:
            h_weight, h_status = dependencies['D']
            k_weight, k_status = dependencies.get('K', (None, None))
            model, source, split, grouped = episodes_from_d(h_weight.parent, seed)
            locked = {str(path): digest(path) for path in [
                h_weight, *(h_weight.parent/name for name in
                            ('model_manifest.json', 'source_split.json', 'training_episodes.csv')),
                *([k_weight] if k_weight is not None else []),
            ]}

            def verify(_):
                for path, sha in locked.items():
                    if digest(path) != sha:
                        raise ValueError(f'Seed{seed} training input changed: {path}')

            def confirm_donor():
                if k_status is not None and k_status['training_dependencies']['D']['sha256'] != h_status['checkpoint_sha256']:
                    raise ValueError('K donor was not trained on this D checkpoint.')

            confirm_donor()
            plan.update(training_settings=model['train_options'], h_checkpoint=str(h_weight),
                        h_checkpoint_sha256=h_status['checkpoint_sha256'], input_sha256=locked)
            if stage == 'O':
                from pqa_cra_joint_train import SETTINGS

                plan.update(arm='fresh_joint', settings=dict(SETTINGS, seed=seed),
                            cra_checkpoint_sha256=k_status['checkpoint_sha256'])
            elif stage == 'P':
                from pqa_training_routes_train import SETTINGS

                plan.update(route='five_scratch', settings=dict(SETTINGS, seed=seed),
                            rma_spec=model['model_spec'], initialization=dict(seed=seed, modules='VA/TA/PQA/RMA/CRA fresh'))
            write_json(output/'source_split.json', split)
            write_json(output/'campaign_config.json', plan)
            train = dependent_trainer(stage, seed, h_weight, h_status, k_weight, verify)
            if stage == 'K':
                status = train(SimpleNamespace(h_checkpoint=h_weight, resume_from=None),
                               output, plan, source, split, grouped, logger)
            else:
                status = train(output, plan, source, split, grouped, logger)
            verify(plan)
            weight = output/'best.pth'
        if not status.get('complete') or (stage != 'A' and status['best_epoch'] != best_epoch(output, stage)):
            raise ValueError(f'Training stage {stage} has an incomplete or inconsistent selection.')
        recorded_epoch(output, EPOCHS, completed=True)
        write_json(output/'run_status.json', dict(status, seed=seed, stage=stage,
            completed_epochs=EPOCHS, checkpoint_sha256=digest(weight),
            training_dependencies=plan['dependencies']))
    finally:
        logger.removeHandler(handler)
        handler.close()
        cleanup()
