"""Shared plan and verified checkpoints for the A/K/Q seed reruns."""

import inspect
import textwrap
from pathlib import Path

from fusion_ablation_utils import read_csv, read_json
from rma_utils import digest

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_ROOT = ROOT / 'results' / 'run_seed_retraining'
REFERENCE_RUN = ROOT / 'results/rma_score_coordination_inference/experiment_H_inference_seed10'
DATASETS = ('Visa', 'BTAD', 'MPDD', 'SDD', 'DTD', 'part_glass')
SHOTS = (1, 2, 4)
SEEDS = (20, 30)
METHODS = ('original_A', 'K_dual', 'Q')
EPOCHS = 15
SOURCE = Path('E:/projects/datasets/mvtec')
CLIP = Path('E:/projects/FSAD/AdaptCLIP/checkpoint/train_base/ViT-L-14-336px.pt')
STAGES = {'original_A': ('A',), 'K_dual': ('D', 'K'), 'Q': ('O', 'P')}
DEPENDENCIES = {'A': (), 'D': ('A',), 'K': ('D',), 'O': ('D', 'K'), 'P': ('D',)}
TEST_DEPENDENCIES = {'original_A': ('A',), 'K_dual': ('D', 'K'), 'Q': ('D', 'K', 'O', 'P')}
TEST_CONFIG_FIELDS = ('dataset', 'test_data_path', 'pretrained_model', 'features_list', 'batch_size',
                      'image_size', 'n_ctx', 'sigma', 'visual_learner', 'textual_learner', 'pq_learner',
                      'pq_context', 'fusion_type', 'vl_reduction', 'pq_mid_dim')


def training_dir(session, seed, stage):
    return session / f'seed{seed}' / 'training' / stage


def training_weight(session, seed, stage):
    """Only consume completed weights from the same campaign and seed."""
    directory = training_dir(session, seed, stage)
    status = read_json(directory / 'run_status.json')
    if not (status['complete'] and status['seed'] == seed and status['stage'] == stage
            and status['completed_epochs'] == EPOCHS):
        raise ValueError(f'Incomplete or mismatched training stage: {directory}')
    weight = directory / (f'epoch_{EPOCHS}.pth' if stage == 'A' else 'best.pth')
    if digest(weight) != status['checkpoint_sha256']:
        raise ValueError(f'Training checkpoint changed: {weight}')
    return weight, status


def make_plan():
    """Lock identical test queries and one ordered normal-reference ledger per seed."""
    import torch

    from h_inference import recorded_inputs

    if not CLIP.is_file() or not (SOURCE / 'meta.json').is_file():
        raise FileNotFoundError('Missing source MVTec metadata or pretrained CLIP: ' + str(CLIP))
    jobs = {}
    metadata = {}
    for dataset in DATASETS:
        for shot in SHOTS:
            historical = recorded_inputs(REFERENCE_RUN, dataset, shot)
            meta_path = historical['meta']
            if dataset not in metadata:
                metadata[dataset] = read_json(meta_path)
            meta = metadata[dataset]
            root = meta_path.parent
            classes = historical['classes']
            config = {key: historical['config'][key] for key in TEST_CONFIG_FIELDS}
            if Path(config['pretrained_model']).resolve() != CLIP.resolve():
                raise ValueError('Pretrained CLIP path differs from the historical protocol.')
            references = {}
            for seed in SEEDS:
                rows = []
                for category in classes:
                    pool = meta['train'][category]
                    if not pool or any(int(item['anomaly']) != 0 or item['cls_name'] != category for item in pool):
                        raise ValueError(f'Invalid normal reference pool: {dataset}/{category}')
                    # Original PromptDataset resets the torch CPU seed per product.
                    # A local generator preserves its sampling, including replacement.
                    rng = torch.Generator(device='cpu').manual_seed(seed)
                    indices = torch.randint(len(pool), (shot,), generator=rng).tolist()
                    rows.extend(pool[index] for index in indices)
                for row in rows:
                    path = (root / row['img_path']).resolve()
                    path.relative_to(root.resolve())
                    if not path.is_file():
                        raise FileNotFoundError(path)
                references[str(seed)] = rows
            jobs[f'{dataset}/{shot}'] = dict(config=config, classes=classes, references=references,
                                          manifest=historical['manifest'], metadata_sha256=digest(meta_path))
    return dict(seeds=list(SEEDS), epochs=EPOCHS, stages=STAGES, jobs=jobs,
                source_meta_sha256=digest(SOURCE / 'meta.json'), pretrained_sha256=digest(CLIP),
                reference_sampling='original torch.randint, category generator reset, with replacement',
                outputs={'A': 'native AdaptCLIP', 'K': 'K native score + H final map',
                         'Q': 'O native score + P final map'})


def verify_pretrained(plan):
    if digest(CLIP) != plan['pretrained_sha256'] or digest(SOURCE/'meta.json') != plan['source_meta_sha256']:
        raise ValueError('Source MVTec metadata or pretrained weights changed.')


def bind_algorithm(function, replacements=(), **bindings):
    """Adapt a few fixed-seed call sites in a private namespace in a child process.

    Each source fragment must match the expected number of times. Historical
    modules retain their own functions, globals and on-disk fingerprints.
    """
    source = textwrap.dedent(inspect.getsource(function))
    for old, new, expected in replacements:
        actual = source.count(old)
        if actual != expected:
            raise ValueError(f'{function.__qualname__}: expected {expected} matches for {old!r}, found {actual}')
        source = source.replace(old, new)
    namespace = dict(function.__globals__, **bindings)
    exec(compile(source, inspect.getsourcefile(function), 'exec'), namespace)
    return namespace[function.__name__]


def best_epoch(directory, stage):
    history = read_csv(directory/'training_history.csv')
    first = 1 if stage == 'D' else 0
    if [int(row['epoch']) for row in history] != list(range(first, EPOCHS + 1)):
        raise ValueError(f'Incomplete source validation history: {directory}')
    return int(max(history, key=lambda row: float(row['validation_score']))['epoch'])
