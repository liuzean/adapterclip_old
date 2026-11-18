"""CPU toy contracts for experiment O; no checkpoints, dataset or CUDA needed.

These tests are authored for an explicit future pytest run. They do not measure
algorithm quality, reproduce a full CLIP forward, or launch the experiment.
"""
import copy
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'models_test'))


@pytest.fixture
def toy_engine_factory(monkeypatch):
    torch = pytest.importorskip('torch')
    from cra_model import ContextResidualAggregation, PQAResidualHook
    import pqa_cra_joint_model as model_module
    import rma_joint_utils
    from rma_utils import freeze_base

    class ToyPQ(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.context = True
            self.sharebn = torch.nn.ModuleList([torch.nn.BatchNorm2d(4) for _ in range(4)])
            local = torch.nn.Sequential(torch.nn.Conv2d(4, 4, 1),
                torch.nn.BatchNorm2d(4), torch.nn.Tanh(), torch.nn.Conv2d(4, 2, 1))
            global_head = torch.nn.Sequential(torch.nn.Linear(4, 4),
                torch.nn.BatchNorm1d(4), torch.nn.Tanh(), torch.nn.Linear(4, 2))
            self.local_adapter = torch.nn.ModuleList([local]*4)
            self.global_adapter = torch.nn.ModuleList([global_head]*4)

        def forward(self, features, patches, pf, pp):
            globals_, pixels, alignment = [], [], []
            for layer, (query, reference) in enumerate(zip(patches, pp)):
                alignment.append((query-reference).square().mean(1, keepdim=True))
                compare = self.sharebn[layer](query+(query-reference).abs())
                pixels.append(self.local_adapter[layer](compare).softmax(1))
                globals_.append(self.global_adapter[layer](compare.mean((2, 3))))
            return globals_, pixels, alignment

    def attach(state, checkpoint):
        cra = ContextResidualAggregation(dim=4, layers=4)
        with torch.no_grad():
            cra.gates.fill_(.2)  # Mimic a learned, nonzero-gated CRA9.
            for convolution in cra.convs:
                convolution.weight.fill_(.05)
        return cra, PQAResidualHook(state.adapters[2], cra)

    def forward(model, adapters, rma, features, patches, pf, pp):
        globals_, pixels, _ = adapters[2](features, patches, pf, pp)
        return {'PQA': globals_}, {'PQA': pixels}, torch.stack([v[:, 1] for v in pixels]).mean(0)

    monkeypatch.setattr(model_module, 'attach', attach)
    monkeypatch.setattr(rma_joint_utils, 'joint_forward', forward)
    engines = []

    def factory(arm):
        # Keep test randomness local to CPU without touching CUDA generators.
        with torch.random.fork_rng(devices=[]):
            torch.set_rng_state(torch.Generator(device='cpu').manual_seed(7).get_state())
            state = SimpleNamespace(model=torch.nn.Linear(4, 4),
                adapters=(torch.nn.Linear(4, 4), torch.nn.Linear(4, 4), ToyPQ()),
                rma=torch.nn.Linear(4, 2), device='cpu')
            state.snapshots = (freeze_base([None, state.model, *state.adapters]),
                               freeze_base([None, state.rma]))
            engine = model_module.HeadCRAPaths(state, arm)
        engines.append(engine)
        return engine

    yield torch, factory
    for engine in engines:
        engine.close()


def toy_features(torch):
    features = torch.linspace(-1, 1, 16).reshape(4, 4)
    base = torch.linspace(-1.4, 1.2, 64).reshape(4, 4, 2, 2)
    patches = [base+layer*.03 for layer in range(4)]
    pp = [base.flip(-1)+layer*.02 for layer in range(4)]
    return features, patches, features[:, None], pp


def exercise_step(torch, engine):
    engine.set_training(True)
    optimizer = torch.optim.AdamW(engine.parameters(), lr=.001)
    engine.check_integrity(optimizer)
    globals_, pixels, raw = engine.train_forward(*toy_features(torch))
    loss = (sum(v.square().mean() for v in globals_['PQA'])
            +sum(v[:, 1].square().mean() for v in pixels['PQA'])+raw.square().mean())
    assert loss.requires_grad
    loss.backward()
    engine.require_gradients()
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    engine.check_integrity(optimizer)
    return optimizer


def equal_state(torch, left, right):
    return left.keys() == right.keys() and all(torch.equal(left[k], right[k]) for k in left)


@pytest.mark.parametrize('arm', ['head_only', 'joint', 'fresh_joint'])
def test_full_heads_train_with_expected_cra_scope_and_bn_modes(toy_engine_factory, arm):
    torch, factory = toy_engine_factory
    engine = factory(arm)
    original = {k: v.clone() for k, v in engine.state.adapters[2].state_dict().items()}
    frozen_bn = {k: v.clone() for k, v in engine.candidate_pq.sharebn.state_dict().items()}
    cra_before = {k: v.clone() for k, v in engine.candidate_cra.state_dict().items()}
    local = engine.candidate_pq.local_adapter[0]
    global_head = engine.candidate_pq.global_adapter[0]
    assert all(head is local for head in engine.candidate_pq.local_adapter)
    assert all(head is global_head for head in engine.candidate_pq.global_adapter)
    expected = {id(p) for group in (local, global_head) for p in group.parameters()}
    if arm != 'head_only':
        expected.update(id(p) for p in engine.candidate_cra.parameters())
    parameters = list(engine.parameters())
    assert len(parameters) == len({id(p) for p in parameters})
    assert {id(p) for p in parameters} == expected
    assert not (expected & {id(p) for p in engine.state.adapters[2].parameters()})

    exercise_step(torch, engine)
    assert local[1].training and global_head[1].training
    assert int(local[1].num_batches_tracked) == 4
    assert int(global_head[1].num_batches_tracked) == 4
    assert not any(module.training for module in engine.candidate_pq.sharebn.modules())
    assert equal_state(torch, frozen_bn, engine.candidate_pq.sharebn.state_dict())
    assert equal_state(torch, original, engine.state.adapters[2].state_dict())
    assert all(p.grad is None for p in engine.state.adapters[2].parameters())
    assert equal_state(torch, cra_before, engine.donor_cra.state_dict())
    if arm == 'head_only':
        assert equal_state(torch, cra_before, engine.candidate_cra.state_dict())
        assert all(not p.requires_grad and p.grad is None for p in engine.candidate_cra.parameters())
    else:
        assert any(not torch.equal(cra_before[k], v) for k, v in engine.candidate_cra.state_dict().items())
        assert all(p.requires_grad for p in engine.candidate_cra.parameters())
    engine.set_training(False)
    assert not any(module.training for module in engine.candidate_pq.modules())
    engine.check_integrity()


@pytest.mark.parametrize('arm', ['head_only', 'joint', 'fresh_joint'])
def test_checkpoint_round_trip_restores_complete_heads_and_bn(toy_engine_factory, arm):
    torch, factory = toy_engine_factory
    trained = factory(arm)
    optimizer = exercise_step(torch, trained)
    saved = trained.candidate_state()
    assert 'local_adapter.0.1.running_mean' in saved['pq']
    assert 'global_adapter.0.1.num_batches_tracked' in saved['pq']
    restored = factory(arm)
    restored.load_candidate(saved)
    actual = restored.candidate_state()
    assert equal_state(torch, actual['pq'], saved['pq'])
    assert equal_state(torch, actual['cra'], saved['cra'])
    resumed_optimizer = torch.optim.AdamW(restored.parameters(), lr=.001)
    resumed_optimizer.load_state_dict(optimizer.state_dict())
    restored.check_integrity(resumed_optimizer)
    assert int(restored.candidate_pq.local_adapter[0][1].num_batches_tracked) == 4
    assert int(restored.candidate_pq.global_adapter[0][1].num_batches_tracked) == 4


def test_frozen_checkpoint_content_and_shared_aliases_cannot_be_changed(toy_engine_factory):
    torch, factory = toy_engine_factory
    engine = factory('head_only')
    original = engine.candidate_state()
    modified = copy.deepcopy(original)
    modified['pq']['sharebn.0.running_mean'][0] += 1
    with pytest.raises(ValueError, match='frozen pre-head'):
        engine.load_candidate(modified)
    modified = copy.deepcopy(original)
    modified['cra']['gates'][0] += .1
    with pytest.raises(ValueError, match='frozen CRA9'):
        engine.load_candidate(modified)
    modified = copy.deepcopy(original)
    modified['pq']['local_adapter.1.0.weight'][0] += .1
    with pytest.raises(ValueError, match='head sharing'):
        engine.load_candidate(modified)
    actual = engine.candidate_state()
    assert equal_state(torch, actual['pq'], original['pq'])
    assert equal_state(torch, actual['cra'], original['cra'])
    engine.check_integrity()


def test_optimizer_rejects_partial_or_duplicate_head_scope(toy_engine_factory):
    torch, factory = toy_engine_factory
    engine = factory('joint')
    partial = torch.optim.AdamW(engine.candidate_pq.local_adapter[0].parameters(), lr=.001)
    with pytest.raises(RuntimeError, match='each full-head'):
        engine.check_integrity(partial)


def test_initial_state_is_identical_between_arms(toy_engine_factory):
    torch, factory = toy_engine_factory
    left, right = factory('head_only').candidate_state(), factory('joint').candidate_state()
    assert equal_state(torch, left['pq'], right['pq'])
    assert equal_state(torch, left['cra'], right['cra'])


def test_fresh_cra_changes_only_cra_initialization_and_preserves_donor(toy_engine_factory):
    torch, factory = toy_engine_factory
    warm, fresh, repeated = factory('joint'), factory('fresh_joint'), factory('fresh_joint')
    assert equal_state(torch,warm.candidate_pq.state_dict(),fresh.candidate_pq.state_dict())
    assert equal_state(torch,warm.donor_cra.state_dict(),fresh.donor_cra.state_dict())
    assert equal_state(torch,fresh.candidate_cra.state_dict(),repeated.candidate_cra.state_dict())
    assert not equal_state(torch,warm.candidate_cra.state_dict(),fresh.candidate_cra.state_dict())
    assert torch.count_nonzero(fresh.candidate_cra.gates)==0
    assert torch.count_nonzero(fresh.donor_cra.gates)>0
    assert fresh.epoch0_map_condition=='K_dual'
    assert warm.epoch0_map_condition=='K_original_local'


def test_zero_gated_cra_is_identity_before_training(toy_engine_factory):
    torch, factory = toy_engine_factory
    fresh=factory('fresh_joint')
    inputs=torch.arange(16,dtype=torch.float32).reshape(1,4,2,2)
    for layer in range(4):
        assert torch.equal(fresh.candidate_cra(inputs,layer),inputs)


def test_source_selection_uses_only_primary_pixel_metrics():
    from pqa_cra_joint_utils import FIELDS, select_source
    rows = [dict(Category='Mean', Condition='O_dual', Shot=shot,
                 **{name: (80. if name.startswith('P-') else 1.) for name in FIELDS})
            for shot in (1, 2, 4)]
    assert select_source(rows) == 80.
    for row in rows:
        for name in FIELDS[:3]:
            row[name] = 99.
    auxiliary = [dict(row, Condition='O_full', **{name: 0. for name in FIELDS}) for row in rows]
    assert select_source(rows+auxiliary) == 80.
    with pytest.raises(ValueError, match='all three shots'):
        select_source(rows[:-1])


def test_retention_requires_strict_dataset_and_total_gains_and_two_shots(tmp_path):
    from fusion_ablation_utils import read_json
    from pqa_cra_joint_utils import DATASETS, retention
    rows = []
    values = {1: [1, 1, 1, -.5, -.5, -.5],
              2: [1, 1, 0, -.1, -.1, -.1],
              4: [1, 1, 1, -1, -1, -1]}
    for shot, changes in values.items():
        rows.extend(dict(Dataset=dataset, Shot=shot, Category='Mean', Condition='O_dual',
                         Comparator='K_dual', Net=change)
                    for dataset, change in zip(DATASETS, changes))
    retention(rows, tmp_path)
    result = read_json(tmp_path/'retention_summary.json')['results'][0]
    assert result['PassingShots'] == 1 and result['Retain'] is False
    for row in rows:
        if row['Shot'] == 2 and row['Net'] == 0:
            row['Net'] = 1
    passing = tmp_path/'two_shots'
    passing.mkdir()
    retention(rows, passing)
    result = read_json(passing/'retention_summary.json')['results'][0]
    assert result['PassingShots'] == 2 and result['Retain'] is True


def test_workflow_stage_order_and_joint_only_scope():
    from pqa_cra_joint_workflow import stage_parts, stages_for
    assert stages_for('both') == ('head_only_train', 'head_only_test', 'joint_train', 'joint_test')
    assert stages_for('joint') == ('joint_train', 'joint_test')
    assert stages_for('joint_then_fresh') == ('joint_train','joint_test','fresh_joint_train','fresh_joint_test')
    assert stage_parts('head_only_train') == ('head_only', 'train')
    assert stage_parts('joint_test') == ('joint', 'test')
    assert stage_parts('fresh_joint_train') == ('fresh_joint','train')
    with pytest.raises(ValueError):
        stages_for('unknown')
