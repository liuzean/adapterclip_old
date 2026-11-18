"""Experiment O: complete PQA heads with frozen, warm-start or fresh CRA.

The original H14 PQA and CRA9 remain separate, immutable output donors. A deep
copy owns the candidate's entire shared local decoder and global prediction
head. No original model file or checkpoint is modified.
"""
import copy

import torch

from cra_model import ContextResidualAggregation, PQAResidualHook
from cra_utils import attach
from pqa_local_control_utils import CRA_WEIGHT
from rma_utils import check_frozen, freeze_base


CONDITIONS = ('K_dual', 'K_original_local', 'O_dual', 'O_full')
ARMS = ('head_only', 'joint', 'fresh_joint')


def _unique_parameters(modules):
    """Collect distinct tensors once, preserving the four-layer shared heads."""
    seen, result = set(), []
    for module in modules:
        for parameter in module.parameters():
            if id(parameter) not in seen:
                seen.add(id(parameter))
                result.append(parameter)
    return result


def _copied_state(module):
    """Make immutable CPU checkpoint tensors, including head BN running state."""
    return {name: value.detach().cpu().clone() for name, value in module.state_dict().items()}


def _equal_state(left, right):
    return (set(left) == set(right)
            and all(torch.equal(left[name].detach().cpu(), right[name].detach().cpu()) for name in left))


class HeadCRAPaths:
    """Independent candidate and frozen donors on already encoded CLIP features.

    Args:
        state: A verified H/new-D epoch14 state from h_inference.load_model.
        arm: ``head_only`` trains the complete local/global PQA heads, keeping
            CRA9 frozen; ``joint`` also updates the independent CRA9 copy.
            ``fresh_joint`` instead creates a zero-gated CRA and jointly trains
            it with those same H14-initialized heads from stage epoch1.

    CLIP, VA, TA, RMA, the original PQA and original CRA9 never change. The
    candidate PQA keeps its matching logic and pre-head ``sharebn`` frozen.
    Only BN layers *inside* the complete local/global heads update statistics
    while training. The four PQA layers continue to use one shared head each.
    """

    def __init__(self, state, arm):
        if arm not in ARMS:
            raise ValueError('Experiment O arm must be head_only, joint or fresh_joint.')
        self.state, self.arm = state, arm
        self._training = False
        self.cra_trainable = arm != 'head_only'
        self.cra_initialization = ('fresh_zero_gated_seed10' if arm == 'fresh_joint'
                                   else 'selected_CRA9')
        self.epoch0_map_condition = 'K_dual' if arm == 'fresh_joint' else 'K_original_local'
        self.epoch0_score_donor = 'H' if arm == 'fresh_joint' else 'K_dual'
        self._epoch0_score = None
        original = state.adapters[2]
        if any(bn._forward_pre_hooks for bn in original.sharebn):
            raise ValueError('Use a fresh H state; do not deepcopy an installed CRA hook.')

        # Copy before attaching any hook: deepcopy must never copy a closure
        # which still points at the original donor CRA.
        self.candidate_pq = copy.deepcopy(original).eval().requires_grad_(False)
        self.donor_cra = self.donor_hook = self.candidate_cra = self.candidate_hook = None
        try:
            self.donor_cra, self.donor_hook = attach(state, CRA_WEIGHT)
            self.donor_cra.eval().requires_grad_(False)
            if arm == 'fresh_joint':
                # Initialize on CPU inside a local RNG scope. Neither donor CRA9
                # nor global CPU/CUDA RNG states are reset or consumed here.
                # The full PQA heads deliberately retain their H14 values.
                with torch.random.fork_rng(devices=[]):
                    torch.set_rng_state(torch.Generator(device='cpu').manual_seed(10).get_state())
                    self.candidate_cra = ContextResidualAggregation(**self.donor_cra.spec)
                donor_parameter = next(self.donor_cra.parameters())
                self.candidate_cra.to(device=donor_parameter.device, dtype=donor_parameter.dtype)
                if bool(torch.count_nonzero(self.candidate_cra.gates)):
                    raise ValueError('Fresh CRA must begin with exactly zero residual gates.')
            else:
                self.candidate_cra = copy.deepcopy(self.donor_cra)
            self.candidate_hook = PQAResidualHook(self.candidate_pq, self.candidate_cra)

            for heads in (self.candidate_pq.local_adapter, self.candidate_pq.global_adapter):
                if len(heads) != 4 or any(head is not heads[0] for head in heads):
                    raise ValueError('Experiment O requires four uses of one shared local/global PQA head.')
                heads.requires_grad_(True)
            self.candidate_cra.requires_grad_(self.cra_trainable)
            self._head_parameters = _unique_parameters(
                (self.candidate_pq.local_adapter, self.candidate_pq.global_adapter))
            self._head_ids = {id(p) for p in self._head_parameters}
            frozen_ids = {id(p) for p in self.candidate_pq.sharebn.parameters()}
            if {id(p) for p in self.candidate_pq.parameters()} != self._head_ids | frozen_ids:
                raise ValueError('Unexpected trainable/frozen PQA interface; refusing partial-head training.')
            self._initial_frozen_pq = {name: value for name, value in _copied_state(self.candidate_pq).items()
                                       if name.startswith('sharebn.')}
            self._initial_cra = _copied_state(self.candidate_cra)
            self._snapshot_frozen()
            self.set_training(False)
            self.check_integrity()
        except BaseException:
            self.close()
            raise

    def _snapshot_frozen(self):
        modules = [self.candidate_pq.sharebn, self.donor_cra]
        if self.arm == 'head_only':
            modules.append(self.candidate_cra)
        self._frozen_snapshot = freeze_base([None, *modules])

    def parameters(self):
        """Exactly the full two shared heads, plus CRA in either joint arm."""
        modules = [self.candidate_pq.local_adapter, self.candidate_pq.global_adapter]
        if self.cra_trainable:
            modules.append(self.candidate_cra)
        return _unique_parameters(modules)

    def set_training(self, training):
        """Update head BN statistics during training, never frozen sharebn."""
        self._training = bool(training)
        # Do not call .train() on the entire PQA: its upstream BN must not drift.
        self.candidate_pq.eval()
        self.candidate_pq.local_adapter.train(self._training)
        self.candidate_pq.global_adapter.train(self._training)
        self.candidate_pq.sharebn.eval()
        self.candidate_cra.train(self._training and self.cra_trainable)
        self.donor_cra.eval()

    def candidate_state(self):
        """Checkpoint the candidate only; original H/CRA donors are referenced."""
        return dict(pq=_copied_state(self.candidate_pq), cra=_copied_state(self.candidate_cra))

    def load_candidate(self, saved):
        """Restore both head parameters and their BN buffers, checking frozen state."""
        if set(saved) != {'pq', 'cra'}:
            raise ValueError('Candidate payload belongs to another interface.')
        current = self.candidate_pq.state_dict()
        if set(saved['pq']) != set(current):
            raise ValueError('Candidate PQA checkpoint keys differ from the original interface.')
        frozen = {name: value for name, value in saved['pq'].items() if name.startswith('sharebn.')}
        if not _equal_state(frozen, self._initial_frozen_pq):
            raise ValueError('Candidate checkpoint changed frozen pre-head PQA normalization.')
        # State dictionaries contain aliases for each of the four shared uses.
        # Refuse contradictory alias tensors instead of accepting last-write wins.
        for prefix in ('local_adapter', 'global_adapter'):
            first = {name[len(prefix)+3:]: value for name, value in saved['pq'].items()
                     if name.startswith(prefix+'.0.')}
            for layer in (1, 2, 3):
                other = {name[len(prefix)+3:]: value for name, value in saved['pq'].items()
                         if name.startswith(f'{prefix}.{layer}.')}
                if not _equal_state(first, other):
                    raise ValueError('Checkpoint broke four-layer head sharing.')
        if self.arm == 'head_only' and not _equal_state(saved['cra'], self._initial_cra):
            raise ValueError('Head-only checkpoint changed its frozen CRA9.')
        self.candidate_pq.load_state_dict(saved['pq'], strict=True)
        self.candidate_cra.load_state_dict(saved['cra'], strict=True)
        # load_state_dict legitimately changes tensor versions even for equal
        # frozen values; refresh only after checking them against initialization.
        self._snapshot_frozen()
        self.set_training(self._training)
        self.check_integrity()

    def check_integrity(self, optimizer=None):
        """Verify donor/frozen state and the exact, nonduplicated optimizer scope."""
        for snapshot in self.state.snapshots:
            check_frozen(snapshot, optimizer)
        check_frozen(self._frozen_snapshot, optimizer)
        expected = {id(p) for p in self.parameters()}
        if any(not p.requires_grad for p in self.parameters()):
            raise RuntimeError('A complete candidate head or joint CRA remains frozen.')
        for parameter in self.candidate_pq.parameters():
            if id(parameter) not in expected and (parameter.requires_grad or parameter.grad is not None):
                raise RuntimeError('An upstream PQA parameter was unexpectedly trainable.')
        for heads in (self.candidate_pq.local_adapter, self.candidate_pq.global_adapter):
            if any(module.training != self._training for module in heads.modules()):
                raise RuntimeError('Complete PQA head training/eval modes diverged.')
        if optimizer is not None:
            actual = [id(p) for group in optimizer.param_groups for p in group['params']]
            if len(actual) != len(set(actual)) or set(actual) != expected:
                raise RuntimeError('Optimizer must contain each full-head/allowed-CRA parameter once.')
        return True

    def require_gradients(self):
        """Reject detached training in either complete head or the joint CRA."""
        groups = [('PQA local decoder', self.candidate_pq.local_adapter),
                  ('PQA global head', self.candidate_pq.global_adapter)]
        if self.cra_trainable:
            groups.append(('CRA', self.candidate_cra))
        for name, module in groups:
            parameters = _unique_parameters((module,))
            gradients = [p.grad for p in parameters if p.grad is not None]
            if (not gradients or not all(torch.isfinite(g).all() for g in gradients)
                    or not any(bool(torch.count_nonzero(g)) for g in gradients)):
                raise RuntimeError(name+' has no finite nonzero training gradient.')
        return True

    def check_epoch0_outputs(self, maps, scores):
        """Check the correct initial donor: warm CRA9 -> K; zero CRA -> H.

        O_dual still uses K's frozen image score in every arm. Only O_full's
        initial score changes donor when a newly zero-gated CRA restores H.
        At zero gates the convolution gradients may be zero on the first step;
        the CRA group is connected through its gates and is trained normally.
        """
        if self._epoch0_score is None:
            raise RuntimeError('Epoch0 validation requires an immediately preceding prediction.')
        if (not torch.equal(maps['O_dual'], maps[self.epoch0_map_condition])
                or not torch.equal(scores['O_full'], self._epoch0_score)):
            raise ValueError('Epoch0 candidate does not restore its '+self.epoch0_score_donor+' donor outputs.')
        if not torch.equal(scores['O_dual'], scores['K_dual']):
            raise ValueError('Epoch0 O_dual must retain the fixed K donor image score.')
        return True

    def train_forward(self, features, patches, pf, pp):
        """Differentiable four-branch supervision, with the unchanged 25% RMA mix.

        Inputs are already encoded: features [B,D], four patch tensors [B,L,D],
        pf [B,S,D], and four pp tensors [B,S,L,D]. The caller may encode CLIP
        under no_grad; this method must remain outside no_grad/infer_batch.
        """
        from rma_joint_utils import joint_forward
        if not torch.is_grad_enabled() or not self._training:
            raise RuntimeError('Candidate training requires gradients and training-mode complete heads.')
        adapters = (*self.state.adapters[:2], self.candidate_pq)
        before = self.candidate_hook.calls
        with self.candidate_hook.active(True):
            result = joint_forward(self.state.model, adapters, self.state.rma,
                                   features, patches, pf, pp)
        if self.candidate_hook.calls-before != 4:
            raise RuntimeError('Candidate CRA must process exactly four PQA feature layers.')
        if not all(value.requires_grad for value in result[0]['PQA']+result[1]['PQA']):
            raise RuntimeError('Complete PQA head training graph was detached.')
        return result

    def predict(self, features, patches, pf, pp, paths):
        """Shared encodings -> frozen K donors and two candidate output views.

        Returns maps [B,H,W] and scores [B] on CPU. O_dual and O_full alias the
        same 12.5%-ALIGN-smoothed candidate map; O_dual aliases the original K
        image score. O_full recomputes .75*SE25 + .25*G0 with the updated heads.
        RMA's native global score remains excluded, as in H/K.
        """
        from fusion_ablation import infer_batch
        from h_inference import select_score
        from rma_fixed_fusion_utils import gated_output
        from rma_output_ablation_utils import route_outputs
        prior_training = self._training
        self.set_training(False)
        shared = (features, pf, *patches, *pp)
        versions = [value._version for value in shared]
        try:
            with torch.no_grad():
                global_logits, local_logits = self.state.rma(patches, pp)

                def evaluate_path(pq, hook, enabled):
                    before = hook.calls
                    with hook.active(enabled):
                        old, maps, scores, _, _, native, extra = infer_batch(
                            self.state.config, features, patches, pf, pp,
                            *self.state.adapters[:2], pq, self.state.text, paths)
                    if hook.calls-before != (4 if enabled else 0):
                        raise RuntimeError('Incorrect CRA layer coverage during prediction.')
                    raw, routed, scored, _ = route_outputs(
                        old, maps, scores, native, extra, global_logits,
                        local_logits, self.state.config.sigma)
                    _, localization, _, _ = gated_output(
                        old, native, extra, local_logits, None, .125,
                        self.state.config.sigma,
                        (raw['G0_L1'], routed['G0_L1'], scored['G0_L1']))
                    image_score = select_score(scored['G0_L1'], native.detach().cpu(), 'H')
                    return localization, image_score, extra['ALIGN']

                original_pq = self.state.adapters[2]
                h_map, h_score, alignment = evaluate_path(original_pq, self.donor_hook, False)
                k_map, k_score, k_alignment = evaluate_path(original_pq, self.donor_hook, True)
                new_map, new_score, new_alignment = evaluate_path(
                    self.candidate_pq, self.candidate_hook, True)
                if not torch.equal(alignment, k_alignment) or not torch.equal(alignment, new_alignment):
                    raise RuntimeError('CRA/head adaptation changed the frozen reference ALIGN path.')
                maps = dict(K_dual=h_map, K_original_local=k_map,
                            O_dual=new_map, O_full=new_map)
                scores = dict(K_dual=k_score, K_original_local=k_score,
                              O_dual=k_score, O_full=new_score)
                self._epoch0_score = h_score if self.arm == 'fresh_joint' else k_score
                if any(not value.isfinite().all() for value in (*maps.values(), *scores.values())):
                    raise ValueError('Nonfinite experiment O map or image score.')
                if any(value.shape != h_map.shape for value in maps.values()):
                    raise ValueError('Candidate localization shapes differ from the donor.')
                if any(value.shape != k_score.shape for value in scores.values()):
                    raise ValueError('Candidate image-score shapes differ from the donor.')
            if versions != [value._version for value in shared]:
                raise RuntimeError('Candidate prediction mutated the shared CLIP feature tensors.')
            return maps, scores
        finally:
            self.set_training(prior_training)

    def close(self):
        """Remove only this engine's hooks; donors/candidate weights stay local."""
        for name in ('candidate_hook', 'donor_hook'):
            hook = getattr(self, name, None)
            if hook is not None:
                hook.close()
                setattr(self, name, None)
