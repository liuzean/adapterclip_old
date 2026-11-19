"""Independent candidate models for a complete-head control and five-module training.

Both candidates share one frozen CLIP with the unchanged H14 output provider.
They own their trainable tensors and never load their state into that provider.
"""
import copy
from types import SimpleNamespace

import torch

from cra_model import ContextResidualAggregation, PQAResidualHook
from pqa_cra_joint_model import _copied_state, _equal_state, _unique_parameters
from rma_joint_utils import ADAPTER_KEYS, encode_learned_text, joint_forward
from rma_utils import check_frozen, freeze_base
from pqa_training_routes_utils import prediction_tensors_close


ROUTES=('head_control','five_scratch')


def _new_five_modules(state, model_spec):
    """Create five modules from a local seed without cloning the CLIP encoder.

    TextualAdapter only needs fixed token embeddings during construction. Its
    CPU constructor receives a small proxy that evaluates the shared frozen
    token embedding on its original device and returns those constants to CPU.
    All learnable contexts, visual/PQA weights, RMA weights and CRA are new.
    """
    from adaptcliplib import TextualAdapter, VisualAdapter, PQAdapter
    from rma_model import ReferenceMatchingAdapter

    model,config=state.model,state.config
    devices=list(range(torch.cuda.device_count())) if torch.device(state.device).type=='cuda' else []
    with torch.random.fork_rng(devices=devices):
        torch.set_rng_state(torch.Generator(device='cpu').manual_seed(10).get_state())
        for index in devices:
            local=torch.Generator(device=f'cuda:{index}').manual_seed(10)
            torch.cuda.set_rng_state(local.get_state(),index)

        def token_embedding(tokens):
            with torch.no_grad():
                return model.token_embedding(tokens.to(model.token_embedding.weight.device)).detach().cpu()

        clip_proxy=SimpleNamespace(transformer=model.transformer,ln_final=model.ln_final,
                                   token_embedding=token_embedding)
        textual=TextualAdapter(clip_proxy,config.image_size,config.n_ctx)
        visual=VisualAdapter(config.image_size,14,input_dim=768,reduction=config.vl_reduction)
        pq=PQAdapter(config.image_size,14,context=config.pq_context,input_dim=768,
                     mid_dim=config.pq_mid_dim,layers_num=4)
        rma=ReferenceMatchingAdapter(**model_spec)
        cra=ContextResidualAggregation(dim=768,layers=4,kernel=3)
    adapters=(textual,visual,pq)
    for module in (*adapters,rma,cra):
        module.to(state.device)
    # These fixed prompts and the frozen CLIP are the same for both routes.
    # The learnable prompt path is recomputed by joint_forward during training.
    textual.static_text_features=state.adapters[0].static_text_features.detach()
    return adapters,rma,cra


def _check_shared_heads(pq, saved=None):
    """Keep all four PQA uses tied to one complete local/global prediction head."""
    for prefix in ('local_adapter','global_adapter'):
        heads=getattr(pq,prefix)
        if len(heads)!=4 or any(head is not heads[0] for head in heads):
            raise ValueError('Four PQA layers must retain their shared complete prediction heads.')
        if saved is None:
            continue
        first={name[len(prefix)+3:]:value for name,value in saved.items() if name.startswith(prefix+'.0.')}
        for layer in (1,2,3):
            other={name[len(prefix)+3:]:value for name,value in saved.items() if name.startswith(f'{prefix}.{layer}.')}
            if not _equal_state(first,other):
                raise ValueError('Saved PQA head aliases contain conflicting tensors.')


class TrainingRouteEngine:
    """Own the requested candidate while sharing immutable image features.

    Args:
        state: H14 provider from h_inference.load_model, including one frozen
            CLIP, the normal-reference feature bank and dataset loader.
        route: head_control or five_scratch.
        model_spec: RMA constructor settings; defaults to the H14 specification.

    Encoded inputs are query [B,D], four patch [B,1+L,D], reference [B,S,D]
    and four reference patch [B,S,1+L,D] tensors. predict returns a CPU final
    localization map [B,H,W] and its candidate's complete image score [B].
    """
    def __init__(self,state,route,model_spec=None):
        if route not in ROUTES:
            raise ValueError('Unknown complete-head/five-module training route.')
        self.state,self.route=state,route
        self._training=False
        self._text_cache=None
        self.cra=self.hook=None
        original_pq=state.adapters[2]
        if any(module._forward_pre_hooks for module in original_pq.sharebn):
            raise ValueError('Construct the candidate before installing a historical CRA donor hook.')
        self.model_spec=dict(model_spec if model_spec is not None else state.rma.spec)
        if self.model_spec.get('matching','learned')!='learned':
            raise ValueError('These routes use the existing learned RMA matching protocol.')
        try:
            if route=='head_control':
                self.candidate_pq=copy.deepcopy(original_pq).eval().requires_grad_(False)
                for heads in (self.candidate_pq.local_adapter,self.candidate_pq.global_adapter):
                    heads.requires_grad_(True)
                self.adapters=(*state.adapters[:2],self.candidate_pq)
                self.rma=state.rma
                self._candidate_frozen=freeze_base([None,self.candidate_pq.sharebn])
                self._initial_frozen_pq={name:value for name,value in _copied_state(self.candidate_pq).items()
                                         if name.startswith('sharebn.')}
            else:
                self.adapters,self.rma,self.cra=_new_five_modules(state,self.model_spec)
                self.candidate_pq=self.adapters[2]
                for module in (*self.adapters,self.rma,self.cra):
                    module.requires_grad_(True)
                self.hook=PQAResidualHook(self.candidate_pq,self.cra)
                self._candidate_frozen=None
                self._initial_frozen_pq=None
            _check_shared_heads(self.candidate_pq)
            self.initialization_metadata=dict(route=route,seed=10,clip_frozen=True,
                adapter_initialization='H14 complete PQA heads' if route=='head_control' else 'fresh TA VA PQA RMA CRA from local seed10',
                head_initialization='H14' if route=='head_control' else 'fresh',
                cra_enabled=self.cra is not None,
                sharebn_trainable=route=='five_scratch',
                complete_local_head=True,complete_global_head=True,rma_spec=self.model_spec,
                shared_pretrained_CLIP=True,learned_text_recomputed_each_training_batch=True,
                fixed_static_text_reused=True)
            from pqa_cra_joint_train import state_digest
            self._initial_state_sha256=state_digest(self.candidate_state())
            self._static_text_version=self.adapters[0].static_text_features._version
            self.set_training(False)
            self.check_initialization()
            self.check_integrity()
        except BaseException:
            self.close()
            raise

    def parameters(self):
        """Unique optimizer tensors for the complete requested training scope."""
        modules=(self.candidate_pq.local_adapter,self.candidate_pq.global_adapter) if self.route=='head_control' else (*self.adapters,self.rma,self.cra)
        return _unique_parameters(modules)

    def set_training(self,training):
        """Train candidate normalization only in the declared modules."""
        training=bool(training)
        if training or self._training!=training:
            self._text_cache=None
        self._training=training
        self.state.model.eval()
        if self.route=='head_control':
            self.candidate_pq.eval()
            self.candidate_pq.local_adapter.train(training)
            self.candidate_pq.global_adapter.train(training)
            self.candidate_pq.sharebn.eval()
        else:
            for module in (*self.adapters,self.rma,self.cra):
                module.train(training)

    def candidate_state(self):
        """Save CPU copies, including every candidate running buffer."""
        if self.route=='head_control':
            return dict(route=self.route,pq=_copied_state(self.candidate_pq))
        return dict(route=self.route,
                    **{name:_copied_state(module) for name,module in zip(ADAPTER_KEYS,self.adapters)},
                    rma=_copied_state(self.rma),cra=_copied_state(self.cra))

    def load_candidate(self,saved):
        """Load only this route's candidate and reject changed frozen inputs."""
        expected={'route','pq'} if self.route=='head_control' else {'route',*ADAPTER_KEYS,'rma','cra'}
        if set(saved)!=expected or saved['route']!=self.route:
            raise ValueError('Candidate checkpoint belongs to another training route.')
        pq_state=saved['pq' if self.route=='head_control' else 'pq_learner']
        _check_shared_heads(self.candidate_pq,pq_state)
        if self.route=='head_control':
            frozen={name:value for name,value in pq_state.items() if name.startswith('sharebn.')}
            if not _equal_state(frozen,self._initial_frozen_pq):
                raise ValueError('Head-control checkpoint changed its frozen input normalization.')
            self.candidate_pq.load_state_dict(pq_state,strict=True)
            self._candidate_frozen=freeze_base([None,self.candidate_pq.sharebn])
        else:
            for name,module in zip(ADAPTER_KEYS,self.adapters):
                module.load_state_dict(saved[name],strict=True)
            self.rma.load_state_dict(saved['rma'],strict=True)
            self.cra.load_state_dict(saved['cra'],strict=True)
        self._text_cache=None
        self.set_training(self._training)
        self.check_integrity()

    def check_initialization(self):
        """Check initial structure and tensor identities before any update."""
        _check_shared_heads(self.candidate_pq)
        if self.route=='head_control':
            if self.cra is not None or self.hook is not None:
                raise RuntimeError('Head control must have the CRA path disabled.')
            if not _equal_state(self.candidate_pq.state_dict(),self.state.adapters[2].state_dict()):
                raise RuntimeError('Head control must inherit the complete H14 PQA.')
        else:
            if self.cra is None or self.hook is None or bool(torch.count_nonzero(self.cra.gates)):
                raise RuntimeError('Five-module training must start with a fresh zero-gated CRA.')
            for candidate,provider in zip((*self.adapters,self.rma),(*self.state.adapters,self.state.rma)):
                if {id(p) for p in candidate.parameters()} & {id(p) for p in provider.parameters()}:
                    raise RuntimeError('Fresh candidate shares adapter weights with the fixed provider.')
        return True

    def check_integrity(self,optimizer=None):
        """Validate frozen CLIP/providers and exact optimizer membership."""
        for snapshot in self.state.snapshots:
            check_frozen(snapshot,optimizer)
        if self._candidate_frozen is not None:
            check_frozen(self._candidate_frozen,optimizer)
        expected={id(p) for p in self.parameters()}
        if not expected or any(not p.requires_grad for p in self.parameters()):
            raise RuntimeError('A requested complete training module remains frozen.')
        allowed=(self.candidate_pq.local_adapter,self.candidate_pq.global_adapter) if self.route=='head_control' else (*self.adapters,self.rma,self.cra)
        if any(module.training!=self._training for group in allowed for module in group.modules()):
            raise RuntimeError('Candidate training/evaluation modes differ from the declared scope.')
        if self.route=='head_control' and any(id(p) not in expected and p.requires_grad for p in self.candidate_pq.parameters()):
            raise RuntimeError('Head control trained an upstream PQA parameter.')
        if self.adapters[0].static_text_features._version!=self._static_text_version:
            raise RuntimeError('Fixed static text features were modified.')
        _check_shared_heads(self.candidate_pq)
        if optimizer is not None:
            actual=[id(p) for group in optimizer.param_groups for p in group['params']]
            if len(actual)!=len(set(actual)) or set(actual)!=expected:
                raise RuntimeError('Optimizer must include each requested candidate parameter once.')
        return True

    def require_gradients(self):
        """Reject detached heads, prompts, RMA or CRA during joint learning."""
        groups=[('complete PQA local decoder',self.candidate_pq.local_adapter),
                ('complete PQA global head',self.candidate_pq.global_adapter)]
        if self.route=='five_scratch':
            groups=[('TA',self.adapters[0]),('VA',self.adapters[1]),
                    ('PQA input normalization',self.candidate_pq.sharebn),*groups,
                    ('RMA',self.rma),('CRA',self.cra)]
        for name,module in groups:
            gradients=[p.grad for p in _unique_parameters((module,)) if p.grad is not None]
            if (not gradients or not all(torch.isfinite(value).all() for value in gradients)
                    or not any(bool(torch.count_nonzero(value)) for value in gradients)):
                raise RuntimeError(name+' has no finite nonzero training gradient.')
        return True

    def train_forward(self,features,patches,pf,pp):
        """Differentiate through every requested module after frozen CLIP encoding."""
        if not self._training or not torch.is_grad_enabled():
            raise RuntimeError('Candidate training requires gradients and training mode.')
        before=self.hook.calls if self.hook is not None else None
        result=joint_forward(self.state.model,self.adapters,self.rma,features,patches,pf,pp)
        if self.hook is not None and self.hook.calls-before!=4:
            raise RuntimeError('CRA must process all four PQA layers during training.')
        if any(not value.requires_grad for value in result[0]['PQA']+result[1]['PQA']):
            raise RuntimeError('The complete PQA prediction heads were detached.')
        return result

    def _learned_text(self):
        if self.route=='head_control':
            return self.state.text
        if self._text_cache is None:
            self._text_cache=encode_learned_text(self.state.model,self.adapters[0]).detach()
        return self._text_cache

    def _predict_path(self,adapters,rma,text,features,patches,pf,pp,paths,*,cra_enabled=True):
        from fusion_ablation import infer_batch
        from h_inference import select_score
        from rma_fixed_fusion_utils import gated_output
        from rma_output_ablation_utils import route_outputs
        from contextlib import nullcontext

        before=self.hook.calls if self.hook is not None else None
        context=self.hook.active(cra_enabled) if self.hook is not None and adapters[2] is self.candidate_pq else nullcontext()
        with context:
            old,maps,scores,_,_,native,extra=infer_batch(self.state.config,features,patches,pf,pp,
                *adapters,text,paths)
        if self.hook is not None and adapters[2] is self.candidate_pq:
            if self.hook.calls-before!=(4 if cra_enabled else 0):
                raise RuntimeError('CRA evaluation coverage differs from the declared path.')
        global_logits,local_logits=rma(patches,pp)
        raw,routed,scored,_=route_outputs(old,maps,scores,native,extra,global_logits,local_logits,self.state.config.sigma)
        _,localization,_,_=gated_output(old,native,extra,local_logits,None,.125,self.state.config.sigma,
            (raw['G0_L1'],routed['G0_L1'],scored['G0_L1']))
        image=select_score(scored['G0_L1'],native.detach().cpu(),'H')
        return localization,image

    def predict(self,features,patches,pf,pp,paths):
        """Return this candidate's H-formula score and complete final local map."""
        prior=self._training
        self.set_training(False)
        tensors=(features,pf,*patches,*pp)
        versions=[tensor._version for tensor in tensors]
        try:
            with torch.no_grad():
                result=self._predict_path(self.adapters,self.rma,self._learned_text(),features,patches,pf,pp,paths)
                local,image=result
                if not torch.isfinite(local).all() or not torch.isfinite(image).all():
                    raise ValueError('Candidate predictions contain NaN or Inf.')
                if local.ndim!=3 or image.shape!=(local.shape[0],):
                    raise ValueError('Candidate predictions require [B,H,W] map and [B] score.')
            if versions!=[tensor._version for tensor in tensors]:
                raise RuntimeError('Candidate prediction changed shared CLIP feature tensors.')
            return result
        finally:
            self.set_training(prior)

    def check_epoch0_outputs(self,features,patches,pf,pp,paths,actual_map=None,actual_score=None):
        """Verify actual epoch0 equivalence using the same encoded source batch."""
        if self._training:
            raise RuntimeError('Epoch0 output checks require evaluation mode.')
        self.check_initialization()
        from pqa_cra_joint_train import state_digest
        if state_digest(self.candidate_state())!=self._initial_state_sha256:
            raise RuntimeError('Epoch0 candidate tensors differ from their recorded initialization.')
        with torch.no_grad():
            if actual_map is None or actual_score is None:
                actual_map,actual_score=self.predict(features,patches,pf,pp,paths)
            if self.route=='head_control':
                if any(module._forward_pre_hooks for module in self.state.adapters[2].sharebn):
                    raise RuntimeError('Check head-control epoch0 before installing a CRA donor hook.')
                reference=self._predict_path(self.state.adapters,self.state.rma,self.state.text,
                                            features,patches,pf,pp,paths)
            else:
                reference=self._predict_path(self.adapters,self.rma,self._learned_text(),
                                            features,patches,pf,pp,paths,cra_enabled=False)
            if not prediction_tensors_close(actual_map,reference[0]) or not prediction_tensors_close(actual_score,reference[1]):
                raise RuntimeError('Epoch0 output differs from its H14 or zero-CRA reference.')
        return True

    def close(self):
        """Release this candidate's hook without changing providers or files."""
        if self.hook is not None:
            self.hook.close()
            self.hook=None
        self._text_cache=None
