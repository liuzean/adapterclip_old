"""CPU toy checks for the complete-head control and all-five training scopes."""
import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'models_test'))

import pqa_training_routes_model as implementation
from cra_model import ContextResidualAggregation
from rma_joint_utils import encode_learned_text
from rma_utils import freeze_base


class ToyClip(nn.Module):
    def __init__(self):
        super().__init__()
        self.text=nn.Linear(4,4,bias=False)
        self.text_calls=0

    def encode_text_learn(self,prompts,tokens):
        self.text_calls+=1
        return self.text(prompts)


class ToyText(nn.Module):
    def __init__(self):
        super().__init__()
        self.context=nn.Parameter(torch.randn(2,4))
        self.static_text_features=torch.tensor([[1.,.2,.3,.5],[.4,1.,.7,.1]])

    def forward(self):
        return self.context,torch.zeros((2,1),dtype=torch.long)

    def compute_global_local_score(self,features,patches,text):
        global_=features@text.T
        pixels=torch.einsum('bchw,kc->bkhw',patches[-1],text).softmax(1)
        return global_,pixels


class ToyVisual(nn.Module):
    def __init__(self):
        super().__init__()
        self.projection=nn.Linear(4,4)
        self.local=nn.Conv2d(4,2,1)

    def forward(self,features,patches,text):
        return self.projection(features)@text.T,self.local(patches[-1]).softmax(1)


class ToyPQ(nn.Module):
    def __init__(self):
        super().__init__()
        self.context=True
        self.sharebn=nn.ModuleList([nn.BatchNorm2d(4) for _ in range(4)])
        local=nn.Sequential(nn.Conv2d(4,4,1),nn.BatchNorm2d(4),nn.Tanh(),nn.Conv2d(4,2,1))
        global_=nn.Sequential(nn.Linear(4,4),nn.BatchNorm1d(4),nn.Tanh(),nn.Linear(4,2))
        self.local_adapter=nn.ModuleList([local]*4)
        self.global_adapter=nn.ModuleList([global_]*4)

    def forward(self,features,patches,pf,pp):
        globals_,pixels,align=[],[],[]
        for layer,(query,reference) in enumerate(zip(patches,pp)):
            align.append(.2+(query-reference).abs().mean(1,keepdim=True))
            compared=self.sharebn[layer](query+(query-reference).abs())
            pixels.append(self.local_adapter[layer](compared).softmax(1))
            globals_.append(self.global_adapter[layer](compared.mean((2,3))))
        return globals_,pixels,align


class ToyRMA(nn.Module):
    def __init__(self):
        super().__init__()
        self.local=nn.Conv2d(4,2,1)
        self.global_=nn.Linear(4,2)
        self.spec=dict(input_dim=4,hidden_dim=8,top_k=2,image_size=2,chunk=1,matching='learned')

    def forward(self,patches,pp):
        features=torch.stack(patches).mean(0)
        return self.global_(features.mean((2,3))),self.local(features)


def features():
    query=torch.linspace(-1.,1.,16).reshape(4,4)
    base=torch.linspace(-1.4,1.7,64).reshape(4,4,2,2)
    patches=[base+layer*.04 for layer in range(4)]
    references=[base.flip(-1)+layer*.01 for layer in range(4)]
    return query,patches,query[:,None],references


def new_provider():
    with torch.random.fork_rng(devices=[]):
        torch.set_rng_state(torch.Generator(device='cpu').manual_seed(3).get_state())
        clip=ToyClip().eval().requires_grad_(False)
        adapters=(ToyText(),ToyVisual(),ToyPQ())
        rma=ToyRMA()
        for module in (*adapters,rma):module.eval().requires_grad_(False)
        state=SimpleNamespace(model=clip,adapters=adapters,rma=rma,device='cpu',
            config=SimpleNamespace(image_size=2,sigma=4,features_list=[6,12,18,24]))
        state.snapshots=(freeze_base([None,clip,*adapters]),freeze_base([None,rma]))
        with torch.no_grad():state.text=encode_learned_text(clip,adapters[0])
        return state


def fresh_toy(state,spec):
    with torch.random.fork_rng(devices=[]):
        torch.set_rng_state(torch.Generator(device='cpu').manual_seed(10).get_state())
        return (ToyText(),ToyVisual(),ToyPQ()),ToyRMA(),ContextResidualAggregation(dim=4,layers=4)


def copied(module):
    return {name:value.clone() for name,value in module.state_dict().items()}


def equal(left,right):
    return left.keys()==right.keys() and all(torch.equal(left[name],right[name]) for name in left)


class TrainingRouteEngineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def engine(self,route):
        provider=new_provider()
        with patch.object(implementation,'_new_five_modules',fresh_toy):
            engine=implementation.TrainingRouteEngine(provider,route)
        self.addCleanup(engine.close)
        return engine

    def step(self,engine):
        engine.set_training(True)
        optimizer=torch.optim.AdamW(engine.parameters(),lr=.003)
        engine.check_integrity(optimizer)
        globals_,pixels,raw=engine.train_forward(*features())
        loss=sum(value.square().mean() for group in globals_.values() for value in group)
        loss+=sum(value[:,1].square().mean() for group in pixels.values() for value in group)+raw.square().mean()
        loss.backward()
        engine.require_gradients()
        optimizer.step();optimizer.zero_grad(set_to_none=True)
        engine.check_integrity(optimizer)
        return optimizer

    def test_head_control_updates_complete_heads_and_preserves_all_frozen_tensors(self):
        engine=self.engine('head_control')
        pq=copied(engine.candidate_pq);provider=copied(engine.state.adapters[2])
        self.assertTrue(engine.check_initialization())
        self.assertTrue(engine.check_epoch0_outputs(*features(),paths=['a','b','c','d']))
        self.step(engine)
        self.assertTrue(equal(provider,engine.state.adapters[2].state_dict()))
        self.assertTrue(all(torch.equal(value,engine.candidate_pq.state_dict()[name])
                            for name,value in pq.items() if name.startswith('sharebn.')))
        self.assertTrue(any(not torch.equal(value,engine.candidate_pq.state_dict()[name])
                            for name,value in pq.items() if name.startswith('local_adapter.')))
        self.assertTrue(any(not torch.equal(value,engine.candidate_pq.state_dict()[name])
                            for name,value in pq.items() if name.startswith('global_adapter.')))
        self.assertIsNone(engine.cra)
        self.assertFalse(any(module.training for module in engine.candidate_pq.sharebn.modules()))

    def test_five_modules_receive_gradients_and_text_is_recomputed_per_training_batch(self):
        engine=self.engine('five_scratch')
        provider=[copied(module) for module in (*engine.state.adapters,engine.state.rma)]
        before=[copied(module) for module in (*engine.adapters,engine.rma,engine.cra)]
        calls=engine.state.model.text_calls
        self.assertTrue(engine.check_epoch0_outputs(*features(),paths=['a','b','c','d']))
        self.step(engine)
        self.assertGreater(engine.state.model.text_calls,calls)
        for old,module in zip(before,(*engine.adapters,engine.rma,engine.cra)):
            self.assertTrue(any(not torch.equal(value,module.state_dict()[name]) for name,value in old.items()))
        for old,module in zip(provider,(*engine.state.adapters,engine.state.rma)):
            self.assertTrue(equal(old,module.state_dict()))
        self.assertTrue(all(module.training for module in engine.candidate_pq.sharebn.modules()))
        self.assertTrue(all(parameter.grad is None for parameter in engine.state.model.parameters()))

    def test_checkpoint_roundtrip_and_route_cross_load_guard(self):
        for route in ('head_control','five_scratch'):
            engine=self.engine(route);optimizer=self.step(engine)
            saved=engine.candidate_state()
            target=self.engine(route);target.load_candidate(saved)
            target_optimizer=torch.optim.AdamW(target.parameters(),lr=.003)
            target_optimizer.load_state_dict(optimizer.state_dict())
            target.check_integrity(target_optimizer)
            restored=target.candidate_state()
            self.assertEqual(saved['route'],restored['route'])
            for name in saved.keys()-{'route'}:self.assertTrue(equal(saved[name],restored[name]))
            wrong=self.engine('five_scratch' if route=='head_control' else 'head_control')
            with self.assertRaisesRegex(ValueError,'another training route'):wrong.load_candidate(saved)

    def test_head_checkpoint_cannot_change_input_bn_or_shared_head_alias(self):
        engine=self.engine('head_control');saved=engine.candidate_state()
        changed=copy.deepcopy(saved);changed['pq']['sharebn.0.running_mean'][0]+=1
        with self.assertRaisesRegex(ValueError,'frozen input normalization'):engine.load_candidate(changed)
        changed=copy.deepcopy(saved);changed['pq']['local_adapter.1.0.weight'][0]+=1
        with self.assertRaisesRegex(ValueError,'conflicting tensors'):engine.load_candidate(changed)

    def test_optimizer_rejects_partial_scope_and_epoch0_rejects_updated_candidate(self):
        engine=self.engine('five_scratch')
        partial=torch.optim.AdamW(engine.candidate_pq.local_adapter[0].parameters(),lr=.001)
        with self.assertRaisesRegex(RuntimeError,'each requested'):engine.check_integrity(partial)
        self.step(engine);engine.set_training(False)
        with self.assertRaisesRegex(RuntimeError,'fresh zero-gated CRA|recorded initialization'):
            engine.check_epoch0_outputs(*features(),paths=['a','b','c','d'])

    def test_real_fresh_constructors_share_only_fixed_clip_constants_and_preserve_rng(self):
        class TokenEmbedding(nn.Module):
            def __init__(self):
                super().__init__()
                self.weight=nn.Parameter(torch.linspace(-.1,.1,768).reshape(1,768),requires_grad=False)

            def forward(self,tokens):
                return torch.nn.functional.embedding(tokens.remainder(1),self.weight)

        clip=SimpleNamespace(token_embedding=TokenEmbedding(),ln_final=SimpleNamespace(weight=torch.zeros(768)),
            transformer=SimpleNamespace(get_cast_dtype=lambda:torch.float32))
        static=torch.linspace(-1,1,1536).reshape(2,768)
        provider=SimpleNamespace(model=clip,device='cpu',adapters=(SimpleNamespace(static_text_features=static),),
            config=SimpleNamespace(image_size=518,n_ctx=12,vl_reduction=4,pq_context=True,pq_mid_dim=128))
        spec=dict(input_dim=768,hidden_dim=128,top_k=8,image_size=518,chunk=128,matching='learned')
        before=torch.get_rng_state().clone();tokens_before=clip.token_embedding.weight.clone()
        with patch.object(torch,'load',side_effect=AssertionError('Fresh construction must not load a checkpoint')):
            first=implementation._new_five_modules(provider,spec)
            second=implementation._new_five_modules(provider,spec)
        self.assertTrue(torch.equal(before,torch.get_rng_state()))
        self.assertTrue(torch.equal(tokens_before,clip.token_embedding.weight))
        left=(*first[0],*first[1:]);right=(*second[0],*second[1:])
        self.assertEqual(len(left),5)
        for a,b in zip(left,right):
            self.assertTrue(equal(a.state_dict(),b.state_dict()))
            self.assertFalse({id(p) for p in a.parameters()} & {id(p) for p in b.parameters()})
        self.assertEqual(first[0][0].static_text_features.data_ptr(),static.data_ptr())
        self.assertEqual(torch.count_nonzero(first[2].gates),0)
        self.assertEqual(first[0][2].sharebn[0].num_features,768)

    def test_real_modules_interoperate_train_predict_and_reload_at_all_shots(self):
        """Real 768-D adapter code, small 4x4 patch grid and frozen fake CLIP.

        Only the text/image encoder and input tensors are synthetic: the VA,
        TA, entire PQA, RMA, CRA, losses and final fusion code are unmodified.
        """
        from rma_joint_utils import joint_losses
        from adaptcliplib import FocalLoss,BinaryDiceLoss
        from pqa_training_routes_test import _load_candidate
        from pqa_training_routes_utils import FORMAT,SETTINGS,INITIALIZATIONS
        from pqa_cra_joint_train import state_digest
        from rma_utils import digest

        class TokenEmbedding(nn.Module):
            def __init__(self):
                super().__init__()
                self.weight=nn.Parameter(torch.linspace(-.1,.1,768).reshape(1,768))
            def forward(self,tokens):
                return torch.nn.functional.embedding(tokens.remainder(1),self.weight)

        class FrozenTextEncoder(nn.Module):
            def __init__(self):
                super().__init__()
                self.token_embedding=TokenEmbedding()
                self.ln_final=nn.LayerNorm(768)
                self.transformer=SimpleNamespace(get_cast_dtype=lambda:torch.float32)
            def encode_text_learn(self,prompts,tokens):
                return self.ln_final(prompts.mean(1))

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(12)
            clip=FrozenTextEncoder().eval().requires_grad_(False)
            config=SimpleNamespace(image_size=56,n_ctx=12,vl_reduction=4,pq_context=True,
                pq_mid_dim=128,features_list=[6,12,18,24],sigma=4)
            stub=SimpleNamespace(model=clip,device='cpu',config=config,
                adapters=(SimpleNamespace(static_text_features=torch.randn(2,768)),))
            spec=dict(input_dim=768,hidden_dim=16,top_k=8,image_size=56,chunk=8,matching='learned')
            adapters,rma,_=implementation._new_five_modules(stub,spec)
            for module in (*adapters,rma):module.eval().requires_grad_(False)
            state=SimpleNamespace(model=clip,device='cpu',config=config,adapters=adapters,rma=rma)
            state.snapshots=(freeze_base([None,clip,*adapters]),freeze_base([None,rma]))
            with torch.no_grad():state.text=encode_learned_text(clip,adapters[0])
            query=torch.randn(2,768)
            patches=[torch.randn(2,17,768) for _ in range(4)]
            labels=torch.tensor([0,1])
            masks=torch.zeros(2,56,56);masks[1,16:40,16:40]=1
            for route in ('head_control','five_scratch'):
                with self.subTest(route=route):
                    engine=implementation.TrainingRouteEngine(state,route)
                    self.addCleanup(engine.close)
                    initial_sha=state_digest(engine.candidate_state())
                    optimizer=torch.optim.AdamW(engine.parameters(),lr=1e-4)
                    for shot in (1,2,4):
                        pf=torch.randn(2,shot,768)
                        pp=[torch.randn(2,shot,17,768) for _ in range(4)]
                        if shot==1:
                            self.assertTrue(engine.check_epoch0_outputs(query,patches,pf,pp,['a','b']))
                        engine.set_training(True)
                        optimizer.zero_grad(set_to_none=True)
                        globals_,pixels,raw=engine.train_forward(query,patches,pf,pp)
                        self.assertEqual(set(globals_),{'VA','TA','PQA','RMA'})
                        loss,_=joint_losses(globals_,pixels,raw,labels,masks,FocalLoss(),BinaryDiceLoss(),1.)
                        self.assertTrue(bool(torch.isfinite(loss)))
                        loss.backward();engine.require_gradients();optimizer.step()
                        optimizer.zero_grad(set_to_none=True)
                        engine.set_training(False);engine.check_integrity(optimizer)
                        pixel,score=engine.predict(query,patches,pf,pp,['a','b'])
                        self.assertEqual(pixel.shape,(2,56,56));self.assertEqual(score.shape,(2,))
                        saved=engine.candidate_state()
                        engine.load_candidate(saved)
                        restored=engine.predict(query,patches,pf,pp,['a','b'])
                        self.assertTrue(torch.equal(pixel,restored[0]))
                        self.assertTrue(torch.equal(score,restored[1]))
                    base=ROOT/'results/pqa_training_routes_development/20261118/model_unit_temp'
                    base.mkdir(parents=True,exist_ok=True)
                    with tempfile.TemporaryDirectory(dir=base) as temporary:
                        weight=Path(temporary)/'best.pth'
                        payload=dict(format=FORMAT,route=route,epoch=15,settings=SETTINGS,
                            campaign_sha256='synthetic',initial_state_sha256=initial_sha,
                            initialization=INITIALIZATIONS[route],model_spec=spec,
                            engine_initialization=engine.initialization_metadata,candidate=engine.candidate_state())
                        torch.save(payload,weight)
                        plan=json.loads(json.dumps(dict(rma_spec=spec,initialization=INITIALIZATIONS[route],
                            weight=dict(path=str(weight),sha256=digest(weight),epoch=15,
                                campaign_sha256='synthetic',initial_state_sha256=initial_sha))))
                        target=_load_candidate(state,route,plan)
                        self.addCleanup(target.close)
                        deployed=target.predict(query,patches,pf,pp,['a','b'])
                        self.assertTrue(torch.equal(pixel,deployed[0]))
                        self.assertTrue(torch.equal(score,deployed[1]))

    def test_epoch0_recomputed_predictions_tolerate_rounding_but_reject_real_changes(self):
        engine=self.engine('head_control')
        paths=['a','b','c','d']
        pixel,score=engine.predict(*features(),paths)
        self.assertTrue(engine.check_epoch0_outputs(*features(),paths,
            actual_map=pixel+1e-7,actual_score=score+1e-7))
        with self.assertRaisesRegex(RuntimeError,'Epoch0 output differs'):
            engine.check_epoch0_outputs(*features(),paths,actual_map=pixel+.01,actual_score=score)


if __name__=='__main__':unittest.main()
