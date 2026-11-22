"""CPU routing/gradient tests; no CLIP, real datasets or CUDA execution."""
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'models_test'))


class GlobalRouteModelTests(unittest.TestCase):
    def setUp(self):
        import torch
        import pqa_cra_joint_model as original
        import rma_joint_utils
        from cra_model import ContextResidualAggregation,PQAResidualHook
        from cra_global_route_model import GlobalCRAPaths
        from rma_utils import freeze_base
        self.torch=torch
        class ToyPQ(torch.nn.Module):
            def __init__(self):
                super().__init__();self.context=True
                self.sharebn=torch.nn.ModuleList([torch.nn.BatchNorm2d(4) for _ in range(4)])
                local=torch.nn.Sequential(torch.nn.Conv2d(4,4,1),torch.nn.BatchNorm2d(4),torch.nn.Tanh(),torch.nn.Conv2d(4,2,1))
                global_=torch.nn.Sequential(torch.nn.Linear(4,4),torch.nn.BatchNorm1d(4),torch.nn.Tanh(),torch.nn.Linear(4,2))
                self.local_adapter=torch.nn.ModuleList([local]*4);self.global_adapter=torch.nn.ModuleList([global_]*4)
            def forward(self,features,patches,pf,pp):
                g,p,a=[],[],[]
                for i,(q,r) in enumerate(zip(patches,pp)):
                    a.append((q-r).square().mean(1,keepdim=True));x=self.sharebn[i](q+(q-r).abs())
                    p.append(self.local_adapter[i](x).softmax(1));g.append(self.global_adapter[i](x.mean((2,3))))
                return g,p,a
        def attach(state,weight):
            cra=ContextResidualAggregation(dim=4,layers=4)
            with torch.no_grad():cra.gates.fill_(.2)
            return cra,PQAResidualHook(state.adapters[2],cra)
        def forward(model,adapters,rma,features,patches,pf,pp):
            g,p,_=adapters[2](features,patches,pf,pp)
            return {'PQA':g},{'PQA':p},torch.stack([v[:,1] for v in p]).mean(0)
        for module,name,value in ((original,'attach',attach),(rma_joint_utils,'joint_forward',forward)):
            h=patch.object(module,name,value);h.start();self.addCleanup(h.stop)
        with torch.random.fork_rng(devices=[]):
            torch.set_rng_state(torch.Generator(device='cpu').manual_seed(7).get_state())
            state=SimpleNamespace(model=torch.nn.Linear(4,4),adapters=(torch.nn.Linear(4,4),torch.nn.Linear(4,4),ToyPQ()),rma=torch.nn.Linear(4,2),device='cpu')
            state.snapshots=(freeze_base([None,state.model,*state.adapters]),freeze_base([None,state.rma]))
            self.e=GlobalCRAPaths(state)
        self.addCleanup(self.e.close)

    def features(self):
        t=self.torch;f=t.linspace(-1,1,16).reshape(4,4);b=t.linspace(-1.4,1.2,64).reshape(4,4,2,2)
        return f,[b+i*.03 for i in range(4)],f[:,None],[b.flip(-1)+i*.02 for i in range(4)]

    def test_zero_gate_identity_and_exact_parameter_scope(self):
        t,e=self.torch,self.e;e.set_training(False);args=self.features();actual=e.candidate_pq(*args)
        with e.donor_hook.active(False):base=e.state.adapters[2](*args)
        self.assertTrue(all(t.equal(a,b) for left,right in zip(base,actual) for a,b in zip(left,right)))
        ids={id(p) for m in (e.candidate_pq.local_adapter,e.candidate_pq.global_adapter,e.candidate_cra) for p in m.parameters()}
        self.assertEqual(ids,{id(p) for p in e.parameters()});self.assertEqual(len(ids),len(list(e.parameters())))

    def test_cra_perturbation_changes_only_global_outputs(self):
        t,e=self.torch,self.e;e.set_training(False);args=self.features();before=e.candidate_pq(*args)
        with t.no_grad():
            e.candidate_cra.gates.fill_(.7)
            for layer in e.candidate_cra.convs:layer.weight.fill_(.1)
        after=e.candidate_pq(*args)
        self.assertTrue(all(t.equal(a,b) for a,b in zip(before[1],after[1])))
        self.assertTrue(all(t.equal(a,b) for a,b in zip(before[2],after[2])))
        self.assertTrue(any(not t.allclose(a,b) for a,b in zip(before[0],after[0])))
        e.check_integrity()

    def test_local_loss_does_not_update_cra(self):
        t,e=self.torch,self.e;e.set_training(True)
        with t.no_grad():e.candidate_cra.gates.fill_(.3)
        _,local,_=e.train_forward(*self.features());sum(v[:,1].square().mean() for v in local['PQA']).backward()
        self.assertTrue(all(p.grad is None for p in e.candidate_cra.parameters()))
        self.assertTrue(any(p.grad is not None and bool(t.count_nonzero(p.grad)) for p in e.candidate_pq.local_adapter.parameters()))
        self.assertTrue(all(p.grad is None for p in e.candidate_pq.global_adapter.parameters()))

    def test_global_loss_updates_cra_and_global_head(self):
        t,e=self.torch,self.e;e.set_training(True)
        with t.no_grad():e.candidate_cra.gates.fill_(.3)
        g,_,_=e.train_forward(*self.features());sum(v.square().mean() for v in g['PQA']).backward()
        self.assertTrue(any(p.grad is not None and bool(t.count_nonzero(p.grad)) for p in e.candidate_cra.parameters()))
        self.assertTrue(any(p.grad is not None and bool(t.count_nonzero(p.grad)) for p in e.candidate_pq.global_adapter.parameters()))
        self.assertTrue(all(p.grad is None for p in e.candidate_pq.local_adapter.parameters()))

    def test_full_optimizer_and_bn_modes(self):
        t,e=self.torch,self.e;e.set_training(True);before={k:v.clone() for k,v in e.candidate_pq.sharebn.state_dict().items()}
        optimizer=t.optim.AdamW(e.parameters(),lr=.001);g,p,raw=e.train_forward(*self.features())
        (sum(v.square().mean() for v in g['PQA'])+sum(v[:,1].square().mean() for v in p['PQA'])+raw.square().mean()).backward()
        e.require_gradients();e.check_integrity(optimizer);optimizer.step();optimizer.zero_grad(set_to_none=True);e.check_integrity(optimizer)
        self.assertTrue(all(t.equal(v,before[k]) for k,v in e.candidate_pq.sharebn.state_dict().items()))
        self.assertTrue(all(int(b.num_batches_tracked)==0 for b in e.candidate_pq.sharebn))
        self.assertEqual(int(e.candidate_pq.local_adapter[0][1].num_batches_tracked),4)
        self.assertEqual(int(e.candidate_pq.global_adapter[0][1].num_batches_tracked),4)

    def test_exception_cleanup_and_hook_removal(self):
        e=self.e;e.set_training(False)
        def fail(module,args):raise RuntimeError('synthetic local decoder error')
        h=e.candidate_pq.local_adapter[0].register_forward_pre_hook(fail)
        with self.assertRaisesRegex(RuntimeError,'synthetic'):e.candidate_pq(*self.features())
        self.assertIsNone(e.local_bypass.pending);self.assertFalse(e.local_bypass.active)
        h.remove();e.candidate_pq(*self.features());pq=e.candidate_pq;e.close()
        self.assertFalse(pq._forward_pre_hooks);self.assertFalse(pq._forward_hooks)
        self.assertFalse(pq.local_adapter[0]._forward_pre_hooks)
        self.assertTrue(all(not b._forward_pre_hooks for b in pq.sharebn))

if __name__=='__main__':unittest.main()
