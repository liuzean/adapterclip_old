"""CPU contracts for N; explicitly run pytest when desired, not full inference."""
import sys
from pathlib import Path
from types import SimpleNamespace
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'models_test'))
from cra_diagnostics_core import CONDITIONS,LAYERS,PIXEL_DONOR


def test_output_interventions_keep_correct_pixel_donors():
    assert len(CONDITIONS)==9
    assert PIXEL_DONOR['K_dual']=='H'
    assert PIXEL_DONOR['G_H_Max_K']=='K_CRA'
    assert PIXEL_DONOR['G_K_Max_H']=='H'


def test_recombined_layers_equal_direct_frozen_bypass():
    torch=pytest.importorskip('torch')
    from cra_model import ContextResidualAggregation,PQAResidualHook
    from cra_diagnostics_core import Probe
    class ToyPQ(torch.nn.Module):
        def __init__(self):
            super().__init__();self.context=True
            self.sharebn=torch.nn.ModuleList([torch.nn.BatchNorm2d(2) for _ in LAYERS])
            local=torch.nn.Sequential(torch.nn.Conv2d(2,2,1))
            self.local_adapter=torch.nn.ModuleList([local]*4)
        def forward(self,x):
            globals_,locals_=[],[]
            for i,bn in enumerate(self.sharebn):
                feature=bn(x+i*.1);logit=self.local_adapter[i](feature)
                globals_.append(logit.mean((2,3)));locals_.append(logit.softmax(1))
            return globals_,locals_,[]
    pq=ToyPQ().eval().requires_grad_(False)
    cra=ContextResidualAggregation(dim=2).eval().requires_grad_(False)
    with torch.no_grad():cra.gates.fill_(.2)
    hook=PQAResidualHook(pq,cra);probe=Probe(SimpleNamespace(adapters=(None,None,pq)),cra,None)
    before=[p._version for p in (*pq.parameters(),*cra.parameters())]
    try:
        x=torch.randn(1,2,3,3)
        with torch.no_grad():
            with hook.active(False):h=pq(x)
            with hook.active(True):k=pq(x)
            for layer in range(4):
                probe.disabled=layer
                with hook.active(True):actual=pq(x)
                probe.disabled=None
                for kind in (0,1):
                    expected=[h[kind][i] if i==layer else k[kind][i] for i in range(4)]
                    assert all(torch.equal(a,b) for a,b in zip(expected,actual[kind]))
        assert before==[p._version for p in (*pq.parameters(),*cra.parameters())]
    finally:
        probe.close();hook.close()
