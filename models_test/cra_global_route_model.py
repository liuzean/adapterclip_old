"""Experiment R: CRA enhances only the PQA global prediction path."""
import torch
from torch.nn import functional as F

from pqa_cra_joint_model import HeadCRAPaths


class LocalFeatureBypass:
    """Send BN(raw residual) to the local head; retain BN(CRA(raw)) globally.

    Each original per-layer sharebn is frozen, so evaluating its original raw
    input with functional batch_norm uses exactly its fixed buffers/affine
    tensors without another running-stat update. There are no new parameters.
    The original PQA forward and global pooling remain unchanged.
    """
    def __init__(self,pq):
        self.pq=pq;self.handles=[];self.pending=None;self.active=False
        self.before_calls=self.local_calls=0;self.completed_calls=0
        if len(pq.sharebn)!=4 or len(pq.local_adapter)!=4:
            raise ValueError('R requires four original PQA layers.')
        if any(head is not pq.local_adapter[0] for head in pq.local_adapter):
            raise ValueError('The original shared local decoder must remain shared.')
        try:
            self.handles.append(pq.register_forward_pre_hook(self.begin))
            for layer,bn in enumerate(pq.sharebn):
                self.handles.append(bn.register_forward_pre_hook(
                    lambda module,args,layer=layer:self.capture(module,args,layer),prepend=True))
            self.handles.append(pq.local_adapter[0].register_forward_pre_hook(self.replace))
            self.handles.append(pq.register_forward_hook(self.finish,always_call=True))
        except BaseException:
            self.close();raise

    def begin(self,module,args):
        if self.active or self.pending is not None:raise RuntimeError('Nested R PQA forward.')
        self.active=True;self.before_calls=self.local_calls=0

    def capture(self,bn,args,layer):
        if (not self.active or self.pending is not None or layer!=self.before_calls
                or bn.training or any(p.requires_grad for p in bn.parameters())):
            raise RuntimeError('R requires ordered layers and immutable input BN.')
        raw=args[0]
        if raw.ndim!=4 or raw.shape[1]!=bn.num_features:
            raise ValueError('R raw residual must be [B,D,H,W].')
        self.pending=F.batch_norm(raw,bn.running_mean,bn.running_var,bn.weight,bn.bias,
                                  training=False,momentum=0.,eps=bn.eps)
        self.before_calls+=1

    def replace(self,module,args):
        if not self.active or self.pending is None or len(args)!=1:
            raise RuntimeError('Missing pre-CRA local feature.')
        raw_normalized=self.pending;self.pending=None;self.local_calls+=1
        if raw_normalized.shape!=args[0].shape:
            raise ValueError('R local feature shape changed.')
        return (raw_normalized,)

    def finish(self,module,args,result):
        try:
            # always_call also clears temporary tensors on an exceptional forward.
            if result is not None:
                if self.before_calls!=4 or self.local_calls!=4 or self.pending is not None:
                    raise RuntimeError('R must bypass CRA for exactly four local decoder calls.')
                self.completed_calls+=1
        finally:
            self.active=False;self.pending=None

    def close(self):
        for handle in self.handles:handle.remove()
        self.handles.clear();self.pending=None;self.active=False


class GlobalCRAPaths(HeadCRAPaths):
    """O-fresh identical initialization/optimizer scope, global-only CRA route."""
    def __init__(self,state,arm='fresh_joint'):
        if arm!='fresh_joint':raise ValueError('R uses only a new zero-gated CRA.')
        self.local_bypass=None
        super().__init__(state,arm)
        try:self.local_bypass=LocalFeatureBypass(self.candidate_pq)
        except BaseException:
            self.close();raise

    def check_integrity(self,optimizer=None):
        super().check_integrity(optimizer)
        if self.local_bypass is not None and len(self.local_bypass.handles)!=7:
            raise RuntimeError('R local route hooks are incomplete.')
        return True

    def close(self):
        if getattr(self,'local_bypass',None) is not None:
            self.local_bypass.close();self.local_bypass=None
        super().close()


def training_engine(state,arm='fresh_joint'):
    """Fail before the first update if O/R initialization or parameter count differs."""
    from cra_global_route_utils import O_TRAIN
    from fusion_ablation_utils import read_json
    from pqa_cra_joint_train import state_digest
    engine=GlobalCRAPaths(state,arm)
    try:
        expected=read_json(O_TRAIN/'run_status.json')
        initial=engine.candidate_state()
        head=state_digest({k:v for k,v in initial['pq'].items() if k.startswith(('local_adapter.','global_adapter.'))})
        if (head!=expected['initial_head_state_sha256']
                or state_digest(initial['cra'])!=expected['initial_cra_state_sha256']
                or sum(p.numel() for p in engine.parameters())!=expected['trainable_parameters']):
            raise ValueError('R must have identical O-fresh initial heads/CRA and trainable parameter count.')
        return engine
    except BaseException:
        engine.close();raise
