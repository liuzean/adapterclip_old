"""Experiment N frozen probes, exact output interventions and disk-bounded metrics.

Imports of torch/numpy remain inside workers. No old module is modified.
"""
import csv
from pathlib import Path

LAYERS = (6, 12, 18, 24)
CONDITIONS = ('H','K_CRA',*(f'without_L{x}' for x in LAYERS),
              'G_H_Max_K','G_K_Max_H','K_dual')
PIXEL_DONOR = {n:n for n in CONDITIONS[:6]}
PIXEL_DONOR.update(G_H_Max_K='K_CRA',G_K_Max_H='H',K_dual='H')


class Stream:
    """Append rows immediately; do not retain full-run diagnostic tables in RAM."""
    def __init__(self,path):
        self.file=Path(path).open('x',encoding='utf-8-sig',newline='');self.writer=None
    def put(self,row):
        if self.writer is None:
            self.writer=csv.DictWriter(self.file,fieldnames=list(row));self.writer.writeheader()
        self.writer.writerow(row)
    def close(self):self.file.close()


def region_row(value,mask):
    """One scalar map; region summaries are explanatory, not new benchmark metrics."""
    import torch
    value=value.detach().float().cpu();mask=mask.detach().bool().cpu()
    result={}
    for name,part in (('All',value.flatten()),('Foreground',value[mask]),('Background',value[~mask])):
        result[name+'Count']=part.numel()
        for key,fn in (('Mean',lambda v:v.mean()),('P95',lambda v:torch.quantile(v,.95)),
                       ('P99',lambda v:torch.quantile(v,.99)),('Max',lambda v:v.max())):
            result[name+key]=float(fn(part)) if part.numel() else None
    index=int(value.flatten().argmax())
    result['MaximumInDefect']=bool(mask.flatten()[index]) if mask.any() else None
    return result


class Probe:
    """Observe original CRA/BN/classifier paths, and test direct layer bypass parity."""
    def __init__(self,state,cra,writer):
        self.state,self.cra,self.writer=state,cra,writer
        self.mode=None;self.disabled=None;self.layer=0;self.batch=None;self.handles=[];self.captured=None
        self.handles.append(cra.register_forward_hook(self.cra_output))
        for index,bn in enumerate(state.adapters[2].sharebn):
            self.handles.append(bn.register_forward_pre_hook(lambda m,a,index=index:self.before_bn(a,index)))
            self.handles.append(bn.register_forward_hook(lambda m,a,o,index=index:self.feature(o,index,'BN_output')))
        last=state.adapters[2].local_adapter[0][-1]
        self.handles.append(last.register_forward_pre_hook(lambda m,a:self.feature(a[0],self.layer,'Classifier_input')))
        self.handles.append(last.register_forward_hook(lambda m,a,o:self.feature(o[:,1:2]-o[:,0:1],self.layer,'Logit_margin')))
        self.handles.append(state.adapters[2].register_forward_hook(self.capture))

    def cra_output(self,module,args,output):
        index=args[1]
        if self.disabled==index:return args[0]
        self.feature(args[0],index,'CRA_input');self.feature(output,index,'CRA_output')
        if self.mode:
            import torch
            difference=(output-args[0]).float().flatten(1).norm(dim=1)
            scale=args[0].float().flatten(1).norm(dim=1).clamp_min(1e-12)
            for i,v in enumerate((difference/scale).cpu().tolist()):
                self.writer.put(self.feature_record(i,index,'CRA_relative_change',v,None,None,None,None))

    def before_bn(self,args,index):
        self.layer=index;self.feature(args[0],index,'BN_input')

    def capture(self,module,args,output):self.captured=output

    def feature_record(self,i,index,stage,mean,std,fg,bg,neighbor):
        item=self.batch
        return dict(Category=item['cls_name'][i],Image=item['img_path'][i],Label=int(item['anomaly'][i]),
            Condition=self.mode,Layer=LAYERS[index],Stage=stage,SpatialRMSMean=mean,SpatialRMSStd=std,
            ForegroundRMS=fg,BackgroundRMS=bg,NormalNeighborCosine=neighbor,
            SignedMarginMean=None,ForegroundMargin=None,BackgroundMargin=None)

    def feature(self,x,index,stage):
        if not self.mode:return
        import torch
        import torch.nn.functional as F
        x=x.detach().float()
        if not torch.isfinite(x).all():raise ValueError('Nonfinite observed PQA features.')
        masks=F.interpolate(self.batch['img_mask'].float().to(x.device),x.shape[-2:],mode='area')[:,0]
        magnitude=x.square().mean(1).sqrt()
        # Pure-background adjacent grid cells only; higher similarity is not automatically better.
        cosine=F.cosine_similarity(x[:,:,:,:-1],x[:,:,:,1:],dim=1)
        valid=(masks[:,:,:-1]==0)&(masks[:,:,1:]==0)
        means=magnitude.flatten(1).mean(1).cpu().tolist()
        stds=magnitude.flatten(1).std(1,unbiased=False).cpu().tolist()
        for i in range(len(x)):
            fg=magnitude[i][masks[i]>=.5];bg=magnitude[i][masks[i]==0];near=cosine[i][valid[i]]
            row=self.feature_record(i,index,stage,means[i],stds[i],
                float(fg.mean()) if fg.numel() else None,float(bg.mean()) if bg.numel() else None,
                float(near.mean()) if near.numel() else None)
            if stage=='Logit_margin':
                margin=x[i,0];f=margin[masks[i]>=.5];b=margin[masks[i]==0]
                row.update(SignedMarginMean=float(margin.mean()),ForegroundMargin=float(f.mean()) if f.numel() else None,
                           BackgroundMargin=float(b.mean()) if b.numel() else None)
            self.writer.put(row)

    def close(self):
        for handle in self.handles:handle.remove()


def predict(state,hook,probe,items,*,verify=False):
    """One encoder/RMA call. Per-layer H/K outputs yield exact frozen leave-one-out paths."""
    import torch
    from adaptcliplib import fusion_fun
    from branch_diagnostics_utils import smooth_maps
    from fusion_ablation import infer_batch
    from h_inference import select_score
    from test import prompt_association
    features,patches=state.model.encode_image(items['img'].to(state.device),state.config.features_list,DPAM_layer=20)
    pf,pp=prompt_association(*state.memory,items['cls_name']);pf=pf.to(state.device);pp=[p.to(state.device) for p in pp]
    shared=(features,pf,*patches,*pp);versions=[x._version for x in shared]
    _,rma_logits=state.rma(patches,pp);rma=rma_logits.softmax(1)[:,1]
    endpoints={};probe.batch=items
    for name in ('H','K_CRA'):
        probe.mode=name
        before=hook.calls
        with hook.active(name=='K_CRA'):
            old,maps,scores,_,globals_,native,extra=infer_batch(state.config,features,patches,pf,pp,
                *state.adapters,state.text,items['img_path'])
        if hook.calls-before!=(4 if name=='K_CRA' else 0):raise ValueError('Missing CRA layer calls.')
        endpoints[name]=dict(old=old,native=native,extra=extra,globals=globals_,layers=probe.captured)
    probe.mode=None
    if not torch.equal(endpoints['H']['extra']['ALIGN'],endpoints['K_CRA']['extra']['ALIGN']):
        raise ValueError('CRA changed ALIGN.')
    # VA/TA are frozen and deterministic; compute once for exact original averaging order.
    _,va=state.adapters[1](features,patches,state.adapters[0].static_text_features)
    _,ta=state.adapters[0].compute_global_local_score(features,patches,state.text)
    maps,score,parts,stages={}, {}, {}, {}
    for condition in CONDITIONS[:6]:
        choices=[0]*4 if condition=='H' else [1]*4
        if condition.startswith('without_L'):choices[LAYERS.index(int(condition.split('L')[-1]))]=0
        records=[endpoints['K_CRA' if v else 'H']['layers'] for v in choices]
        pg=[records[i][0][i] for i in range(4)];pl=[records[i][1][i] for i in range(4)]
        if verify and condition.startswith('without_L'):
            index=choices.index(0);probe.disabled=index
            try:
                with hook.active(True):actual=state.adapters[2](features,patches,pf,pp)
            finally:probe.disabled=None
            if any(not torch.equal(a,b) for a,b in zip(pg+pl,actual[0]+actual[1])):
                raise ValueError('Recombined layer bypass differs from direct frozen forward.')
        pqa=torch.concat([x[:,1,None] for x in pl],dim=1).mean(1)
        mean=fusion_fun([va[:,1],ta[:,1],pqa],fusion_type='average_mean')
        pq_global=torch.concat([x.softmax(-1).unsqueeze(-1) for x in pg],dim=-1).mean(-1)[:,1]
        native=fusion_fun([endpoints['H']['globals']['VA'],endpoints['H']['globals']['TA'],pq_global],fusion_type='average_mean')
        if condition in endpoints:
            if not torch.equal(mean,endpoints[condition]['old']['no_align']) or not torch.equal(native,endpoints[condition]['native']):
                raise ValueError('Endpoint aggregation differs from original infer_batch.')
        align=endpoints['H']['extra']['ALIGN']
        mix25=(3*mean+rma)/4;mix125=.875*mean+.125*rma
        raw25=fusion_fun([mix25,align],fusion_type='harmonic_mean')
        raw125=fusion_fun([mix125,align],fusion_type='harmonic_mean')
        final25=smooth_maps(raw25,state.config.sigma).cpu();final125=smooth_maps(raw125,state.config.sigma).cpu()
        maximum=final25.flatten(1).max(1).values.to(native.device)
        se=fusion_fun([native,maximum],fusion_type='harmonic_mean').cpu()
        maps[condition]=final125;score[condition]=select_score(se,native.cpu(),'H')
        parts[condition]=dict(G0=native.cpu(),Maximum25=maximum.cpu(),SE=se)
        if condition in endpoints:
            stages[condition]={**{f'PQA_L{x}':pl[i][:,1] for i,x in enumerate(LAYERS)},
                'PQA_mean':pqa,'Three_mean':mean,'RMA':rma,'ALIGN':align,'Mixed25':mix25,'Mixed125':mix125,
                'Aligned25':raw25,'Aligned125':raw125,'Smoothed25':final25,'Smoothed125':final125}
    for name,global_source,max_source in (('G_H_Max_K','H','K_CRA'),('G_K_Max_H','K_CRA','H')):
        native=parts[global_source]['G0'].to(state.device);maximum=parts[max_source]['Maximum25'].to(state.device)
        se=fusion_fun([native,maximum],fusion_type='harmonic_mean').cpu()
        parts[name]=dict(G0=native.cpu(),Maximum25=maximum.cpu(),SE=se)
        score[name]=select_score(se,native.cpu(),'H');maps[name]=maps[PIXEL_DONOR[name]]
    maps['K_dual']=maps['H'];score['K_dual']=score['K_CRA'];parts['K_dual']=parts['K_CRA']
    if versions!=[x._version for x in shared]:raise ValueError('Shared CLIP features mutated.')
    if any(not torch.isfinite(x).all() for x in (*maps.values(),*score.values())):raise ValueError('Nonfinite diagnostic output.')
    return maps,score,parts,stages


class DiskCategory:
    """Six map sets on E: temporary disk; load/evaluate only one map set at a time."""
    def __init__(self,category,output):
        self.category=category;self.root=(output/'temporary_maps'/category).resolve()
        self.root.relative_to((output/'temporary_maps').resolve());self.root.mkdir(parents=True,exist_ok=False)
        self.labels=[];self.scores={n:[] for n in CONDITIONS}
    def append(self,mask,label,maps,scores,index):
        import numpy as np
        k=len(self.labels);self.labels.append(label)
        np.save(self.root/f'{k}_mask.npy',mask.cpu().numpy().astype('uint8'),allow_pickle=False)
        for name in CONDITIONS[:6]:np.save(self.root/f'{k}_{name}.npy',maps[name][index].numpy(),allow_pickle=False)
        for name in CONDITIONS:self.scores[name].append(float(scores[name][index]))
    def finish(self,device):
        import numpy as np
        import torch
        import shutil
        from tools import Evaluator
        from branch_diagnostics_utils import evaluate_scores
        masks=torch.from_numpy(np.stack([np.load(self.root/f'{i}_mask.npy',allow_pickle=False) for i in range(len(self.labels))])).int()
        labels=torch.tensor(self.labels).int();pixels=[];images=[];lookup={}
        for name in CONDITIONS:
            scores=torch.tensor(self.scores[name]);donor=PIXEL_DONOR[name]
            if donor not in lookup:
                maps=torch.from_numpy(np.stack([np.load(self.root/f'{i}_{donor}.npy',allow_pickle=False) for i in range(len(labels))]))
                evaluator=Evaluator(device,metrics=['P-AUROC','P-AP','P-F1max'])
                lookup[donor]=evaluate_scores(evaluator,self.category,masks,maps,labels,scores,device,'pixel')
                del evaluator,maps
            pixels.append(dict(Category=self.category,Condition=name,**lookup[donor]))
            dummy=torch.zeros(len(labels),1,1);evaluator=Evaluator(device,metrics=['I-AUROC','I-AP','I-F1max'])
            images.append(dict(Category=self.category,Condition=name,**evaluate_scores(evaluator,self.category,dummy,dummy,labels,scores,device,'image')))
            del evaluator
        # Only this worker's verified scratch category is removed, after successful evaluation.
        self.root.relative_to((self.root.parent).resolve())
        if self.root.parent.name!='temporary_maps':raise ValueError('Unsafe scratch cleanup path.')
        shutil.rmtree(self.root)
        return pixels,images
