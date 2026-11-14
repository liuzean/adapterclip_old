r"""实验N CRA输出路径与逐层归因，不训练、不选新参数。

python .\models_test\cra_path_diagnostics.py
六数据集依次1/2/4-shot、seed10；每dataset/shot独立进程。
--status <总目录> 只读进度；--resume_from <总目录> 核验后复用完成条件。
"""
import argparse
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from cra_diagnostics_core import CONDITIONS,LAYERS,Stream,DiskCategory,Probe,predict,region_row
from cra_utils import attach,checked_checkpoint
from fusion_ablation_utils import new_directory,project_path,path_key,read_json,read_csv,write_csv
from h_inference import load_model
from pqa_local_control_utils import (H_WEIGHT,CRA_WEIGHT,REFERENCE_RUN,DUAL_RUN,CRA_SHA,
                                     DATASETS,target_inputs,code_hashes as base_hashes)
from rma_control_io import write_json,write_progress
from rma_utils import FIELDS,cleanup,digest,run_child,check_frozen,freeze_base,save_tables

RESULT_ROOT=ROOT/'results'/Path(__file__).stem


def hashes():
    return dict(base_hashes(),**{str(ROOT/'models_test'/n):digest(ROOT/'models_test'/n)
                               for n in ('cra_path_diagnostics.py','cra_diagnostics_core.py')})


def verify(plan):
    if plan['code_sha256']!=hashes():raise ValueError('Diagnostic implementation changed.')
    for path,value in plan['input_sha256'].items():
        if digest(path)!=value:raise ValueError('Diagnostic input changed: '+path)


def preflight():
    original,status,sha=checked_checkpoint(CRA_WEIGHT)
    if sha!=CRA_SHA or status['best_epoch']!=9:raise ValueError('Requires fixed CRA9.')
    paths=[CRA_WEIGHT,CRA_WEIGHT.parent/'run_status.json',DUAL_RUN/'run_status.json'];jobs={}
    for d in DATASETS:
        for s in (1,2,4):
            inputs,folder,_,_,_=target_inputs(REFERENCE_RUN,DUAL_RUN,d,s)
            jobs[f'{d}/{s}']=dict(queries=len(inputs['manifest']))
            for parent in (folder,inputs['history']):
                paths += [parent/n for n in ('run_status.json','experiment_config.json','references.csv',
                                           'sample_manifest.csv','image_scores.csv','metrics_combined.csv')]
            paths.append(inputs['meta'])
    return dict(experiment='N',seed=10,h_epoch=14,cra_epoch=9,conditions=CONDITIONS,jobs=jobs,
                code_sha256=hashes(),input_sha256=dict(original['input_sha256'],**{str(p):digest(p) for p in paths}),
                diagnostic_only=True,new_parameters_selected=False,feature_mask_rule='area downsample: >=0.5 foreground, exactly0 pure background',
                interpretation='Output interventions and conditional layer contribution; not retrained structure ablation or proof of better matching.')


def completed(folder,queries):
    state=read_json(folder/'run_status.json')
    if not all(state.get(k) is True for k in ('complete','history_parity_passed','frozen_integrity_passed','direct_layer_bypass_parity_passed')) or state.get('processed_queries')!=queries:
        raise ValueError('Diagnostic round incomplete/unverified.')
    required={'metrics_combined.csv','image_scores.csv','region_statistics.csv','feature_statistics.csv','history_checks.csv','references.csv','sample_manifest.csv'}
    files=state.get('output_sha256',{})
    if not required<=files.keys():raise ValueError('Missing diagnostic receipts.')
    for name,sha in files.items():
        if Path(name).name!=name or digest(folder/name)!=sha:raise ValueError('Diagnostic artifact changed: '+name)


def worker(args,session,plan):
    import torch
    output=project_path(args._output,ROOT);key=f'{args._dataset}/{args._shot}'
    if key not in plan['jobs'] or output.parent!=session/args._dataset:raise ValueError('Invalid worker condition/output.')
    output.mkdir(parents=True,exist_ok=False)
    status=dict(complete=False,dataset=args._dataset,shot=args._shot,processed_queries=0)
    write_json(output/'run_status.json',status)
    state=hook=probe=buffer=None;streams=[]
    try:
        verify(plan)
        inputs,_,history,old_scores,_=target_inputs(REFERENCE_RUN,DUAL_RUN,args._dataset,args._shot)
        write_json(output/'experiment_config.json',dict(inputs['config'],experiment='N',h_checkpoint=str(H_WEIGHT),
            cra_checkpoint=str(CRA_WEIGHT),conditions=CONDITIONS,local_fraction=.125,score_local_fraction=.25,
            image_lambda=.25,temporary_map_cache=str(output/'temporary_maps'),history_pixel_arrays_compared=False))
        for name in ('references.csv','sample_manifest.csv'):
            r=read_csv(inputs['history']/name);write_csv(output/name,list(r[0]),r)
        region,features,scores=(Stream(output/n) for n in ('region_statistics.csv','feature_statistics.csv','image_scores.csv'))
        streams=[region,features,scores]
        state=load_model(H_WEIGHT,inputs,output,0)
        cra,hook=attach(state,CRA_WEIGHT);frozen=freeze_base([None,cra]);probe=Probe(state,cra,features)
        pixels=[];images=[];count=0;closed=set();max_score_error=0.
        def flush():
            p,i=buffer.finish(state.device);pixels.extend(p);images.extend(i);save_tables(output,pixels,images);cleanup()
        with torch.no_grad():
            for batch,items in enumerate(state.loader,1):
                status.update(batch=batch,processed_queries=count);write_progress(output/'evaluation_progress.json',status)
                maps,image,parts,stages=predict(state,hook,probe,items,verify=batch==1)
                for j,category in enumerate(items['cls_name']):
                    if count>=len(inputs['manifest']):raise ValueError('Extra diagnostic query.')
                    expected=inputs['manifest'][count];label=int(items['anomaly'][j]);path=items['img_path'][j]
                    if (category!=expected['Category'] or path_key(path)!=path_key(expected['Image Path']) or label!=int(expected['Sample Type']=='Anomaly')):
                        raise ValueError('Diagnostic query identity/order/label changed.')
                    mask=items['img_mask'][j,0]>.5
                    if any(v[j].shape!=mask.shape for v in maps.values()):raise ValueError('Map/mask shape mismatch.')
                    for n in ('H','K_CRA','K_dual'):
                        delta=abs(float(image[n][j])-float(old_scores[count][n]));max_score_error=max(max_score_error,delta)
                        if delta>1e-6:raise ValueError('Historical H/K score mismatch.')
                    if buffer is None or category!=buffer.category:
                        if buffer is not None:flush();closed.add(buffer.category)
                        if category in closed:raise ValueError('Noncontiguous category.')
                        buffer=DiskCategory(category,output)
                    buffer.append(mask,label,maps,image,j)
                    record=dict(Category=category,Image=path,Label=label)
                    for n in CONDITIONS:
                        record[n]=float(image[n][j])
                        for component,value in parts[n].items():record[n+'_'+component]=float(value[j])
                    scores.put(record)
                    for n,values in stages.items():
                        for stage,value in values.items():
                            region.put(dict(Category=category,Image=path,Label=label,Condition=n,Stage=stage,
                                            **region_row(value[j],mask)))
                    count+=1
                del maps,image,parts,stages
        if buffer is None or count!=plan['jobs'][key]['queries']:raise ValueError('Incomplete diagnostic coverage.')
        flush();table=save_tables(output,pixels,images)
        current={(r['Category'],r['Condition']):r for r in table}
        checks=[]
        for old in history:
            for field in FIELDS:
                delta=float(current[old['Category'],old['Condition']][field])-float(old[field])
                checks.append(dict(Category=old['Category'],Condition=old['Condition'],Metric=field,DeltaPP=delta,Passed=abs(delta)<=.001))
        write_csv(output/'history_checks.csv',list(checks[0]),checks)
        if not all(r['Passed'] for r in checks):raise ValueError('H/K endpoints differ from historical metrics.')
        for snapshot in (*state.snapshots,frozen):check_frozen(snapshot)
        for stream in streams:stream.close()
        streams=[];verify(plan)
        files=[p for p in output.iterdir() if p.is_file() and p.name not in ('run_status.json','evaluation_progress.json')]
        status.update(complete=True,processed_queries=count,history_parity_passed=True,frozen_integrity_passed=True,
            direct_layer_bypass_parity_passed=True,max_historical_score_error=max_score_error,
            output_sha256={p.name:digest(p) for p in files})
        write_json(output/'run_status.json',status)
    except BaseException as error:
        status.update(complete=False,error=str(error) or type(error).__name__)
        write_json(output/'run_status.json',status);raise
    finally:
        for stream in streams:stream.close()
        if probe is not None:probe.close()
        if hook is not None:hook.close()
        state=probe=buffer=None;cleanup()


def summarize(session,status):
    all_rows=[];deltas=[]
    for key,folder in status['job_results'].items():
        d,s=key.split('/');table=read_csv(Path(folder)/'metrics_combined.csv')
        all_rows.extend(dict(Dataset=d,Shot=int(s),**r) for r in table)
        reference={r['Category']:r for r in table if r['Condition']=='K_CRA'}
        for r in table:
            if r['Condition']=='K_CRA':continue
            changes={f:float(r[f])-float(reference[r['Category']][f]) for f in FIELDS}
            deltas.append(dict(Dataset=d,Shot=int(s),Category=r['Category'],Condition=r['Condition'],
                               Comparator='K_CRA',**changes,Net=sum(changes.values())))
    for filename,values in (('metrics_summary.csv',[r for r in all_rows if r['Category']=='Mean']),
                            ('metrics_by_category.csv',[r for r in all_rows if r['Category']!='Mean']),('deltas_vs_K.csv',deltas)):
        write_csv(session/filename,list(values[0]),values)
    write_json(session/'interpretation.json',dict(diagnostic_only=True,new_method_selected=False,
        primary_questions=['G0 versus scoring-map maximum','conditional layer contribution','regional and feature changes'],
        causal_limits=['No retrained structural comparison','Feature correlations are not proof of matching correctness',
                       'Layer effects can interact','Target labels used only for retrospective diagnosis, not parameter selection']))


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument('--status');p.add_argument('--resume_from')
    for n in ('session','output','dataset','shot'):p.add_argument('--_'+n,type=int if n=='shot' else str,help=argparse.SUPPRESS)
    a=p.parse_args(argv)
    if a.status and a.resume_from:p.error('Use status or resume separately.')
    hidden=[getattr(a,'_'+n) is not None for n in ('session','output','dataset','shot')]
    if any(hidden) and (not all(hidden) or a.status or a.resume_from):p.error('Invalid internal worker arguments.')
    if a.status:
        session=project_path(a.status,ROOT);session.relative_to(RESULT_ROOT.resolve());s=read_json(session/'run_status.json')
        print('只读最后进度，不启动模型或判断进程是否仍运行。当前数据集/shot：',s.get('current'))
        print('已完成：',s.get('completed_jobs',[]));return
    if a._session:
        session=project_path(a._session,ROOT);session.relative_to(RESULT_ROOT.resolve())
        worker(a,session,read_json(session/'campaign_config.json'));return
    if a.resume_from:
        session=project_path(a.resume_from,ROOT);session.relative_to(RESULT_ROOT.resolve())
        plan,status=read_json(session/'campaign_config.json'),read_json(session/'run_status.json');verify(plan)
        if set(status['job_results'])-set(plan['jobs']):raise ValueError('Unexpected resume jobs.')
    else:
        plan=preflight();session=new_directory(RESULT_ROOT,'N_seed10');write_json(session/'campaign_config.json',plan)
        status=dict(complete=False,current=None,completed_jobs=[],job_results={});write_json(session/'run_status.json',status)
    try:
        for key,spec in plan['jobs'].items():
            d,s=key.split('/');status.update(complete=False,current=key);previous=status['job_results'].get(key)
            if previous:
                old=Path(previous).resolve();old.relative_to(session)
                if (old/'run_status.json').is_file() and read_json(old/'run_status.json').get('complete'):
                    completed(old,spec['queries'])
                    if key not in status['completed_jobs']:status['completed_jobs'].append(key)
                    continue
            parent=session/d;parent.mkdir(parents=True,exist_ok=True)
            # Reserve no existing output: worker creates the final condition directory.
            output=parent/f'{s}shot_seed10';number=2
            while output.exists():output=parent/f'{s}shot_seed10_run{number:02d}';number+=1
            status['job_results'][key]=str(output);status['current_output']=str(output);status.pop('error',None)
            if key in status['completed_jobs']:status['completed_jobs'].remove(key)
            write_json(session/'run_status.json',status)
            print(f'实验N：{d}，{s}-shot',flush=True)
            run_child([sys.executable,'-u',str(Path(__file__).resolve()),'--_session',str(session),
                       '--_output',str(output),'--_dataset',d,'--_shot',s])
            completed(output,spec['queries']);cleanup();status['completed_jobs'].append(key)
            write_json(session/'run_status.json',status)
        summarize(session,status);verify(plan);status.update(complete=True,current=None);status.pop('error',None)
        write_json(session/'run_status.json',status);print('CRA诊断完成：',session,flush=True)
    except BaseException as error:
        status.update(complete=False,error=str(error) or type(error).__name__);write_json(session/'run_status.json',status)
        print(f'诊断停止，后续不启动。数据集/shot={status.get("current")}\n{session}',flush=True);raise


if __name__=='__main__':main()
