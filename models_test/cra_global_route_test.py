"""R actual target inference plus unchanged O/Q donors, one child per condition."""
import argparse
import copy
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))

from cra_global_route_utils import (ARM,FORMAT,MODEL_ROUTE,SETTINGS,TRAIN_ROOT,TEST_ROOT,CONDITIONS,
    ALIASES,ROUND_FILES,SUMMARY_FILES,FLAGS,target_plan,verify_plan,verified_round,checked_testing,
    comparisons,save_rows)
from fusion_ablation_utils import new_directory,project_path,read_csv,read_json,path_key
from pqa_cra_joint_utils import H_WEIGHT,session_lock
from pqa_cra_p_dual_utils import prediction_close,target_inputs
from rma_control_io import write_json,write_progress
from rma_utils import cleanup,digest,FIELDS,run_child


class FrozenOPath:
    """Only the O15 candidate path, without installing hooks on the H provider."""
    def __init__(self,state,weight):
        import torch
        from cra_model import ContextResidualAggregation,PQAResidualHook
        from pqa_cra_joint_model import _equal_state
        from pqa_cra_joint_utils import FORMAT as OLD_FORMAT,SETTINGS as OLD_SETTINGS
        from pqa_training_routes_model import _check_shared_heads
        from rma_utils import freeze_base
        self.state=state;self.hook=None
        self.candidate_pq=copy.deepcopy(state.adapters[2])
        if any(bn._forward_pre_hooks for bn in self.candidate_pq.sharebn):
            raise ValueError('Copy O provider before R installs original-H donor hooks.')
        if digest(weight['path'])!=weight['sha256']:raise ValueError('O donor weight changed.')
        payload=torch.load(weight['path'],map_location='cpu',weights_only=True)
        expected=dict(format=OLD_FORMAT,arm=ARM,epoch=15,settings=OLD_SETTINGS,
            campaign_sha256=weight['campaign_sha256'],initial_state_sha256=weight['initial_state_sha256'],
            initial_head_state_sha256=weight['initial_head_state_sha256'],
            initial_cra_state_sha256=weight['initial_cra_state_sha256'],
            head_initialization='H14',cra_initialization='fresh_zero_gated_seed10')
        if any(payload.get(k)!=v for k,v in expected.items()):raise ValueError('Wrong O15 native donor.')
        saved=payload['candidate'];_check_shared_heads(self.candidate_pq,saved['pq'])
        frozen=lambda d:{k:v for k,v in d.items() if k.startswith('sharebn.')}
        if not _equal_state(frozen(saved['pq']),frozen(self.candidate_pq.state_dict())):
            raise ValueError('O donor changed upstream H14 normalization.')
        self.candidate_pq.load_state_dict(saved['pq'],strict=True)
        self.cra=ContextResidualAggregation(dim=768,layers=4,kernel=3).to(state.device)
        self.cra.load_state_dict(saved['cra'],strict=True)
        self.candidate_pq.eval().requires_grad_(False);self.cra.eval().requires_grad_(False)
        self.hook=PQAResidualHook(self.candidate_pq,self.cra)
        self.snapshots=freeze_base([None,self.candidate_pq,self.cra])

    def predict(self,features,patches,pf,pp,paths):
        import torch
        from pqa_training_routes_model import TrainingRouteEngine
        with torch.no_grad():
            return TrainingRouteEngine._predict_path(self,(*self.state.adapters[:2],self.candidate_pq),
                self.state.rma,self.state.text,features,patches,pf,pp,paths)

    def check_integrity(self):
        from rma_utils import check_frozen
        check_frozen(self.snapshots)

    def close(self):
        if self.hook is not None:self.hook.close();self.hook=None


class TargetRouter:
    """Actual tensors for R and fixed O/P/Q; no selecting a better output."""
    def __init__(self,r,o,p,expected,history):
        if len(expected)!=len(history):raise ValueError('R historical query count differs.')
        self.r,self.o,self.p=r,o,p;self.expected,self.history=expected,history
        self.count=0;self.checks=[]

    def __call__(self,features,patches,pf,pp,paths):
        maps,scores=self.r.predict(features,patches,pf,pp,paths)
        o_map,o_score=self.o.predict(features,patches,pf,pp,paths)
        p_map,p_score=self.p.predict(features,patches,pf,pp,paths)
        routed_maps=dict(K_dual=maps['K_dual'],O_full=o_map,O_fresh_dual=maps['K_dual'],
            P_full=p_map,Q=p_map,R_full=maps['O_full'],R_dual=maps['K_dual'])
        routed_scores=dict(K_dual=scores['K_dual'],O_full=o_score,O_fresh_dual=o_score,
            P_full=p_score,Q=o_score,R_full=scores['O_full'],R_dual=scores['O_full'])
        for i,path in enumerate(paths):
            position=self.count+i
            if position>=len(self.expected):raise ValueError('Extra R test query.')
            query,old=self.expected[position],self.history[position]
            if (path_key(path)!=path_key(query['Image Path']) or path_key(path)!=path_key(old['Image Path'])
                or query['Category']!=old['Category'] or int(old['Label'])!=int(query['Sample Type']=='Anomaly')):
                raise ValueError('R query identity/order/label changed.')
            for condition,historical in [('K_dual','K_dual'),('O_full','O_full'),
                    ('O_fresh_dual','O_fresh_dual'),('P_full','route_full'),('Q','Q')]:
                actual,reference=float(routed_scores[condition][i]),float(old[historical])
                passed=prediction_close(actual,reference)
                self.checks.append(dict(Category=query['Category'],**{'Image Path':path},Condition=condition,
                    Actual=actual,Historical=reference,Delta=actual-reference,Passed=passed))
                if not passed:raise ValueError('Fixed donor score changed: '+condition)
        self.count+=len(paths)
        return routed_maps,routed_scores


def load_r(state,plan):
    import torch
    from cra_global_route_model import GlobalCRAPaths
    from pqa_cra_joint_train import state_digest
    engine=GlobalCRAPaths(state)
    try:
        weight=plan['weight'];initial=engine.candidate_state()
        if state_digest(initial)!=weight['initial_state_sha256']:raise ValueError('R test initialization changed.')
        if digest(weight['path'])!=weight['sha256']:raise ValueError('R selected weight changed.')
        payload=torch.load(weight['path'],map_location='cpu',weights_only=True)
        expected=dict(format=FORMAT,arm=ARM,epoch=weight['epoch'],settings=SETTINGS,
            campaign_sha256=plan['train_campaign_sha256'],initial_state_sha256=weight['initial_state_sha256'],
            initial_head_state_sha256=weight['initial_head_state_sha256'],initial_cra_state_sha256=weight['initial_cra_state_sha256'],
            h_checkpoint_sha256=plan['h_checkpoint_sha256'],cra_checkpoint_sha256=plan['cra_checkpoint_sha256'],
            head_initialization='H14',cra_initialization='fresh_zero_gated_seed10')
        if any(payload.get(k)!=v for k,v in expected.items()):raise ValueError('R checkpoint protocol/route mismatch.')
        engine.load_candidate(payload['candidate']);engine.set_training(False);return engine
    except BaseException:
        engine.close();raise


def parity(rows,history):
    old={(r['Category'],r['Condition']):r for r in history}
    now={(r['Category'],r['Condition']):r for r in rows}
    aliases={'K_dual':'K_dual','O_full':'O_full','O_fresh_dual':'O_fresh_dual','P_full':'route_full','Q':'Q'}
    checks=[]
    for (category,condition),item in now.items():
        if condition not in aliases:continue
        base=old[category,aliases[condition]]
        for field in FIELDS:
            delta=float(item[field])-float(base[field])
            checks.append(dict(Category=category,Condition=condition,Metric=field,DeltaPP=delta,Passed=abs(delta)<=.001))
    if len(checks)!=(len({r['Category'] for r in rows})*len(aliases)*6):raise ValueError('Donor metric coverage changed.')
    return checks


def worker(args,session,plan):
    from h_inference import load_model
    from pqa_cra_joint_train import state_digest
    from pqa_training_routes_test import _evaluate,_load_candidate
    from baseline_error_utils import summarize_image_scores
    key=f'{args._dataset}/{args._shot}';job=plan['jobs'][key]
    output=project_path(args._output,ROOT)
    if output.parent!=session/args._dataset:raise ValueError('R output escaped dataset directory.')
    output.mkdir(parents=True,exist_ok=False)
    status=dict(complete=False,current=dict(dataset=args._dataset,shot=args._shot),processed_queries=0)
    write_json(output/'run_status.json',status)
    state=r=o=p=router=None
    try:
        verify_plan(plan);qplan=plan['source_q_plan'];qfolder=Path(job['q_folder'])
        inputs,_,_,_,a_native=target_inputs(qplan['reference_run'],qplan['dual_run'],args._dataset,args._shot)
        for name in ('references.csv','sample_manifest.csv'):
            values=read_csv(qfolder/name)
            if values!=read_csv(inputs['history']/name):raise ValueError('R ledger differs from historical Q.')
            save_rows(output/name,values)
        write_json(output/'experiment_config.json',dict(inputs['config'],experiment='R',model_route=MODEL_ROUTE,
            conditions=CONDITIONS,primary_output='R_full',auxiliary_output='R_dual: R image plus fixed H map',
            primary_structural_comparator='O_full',primary_deployment_comparator='Q',weight=plan['weight'],
            target_chooses_better_output=False,FPR_FNR_used_for_retention=False))
        state=load_model(H_WEIGHT,inputs,output,0)
        # Copy/init candidate providers BEFORE R installs hooks on the H donor.
        p=_load_candidate(state,'five_scratch',qplan['source_plans']['p']);p.set_training(False)
        o=FrozenOPath(state,qplan['donor_weight'])
        r=load_r(state,plan);initial=state_digest(r.candidate_state())
        router=TargetRouter(r,o,p,inputs['manifest'],read_csv(qfolder/'image_scores.csv'))
        def progress(batch,count):
            status.update(batch=batch,processed_queries=count);write_progress(output/'evaluation_progress.json',status)
        native=_evaluate(state,state.loader,output,inputs['manifest'],router,CONDITIONS,
            aliases=ALIASES,progress=progress,common_evaluation=True,history_scores=read_csv(qfolder/'image_scores.csv'))
        save_rows(output/'donor_checks.csv',router.checks)
        if router.count!=job['queries'] or not r.local_bypass.completed_calls:raise ValueError('Incomplete R routing/query coverage.')
        for protocol,table,name,baseline in [('historical',native,'metrics_combined.csv',a_native),
                ('common',read_csv(output/'common_metrics.csv'),'common_metrics.csv',read_csv(Path(job['a_folder'])/'common_metrics.csv'))]:
            checks=parity(table,read_csv(qfolder/name));save_rows(output/(protocol+'_parity_checks.csv'),checks)
            if not all(row['Passed'] for row in checks):raise ValueError('Fixed O/P/Q six metrics changed: '+protocol)
            if protocol=='historical':baseline=[row for row in baseline if row['Condition']=='baseline']
            save_rows(output/(protocol+'_deltas.csv'),comparisons(table,baseline))
        scores=read_csv(output/'image_scores.csv');decisions=[];errors=[]
        for condition in CONDITIONS:
            d,e=summarize_image_scores([dict(row,Score=row[condition]) for row in scores])
            decisions.extend(dict(row,Condition=condition) for row in d)
            errors.extend(dict(row,Condition=condition) for row in e)
        save_rows(output/'image_decisions.csv',decisions);save_rows(output/'fpr_fnr_by_product.csv',errors)
        r.check_integrity();o.check_integrity();p.check_integrity()
        if state_digest(r.candidate_state())!=initial:raise ValueError('R parameters/BN buffers changed in target inference.')
        verify_plan(plan)
        status.update(**{flag:True for flag in FLAGS},current=None,processed_queries=router.count,
            artifact_sha256={name:digest(output/name) for name in ROUND_FILES})
        write_json(output/'run_status.json',status)
    except BaseException as error:
        if router is not None and router.checks:save_rows(output/'donor_checks.csv',router.checks)
        status.update(complete=False,error=str(error) or type(error).__name__);write_json(output/'run_status.json',status);raise
    finally:
        for value in (r,o,p):
            if value is not None:value.close()
        state=r=o=p=router=None;cleanup()


def summarize(session,status):
    sources={'metrics_summary.csv':'metrics_combined.csv','common_metrics_summary.csv':'common_metrics.csv',
        'historical_deltas.csv':'historical_deltas.csv','common_deltas.csv':'common_deltas.csv',
        'image_scores.csv':'image_scores.csv','fpr_fnr_by_product.csv':'fpr_fnr_by_product.csv'}
    for destination,source in sources.items():
        values=[]
        for key,folder in status['job_results'].items():
            dataset,shot=key.split('/')
            chosen=read_csv(Path(folder)/source)
            if destination.endswith('summary.csv'):chosen=[r for r in chosen if r['Category']=='Mean']
            values.extend(dict(r,Dataset=dataset,Shot=int(shot),Seed=10) for r in chosen)
        save_rows(session/destination,values)
    summary={}
    for protocol in ('historical','common'):
        rows=[r for r in read_csv(session/(protocol+'_deltas.csv')) if r['Category']=='Mean']
        retained=[]
        for condition in ('R_full','R_dual'):
            for reference in ('O_full','O_fresh_dual','Q','original_A'):
                chosen=[r for r in rows if r['Condition']==condition and r['Reference']==reference]
                passed=0
                for shot in (1,2,4):
                    group=[r for r in chosen if int(r['Shot'])==shot]
                    if len(group)!=6:raise ValueError('R comparison must report all six datasets per shot.')
                    net=sum(float(r['Net']) for r in group);positive=sum(float(r['Net'])>0 for r in group)
                    ok=positive>=3 and net>0;passed+=int(ok)
                    retained.append(dict(Condition=condition,Reference=reference,Shot=shot,PositiveDatasets=positive,
                        Net=net,SixMetricAverageDeltaPP=net/36,ShotPass=ok))
                summary[protocol+'/'+condition+'/'+reference]=dict(passing_shots=passed,retain=passed>=2)
        save_rows(session/(protocol+'_retention_by_shot.csv'),retained)
    write_json(session/'retention_summary.json',dict(primary_output='R_full',auxiliary_output='R_dual',
        no_output_selected_by_target_metrics=True,FPR_FNR_used=False,comparisons=summary))
    write_json(session/'evaluation_protocols.json',dict(historical='original trapezoidal PR-area AP',
        common='average_precision_score; original masks, bilinear 518, >.5',image_scores='same native predictions',
        primary_comparator='O fresh shared CRA full output',deployment_comparator='fixed Q',
        model_route=MODEL_ROUTE,selection='source pixel-three average, never target metrics'))


def parse_args(argv=None):
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument('--training_run',default=str(TRAIN_ROOT/'mvtec_seed10'))
    mode=p.add_mutually_exclusive_group();mode.add_argument('--dry_run',action='store_true');mode.add_argument('--status');mode.add_argument('--resume_from')
    for name in ('session','dataset','shot','output','progress_file'):
        p.add_argument('--_'+name,type=int if name=='shot' else str,help=argparse.SUPPRESS)
    args=p.parse_args(argv)
    hidden=[getattr(args,'_'+n) is not None for n in ('session','dataset','shot','output')]
    if any(hidden) and (not all(hidden) or args.status or args.resume_from or args.dry_run):p.error('Invalid internal R worker arguments.')
    tokens=sys.argv[1:] if argv is None else argv
    if args.resume_from and any(t.startswith('--') and t.split('=',1)[0] not in ('--resume_from','--_progress_file') for t in tokens):
        p.error('R resume only restores the recorded schedule/weights.')
    return args


def main(argv=None):
    args=parse_args(argv)
    if args.status:
        session=project_path(args.status,ROOT);session.relative_to(TEST_ROOT)
        status=read_json(session/'run_status.json');print('只显示最后保存进度，不启动模型：',status.get('current'),len(status['completed_jobs']),'/18');return
    if args._session:
        session=project_path(args._session,ROOT);session.relative_to(TEST_ROOT)
        worker(args,session,read_json(session/'campaign_config.json'));return
    if args.resume_from:
        session=project_path(args.resume_from,ROOT);session.relative_to(TEST_ROOT)
        plan,status=read_json(session/'campaign_config.json'),read_json(session/'run_status.json')
    else:
        plan=target_plan(project_path(args.training_run,ROOT))
        if args.dry_run:print('R测试预检通过：六集18条件、O15/P14/Q及原A台账已核对；未加载模型。');return
        session=new_directory(TEST_ROOT,'R_global_seed10');write_json(session/'campaign_config.json',plan)
        status=dict(complete=False,current=None,completed_jobs=[],job_results={});write_json(session/'run_status.json',status)
    if args._progress_file:write_json(project_path(args._progress_file,ROOT),dict(session=str(session),phase='testing'))
    with session_lock(session):
        try:
            verify_plan(plan)
            for key,job in plan['jobs'].items():
                status.update(complete=False,current=dict(dataset=job['dataset'],shot=job['shot']))
                previous=status['job_results'].get(key)
                if previous and (Path(previous)/'run_status.json').is_file() and read_json(Path(previous)/'run_status.json').get('complete'):
                    Path(previous).resolve().relative_to(session);verified_round(previous,job['queries'])
                    if key not in status['completed_jobs']:status['completed_jobs'].append(key)
                    continue
                parent=session/job['dataset'];parent.mkdir(parents=True,exist_ok=True)
                output=parent/f"{job['shot']}shot_seed10";number=2
                while output.exists():output=parent/f"{job['shot']}shot_seed10_run{number:02d}";number+=1
                status['job_results'][key]=str(output);status['current_output']=str(output);status.pop('error',None)
                if key in status['completed_jobs']:status['completed_jobs'].remove(key)
                write_json(session/'run_status.json',status)
                print(f"R测试：{job['dataset']}，{job['shot']}-shot",flush=True)
                try:run_child([sys.executable,'-u',str(ROOT/'models_test/test_cra_global_route.py'),
                    '--_session',str(session),'--_dataset',job['dataset'],'--_shot',str(job['shot']),'--_output',str(output)])
                finally:cleanup()
                verified_round(output,job['queries']);status['completed_jobs'].append(key);write_json(session/'run_status.json',status)
                print('本轮子进程已退出并释放CPU/GPU资源。',flush=True)
            summarize(session,status);verify_plan(plan)
            status.update(complete=True,current=None,summary_sha256={n:digest(session/n) for n in SUMMARY_FILES})
            status.pop('error',None);write_json(session/'run_status.json',status);checked_testing(session)
            print('R六数据集测试完成：',session,flush=True)
        except BaseException as error:
            status.update(complete=False,error=str(error) or type(error).__name__);write_json(session/'run_status.json',status)
            print('R测试停止，数据集/shot：',status.get('current'),'；',session,flush=True);raise


if __name__=='__main__':main()
