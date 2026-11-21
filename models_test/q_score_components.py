"""Fixed-Q image-score components: BTAD/part_glass, 1/2/4-shot, seed10.

Observe actual O15 intermediates during the unchanged Q inference. No training,
coefficient search, alternate deployed output, or historical code modification.
"""
import argparse
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))

from fusion_ablation_utils import new_directory,project_path,read_csv,read_json
from pqa_cra_p_dual_output import PredictionRouter
from pqa_cra_p_dual_utils import CONDITIONS,ALIASES,H_WEIGHT,target_inputs,session_lock
from q_score_components_utils import (
    COMPONENTS,REPORT_COMPONENTS,PROTOCOL,Q_RUN,RESULT_ROOT,ROUND_FILES,SUMMARY_FILES,TARGETS,SHOTS,
    preflight,verify_plan,save_rows,component_rows,compare_six_metrics,verified_round,
    summarize,prediction_close,
)
from rma_control_io import write_json,write_progress
from rma_utils import cleanup,digest,run_child


class DiagnosticRouter:
    """Route original Q outputs, then copy only observed scalar intermediates."""
    def __init__(self,router,capture,manifest,history,dataset,shot):
        self.router,self.capture=router,capture
        self.manifest,self.history=manifest,history
        self.dataset,self.shot=dataset,shot
        self.count,self.rows,self.checks=0,[],[]

    def __call__(self,features,patches,pf,pp,paths):
        maps,scores=self.router(features,patches,pf,pp,paths)
        captured=self.capture.take()
        stop=self.count+len(paths)
        selected=self.manifest[self.count:stop]
        current=component_rows(captured,selected,self.dataset,self.shot)
        if len(current)!=len(paths):raise ValueError('Component batch coverage differs from actual predictions.')
        for index,row in enumerate(current):
            g0,local,se,final=(float(row[name]) for name in COMPONENTS)
            harmonic=2*g0*local/(g0+local) if g0+local else 0.
            old=self.history[self.count+index]
            comparisons=[('SE25_harmonic',se,harmonic),
                ('Q_mix',final,.75*se+.25*g0),
                ('actual_Q',final,float(scores['Q'][index])),
                ('historical_Q',final,float(old['Q']))]
            if all(name in row for name in ('G_VA','G_TA','G_PQA')):
                comparisons.append(('G0_branch_mean',g0,sum(float(row[n]) for n in ('G_VA','G_TA','G_PQA'))/3))
            for check,actual,expected in comparisons:
                passed=prediction_close(actual,expected)
                self.checks.append(dict(Category=row['Category'],**{'Image Path':row['Image Path']},
                    Check=check,Actual=actual,Expected=expected,Delta=actual-expected,Passed=passed))
                if not passed:raise ValueError('Frozen-Q component reconstruction/parity failed: '+check)
        self.rows.extend(current);self.count=stop
        return maps,scores


def worker(args,session,plan):
    from h_inference import load_model
    from pqa_cra_joint_train import state_digest
    from pqa_training_routes_test import _evaluate,_load_candidate,_load_reference_donor
    from q_score_components_capture import ComponentCapture
    from q_score_components_reports import analyze_scores

    key=f'{args._dataset}/{args._shot}'
    if key not in plan['jobs']:raise ValueError('Unscheduled component diagnostic condition.')
    job=plan['jobs'][key]
    output=project_path(args._output,ROOT)
    if output.parent!=session/args._dataset:raise ValueError('Diagnostic output escaped dataset directory.')
    output.mkdir(parents=True,exist_ok=False)
    status=dict(complete=False,current=dict(dataset=args._dataset,shot=args._shot),processed_queries=0)
    write_json(output/'run_status.json',status)
    state=engine=donor=router=observer=None
    try:
        verify_plan(plan)
        source=plan['source_q_plan'];history=Path(job['q_folder'])
        inputs,_,_,_,_=target_inputs(source['reference_run'],source['dual_run'],args._dataset,args._shot)
        for name in ('references.csv','sample_manifest.csv'):
            rows=read_csv(history/name)
            if rows!=read_csv(inputs['history']/name):raise ValueError('Q query/reference ledgers changed.')
            save_rows(output/name,rows)
        write_json(output/'experiment_config.json',dict(inputs['config'],
            diagnostic_protocol=PROTOCOL,p_weight=source['p_weight'],donor_weight=source['donor_weight'],
            history_q_folder=str(history),seed=10))
        state=load_model(H_WEIGHT,inputs,output,plan['num_workers'])
        # Preserve the exact initialization/hook order of the completed Q run.
        engine=_load_candidate(state,'five_scratch',source['source_plans']['p'])
        donor=_load_reference_donor(state,source['donor_weight'])
        engine.set_training(False);donor.set_training(False)
        initial_p,initial_o=state_digest(engine.candidate_state()),state_digest(donor.candidate_state())
        def progress(batch,count):
            status.update(batch=batch,processed_queries=count)
            write_progress(output/'evaluation_progress.json',status)
        with ComponentCapture(donor) as observer:
            router=PredictionRouter(engine,observer,
                read_csv(Path(source['jobs'][key]['p_folder'])/'image_scores.csv'),inputs['manifest'])
            diagnostic=DiagnosticRouter(router,observer,inputs['manifest'],
                read_csv(history/'image_scores.csv'),args._dataset,args._shot)
            native=_evaluate(state,state.loader,output,inputs['manifest'],diagnostic,CONDITIONS,
                aliases=ALIASES,progress=progress,common_evaluation=True,
                history_scores=read_csv(history/'image_scores.csv'))
        router.write_checks(output)
        if diagnostic.count!=job['queries'] or router.count!=job['queries']:
            raise ValueError('Incomplete full-test component diagnostic.')
        save_rows(output/'score_components.csv',diagnostic.rows)
        save_rows(output/'component_reconstruction_checks.csv',diagnostic.checks)
        checks=[]
        for protocol,actual,name in [('historical',native,'metrics_combined.csv'),
                ('common',read_csv(output/'common_metrics.csv'),'common_metrics.csv')]:
            checks.extend(compare_six_metrics(actual,read_csv(history/name),protocol))
        save_rows(output/'six_metric_checks.csv',checks)
        if not all(r['Passed'] for r in checks):raise ValueError('Original Q six metrics changed during diagnostics.')
        report=analyze_scores(diagnostic.rows,component_fields=REPORT_COMPONENTS)
        files={'components_metrics':'component_metrics.csv','decisions':'component_decisions.csv',
            'ranking_cases':'component_ranking_cases.csv','component_attribution':'component_attribution.csv',
            'macro':'component_macro.csv','subtype_metrics':'component_subtype_metrics.csv'}
        for field,name in files.items():save_rows(output/name,report[field])
        q_common={r['Category']:r for r in read_csv(output/'common_metrics.csv') if r['Condition']=='Q'}
        component_checks=[]
        for row in [*report['components_metrics'],*report['macro']]:
            if row['Component']!='Q_final':continue
            for field in ('I-AUROC','I-AP','I-F1max'):
                delta=float(row[field])-float(q_common[row['Category']][field])
                component_checks.append(dict(Category=row['Category'],Metric=field,DeltaPP=delta,Passed=abs(delta)<=1e-6))
        save_rows(output/'component_metric_parity_checks.csv',component_checks)
        if not all(r['Passed'] for r in component_checks):
            raise ValueError('Diagnostic Q scalar metrics differ from actual common Q image metrics.')
        # Every real test continues to save Q's own FPR/FNR separately. Component
        # operating points are explanatory statistics, never retention criteria.
        from baseline_error_utils import summarize_image_scores
        q_scores=[dict(row,Score=row['Q_final']) for row in diagnostic.rows]
        decisions,products=summarize_image_scores(q_scores)
        save_rows(output/'q_image_decisions.csv',decisions)
        save_rows(output/'fpr_fnr_by_product.csv',products)
        engine.check_integrity();donor.check_integrity()
        if state_digest(engine.candidate_state())!=initial_p or state_digest(donor.candidate_state())!=initial_o:
            raise ValueError('Frozen donor parameters or normalization buffers changed.')
        verify_plan(plan)
        status.update(complete=True,current=None,processed_queries=diagnostic.count,
            six_metric_parity_passed=True,Q_score_parity_passed=True,P_map_identity_passed=True,
            components_reconstructed=True,component_metric_parity_passed=True,
            frozen_integrity_passed=True,candidate_state_unchanged_passed=True,
            artifact_sha256={name:digest(output/name) for name in ROUND_FILES})
        write_json(output/'run_status.json',status)
    except BaseException as error:
        if router is not None:router.write_checks(output)
        if 'diagnostic' in locals():
            if diagnostic.rows:save_rows(output/'score_components.csv',diagnostic.rows)
            if diagnostic.checks:save_rows(output/'component_reconstruction_checks.csv',diagnostic.checks)
        status.update(complete=False,error=str(error) or type(error).__name__)
        write_json(output/'run_status.json',status)
        raise
    finally:
        for value in (donor,engine):
            if value is not None:value.close()
        state=engine=donor=router=observer=None
        cleanup()


def parse_args(argv=None):
    parser=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument('--q_run',default=str(Q_RUN))
    parser.add_argument('--datasets',choices=TARGETS,nargs='+',default=list(TARGETS))
    parser.add_argument('--shots',type=int,choices=SHOTS,nargs='+',default=list(SHOTS))
    parser.add_argument('--num_workers',type=int,default=0)
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument('--dry_run',action='store_true',help='Verify weights/code/input ledgers, no model import or inference.')
    mode.add_argument('--status',help='Show saved dataset/shot progress only.')
    mode.add_argument('--resume_from',help='Verify completed jobs and resume the unchanged saved schedule.')
    for name in ('session','dataset','shot','output'):
        parser.add_argument('--_'+name,type=int if name=='shot' else str,help=argparse.SUPPRESS)
    args=parser.parse_args(argv)
    if (args.datasets!=sorted(set(args.datasets),key=TARGETS.index)
            or args.shots!=sorted(set(args.shots)) or args.num_workers<0):
        parser.error('Use unique ordered datasets/shots and nonnegative workers.')
    internal=[getattr(args,'_'+name) is not None for name in ('session','dataset','shot','output')]
    if any(internal) and (not all(internal) or args.dry_run or args.status or args.resume_from):
        parser.error('Invalid internal worker arguments.')
    tokens=sys.argv[1:] if argv is None else argv
    if args.resume_from and any(t.startswith('--') and t.split('=',1)[0]!='--resume_from' for t in tokens):
        parser.error('Resume only accepts --resume_from; settings stay locked.')
    return args


def main(argv=None):
    args=parse_args(argv)
    if args.status:
        session=project_path(args.status,ROOT);session.relative_to(RESULT_ROOT)
        state=read_json(session/'run_status.json')
        print('只显示最后保存进度，不启动模型，也不判断进程是否仍在运行。')
        print('当前数据集/shot：',state.get('current'),'；已完成：',len(state.get('completed_jobs',[])))
        print('完成状态：',state.get('complete'),'；结果目录：',session)
        if state.get('error'):print('错误/中断：',state['error'])
        return
    if args._session:
        session=project_path(args._session,ROOT);session.relative_to(RESULT_ROOT)
        worker(args,session,read_json(session/'campaign_config.json'));return
    if args.resume_from:
        session=project_path(args.resume_from,ROOT);session.relative_to(RESULT_ROOT)
        plan,state=read_json(session/'campaign_config.json'),read_json(session/'run_status.json')
    else:
        plan=preflight(project_path(args.q_run,ROOT),args.datasets,args.shots,args.num_workers)
        if args.dry_run:
            for index,key in enumerate(plan['jobs'],1):print(f"[{index}/{len(plan['jobs'])}] {key}")
            print('固定Q评分分量预检通过；未加载模型、未推理、未训练。');return
        session=new_directory(RESULT_ROOT,'Q_components_seed10')
        state=dict(complete=False,current=None,completed_jobs=[],job_results={})
        write_json(session/'campaign_config.json',plan);write_json(session/'run_status.json',state)
    with session_lock(session):
        try:
            verify_plan(plan)
            for key,job in plan['jobs'].items():
                state.update(complete=False,current=dict(dataset=job['dataset'],shot=job['shot']))
                previous=state['job_results'].get(key)
                if previous and (Path(previous)/'run_status.json').is_file() and read_json(Path(previous)/'run_status.json').get('complete'):
                    Path(previous).resolve().relative_to(session);verified_round(previous,job)
                    if key not in state['completed_jobs']:state['completed_jobs'].append(key)
                    continue
                parent=session/job['dataset'];parent.mkdir(parents=True,exist_ok=True)
                output=parent/f"{job['shot']}shot_seed10";number=2
                while output.exists():output=parent/f"{job['shot']}shot_seed10_run{number:02d}";number+=1
                state['job_results'][key]=str(output);state['current_output']=str(output)
                if key in state['completed_jobs']:state['completed_jobs'].remove(key)
                state.pop('error',None);write_json(session/'run_status.json',state)
                print(f"固定Q评分分量诊断：{job['dataset']}，{job['shot']}-shot",flush=True)
                try:
                    run_child([sys.executable,'-u',str(Path(__file__).resolve()),'--_session',str(session),
                        '--_dataset',job['dataset'],'--_shot',str(job['shot']),'--_output',str(output)])
                finally:cleanup()
                verified_round(output,job);state['completed_jobs'].append(key)
                write_json(session/'run_status.json',state)
                print('本轮子进程已退出并释放CPU/GPU资源。',flush=True)
            summarize(session,state);verify_plan(plan)
            state.update(complete=True,current=None,summary_sha256={name:digest(session/name) for name in SUMMARY_FILES})
            state.pop('error',None);write_json(session/'run_status.json',state)
            print('固定Q评分分量诊断已完成：',session,flush=True)
        except BaseException as error:
            state.update(complete=False,error=str(error) or type(error).__name__)
            write_json(session/'run_status.json',state)
            print('诊断停止，后续条件不启动。当前数据集/shot：',state.get('current'),'；目录：',session,flush=True)
            raise


if __name__=='__main__':main()
