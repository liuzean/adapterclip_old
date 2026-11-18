"""O target test implementation: one process per dataset/shot, two output modes."""
import argparse
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))

from fusion_ablation_utils import new_directory,project_path,read_json,read_csv,write_csv
from pqa_cra_joint_utils import (ARMS,CONDITIONS,ENTRY_POINTS,FORMAT,H_WEIGHT,SETTINGS,TEST_SUMMARIES,
    checked_training,checked_testing,compare,compare_common,result_root,session_lock,summarize,target_inputs,
    test_plan,verified_complete,verify_plan)
from rma_control_io import write_json,write_progress
from rma_utils import cleanup,digest,run_child


def worker(args,session,plan):
    import torch
    from h_inference import load_model
    from pqa_cra_joint_model import HeadCRAPaths
    from pqa_cra_joint_evaluation import evaluate_model
    from pqa_cra_joint_train import state_digest
    key=f'{args._dataset}/{args._shot}'
    if key not in plan['jobs'] or plan['arm']!=args.arm:raise ValueError('Unscheduled O worker.')
    output=project_path(args._output,ROOT)
    if output.parent!=session/args._dataset:raise ValueError('Worker output escaped O session.')
    output.mkdir(parents=True,exist_ok=False)
    status=dict(complete=False,dataset=args._dataset,shot=args._shot,processed_queries=0,arm=args.arm)
    write_json(output/'run_status.json',status)
    state=engine=None
    try:
        verify_plan(plan)
        inputs,_,historical,old_scores,original=target_inputs(plan['reference_run'],plan['dual_run'],args._dataset,args._shot)
        write_json(output/'experiment_config.json',dict(inputs['config'],experiment='O',arm=args.arm,
            settings=SETTINGS,weight=plan['weight'],conditions=CONDITIONS,
            historical_pixel_arrays_compared=False,trained_output_modes='fixed-K score and adapted full score'))
        for name in ('references.csv','sample_manifest.csv'):
            rows=read_csv(inputs['history']/name);write_csv(output/name,list(rows[0]),rows)
        state=load_model(H_WEIGHT,inputs,output,0)
        engine=HeadCRAPaths(state,args.arm)
        weight=plan['weight']
        initial=engine.candidate_state()
        initial_head=state_digest({k:v for k,v in initial['pq'].items()
            if k.startswith(('local_adapter.','global_adapter.'))})
        initial_cra=state_digest(initial['cra'])
        if (state_digest(initial)!=weight['initial_state_sha256']
            or initial_head!=weight['initial_head_state_sha256']
            or initial_cra!=weight['initial_cra_state_sha256']):
            raise ValueError('O test initialization differs from the training initialization.')
        del initial
        payload=torch.load(weight['path'],map_location='cpu',weights_only=True)
        if (payload.get('format')!=FORMAT or payload.get('arm')!=args.arm
            or payload.get('epoch')!=weight['epoch'] or payload.get('settings')!=SETTINGS
            or payload.get('campaign_sha256')!=weight['campaign_sha256']
            or payload.get('h_checkpoint_sha256')!=plan['h_checkpoint_sha256']
            or payload.get('cra_checkpoint_sha256')!=plan['cra_checkpoint_sha256']
            or payload.get('initial_state_sha256')!=weight['initial_state_sha256']
            or payload.get('head_initialization')!='H14'
            or payload.get('cra_initialization')!=('fresh_zero_gated_seed10' if args.arm=='fresh_joint' else 'selected_CRA9')
            or payload.get('initial_head_state_sha256')!=initial_head
            or payload.get('initial_cra_state_sha256')!=initial_cra):
            raise ValueError('Wrong O full-head/CRA checkpoint, arm or initialization.')
        engine.load_candidate(payload['candidate'])
        engine.set_training(False)
        def progress(batch,count):
            status.update(batch=batch,processed_queries=count)
            write_progress(output/'evaluation_progress.json',status)
        table=evaluate_model(state,engine,state.loader,output,inputs['manifest'],history_scores=old_scores,
            progress=progress,common_evaluation=True)
        checks,deltas=compare(table,historical,original,inputs['classes'])
        write_csv(output/'history_checks.csv',list(checks[0]),checks)
        write_csv(output/'deltas.csv',list(deltas[0]),deltas)
        common_deltas=compare_common(read_csv(output/'common_metrics.csv'),inputs['classes'])
        write_csv(output/'common_deltas.csv',list(common_deltas[0]),common_deltas)
        if not all(r['Passed'] for r in checks):raise ValueError('Frozen historical K/H metrics differ.')
        engine.check_integrity();verify_plan(plan)
        names=('experiment_config.json','references.csv','sample_manifest.csv','metrics_combined.csv',
            'image_scores.csv','history_checks.csv','deltas.csv',
            'common_metrics.csv','common_evaluation.json','common_deltas.csv')
        status.update(complete=True,processed_queries=len(inputs['manifest']),history_parity_passed=True,
            fixed_K_image_passed=True,frozen_integrity_passed=True,same_local_maps_passed=True,
            dual_evaluation_passed=True,
            artifact_sha256={n:digest(output/n) for n in names})
        write_json(output/'run_status.json',status)
    except BaseException as error:
        status.update(complete=False,error=str(error) or 'KeyboardInterrupt')
        write_json(output/'run_status.json',status);raise
    finally:
        if engine is not None:engine.close()
        state=engine=None;cleanup()


def parse_args(arm,argv=None):
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument('--training_run',default=str(result_root(arm,'train')/'mvtec_seed10'),
        help='Actual completed training directory; never guesses the latest numbered run.')
    p.add_argument('--resume_from');p.add_argument('--status')
    for name in ('session','output','dataset','shot','progress_file'):
        p.add_argument('--_'+name,type=int if name=='shot' else str,help=argparse.SUPPRESS)
    args=p.parse_args(argv);args.arm=arm
    if args.status and args.resume_from:p.error('Use --status or --resume_from separately.')
    hidden=[getattr(args,'_'+n) is not None for n in ('session','output','dataset','shot')]
    if any(hidden) and (not all(hidden) or args.status or args.resume_from):p.error('Incomplete internal worker arguments.')
    tokens=sys.argv[1:] if argv is None else argv
    if args.resume_from and any(t.startswith('--') and t.split('=',1)[0] not in ('--resume_from','--_progress_file') for t in tokens):
        p.error('Resume restores the recorded training/output contract.')
    args.training_run=project_path(args.training_run,ROOT)
    return args


def main(arm,entry_stem,argv=None):
    if arm not in ARMS or entry_stem!=Path(ENTRY_POINTS[arm]['test']).stem:raise ValueError('Wrong O test entry point.')
    args=parse_args(arm,argv);root=result_root(arm,'test')
    if args.status:
        session=project_path(args.status,ROOT);session.relative_to(root.resolve())
        status=read_json(session/'run_status.json')
        print('只读最后保存进度，不启动模型，也不判断进程是否仍在运行。')
        print('当前数据集/shot：',status.get('current'),'；已完成：',len(status.get('completed_jobs',[])),'/18')
        print('结果目录：',session);return
    if args._session:
        session=project_path(args._session,ROOT);session.relative_to(root.resolve())
        worker(args,session,read_json(session/'campaign_config.json'));return
    if args.resume_from:
        session=project_path(args.resume_from,ROOT);session.relative_to(root.resolve())
        plan,status=read_json(session/'campaign_config.json'),read_json(session/'run_status.json')
        verify_plan(plan)
        if plan['arm']!=arm or set(status['job_results'])-set(plan['jobs']):raise ValueError('Wrong O resume arm/jobs.')
    else:
        plan=test_plan(args.training_run,arm)
        session=new_directory(root,'O_'+arm+'_seed10')
        write_json(session/'campaign_config.json',plan)
        status=dict(complete=False,arm=arm,current=None,completed_jobs=[],job_results={})
        write_json(session/'run_status.json',status)
    if args._progress_file:write_json(project_path(args._progress_file,ROOT),dict(session=str(session),phase='testing'))
    with session_lock(session):
        try:
            for key,spec in plan['jobs'].items():
                dataset,shot=key.split('/')
                status.update(complete=False,current=dict(dataset=dataset,shot=int(shot)))
                previous=status['job_results'].get(key)
                if previous:
                    old=Path(previous).resolve();old.relative_to(session)
                    if (old/'run_status.json').is_file() and read_json(old/'run_status.json').get('complete'):
                        verified_complete(old,spec['queries'])
                        if key not in status['completed_jobs']:status['completed_jobs'].append(key)
                        continue
                parent=session/dataset;parent.mkdir(parents=True,exist_ok=True)
                output=parent/f'{shot}shot_seed10';number=2
                while output.exists():output=parent/f'{shot}shot_seed10_run{number:02d}';number+=1
                status['job_results'][key]=str(output);status['current_output']=str(output);status.pop('error',None)
                if key in status['completed_jobs']:status['completed_jobs'].remove(key)
                write_json(session/'run_status.json',status)
                print(f'O-{arm}测试：{dataset}，{shot}-shot；同时输出双输出与完整输出',flush=True)
                try:
                    run_child([sys.executable,'-u',str(ROOT/'models_test'/ENTRY_POINTS[arm]['test']),
                        '--_session',str(session),'--_output',str(output),'--_dataset',dataset,'--_shot',shot])
                finally:cleanup()
                verified_complete(output,spec['queries'])
                status['completed_jobs'].append(key);write_json(session/'run_status.json',status)
            summarize(session,status);verify_plan(plan)
            status.update(complete=True,current=None,summary_sha256={n:digest(session/n) for n in TEST_SUMMARIES})
            status.pop('error',None);write_json(session/'run_status.json',status)
            checked_testing(session,arm)
            print(f'O-{arm}六数据集测试完成：{session}',flush=True)
        except BaseException as error:
            status.update(complete=False,error=str(error) or 'KeyboardInterrupt')
            write_json(session/'run_status.json',status)
            print(f'测试停止，后续不启动：数据集/shot={status.get("current")}\n{session}',flush=True);raise
