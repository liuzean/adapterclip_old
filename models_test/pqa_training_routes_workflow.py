"""Run the O no-CRA head control and experiment P in a recorded sequence."""
import argparse
from pathlib import Path
import sys

from fusion_ablation_utils import new_directory, project_path, read_json
from pqa_training_routes_utils import (
    ROOT, ENTRY_POINTS, DATASETS, SHOTS, checked_training, checked_testing,
    training_plan, target_preflight, verify_plan, session_lock,
)
from rma_control_io import write_json
from rma_utils import cleanup, run_child

STAGES=('head_control_train','head_control_test','five_scratch_train','five_scratch_test')
LABELS=dict(
    head_control_train='O补充对照：关闭CRA，训练完整PQA两个预测头',
    head_control_test='O补充对照：六数据集1/2/4-shot测试',
    five_scratch_train='实验P：VA、TA、完整PQA、RMA、CRA从第1轮共同训练',
    five_scratch_test='实验P：六数据集1/2/4-shot测试',
)


def stage_parts(stage):
    route,phase=stage.rsplit('_',1)
    if route not in ENTRY_POINTS or phase not in ('train','test'):
        raise ValueError('Unknown training-sequence stage.')
    return route,phase


def child_session(session,stage):
    receipt=Path(session)/(stage+'_receipt.json')
    if not receipt.is_file():
        return None
    child=project_path(read_json(receipt)['session'],ROOT)
    route,phase=stage_parts(stage)
    expected=ROOT/'results'/Path(ENTRY_POINTS[route][phase]).stem
    child.relative_to(expected.resolve())
    if child==expected.resolve() or not child.is_dir():
        raise ValueError('Stage receipt does not identify a child output directory.')
    return child


def verified_stage(session,stage):
    child=child_session(session,stage)
    if child is None:
        raise ValueError('Completed stage lacks its child receipt.')
    route,phase=stage_parts(stage)
    if phase=='train':
        checked_training(child,route)
    else:
        plan,_=checked_testing(child,route)
        train=verified_stage(session,route+'_train')
        if Path(plan['training_run']).resolve()!=train:
            raise ValueError('Test receipt points to another training session.')
        _,_,weight=checked_training(train,route)
        if plan['weight']['sha256']!=weight['sha256']:
            raise ValueError('Test did not use this sequence source-best checkpoint.')
    return child


def show_progress(session,state):
    print('总记录目录：',session,flush=True)
    print('状态：',state.get('phase'),'；已完成阶段：',state.get('completed',[]),flush=True)
    stage=state.get('current')
    if stage in LABELS:
        print('当前阶段：',LABELS[stage],flush=True)
        try:
            child=child_session(session,stage)
            if child is not None:
                print('当前子任务目录：',child,flush=True)
                _,phase=stage_parts(stage)
                file=child/('training_progress.json' if phase=='train' else 'run_status.json')
                progress=read_json(file) if file.is_file() else {}
                if phase=='train':
                    print(f'训练：epoch={progress.get("epoch")}，batch={progress.get("batch")}',flush=True)
                else:
                    current=progress.get('current') or {}
                    print(f'测试：dataset={current.get("dataset")}，shot={current.get("shot")}',flush=True)
        except (OSError,KeyError,TypeError,ValueError) as error:
            print('暂无法读取子任务进度：',error,flush=True)
    if state.get('error'):
        print('错误或中断：',state['error'],flush=True)


def execute(session,plan,state):
    if plan.get('sequence')!=dict(stages=list(STAGES),datasets=list(DATASETS),shots=list(SHOTS),seed=10):
        raise ValueError('Recorded training sequence differs.')
    completed=state.get('completed')
    if not isinstance(completed,list) or completed!=list(STAGES[:len(completed)]):
        raise ValueError('Completed stages are not an ordered sequence prefix.')
    try:
        verify_plan(plan)
        for index,stage in enumerate(STAGES,1):
            state.update(complete=False,phase='checking',current=stage)
            state.pop('error',None)
            write_json(session/'run_status.json',state)
            if stage in state['completed']:
                verified_stage(session,stage)
                print(f'[{index}/4] 已核对并复用：{LABELS[stage]}',flush=True)
                continue
            route,phase=stage_parts(stage)
            previous=child_session(session,stage)
            status_file=previous/'run_status.json' if previous is not None else None
            previous_state=read_json(status_file) if status_file is not None and status_file.is_file() else {}
            if previous_state.get('complete') is True:
                verified_stage(session,stage)
            else:
                command=[sys.executable,'-u',str(ROOT/'models_test'/ENTRY_POINTS[route][phase])]
                can_resume=previous is not None and (previous/'campaign_config.json').is_file() and status_file.is_file()
                if previous is not None and not can_resume:
                    if any((previous/name).exists() for name in ('last.pth','training_history.csv','best.pth')):
                        raise ValueError('Child progress metadata is missing beside saved weights/history.')
                    print('上次子任务尚未完成初始化，保留该目录并重新启动本阶段。',flush=True)
                if can_resume:
                    command.extend(['--resume_from',str(previous)])
                elif phase=='test':
                    command.extend(['--training_run',str(verified_stage(session,route+'_train'))])
                command.extend(['--_progress_file',str(session/(stage+'_receipt.json'))])
                state['phase']='running'
                write_json(session/'run_status.json',state)
                write_json(session/(stage+'_command.json'),dict(command=command))
                print(f'[{index}/4] {LABELS[stage]}',flush=True)
                try:
                    run_child(command)
                finally:
                    cleanup()
                verified_stage(session,stage)
            state['completed'].append(stage)
            state['phase']='stage_completed'
            write_json(session/'run_status.json',state)
        verify_plan(plan)
        state.update(complete=True,phase='completed',current=None)
        state.pop('error',None)
        write_json(session/'run_status.json',state)
        print('两组训练和测试均已完成：',session,flush=True)
    except BaseException as error:
        state.update(complete=False,phase='stopped',error=str(error) or type(error).__name__)
        write_json(session/'run_status.json',state)
        print('运行停止，后续训练或测试不启动。',flush=True)
        show_progress(session,state)
        raise


def main(entry_stem,argv=None):
    parser=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    modes=parser.add_mutually_exclusive_group()
    modes.add_argument('--status',help='Display recorded stage and epoch/batch or dataset/shot.')
    modes.add_argument('--resume_from',help='Resume and verify completed stages from this session.')
    args=parser.parse_args(argv)
    output_root=(ROOT/'results'/entry_stem).resolve()
    if args.status:
        session=project_path(args.status,ROOT)
        session.relative_to(output_root)
        print('只显示最后保存进度，不启动模型，也不判断进程是否仍在运行。',flush=True)
        show_progress(session,read_json(session/'run_status.json'))
        return
    if args.resume_from:
        session=project_path(args.resume_from,ROOT)
        session.relative_to(output_root)
    else:
        _,_,_,source=training_plan('head_control')
        targets=target_preflight()
        plan=dict(source,target_preflight=targets['jobs'],
            input_sha256=dict(source['input_sha256'],**targets['target_input_sha256']),
            sequence=dict(stages=list(STAGES),datasets=list(DATASETS),shots=list(SHOTS),seed=10))
        session=new_directory(output_root,'O_control_P_scratch_seed10')
        write_json(session/'campaign_config.json',plan)
        write_json(session/'run_status.json',dict(complete=False,phase='created',current=None,completed=[]))
    with session_lock(session):
        execute(session,read_json(session/'campaign_config.json'),read_json(session/'run_status.json'))
