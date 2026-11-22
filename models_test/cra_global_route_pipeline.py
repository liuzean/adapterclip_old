r"""实验R：先训练全局专用CRA，再测试六数据集1/2/4-shot；status/resume可用。"""
import argparse
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))

from cra_global_route_utils import (PIPE_ROOT,TRAIN_ROOT,TEST_ROOT,training_plan,reference_plan,
    verify_plan,checked_training,checked_testing)
from fusion_ablation_utils import new_directory,project_path,read_json
from pqa_cra_joint_utils import session_lock
from rma_control_io import write_json
from rma_utils import cleanup,run_child


def child_session(session,stage):
    receipt=Path(session)/(stage+'_receipt.json')
    if not receipt.exists():return None
    child=project_path(read_json(receipt)['session'],ROOT)
    root=TRAIN_ROOT if stage=='train' else TEST_ROOT
    child.relative_to(root)
    if child==root or not child.is_dir():raise ValueError('R receipt is not a child run directory.')
    return child


def show_status(session,state):
    print('只显示最后保存进度，不启动模型，也不判断进程是否仍在运行。')
    print('总记录目录：',session,'；当前阶段：',state.get('current'),'；已完成：',state.get('completed',[]))
    stage=state.get('current')
    if stage in ('train','test'):
        child=child_session(session,stage)
        if child:
            file=child/('training_progress.json' if stage=='train' else 'run_status.json')
            progress=read_json(file) if file.exists() else {}
            if stage=='train':print('训练：epoch=',progress.get('epoch'),'，batch=',progress.get('batch'))
            else:print('测试：数据集/shot=',progress.get('current'))
            print('子任务目录：',child)
    if state.get('error'):print('错误/中断：',state['error'])
    print('全部完成：',state.get('complete',False))


def parse_args(argv=None):
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    mode=p.add_mutually_exclusive_group();mode.add_argument('--dry_run',action='store_true');mode.add_argument('--status');mode.add_argument('--resume_from')
    return p.parse_args(argv)


def main(argv=None):
    args=parse_args(argv)
    if args.status:
        session=project_path(args.status,ROOT);session.relative_to(PIPE_ROOT)
        show_status(session,read_json(session/'run_status.json'));return
    if args.resume_from:
        session=project_path(args.resume_from,ROOT);session.relative_to(PIPE_ROOT)
        plan,state=read_json(session/'campaign_config.json'),read_json(session/'run_status.json')
        if state['completed']!=['train','test'][:len(state['completed'])]:raise ValueError('R workflow stage order changed.')
    else:
        _,_,_,plan=training_plan();references=reference_plan()
        plan=dict(plan,workflow='R_train_then_test_v1',target_jobs=references['jobs'],
            input_sha256=dict(plan['input_sha256'],**references['input_sha256']))
        verify_plan(plan)
        if args.dry_run:
            print('R完整预检通过：训练15轮＋源域选优；已有O/Q/原A参考及六集18条件已核对。未训练或推理。')
            for key in plan['target_jobs']:print(key)
            return
        session=new_directory(PIPE_ROOT,'R_global_seed10');write_json(session/'campaign_config.json',plan)
        state=dict(complete=False,current=None,completed=[]);write_json(session/'run_status.json',state)
    with session_lock(session):
        try:
            verify_plan(plan)
            if plan.get('workflow')!='R_train_then_test_v1':raise ValueError('Wrong R workflow.')
            for stage in ('train','test'):
                state.update(complete=False,current=stage);state.pop('error',None)
                write_json(session/'run_status.json',state)
                child=child_session(session,stage)
                if child and read_json(child/'run_status.json').get('complete'):
                    if stage=='train':checked_training(child)
                    else:
                        tested,_=checked_testing(child)
                        train=child_session(session,'train');_,_,weight=checked_training(train)
                        if Path(tested['training_run'])!=train or tested['weight']['sha256']!=weight['sha256']:
                            raise ValueError('R test used a different training child.')
                    if stage not in state['completed']:state['completed'].append(stage)
                    write_json(session/'run_status.json',state);print('已核对并复用完成阶段：',stage,flush=True);continue
                if stage in state['completed']:raise ValueError('Completed R stage lost its verified child.')
                entry='train_cra_global_route.py' if stage=='train' else 'test_cra_global_route.py'
                command=[sys.executable,'-u',str(ROOT/'models_test'/entry),'--_progress_file',str(session/(stage+'_receipt.json'))]
                if child:command+=['--resume_from',str(child)]
                elif stage=='test':
                    training=child_session(session,'train');checked_training(training)
                    command+=['--training_run',str(training)]
                print('[实验R] '+('训练完整PQA两头和全局专用CRA' if stage=='train' else '测试六数据集各1/2/4-shot'),flush=True)
                try:run_child(command)
                finally:cleanup()
                child=child_session(session,stage)
                if child is None:raise ValueError('R child exited without its output receipt.')
                if stage=='train':checked_training(child)
                else:
                    tested,_=checked_testing(child);training=child_session(session,'train')
                    _,_,weight=checked_training(training)
                    if Path(tested['training_run'])!=training or tested['weight']['sha256']!=weight['sha256']:
                        raise ValueError('R target test checkpoint differs from this workflow.')
                state['completed'].append(stage);write_json(session/'run_status.json',state)
            verify_plan(plan);state.update(complete=True,current=None);state.pop('error',None)
            write_json(session/'run_status.json',state);print('R训练和全部测试完成：',session,flush=True)
        except BaseException as error:
            state.update(complete=False,error=str(error) or type(error).__name__);write_json(session/'run_status.json',state)
            print('R运行停止，后续任务未启动。',flush=True);show_status(session,state);raise


if __name__=='__main__':main()
