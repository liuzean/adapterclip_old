"""Experiment O process scheduling; imports do not initialize PyTorch or CUDA.

Only the new O session and its child output directories are written. Existing
DictAS code, campaigns and model weights are never modified or imported here.
"""
import argparse
from contextlib import contextmanager
from pathlib import Path
import sys

from fusion_ablation_utils import new_directory, project_path, read_json
from pqa_cra_joint_utils import (
    ROOT, DATASETS, SHOTS, ENTRY_POINTS, REFERENCE_RUN, DUAL_RUN,
    checked_training, checked_testing, compare_arms, compare_initializations, target_inputs,
    training_plan, verify_plan,
)
from rma_control_io import write_json
from rma_utils import cleanup, digest, run_child


FORMAT = 'adaptclip-pqa-cra-full-head-workflow-v1'
STAGE_LABELS = {
    'head_only_train': '对照臂：训练完整PQA局部／全局预测头，冻结CRA',
    'head_only_test': '对照臂：六数据集1/2/4-shot，两种输出测试',
    'joint_train': '共同学习臂：从CRA第9轮继续训练CRA及完整PQA局部／全局预测头',
    'joint_test': '共同学习臂：六数据集1/2/4-shot，两种输出测试',
    'fresh_joint_train': '初始化补充臂：新建CRA，与H14完整PQA局部／全局预测头共同训练',
    'fresh_joint_test': '初始化补充臂：六数据集1/2/4-shot，历史与共同评价同时保存',
}


def stages_for(scope):
    if scope == 'both':
        return ('head_only_train', 'head_only_test', 'joint_train', 'joint_test')
    if scope == 'joint':
        return ('joint_train', 'joint_test')
    if scope == 'joint_then_fresh':
        return ('joint_train', 'joint_test', 'fresh_joint_train', 'fresh_joint_test')
    raise ValueError('Unknown experiment O workflow scope: ' + str(scope))


def stage_parts(stage):
    arm, kind = stage.rsplit('_', 1)
    if arm not in ENTRY_POINTS or kind not in ('train', 'test'):
        raise ValueError('Unknown experiment O stage: ' + str(stage))
    return arm, kind


@contextmanager
def session_lock(session):
    """Hold an OS lock only inside this new O session; release on process exit."""
    with (Path(session) / 'workflow.lock').open('a+b') as stream:
        stream.seek(0, 2)
        if stream.tell() == 0:
            stream.write(b'0')
            stream.flush()
        stream.seek(0)
        if sys.platform == 'win32':
            import msvcrt
            try:
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as error:
                raise RuntimeError('本实验O会话已由另一个进程运行，请勿同时恢复同一会话。') from error
            try:
                yield
            finally:
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            try:
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as error:
                raise RuntimeError('This experiment O session is already running.') from error
            try:
                yield
            finally:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def _child_session(session, stage):
    receipt = Path(session) / f'{stage}_receipt.json'
    if not receipt.is_file():
        return None
    row = read_json(receipt)
    if not isinstance(row.get('session'), str) or not row['session']:
        raise ValueError('Missing child session in receipt: ' + str(receipt))
    child = project_path(row['session'], ROOT)
    arm, kind = stage_parts(stage)
    expected = ROOT / 'results' / Path(ENTRY_POINTS[arm][kind]).stem
    child.relative_to(expected.resolve())
    if child == expected.resolve() or not child.is_dir():
        raise ValueError('Child receipt does not identify an experiment output directory.')
    return child


def verified_stage(session, stage):
    """Validate a receipt and exact completed child; never choose latest output."""
    child = _child_session(session, stage)
    if child is None:
        raise ValueError('Completed stage has no child receipt: ' + stage)
    arm, kind = stage_parts(stage)
    if kind == 'train':
        checked_training(child, arm)
    else:
        plan, _ = checked_testing(child, arm)
        training = verified_stage(session, arm + '_train')
        if Path(plan['training_run']).resolve() != training:
            raise ValueError('Test receipt uses a different training session than this workflow.')
        _, _, selected = checked_training(training, arm)
        if plan['training_checkpoint_sha256'] != selected['sha256']:
            raise ValueError('Test receipt does not use this workflow training best checkpoint.')
    return child


def show_progress(session, state):
    """Print saved stage, training epoch/batch or target dataset/shot only."""
    print('总记录目录：', session, flush=True)
    stage = state.get('current')
    print('状态：', state.get('phase', 'unknown'), '；全部完成：', state.get('complete') is True, flush=True)
    print('已完成阶段：', state.get('completed', []), flush=True)
    if stage == 'comparison':
        print('当前阶段：训练和测试已完成，正在分别汇总两套评价的差值。', flush=True)
    elif stage in STAGE_LABELS:
        print('当前阶段：', STAGE_LABELS[stage], flush=True)
        try:
            child = _child_session(session, stage)
            if child is None:
                print('子任务尚未写入结果目录回执。', flush=True)
            else:
                print('当前子任务目录：', child, flush=True)
                _, kind = stage_parts(stage)
                if kind == 'train':
                    path = child / 'training_progress.json'
                    progress = read_json(path) if path.is_file() else {}
                    print(f'训练：epoch={progress.get("epoch")}，batch={progress.get("batch")}', flush=True)
                else:
                    path = child / 'run_status.json'
                    progress = read_json(path) if path.is_file() else {}
                    current = progress.get('current') or {}
                    if isinstance(current, dict):
                        print(f'测试：dataset={current.get("dataset")}，shot={current.get("shot")}', flush=True)
                    else:
                        print('测试最后记录的数据集/shot：', current, flush=True)
        except (OSError, ValueError, KeyError, TypeError) as error:
            print('暂无法读取子任务进度：', str(error), flush=True)
    if state.get('error'):
        print('错误/中断：', state['error'], flush=True)
    if state.get('comparison_output'):
        print('两臂对比目录：', state['comparison_output'], flush=True)


def _verify_workflow_plan(plan, scope):
    expected = dict(format=FORMAT, scope=scope, stages=list(stages_for(scope)),
                    datasets=list(DATASETS), shots=list(SHOTS), seed=10)
    if plan.get('workflow') != expected:
        raise ValueError('Workflow scope, stages or six-dataset/three-shot schedule differs.')
    targets = plan.get('target_preflight', {})
    if set(targets) != {f'{dataset}/{shot}' for dataset in DATASETS for shot in SHOTS}:
        raise ValueError('Workflow must lock all 18 historical target conditions before training.')
    if any(not isinstance(row.get('queries'), int) or row['queries'] <= 0
           for row in targets.values()):
        raise ValueError('Target preflight has invalid historical query coverage.')
    verify_plan(plan)


def preflight_targets(plan):
    """Audit all target identities/metrics before allocating a training session.

    Only historical metadata, manifests, scores and metric receipts are read.
    Their hashes join the parent input lock; no target image/model is loaded and
    nothing is written to any historical output or the active DictAS campaign.
    """
    files = {Path(REFERENCE_RUN) / 'run_status.json', Path(DUAL_RUN) / 'run_status.json'}
    targets = {}
    for dataset in DATASETS:
        for shot in SHOTS:
            inputs, donor, _, _, _ = target_inputs(REFERENCE_RUN, DUAL_RUN, dataset, shot)
            history = Path(inputs['history']).resolve()
            donor = Path(donor).resolve()
            metadata = Path(inputs['meta']).resolve()
            files.add(metadata)
            files.update(history / name for name in (
                'experiment_config.json', 'references.csv', 'sample_manifest.csv',
                'run_status.json', 'input_audit.json', 'metrics_combined.csv', 'image_scores.csv'))
            files.update(donor / name for name in (
                'run_status.json', 'experiment_config.json', 'references.csv',
                'sample_manifest.csv', 'metrics_combined.csv', 'image_scores.csv'))
            targets[f'{dataset}/{shot}'] = dict(
                queries=len(inputs['manifest']), categories=list(inputs['classes']),
                h_history=str(history), k_history=str(donor), metadata=str(metadata))
    return dict(plan, target_preflight=targets,
                input_sha256=dict(plan['input_sha256'],
                                  **{str(path.resolve()): digest(path) for path in sorted(files)}))


def _verify_state(state, scope):
    stages = stages_for(scope)
    completed = state.get('completed')
    if not isinstance(completed, list) or completed != list(stages[:len(completed)]):
        raise ValueError('Completed stages are not a valid ordered workflow prefix.')
    if state.get('complete') is True and completed != list(stages):
        raise ValueError('Workflow completion conflicts with its stage records.')


def _comparison_verified(session, state):
    directory = state.get('comparison_output')
    artifacts = state.get('comparison_artifacts')
    if not directory or not isinstance(artifacts, dict) or not artifacts:
        return False
    directory = Path(directory).resolve()
    directory.relative_to(Path(session).resolve())
    for name, expected in artifacts.items():
        path = (directory / name).resolve()
        path.relative_to(directory)
        if digest(path) != expected:
            raise ValueError('Completed experiment O arm comparison changed: ' + str(path))
    return True


def execute(session, plan, state, scope):
    """Run one child at a time; cleanup occurs after both success and failure."""
    stages = stages_for(scope)
    try:
        _verify_workflow_plan(plan, scope)
        _verify_state(state, scope)
        for index, stage in enumerate(stages, 1):
            verify_plan(plan)
            state.update(complete=False, phase='checking', current=stage)
            state.pop('error', None)
            write_json(session / 'run_status.json', state)
            if stage in state['completed']:
                verified_stage(session, stage)
                print(f'[{index}/{len(stages)}] 已核对并复用：{STAGE_LABELS[stage]}', flush=True)
                continue
            arm, kind = stage_parts(stage)
            receipt = session / f'{stage}_receipt.json'
            previous = _child_session(session, stage)
            previous_status = (read_json(previous / 'run_status.json')
                               if previous is not None and (previous / 'run_status.json').is_file() else {})
            if previous_status.get('complete') is True:
                verified_stage(session, stage)
                print(f'[{index}/{len(stages)}] 核对并接纳已完成子任务：{STAGE_LABELS[stage]}', flush=True)
            else:
                command = [sys.executable, '-u', str(ROOT / 'models_test' / ENTRY_POINTS[arm][kind])]
                if previous is not None:
                    command += ['--resume_from', str(previous)]
                elif kind == 'test':
                    command += ['--training_run', str(verified_stage(session, arm + '_train'))]
                command += ['--_progress_file', str(receipt)]
                state['phase'] = 'running'
                write_json(session / 'run_status.json', state)
                write_json(session / f'{stage}_command.json', dict(command=command))
                print(f'[{index}/{len(stages)}] {STAGE_LABELS[stage]}', flush=True)
                print('总记录目录：', session, flush=True)
                try:
                    run_child(command)
                finally:
                    cleanup()
                verified_stage(session, stage)
            state['completed'].append(stage)
            state['phase'] = 'stage_completed'
            write_json(session / 'run_status.json', state)
            print('本阶段子进程已退出，释放其内存及CUDA上下文后再继续。', flush=True)
        if scope in ('both','joint_then_fresh'):
            state.update(complete=False, phase='comparing', current='comparison')
            write_json(session / 'run_status.json', state)
            if not _comparison_verified(session, state):
                output = new_directory(session, 'arm_comparison' if scope=='both' else 'initialization_comparison')
                if scope=='both':
                    compare_arms(verified_stage(session, 'head_only_test'),
                                 verified_stage(session, 'joint_test'), output)
                else:
                    compare_initializations(verified_stage(session,'joint_test'),
                                            verified_stage(session,'fresh_joint_test'),output)
                artifacts = {str(path.relative_to(output)): digest(path)
                             for path in output.rglob('*') if path.is_file()}
                if not artifacts:
                    raise ValueError('Arm comparison produced no result files.')
                state.update(comparison_output=str(output), comparison_artifacts=artifacts)
                write_json(session / 'run_status.json', state)
        verify_plan(plan)
        state.update(complete=True, phase='completed', current=None)
        state.pop('error', None)
        write_json(session / 'run_status.json', state)
        print('实验O串行任务全部完成：', session, flush=True)
    except BaseException as error:
        state.update(complete=False, phase='stopped', error=str(error) or type(error).__name__)
        try:
            write_json(session / 'run_status.json', state)
        except OSError as save_error:
            print('停止记录暂时无法写入：', save_error, file=sys.stderr, flush=True)
        print('运行停止，后续训练或测试不启动。', file=sys.stderr, flush=True)
        show_progress(session, state)
        raise


def main(scope, entry_stem, argv=None):
    """Shared CLI for the original arms and the warm-then-fresh sequence."""
    descriptions=dict(both='实验O：依次完成对照臂训练/测试、共同学习臂训练/测试。',
        joint='实验O：只完成共同学习臂训练，再测试该次源域best权重。',
        joint_then_fresh='实验O：CRA9共同学习训练/测试，再新建CRA共同学习训练/测试。')
    parser = argparse.ArgumentParser(
        description=descriptions[scope],
        allow_abbrev=False,
    )
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument('--status', help='Only display saved stage/progress; do not start any job.')
    choice.add_argument('--resume_from', help='Resume this workflow and verify completed child stages.')
    args = parser.parse_args(argv)
    result_root = (ROOT / 'results' / entry_stem).resolve()
    if args.status:
        session = project_path(args.status, ROOT)
        session.relative_to(result_root)
        print('以下只显示最后保存进度，不启动模型，也不据此判断进程是否仍在运行。', flush=True)
        show_progress(session, read_json(session / 'run_status.json'))
        return
    if args.resume_from:
        session = project_path(args.resume_from, ROOT)
        session.relative_to(result_root)
        if session == result_root:
            raise ValueError('Supply a specific workflow session, not the result root.')
    else:
        for stage in stages_for(scope):
            arm, kind = stage_parts(stage)
            if not (ROOT / 'models_test' / ENTRY_POINTS[arm][kind]).is_file():
                raise FileNotFoundError(ENTRY_POINTS[arm][kind])
        _, _, _, plan = training_plan()
        plan = preflight_targets(plan)
        plan = dict(plan, workflow=dict(format=FORMAT, scope=scope, stages=list(stages_for(scope)),
                                       datasets=list(DATASETS), shots=list(SHOTS), seed=10))
        _verify_workflow_plan(plan, scope)
        names=dict(both='O_both_seed10',joint='O_joint_seed10',joint_then_fresh='O_joint_then_fresh_seed10')
        session = new_directory(result_root,names[scope])
        write_json(session / 'campaign_config.json', plan)
        write_json(session / 'run_status.json', dict(complete=False, phase='created', current=None, completed=[]))
    with session_lock(session):
        plan = read_json(session / 'campaign_config.json')
        state = read_json(session / 'run_status.json')
        execute(session, plan, state, scope)

