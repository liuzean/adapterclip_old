"""R training: reuse the unchanged O training loop with one model binding."""
import argparse
import ast
import logging
from pathlib import Path
import sys
import types

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))

from cra_global_route_utils import (ARM,FORMAT,MODEL_ROUTE,SETTINGS,TRAIN_ROOT,
    training_plan,verify_plan,checked_training)
from fusion_ablation_utils import new_directory,project_path,read_json
from pqa_cra_joint_utils import session_lock
from rma_control_io import write_json
from rma_utils import cleanup,digest


def bound_loop():
    """Load O in a private namespace and redirect its one candidate import.

    This is not a general patching framework. Exactly one ImportFrom is bound
    to R; sampling, gradient accumulation, losses, RNG/checkpoint resume, source
    validation and BN checks are executed from the original O file. Original
    module globals, source files and historical campaign hashes are untouched.
    """
    source=ROOT/'models_test/pqa_cra_joint_train.py'
    tree=ast.parse(source.read_text(encoding='utf-8'),filename=str(source))
    changed=0
    for node in ast.walk(tree):
        if isinstance(node,ast.ImportFrom) and node.module=='pqa_cra_joint_model':
            if [a.name for a in node.names]!=['HeadCRAPaths']:raise ValueError('Unexpected O candidate import.')
            node.module='cra_global_route_model'
            node.names=[ast.alias(name='training_engine',asname='HeadCRAPaths')];changed+=1
    if changed!=1:raise ValueError('O loop candidate binding changed; review before reuse.')
    ast.fix_missing_locations(tree)
    module=types.ModuleType('_R_private_O_training_loop');module.__file__=str(source)
    exec(compile(tree,str(source),'exec'),module.__dict__)
    module.FORMAT=FORMAT;module.SETTINGS=SETTINGS
    module.verify_plan=verify_plan;module.select_source=select_source
    return module


def select_source(rows):
    """O-identical pixel-three mean, accepting boundary-only float roundoff."""
    import math
    from rma_utils import FIELDS
    selected=[r for r in rows if r['Category']=='Mean' and r['Condition']=='O_dual']
    if sorted(int(r['Shot']) for r in selected)!=[1,2,4]:raise ValueError('Missing R source shots.')
    values=[float(r[f]) for r in selected for f in FIELDS[3:]]
    if not all(math.isfinite(v) and -1e-6<=v<=100+1e-6 for v in values):
        raise ValueError('Invalid R source metric, beyond floating-point tolerance.')
    return sum(values)/len(values)


def parse_args(argv=None):
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    modes=p.add_mutually_exclusive_group()
    modes.add_argument('--dry_run',action='store_true');modes.add_argument('--status');modes.add_argument('--resume_from')
    p.add_argument('--_progress_file',help=argparse.SUPPRESS)
    return p.parse_args(argv)


def main(argv=None):
    args=parse_args(argv)
    if args.status:
        from pqa_cra_joint_train import show_status
        output=project_path(args.status,ROOT);output.relative_to(TRAIN_ROOT);show_status(output);return
    source,split,grouped,fresh=training_plan();verify_plan(fresh)
    if args.dry_run:
        print('R训练预检通过：同O源域/采样/初始化/参数量；仅改变CRA输出路由。未加载模型。');return
    output=project_path(args.resume_from,ROOT) if args.resume_from else new_directory(TRAIN_ROOT,'mvtec_seed10')
    output.relative_to(TRAIN_ROOT)
    if args._progress_file:write_json(project_path(args._progress_file,ROOT),dict(session=str(output),phase='training'))
    with session_lock(output):
        if args.resume_from:
            plan=read_json(output/'campaign_config.json');verify_plan(plan)
            if plan!=fresh:raise ValueError('R resume changed source/settings/route.')
            if read_json(output/'run_status.json').get('complete'):
                checked_training(output);print('R训练已完成并核对：',output);return
            if (output/'training_history.csv').exists() and not (output/'last.pth').exists():
                raise ValueError('Training history exists without the committed last.pth; do not restart over it.')
        else:
            plan=fresh;write_json(output/'campaign_config.json',plan);write_json(output/'source_split.json',split)
            write_json(output/'run_status.json',dict(complete=False,experiment='R',completed_epochs=0))
        logger=logging.getLogger('R_global_CRA');logger.setLevel(logging.INFO)
        handler=logging.FileHandler(output/'train.log',encoding='utf-8');logger.addHandler(handler)
        try:
            print('实验R：新建CRA与完整PQA两头共同学习；CRA仅作用全局头。',flush=True)
            state=bound_loop().train(output,plan,source,split,grouped,logger,resume=bool(args.resume_from))
            scope=read_json(output/'trainable_scope.json');scope.update(model_route=MODEL_ROUTE)
            write_json(output/'trainable_scope.json',scope)
            state.update(experiment='R',model_route=MODEL_ROUTE,trainable_scope_sha256=digest(output/'trainable_scope.json'))
            write_json(output/'run_status.json',state);checked_training(output)
            print(f'R训练完成：{output}\n源域best epoch={state["best_epoch"]}，权重={output/"best.pth"}',flush=True)
        except BaseException as error:
            state=read_json(output/'run_status.json');state.update(complete=False,error=str(error) or type(error).__name__)
            write_json(output/'run_status.json',state)
            progress=read_json(output/'training_progress.json') if (output/'training_progress.json').exists() else {}
            print('R训练停止，epoch/batch：',progress.get('epoch'),progress.get('batch'),'；',output,flush=True);raise
        finally:
            handler.close();logger.removeHandler(handler);cleanup()


if __name__=='__main__':main()
