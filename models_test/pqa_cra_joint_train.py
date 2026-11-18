r"""Experiment O training shared by independently initialized route entry points.

Start from H epoch14 plus CRA epoch9, or initialize a new zero-gated CRA for the
fresh_joint supplement. Train all original PQA local/global prediction-head
layers; either joint route also updates CRA. Frozen CLIP,
VA, TA, RMA and the PQA sharebn input normalization retain their original state.
Only source validation selects weights; target labels never enter training.
"""
import argparse
import copy
import hashlib
import logging
import math
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fusion_ablation_utils import new_directory, path_key, project_path, read_csv, read_json, write_csv
from h_inference import load_model
from pqa_cra_joint_utils import (ARMS, CRA_WEIGHT, ENTRY_POINTS, FORMAT, H_WEIGHT, SETTINGS,
    checked_training, result_root, select_source, session_lock, training_plan, verify_plan)
from rma_control_io import write_json, write_progress
from rma_utils import FIELDS, atomic_checkpoint, cleanup, digest


def state_digest(value):
    """Hash nested tensor state, including BN buffers, without changing it.

    The same function is used by test workers before loading selected weights.
    Values originate from state_dicts, so no model execution/import is required
    until this function is actually given tensor objects by a training worker.
    """
    hasher = hashlib.sha256()

    def visit(item):
        if isinstance(item, dict):
            hasher.update(b'dict\0')
            for key in sorted(item):
                hasher.update(str(key).encode('utf-8') + b'\0')
                visit(item[key])
        elif isinstance(item, (list, tuple)):
            hasher.update(type(item).__name__.encode() + b'\0')
            for child in item:
                visit(child)
        elif hasattr(item, 'detach'):
            tensor = item.detach().cpu().contiguous()
            hasher.update(str(tensor.dtype).encode() + b'\0')
            hasher.update(str(tuple(tensor.shape)).encode() + b'\0')
            hasher.update(tensor.numpy().tobytes())
        else:
            hasher.update((type(item).__name__ + ':' + repr(item)).encode('utf-8') + b'\0')

    visit(value)
    return hasher.hexdigest()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--resume_from', help='Resume after the latest committed complete epoch; replay any partial epoch.')
    modes.add_argument('--status', help='Read the last saved epoch/batch only; do not initialize a model.')
    parser.add_argument('--_progress_file', help=argparse.SUPPRESS)
    return parser.parse_args(argv)


def show_status(output):
    """Display persisted progress without claiming the process is still running."""
    status = read_json(output/'run_status.json')
    progress_file = output/'training_progress.json'
    progress = read_json(progress_file) if progress_file.is_file() else {}
    print('以下只显示最后保存进度，不启动模型，也不判断进程是否仍在运行。', flush=True)
    print(f'训练：epoch={progress.get("epoch")}，batch={progress.get("batch")}', flush=True)
    print(f'完整训练轮次：{status.get("completed_epochs", 0)}/15；完成={status.get("complete", False)}', flush=True)
    print('结果目录：', output, flush=True)
    if status.get('error'):
        print('错误／中断：', status['error'], flush=True)


def validate_source(state, engine, loader, split, output, epoch, progress):
    """Evaluate all held-out source queries for 1/2/4 references, using O_dual.

    The source score is the category-macro pixel-three-metric mean, then the
    mean over shots. Frozen donor metrics must remain unchanged across epochs.
    """
    from pqa_cra_joint_evaluation import evaluate_model
    directory = new_directory(output/'validation', f'epoch_{epoch:03d}')
    root = Path(state.config.test_data_path)
    expected = [dict(Category=row['cls_name'], **{'Image Path': str(root/row['img_path'])},
                     **{'Sample Type': 'Anomaly' if int(row['anomaly']) else 'Normal'})
                for row in split['validation_queries']]
    original_memory, rows = state.memory, []
    engine.set_training(False)
    try:
        for shot in (1, 2, 4):
            state.memory = ({key: value[:shot] for key, value in original_memory[0].items()},
                            {key: [value[:shot] for value in values]
                             for key, values in original_memory[1].items()})
            child = directory/f'{shot}shot'
            child.mkdir()
            references = [row for category in split['classes'] for row in
                          [r for r in split['validation_supports'] if r['cls_name'] == category][:shot]]
            if len(references) != len(split['classes'])*shot:
                raise ValueError('Source validation reference coverage differs from the locked split.')
            write_json(child/'references.json', references)
            table = evaluate_model(state, engine, loader, child, expected=expected, epoch0=epoch == 0,
                progress=lambda batch, count: progress(phase='source_validation', epoch=epoch,
                    validation_shot=shot, validation_batch=batch, processed_queries=count))
            rows.extend(dict(Shot=shot, **row) for row in table)
            cleanup()
    finally:
        state.memory = original_memory
    score = select_source(rows)
    baseline = [row for row in rows if row['Condition'] in ('K_dual', 'K_original_local')]
    baseline_path = output/'source_unadapted_metrics.csv'
    if epoch == 0:
        write_csv(baseline_path, list(baseline[0]), baseline)
    else:
        previous = {(int(row['Shot']), row['Category'], row['Condition']): row for row in read_csv(baseline_path)}
        current_keys = {(int(row['Shot']), row['Category'], row['Condition']) for row in baseline}
        if set(previous) != current_keys:
            raise ValueError('Frozen source donor category/shot coverage changed.')
        for row in baseline:
            old = previous[int(row['Shot']), row['Category'], row['Condition']]
            if any(abs(float(row[field])-float(old[field])) > .001 for field in FIELDS):
                raise ValueError('Frozen source H/K donor metrics changed during O training.')
    write_csv(directory/'metrics.csv', list(rows[0]), rows)
    engine.check_integrity()
    return score, str(directory)


def _head_bn_counters(engine):
    """Require training-mode BN throughout both full prediction heads."""
    import torch
    counters = {}
    for name in ('local_adapter', 'global_adapter'):
        for module in getattr(engine.candidate_pq, name).modules():
            if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
                if not module.training or module.num_batches_tracked is None:
                    raise ValueError('Every prediction-head BN must update statistics during training.')
                counters[id(module)] = (module, int(module.num_batches_tracked))
    if not counters:
        raise ValueError('Original complete PQA heads must contain internal BN layers.')
    return counters


def _restore_last(output, plan, engine, optimizer, initial_sha, rng, campaign_sha):
    import torch
    from rma_control_resume import restore_rng
    last = torch.load(output/'last.pth', map_location='cpu', weights_only=True)
    if (last.get('format') != FORMAT or last.get('arm') != plan['arm']
            or last.get('campaign_sha256') != campaign_sha or last.get('settings') != SETTINGS
            or last.get('h_checkpoint_sha256') != plan['h_checkpoint_sha256']
            or last.get('cra_checkpoint_sha256') != plan['cra_checkpoint_sha256']
            or last.get('initial_state_sha256') != initial_sha
            or last.get('cra_initialization') != engine.cra_initialization
            or last.get('head_initialization') != 'H14'
            or not last.get('complete_epoch')):
        raise ValueError('O resume checkpoint does not match this route, initialization or campaign.')
    history = last['history']
    if (not 0 <= last['epoch'] <= SETTINGS['epochs']
            or [int(row['epoch']) for row in history] != list(range(last['epoch']+1))
            or any(not math.isfinite(float(row['validation_score'])) for row in history)):
        raise ValueError('O committed epoch/source history is incomplete.')
    best_file = Path(last['best_file']).resolve()
    best_file.relative_to(output)
    selected = max(history, key=lambda row: float(row['validation_score']))
    if (int(selected['epoch']) != last['best_epoch'] or float(selected['validation_score']) != last['best_score']
            or digest(best_file) != last['best_file_sha256']
            or digest(output/'source_unadapted_metrics.csv') != last['source_baseline_sha256']):
        raise ValueError('O committed best weight or frozen source baseline changed.')
    best_payload = torch.load(best_file, map_location='cpu', weights_only=True)
    if (best_payload.get('epoch') != last['best_epoch']
            or best_payload.get('campaign_sha256') != campaign_sha
            or best_payload.get('validation_score') != last['best_score']):
        raise ValueError('O source-best payload disagrees with committed history.')
    engine.load_candidate(last['candidate'])
    optimizer.load_state_dict(last['optimizer'])
    engine.check_integrity(optimizer)
    # last.pth is the transaction boundary. Undo any uncommitted newer best copy.
    atomic_checkpoint(output/'best.pth', best_payload)
    write_csv(output/'training_history.csv', list(history[0]), history)
    restore_rng(last['resume_rng'], rng)
    print(f'从完整epoch={last["epoch"]}之后续训；下一轮={last["epoch"]+1}，半轮内容保留但重新计算。', flush=True)
    return history, last['best_score'], last['best_epoch'], str(best_file), last['epoch']+1, last['gradient_checks_passed']


def train(output, plan, source, split, grouped, logger, *, resume=False):
    """Run exactly the saved source episodes; all tensor work stays in this worker."""
    import torch
    from adaptcliplib import BinaryDiceLoss, FocalLoss
    from fusion_ablation_utils import RecordedPromptDataset
    from pqa_cra_joint_model import HeadCRAPaths
    from rma_control_resume import capture_rng
    from rma_joint_utils import joint_losses
    from tqdm import tqdm
    state = engine = None
    progress_state = dict(epoch=0, batch=0, arm=plan['arm'])

    def progress(**values):
        progress_state.update(values)
        write_progress(output/'training_progress.json', progress_state)

    progress(phase='initializing')
    try:
        state = load_model(H_WEIGHT, source, output, 0)
        engine = HeadCRAPaths(state, plan['arm'])
        initial_state = engine.candidate_state()
        initial_sha = state_digest(initial_state)
        initial_head_sha = state_digest({name: value for name, value in initial_state['pq'].items()
            if name.startswith(('local_adapter.', 'global_adapter.'))})
        initial_cra_sha = state_digest(initial_state['cra'])
        del initial_state
        parameters = list(engine.parameters())
        if (not parameters or len({id(p) for p in parameters}) != len(parameters)
                or not all(p.requires_grad for p in parameters)):
            raise ValueError('O optimizer parameters must be unique, trainable full-head parameters.')
        optimizer = torch.optim.AdamW(parameters, lr=SETTINGS['learning_rate'], betas=tuple(SETTINGS['betas']),
                                      weight_decay=SETTINGS['weight_decay'])
        engine.check_integrity(optimizer)
        parameter_count = sum(p.numel() for p in parameters)
        if parameter_count <= 130:
            raise ValueError('O must train complete PQA heads, not only the old 130-parameter classifier.')
        write_json(output/'trainable_scope.json', dict(arm=plan['arm'], trainable_parameters=parameter_count,
            initial_state_sha256=initial_sha, full_local_head=True, full_global_head=True,
            initial_head_state_sha256=initial_head_sha, initial_cra_state_sha256=initial_cra_sha,
            head_initialization='H14', cra_initialization=engine.cra_initialization,
            epoch0_map_donor=engine.epoch0_map_condition, epoch0_score_donor=engine.epoch0_score_donor,
            cra_trainable=engine.cra_trainable, sharebn_frozen=True, internal_head_bn_updates=True))
        base = state.loader.dataset
        train_data, val_data = copy.copy(base), copy.copy(base)
        train_data.data_all, train_data.length = split['train_queries'], len(split['train_queries'])
        val_data.data_all, val_data.length = split['validation_queries'], len(split['validation_queries'])
        val_loader = torch.utils.data.DataLoader(val_data, batch_size=2, shuffle=False, num_workers=0)
        state.memory = ({key: value.cpu() for key, value in state.memory[0].items()},
                        {key: [value.cpu() for value in values] for key, values in state.memory[1].items()})
        root = Path(state.config.test_data_path)
        indices = {path_key(root/row['img_path']): index for index, row in enumerate(train_data.data_all)}
        supports = {row['img_path']: row for pool in split['training_support_pool'].values() for row in pool}
        focal, dice, rng = FocalLoss(), BinaryDiceLoss(), random.Random(SETTINGS['seed'])
        history, best_score, best_epoch, best_file, first_epoch = [], -math.inf, None, None, 0
        gradients_passed = False
        campaign_sha = digest(output/'campaign_config.json')
        if resume and (output/'last.pth').is_file():
            history, best_score, best_epoch, best_file, first_epoch, gradients_passed = _restore_last(
                output, plan, engine, optimizer, initial_sha, rng, campaign_sha)
        for epoch in range(first_epoch, SETTINGS['epochs']+1):
            progress(phase='training' if epoch else 'epoch0_validation', epoch=epoch, batch=0)
            work = new_directory(output/'epochs', f'epoch_{epoch:03d}')
            step_rows = []
            engine.set_training(bool(epoch))
            optimizer.zero_grad(set_to_none=True)
            if epoch:
                bn_counters = _head_bn_counters(engine)
                batches = [grouped[epoch, step] for step in range(1, 691)]
                sampler = [[indices[path_key(row['query'])] for row in batch] for batch in batches]
                loader = torch.utils.data.DataLoader(train_data, batch_sampler=sampler, num_workers=0)
                for step, items in enumerate(tqdm(loader, desc=f'O {plan["arm"]} epoch{epoch}/15'), 1):
                    progress(phase='training', epoch=epoch, batch=step)
                    episode, actual = batches[step-1], [path_key(path) for path in items['img_path']]
                    if actual != [path_key(row['query']) for row in episode]:
                        raise ValueError('O training query order differs from the locked new-D episode.')
                    shot = int(episode[0]['shot'])
                    references = [supports[path] for row in episode for path in row['references'].split(' | ')]
                    support_data = RecordedPromptDataset(str(root), references, split['classes'],
                                                        train_data.transform, train_data.target_transform)
                    prompt = torch.stack([support_data[index]['img'] for index in range(len(support_data))]).to(state.device)
                    batch = len(items['cls_name'])
                    with torch.no_grad():
                        features, patches = state.model.encode_image(items['img'].to(state.device),
                            state.config.features_list, DPAM_layer=20)
                        pf, pp = state.model.encode_image(prompt, state.config.features_list, DPAM_layer=20)
                        pf, pp = pf.reshape(batch, shot, -1), [p.reshape(batch, shot, *p.shape[1:]) for p in pp]
                    globals_, pixels, raw = engine.train_forward(features, patches, pf, pp)
                    loss, parts = joint_losses(globals_, pixels, raw, items['anomaly'].to(state.device),
                        (items['img_mask'][:, 0] > .5).float().to(state.device), focal, dice, SETTINGS['fusion_weight'])
                    if not torch.isfinite(loss) or not loss.requires_grad:
                        raise ValueError('Invalid or detached O training loss.')
                    accumulation = SETTINGS['accumulation']
                    group_size = min(accumulation, len(loader)-((step-1)//accumulation)*accumulation)
                    (loss/group_size).backward()
                    if step % accumulation == 0 or step == len(loader):
                        engine.require_gradients()
                        gradients_passed = True
                        torch.nn.utils.clip_grad_norm_(parameters, SETTINGS['gradient_clip'], error_if_nonfinite=True)
                        optimizer.step()
                        optimizer.zero_grad(set_to_none=True)
                    step_rows.append(dict(epoch=epoch, batch=step, shot=shot,
                        **{name: float(value.detach()) for name, value in parts.items()}))
                    if step % 50 == 0:
                        logger.info('epoch=%s batch=%s total_loss=%.6f', epoch, step, float(loss.detach()))
                    del globals_, pixels, raw, loss, parts, prompt, features, patches, pf, pp
                if any(int(module.num_batches_tracked) <= old for module, old in bn_counters.values()):
                    raise ValueError('A complete prediction-head BN did not update during training.')
                write_csv(work/'training_steps.csv', list(step_rows[0]), step_rows)
            score, validation = validate_source(state, engine, val_loader, split, output, epoch, progress)
            engine.check_integrity(optimizer)
            verify_plan(plan)
            payload = dict(format=FORMAT, arm=plan['arm'], epoch=epoch, validation_score=score,
                settings=SETTINGS, h_checkpoint_sha256=plan['h_checkpoint_sha256'],
                cra_checkpoint_sha256=plan['cra_checkpoint_sha256'], initial_state_sha256=initial_sha,
                initial_head_state_sha256=initial_head_sha, initial_cra_state_sha256=initial_cra_sha,
                head_initialization='H14', cra_initialization=engine.cra_initialization,
                campaign_sha256=campaign_sha, candidate=engine.candidate_state())
            weight = work/'weights.pth'
            atomic_checkpoint(weight, payload)
            if score > best_score:
                best_score, best_epoch, best_file = score, epoch, str(weight)
                atomic_checkpoint(output/'best.pth', payload)
            summary = dict(epoch=epoch, validation_score=score, best_epoch=best_epoch,
                **{name: sum(row[name] for row in step_rows)/len(step_rows) if step_rows else None
                   for name in ('total_loss', 'global_loss', 'local_loss', 'fusion_loss')},
                validation_directory=validation, checkpoint=str(weight))
            history.append(summary)
            source_baseline_sha = digest(output/'source_unadapted_metrics.csv')
            atomic_checkpoint(output/'last.pth', dict(payload, optimizer=optimizer.state_dict(), history=history,
                best_score=best_score, best_epoch=best_epoch, best_file=best_file,
                best_file_sha256=digest(best_file), source_baseline_sha256=source_baseline_sha,
                complete_epoch=True, gradient_checks_passed=gradients_passed, resume_rng=capture_rng(rng)))
            write_csv(output/'training_history.csv', list(history[0]), history)
            write_json(output/'run_status.json', dict(complete=False, arm=plan['arm'], phase='epoch_complete',
                completed_epochs=epoch, best_epoch=best_epoch, best_score=best_score,
                initial_state_sha256=initial_sha, trainable_parameters=parameter_count,
                initial_head_state_sha256=initial_head_sha, initial_cra_state_sha256=initial_cra_sha,
                head_initialization='H14', cra_initialization=engine.cra_initialization))
            progress(phase='epoch_complete', completed_epochs=epoch)
            logger.info('epoch=%s source_pixel_score=%.6f best_epoch=%s', epoch, score, best_epoch)
            cleanup()
        engine.check_integrity(optimizer)
        return dict(complete=True, arm=plan['arm'], completed_epochs=SETTINGS['epochs'],
            best_epoch=best_epoch, best_score=best_score, selected_checkpoint=str(output/'best.pth'),
            selected_checkpoint_sha256=digest(output/'best.pth'),
            training_history_sha256=digest(output/'training_history.csv'),
            source_baseline_sha256=digest(output/'source_unadapted_metrics.csv'),
            trainable_scope_sha256=digest(output/'trainable_scope.json'),
            initial_state_sha256=initial_sha, trainable_parameters=parameter_count,
            initial_head_state_sha256=initial_head_sha, initial_cra_state_sha256=initial_cra_sha,
            head_initialization='H14', cra_initialization=engine.cra_initialization,
            frozen_integrity_passed=True, gradient_checks_passed=gradients_passed,
            epoch0_identity_passed=True, internal_head_bn_updates_passed=True,
            no_op_selected=best_epoch == 0)
    finally:
        if engine is not None:
            engine.close()
        state = engine = None
        cleanup()


def main(arm, entry_stem, argv=None):
    """Independent route CLI; source preflight never imports a tensor library."""
    if arm not in ARMS or entry_stem != Path(ENTRY_POINTS[arm]['train']).stem:
        raise ValueError('Training route and entry point do not match.')
    args = parse_args(argv)
    root = result_root(arm, 'train').resolve()
    if args.status:
        output = project_path(args.status, ROOT)
        output.relative_to(root)
        show_status(output)
        return
    source, split, grouped, fresh = training_plan()
    if args.resume_from:
        output = project_path(args.resume_from, ROOT)
        output.relative_to(root)
    else:
        output = new_directory(root, 'mvtec_seed10')
    receipt = project_path(args._progress_file, ROOT) if args._progress_file else None
    if receipt:
        write_json(receipt, dict(session=str(output), phase='training'))
    with session_lock(output):
        if args.resume_from:
            plan = read_json(output/'campaign_config.json')
            verify_plan(plan)
            if plan.get('arm') != arm or {k: v for k, v in plan.items() if k != 'arm'} != fresh:
                raise ValueError('O resume changes the saved training route or source contract.')
            if read_json(output/'run_status.json').get('complete') is True:
                checked_training(output, arm)
                if receipt:
                    write_json(receipt, dict(session=str(output), phase='completed'))
                print('本臂训练已完成并通过核对：', output, flush=True)
                return
            if (output/'training_history.csv').is_file() and not (output/'last.pth').is_file():
                raise ValueError('Committed training history exists but last.pth is missing; refusing to restart over it.')
        else:
            plan = dict(fresh, arm=arm)
            write_json(output/'campaign_config.json', plan)
            write_json(output/'source_split.json', split)
            write_json(output/'run_status.json', dict(complete=False, arm=arm, completed_epochs=0, phase='initializing'))
        logger = logging.getLogger('O_'+arm)
        logger.setLevel(logging.INFO)
        handler = logging.FileHandler(output/'train.log', encoding='utf-8')
        logger.addHandler(handler)
        try:
            status = train(output, plan, source, split, grouped, logger, resume=bool(args.resume_from))
            write_json(output/'run_status.json', status)
            checked_training(output, arm)
            if receipt:
                write_json(receipt, dict(session=str(output), phase='completed'))
            print(f'O-{arm}训练完成：{output}\n源域best epoch={status["best_epoch"]}；权重={status["selected_checkpoint"]}', flush=True)
        except BaseException as error:
            status = read_json(output/'run_status.json')
            status.update(complete=False, error=str(error) or 'KeyboardInterrupt')
            write_json(output/'run_status.json', status)
            progress_file = output/'training_progress.json'
            progress = read_json(progress_file) if progress_file.is_file() else {}
            print(f'训练停止：arm={arm}，epoch={progress.get("epoch")}，batch={progress.get("batch")}；后续不启动。\n{output}', flush=True)
            raise
        finally:
            handler.close()
            logger.removeHandler(handler)
            cleanup()
