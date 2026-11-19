"""Source-only training for the no-CRA full-head control and five-module route.

Both routes replay the locked MVTec queries and normal-reference episodes.
Weights are selected by held-out source pixel metrics over 1/2/4 references.
"""
import argparse
import copy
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
from pqa_cra_joint_train import _head_bn_counters, state_digest
from pqa_training_routes_utils import (
    ENTRY_POINTS, FORMAT, H_WEIGHT, ROUTES, SETTINGS, checked_training,
    result_root, select_source, session_lock, training_plan, verify_plan,
)
from rma_control_io import write_json, write_progress
from rma_utils import atomic_checkpoint, cleanup, digest


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--status', help='Display the last saved epoch/batch.')
    modes.add_argument('--resume_from', help='Resume after the latest complete epoch, replaying any partial epoch.')
    parser.add_argument('--_progress_file', help=argparse.SUPPRESS)
    return parser.parse_args(argv)


def show_status(output):
    """Read persisted progress without initializing the model."""
    status = read_json(output/'run_status.json')
    path = output/'training_progress.json'
    progress = read_json(path) if path.is_file() else {}
    print('以下显示最后保存进度，不启动模型，也不判断进程是否仍在运行。', flush=True)
    print(f'训练：epoch={progress.get("epoch")}，batch={progress.get("batch")}', flush=True)
    print(f'完整训练轮次：{status.get("completed_epochs", 0)}/15；完成={status.get("complete", False)}', flush=True)
    print('结果目录：', output, flush=True)
    if status.get('error'):
        print('错误／中断：', status['error'], flush=True)


def validate_source(state, engine, loader, split, output, epoch, progress):
    """Evaluate candidate outputs on every held-out query and all three shots."""
    from pqa_training_routes_test import evaluate_candidate

    directory = new_directory(output/'validation', f'epoch_{epoch:03d}')
    root = Path(state.config.test_data_path)
    expected = [dict(Category=row['cls_name'], **{'Image Path': str(root/row['img_path'])},
                     **{'Sample Type': 'Anomaly' if int(row['anomaly']) else 'Normal'})
                for row in split['validation_queries']]
    memory, rows = state.memory, []
    engine.set_training(False)
    try:
        for shot in (1, 2, 4):
            state.memory = ({key: value[:shot] for key, value in memory[0].items()},
                            {key: [value[:shot] for value in values] for key, values in memory[1].items()})
            child = directory/f'{shot}shot'
            child.mkdir()
            references = []
            for category in split['classes']:
                pool = [row for row in split['validation_supports'] if row['cls_name'] == category]
                references.extend(pool[:shot])
            if len(references) != len(split['classes'])*shot:
                raise ValueError('Source validation does not cover the locked reference count.')
            write_json(child/'references.json', references)
            table = evaluate_candidate(state, engine, loader, child, expected,
                progress=lambda batch, count: progress(phase='source_validation', epoch=epoch,
                    validation_shot=shot, validation_batch=batch, processed_queries=count),
                common_evaluation=False, epoch0=epoch == 0)
            rows.extend(dict(Shot=shot, **row) for row in table)
            cleanup()
    finally:
        state.memory = memory
    score = select_source(rows)
    write_csv(directory/'metrics.csv', list(rows[0]), rows)
    if epoch == 0:
        write_csv(output/'source_epoch0_metrics.csv', list(rows[0]), rows)
    engine.check_integrity()
    return score, str(directory)


def _restore_last(output, plan, engine, optimizer, initial_sha, support_rng, campaign_sha):
    """Restore one complete-epoch transaction and discard uncommitted selection."""
    import torch
    from rma_control_resume import restore_rng

    last = torch.load(output/'last.pth', map_location='cpu', weights_only=True)
    expected = dict(format=FORMAT, route=plan['route'], settings=SETTINGS,
        campaign_sha256=campaign_sha, initial_state_sha256=initial_sha,
        initialization=plan['initialization'], engine_initialization=engine.initialization_metadata)
    if any(last.get(key) != value for key, value in expected.items()) or last.get('complete_epoch') is not True:
        raise ValueError('Resume weight differs from this route, source campaign or initialization.')
    history = last['history']
    if (not 0 <= last['epoch'] <= SETTINGS['epochs']
        or [int(row['epoch']) for row in history] != list(range(last['epoch']+1))
        or any(not math.isfinite(float(row['validation_score'])) for row in history)):
        raise ValueError('Committed source history is incomplete or invalid.')
    selected = max(history, key=lambda row: float(row['validation_score']))
    best_file = Path(last['best_file']).resolve()
    best_file.relative_to(output)
    if (int(selected['epoch']) != last['best_epoch']
        or float(selected['validation_score']) != last['best_score']
        or digest(best_file) != last['best_file_sha256']
        or digest(output/'source_epoch0_metrics.csv') != last['source_baseline_sha256']):
        raise ValueError('Committed source best or epoch0 reference metrics changed.')
    best = torch.load(best_file, map_location='cpu', weights_only=True)
    if (best.get('format') != FORMAT or best.get('route') != plan['route']
        or best.get('campaign_sha256') != campaign_sha or best.get('epoch') != last['best_epoch']
        or best.get('validation_score') != last['best_score']):
        raise ValueError('Selected payload does not match the committed selection.')
    engine.load_candidate(last['candidate'])
    optimizer.load_state_dict(last['optimizer'])
    engine.check_integrity(optimizer)
    atomic_checkpoint(output/'best.pth', best)
    write_csv(output/'training_history.csv', list(history[0]), history)
    restore_rng(last['resume_rng'], support_rng)
    print(f'从完整epoch={last["epoch"]}后继续；下一轮={last["epoch"]+1}。半轮重新计算。', flush=True)
    return history, last['best_score'], last['best_epoch'], str(best_file), last['epoch']+1, last['gradient_checks_passed']


def train(output, plan, source, split, grouped, logger, *, resume=False):
    """Replay each recorded query/support batch with route-specific trainables."""
    import torch
    from adaptcliplib import BinaryDiceLoss, FocalLoss
    from fusion_ablation_utils import RecordedPromptDataset
    from pqa_training_routes_model import TrainingRouteEngine
    from rma_control_resume import capture_rng
    from rma_joint_utils import joint_losses
    from tqdm import tqdm

    state = engine = None
    saved_progress = dict(route=plan['route'], epoch=0, batch=0)

    def progress(**values):
        saved_progress.update(values)
        write_progress(output/'training_progress.json', saved_progress)

    progress(phase='initializing')
    try:
        # This supplies the frozen CLIP, data loaders and reference memory. The
        # five-module engine separately constructs every candidate module fresh.
        state = load_model(H_WEIGHT, source, output, 0)
        engine = TrainingRouteEngine(state, plan['route'], model_spec=plan['rma_spec'])
        engine.check_initialization()
        initial = engine.candidate_state()
        initial_sha = state_digest(initial)
        initial_head_sha = state_digest({name: value for name, value in engine.candidate_pq.state_dict().items()
            if name.startswith(('local_adapter.', 'global_adapter.'))})
        del initial
        parameters = list(engine.parameters())
        if (not parameters or len(parameters) != len({id(parameter) for parameter in parameters})
            or not all(parameter.requires_grad for parameter in parameters)):
            raise ValueError('Trainable parameters must be nonempty, unique and enabled.')
        optimizer = torch.optim.AdamW(parameters, lr=SETTINGS['learning_rate'],
            betas=tuple(SETTINGS['betas']), weight_decay=SETTINGS['weight_decay'])
        engine.check_integrity(optimizer)
        parameter_count = sum(parameter.numel() for parameter in parameters)
        scope = dict(route=plan['route'], trainable_parameters=parameter_count,
            initial_state_sha256=initial_sha, initial_head_state_sha256=initial_head_sha,
            initialization=plan['initialization'], engine_initialization=engine.initialization_metadata,
            full_local_head=True, full_global_head=True,
            full_five_modules=plan['route'] == 'five_scratch',
            cra_trainable=plan['route'] == 'five_scratch',
            sharebn_frozen=plan['route'] == 'head_control', internal_head_bn_updates=True)
        write_json(output/'trainable_scope.json', scope)

        base = state.loader.dataset
        train_data, val_data = copy.copy(base), copy.copy(base)
        train_data.data_all, train_data.length = split['train_queries'], len(split['train_queries'])
        val_data.data_all, val_data.length = split['validation_queries'], len(split['validation_queries'])
        val_loader = torch.utils.data.DataLoader(val_data, batch_size=SETTINGS['batch_size'],
                                                 shuffle=False, num_workers=0)
        state.memory = ({key: value.cpu() for key, value in state.memory[0].items()},
                        {key: [value.cpu() for value in values] for key, values in state.memory[1].items()})
        root = Path(state.config.test_data_path)
        indices = {path_key(root/row['img_path']): index for index, row in enumerate(train_data.data_all)}
        supports = {row['img_path']: row for pool in split['training_support_pool'].values() for row in pool}
        focal, dice = FocalLoss(), BinaryDiceLoss()
        support_rng = random.Random(SETTINGS['seed'])
        history, best_score, best_epoch, best_file, first_epoch = [], -math.inf, None, None, 0
        gradients_passed = False
        campaign_sha = digest(output/'campaign_config.json')
        if resume and (output/'last.pth').is_file():
            history, best_score, best_epoch, best_file, first_epoch, gradients_passed = _restore_last(
                output, plan, engine, optimizer, initial_sha, support_rng, campaign_sha)
        for epoch in range(first_epoch, SETTINGS['epochs']+1):
            progress(phase='training' if epoch else 'epoch0_validation', epoch=epoch, batch=0)
            work = new_directory(output/'epochs', f'epoch_{epoch:03d}')
            steps = []
            engine.set_training(bool(epoch))
            optimizer.zero_grad(set_to_none=True)
            if epoch:
                bn_counters = _head_bn_counters(engine)
                step_ids = sorted(step for saved_epoch, step in grouped if saved_epoch == epoch)
                batches = [grouped[epoch, step] for step in step_ids]
                sampler = [[indices[path_key(row['query'])] for row in batch] for batch in batches]
                loader = torch.utils.data.DataLoader(train_data, batch_sampler=sampler, num_workers=0)
                for step, items in enumerate(tqdm(loader, desc=f'{plan["route"]} epoch{epoch}/15'), 1):
                    progress(phase='training', epoch=epoch, batch=step)
                    episode = batches[step-1]
                    if [path_key(path) for path in items['img_path']] != [path_key(row['query']) for row in episode]:
                        raise ValueError('Training query identity/order differs from the source episode.')
                    shot = int(episode[0]['shot'])
                    references = [supports[name] for row in episode for name in row['references'].split(' | ')]
                    support_data = RecordedPromptDataset(str(root), references, split['classes'],
                        train_data.transform, train_data.target_transform)
                    prompt = torch.stack([support_data[index]['img'] for index in range(len(support_data))]).to(state.device)
                    batch_size = len(items['cls_name'])
                    with torch.no_grad():
                        features, patches = state.model.encode_image(items['img'].to(state.device),
                            state.config.features_list, DPAM_layer=20)
                        reference_features, reference_patches = state.model.encode_image(
                            prompt, state.config.features_list, DPAM_layer=20)
                        reference_features = reference_features.reshape(batch_size, shot, -1)
                        reference_patches = [value.reshape(batch_size, shot, *value.shape[1:]) for value in reference_patches]
                    globals_, pixels, raw = engine.train_forward(features, patches, reference_features, reference_patches)
                    loss, parts = joint_losses(globals_, pixels, raw, items['anomaly'].to(state.device),
                        (items['img_mask'][:, 0] > .5).float().to(state.device), focal, dice, SETTINGS['fusion_weight'])
                    if not torch.isfinite(loss) or not loss.requires_grad:
                        raise ValueError('Training loss is nonfinite or disconnected.')
                    accumulation = SETTINGS['accumulation']
                    group_size = min(accumulation, len(loader)-((step-1)//accumulation)*accumulation)
                    (loss/group_size).backward()
                    if step % accumulation == 0 or step == len(loader):
                        engine.require_gradients()
                        gradients_passed = True
                        torch.nn.utils.clip_grad_norm_(parameters, SETTINGS['gradient_clip'], error_if_nonfinite=True)
                        optimizer.step()
                        optimizer.zero_grad(set_to_none=True)
                    steps.append(dict(epoch=epoch, batch=step, shot=shot,
                                      **{name: float(value.detach()) for name, value in parts.items()}))
                    if step % 50 == 0:
                        logger.info('epoch=%s batch=%s total_loss=%.6f', epoch, step, float(loss.detach()))
                    del globals_, pixels, raw, loss, parts, prompt, features, patches, reference_features, reference_patches
                if any(int(module.num_batches_tracked) <= previous for module, previous in bn_counters.values()):
                    raise ValueError('A full prediction-head BN failed to update its running statistics.')
                write_csv(work/'training_steps.csv', list(steps[0]), steps)

            score, validation_directory = validate_source(state, engine, val_loader, split, output, epoch, progress)
            engine.check_integrity(optimizer)
            verify_plan(plan)
            payload = dict(format=FORMAT, route=plan['route'], epoch=epoch, validation_score=score,
                settings=SETTINGS, campaign_sha256=campaign_sha, initial_state_sha256=initial_sha,
                initial_head_state_sha256=initial_head_sha, initialization=plan['initialization'],
                engine_initialization=engine.initialization_metadata, model_spec=plan['rma_spec'],
                candidate=engine.candidate_state())
            weight = work/'weights.pth'
            atomic_checkpoint(weight, payload)
            if score > best_score:
                best_score, best_epoch, best_file = score, epoch, str(weight)
                atomic_checkpoint(output/'best.pth', payload)
            summary = dict(epoch=epoch, validation_score=score, best_epoch=best_epoch,
                **{name: sum(row[name] for row in steps)/len(steps) if steps else None
                   for name in ('total_loss', 'global_loss', 'local_loss', 'fusion_loss')},
                validation_directory=validation_directory, checkpoint=str(weight))
            history.append(summary)
            baseline_sha = digest(output/'source_epoch0_metrics.csv')
            atomic_checkpoint(output/'last.pth', dict(payload, optimizer=optimizer.state_dict(), history=history,
                best_score=best_score, best_epoch=best_epoch, best_file=best_file,
                best_file_sha256=digest(best_file), source_baseline_sha256=baseline_sha,
                complete_epoch=True, gradient_checks_passed=gradients_passed, resume_rng=capture_rng(support_rng)))
            write_csv(output/'training_history.csv', list(history[0]), history)
            write_json(output/'run_status.json', dict(complete=False, route=plan['route'], phase='epoch_complete',
                completed_epochs=epoch, best_epoch=best_epoch, best_score=best_score,
                initial_state_sha256=initial_sha, initial_head_state_sha256=initial_head_sha,
                trainable_parameters=parameter_count))
            progress(phase='epoch_complete', completed_epochs=epoch)
            logger.info('epoch=%s source_pixel_score=%.6f best_epoch=%s', epoch, score, best_epoch)
            cleanup()
        engine.check_integrity(optimizer)
        return dict(complete=True, route=plan['route'], completed_epochs=SETTINGS['epochs'],
            best_epoch=best_epoch, best_score=best_score, selected_checkpoint=str(output/'best.pth'),
            selected_checkpoint_sha256=digest(output/'best.pth'),
            training_history_sha256=digest(output/'training_history.csv'),
            source_baseline_sha256=digest(output/'source_epoch0_metrics.csv'),
            trainable_scope_sha256=digest(output/'trainable_scope.json'),
            initial_state_sha256=initial_sha, initial_head_state_sha256=initial_head_sha,
            initialization=plan['initialization'], engine_initialization=engine.initialization_metadata,
            trainable_parameters=parameter_count, frozen_integrity_passed=True,
            gradient_checks_passed=gradients_passed, epoch0_validation_passed=True,
            internal_head_bn_updates_passed=True, no_op_selected=best_epoch == 0)
    finally:
        if engine is not None:
            engine.close()
        state = engine = None
        cleanup()


def main(route, entry_stem, argv=None):
    """Launch one training route, or display/recover its own saved session."""
    if route not in ROUTES or entry_stem != Path(ENTRY_POINTS[route]['train']).stem:
        raise ValueError('Training route and entry point differ.')
    args = parse_args(argv)
    root = result_root(route, 'train').resolve()
    if args.status:
        output = project_path(args.status, ROOT)
        output.relative_to(root)
        show_status(output)
        return
    source, split, grouped, fresh = training_plan(route)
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
            if plan != fresh:
                raise ValueError('Resume changes the saved route, initialization or source plan.')
            if read_json(output/'run_status.json').get('complete') is True:
                checked_training(output, route)
                if receipt:
                    write_json(receipt, dict(session=str(output), phase='completed'))
                print('训练已完成且核对通过：', output, flush=True)
                return
            if (output/'training_history.csv').is_file() and not (output/'last.pth').is_file():
                raise ValueError('Committed history exists without its epoch checkpoint.')
        else:
            plan = fresh
            write_json(output/'campaign_config.json', plan)
            write_json(output/'source_split.json', split)
            write_json(output/'run_status.json', dict(complete=False, route=route, completed_epochs=0, phase='initializing'))
        logger = logging.getLogger('pqa_training_route_'+route)
        logger.setLevel(logging.INFO)
        handler = logging.FileHandler(output/'train.log', encoding='utf-8')
        logger.addHandler(handler)
        try:
            status = train(output, plan, source, split, grouped, logger, resume=bool(args.resume_from))
            write_json(output/'run_status.json', status)
            checked_training(output, route)
            if receipt:
                write_json(receipt, dict(session=str(output), phase='completed'))
            print(f'{route}训练完成：{output}\n源域best epoch={status["best_epoch"]}；权重={status["selected_checkpoint"]}', flush=True)
        except BaseException as error:
            status = read_json(output/'run_status.json')
            status.update(complete=False, error=str(error) or type(error).__name__)
            write_json(output/'run_status.json', status)
            path = output/'training_progress.json'
            progress = read_json(path) if path.is_file() else {}
            print(f'训练停止：route={route}，epoch={progress.get("epoch")}，batch={progress.get("batch")}。\n{output}', flush=True)
            raise
        finally:
            handler.close()
            logger.removeHandler(handler)
            cleanup()
