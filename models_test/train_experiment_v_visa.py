r"""VisA-source training pipeline for Experiment V (H / New-D -> O / fresh_joint -> P / five_scratch).

Trains Experiment V's three CLIP adapter checkpoints on the VisA dataset so that
target evaluation on MVTec-AD uses strictly cross-dataset (VisA-trained) weights
with zero target leakage.

Saved checkpoint paths mirror Experiment V's MVTec-trained weight layout:
  - Stage H (New-D):
      results/train_rma_scratch_new/visa_seed10/best.pth
  - Stage O (fresh_joint):
      results/train_pqa_cra_fresh/visa_seed10/best.pth
  - Stage P (five_scratch):
      results/train_five_adapters_scratch/visa_seed10/best.pth

Each stage follows the exact MVTec recipe (80/20 stratified VisA held-out source
split, 1/2/4-shot reference rotation, AdamW lr=1e-4, batch_size=2, accum=4,
gradient_clip=1.0, fusion_weight=1.0, 15 epochs, source validation selection)
and supports clean epoch-level resume from last.pth if interrupted.
"""
from __future__ import annotations

import argparse
import copy
import logging
import math
import random
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
MODELS_TEST = Path(__file__).resolve().parent
for _p in (str(ROOT), str(MODELS_TEST)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from fusion_ablation_utils import path_key, project_path, read_csv, read_json, write_csv
from rma_control_io import write_json, write_progress
from rma_utils import FIELDS, atomic_checkpoint, check_frozen, cleanup, curves, digest, freeze_base, save_tables, source_split

DEFAULT_VISA_PATH = Path(r"E:\projects\datasets\Visa")
DEFAULT_PRETRAINED_MODEL = Path(r"E:\projects\FSAD\AdaptCLIP\checkpoint\train_base\ViT-L-14-336px.pt")

STAGE_OUTPUT_DIRS = {
    "H": ROOT / "results" / "train_rma_scratch_new" / "visa_seed10",
    "O": ROOT / "results" / "train_pqa_cra_fresh" / "visa_seed10",
    "P": ROOT / "results" / "train_five_adapters_scratch" / "visa_seed10",
}

COMPLETE_FLAG_NAME = "train_complete.flag"

H_FORMAT = "adaptclip-rma-scratch-v1"
O_FORMAT = "adaptclip-pqa-full-heads-cra-v2"
P_FORMAT = "adaptclip-pqa-training-routes-v1"

VISA_BASE_PROTOCOL = dict(
    dataset="visa",
    features_list=[6, 12, 18, 24],
    image_size=518,
    n_ctx=12,
    vl_reduction=4,
    pq_mid_dim=128,
    pq_context=True,
    visual_learner=True,
    textual_learner=True,
    pq_learner=True,
    fusion_type="average_mean",
    sigma=4,
    batch_size=2,
    k_shots=1,
    seed=10,
)

TRAIN_SETTINGS = dict(
    seed=10,
    epochs=15,
    batch_size=2,
    accumulation=4,
    optimizer="adamw",
    learning_rate=1e-4,
    betas=[0.9, 0.999],
    weight_decay=1e-4,
    gradient_clip=1.0,
    num_workers=0,
    train_reference_shots=[1, 2, 4],
    fusion_weight=1.0,
    train_local_fraction=0.25,
    deploy_local_fraction=0.125,
    sigma=4,
    validation_fraction=0.2,
    hidden_dim=128,
    top_k=8,
    match_chunk=128,
    matching="learned",
)


def stage_output_dir(stage: str, seed: int = 10, root: Path = ROOT) -> Path:
    mapping = {
        "H": root / "results" / "train_rma_scratch_new" / f"visa_seed{seed}",
        "O": root / "results" / "train_pqa_cra_fresh" / f"visa_seed{seed}",
        "P": root / "results" / "train_five_adapters_scratch" / f"visa_seed{seed}",
    }
    if stage not in mapping:
        raise ValueError(f"Unknown stage {stage!r}; expected one of ('H', 'O', 'P').")
    return mapping[stage]


def stage_is_complete(output: Path) -> bool:
    output = Path(output)
    best_path = output / "best.pth"
    flag_path = output / COMPLETE_FLAG_NAME
    status_path = output / "run_status.json"
    if not (best_path.is_file() and flag_path.is_file() and status_path.is_file()):
        return False
    try:
        status = read_json(status_path)
        return status.get("complete") is True
    except Exception:
        return False


def write_complete_flag(output: Path, stage: str, best_epoch: int, best_score: float):
    best_path = output / "best.pth"
    write_json(
        output / COMPLETE_FLAG_NAME,
        dict(
            stage=stage,
            complete=True,
            best_epoch=int(best_epoch),
            best_score=float(best_score),
            best_checkpoint=str(best_path),
            best_checkpoint_sha256=digest(best_path),
        ),
    )


def _setup_logger(output: Path, name: str):
    logger = logging.getLogger(name)
    logger.handlers.clear()
    logger.setLevel(logging.INFO)
    logger.propagate = False
    fmt = logging.Formatter("%(asctime)s - %(levelname)s: %(message)s", datefmt="%y-%m-%d %H:%M:%S")
    fh = logging.FileHandler(output / "train.log", mode="a", encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(sh)
    return logger, [fh, sh]


def _close_logger(logger, handlers):
    for h in handlers:
        h.close()
        logger.removeHandler(h)


def _build_visa_config(visa_data_path: Path, pretrained_model: Path, seed: int, batch_size: int = 2, k_shots: int = 4):
    cfg = dict(VISA_BASE_PROTOCOL)
    cfg.update(
        dataset="visa",
        test_data_path=str(visa_data_path),
        pretrained_model=str(pretrained_model),
        checkpoint_path="",
        seed=int(seed),
        batch_size=int(batch_size),
        k_shots=int(k_shots),
    )
    return SimpleNamespace(**cfg)


def _load_visa_h_state(h_dir: Path, visa_data_path: Path, pretrained_model: Path, split: dict, seed: int):
    """Load completed VisA H checkpoint on frozen CLIP with VisA validation memory."""
    import torch
    import adaptcliplib
    from adaptcliplib import PQAdapter, TextualAdapter, VisualAdapter
    from dataset import Dataset
    from fusion_ablation_utils import RecordedPromptDataset
    from rma_model import ReferenceMatchingAdapter
    from test import build_prompt_memory, resolve_pretrained_model_type
    from tools import get_transform, setup_seed

    if not torch.cuda.is_available():
        raise RuntimeError("VisA Experiment V training requires CUDA.")
    h_ckpt = h_dir / "best.pth"
    if not h_ckpt.is_file():
        raise FileNotFoundError(f"VisA H checkpoint not found: {h_ckpt}")

    setup_seed(seed)
    config = _build_visa_config(visa_data_path, pretrained_model, seed=seed, batch_size=2, k_shots=4)
    if resolve_pretrained_model_type(str(pretrained_model)) != "ViT-L/14@336px":
        raise ValueError("Experiment V requires CLIP ViT-L/14@336px.")

    payload = torch.load(h_ckpt, map_location="cpu", weights_only=True)
    if payload.get("format") != H_FORMAT or payload.get("flow") != "new":
        raise ValueError(f"Unexpected VisA H checkpoint format: {payload.get('format')!r}")

    device = "cuda"
    model, _ = adaptcliplib.load(str(pretrained_model), device=device)
    model.visual.DAPM_replace(DPAM_layer=20)
    textual = TextualAdapter(model.to("cpu"), config.image_size, config.n_ctx)
    visual = VisualAdapter(config.image_size, 14, input_dim=768, reduction=config.vl_reduction)
    pq = PQAdapter(
        config.image_size,
        14,
        context=config.pq_context,
        input_dim=768,
        mid_dim=config.pq_mid_dim,
        layers_num=len(config.features_list),
    )
    rma = ReferenceMatchingAdapter(**payload["model_spec"])
    for key, mod in (("textual_learner", textual), ("visual_learner", visual), ("pq_learner", pq), ("rma", rma)):
        mod.load_state_dict(payload[key], strict=True)
    model_spec = dict(payload["model_spec"])
    del payload

    for mod in (model, textual, visual, pq, rma):
        mod.to(device).eval().requires_grad_(False)
    textual.prepare_static_text_feature(model)

    transform, target_transform = get_transform(image_size=config.image_size)
    prompts = RecordedPromptDataset(
        str(visa_data_path), split["validation_supports"], split["classes"], transform, target_transform
    )
    queries = Dataset(
        root=str(visa_data_path),
        transform=transform,
        target_transform=target_transform,
        dataset_name="visa",
        k_shots=4,
        save_dir=str(h_dir),
        mode="test",
        seed=seed,
    )
    ref_loader = torch.utils.data.DataLoader(prompts, batch_size=config.batch_size, shuffle=False)
    loader = torch.utils.data.DataLoader(queries, batch_size=config.batch_size, shuffle=False, num_workers=0)
    with torch.no_grad():
        ctx, tokens = textual()
        text = model.encode_text_learn(ctx, tokens).float()
        memory = build_prompt_memory(
            model, ref_loader, device, queries.obj_list, queries.view_list, config.features_list, 20
        )
    memory_cpu = (
        {k: v.cpu() for k, v in memory[0].items()},
        {k: [v.cpu() for v in vs] for k, vs in memory[1].items()},
    )
    snapshot = freeze_base([None, model, textual, visual, pq])
    rma_snapshot = freeze_base([None, rma])
    state = SimpleNamespace(
        config=config,
        model=model,
        adapters=(textual, visual, pq),
        text=text,
        rma=rma,
        memory=memory_cpu,
        loader=loader,
        device=device,
        snapshots=(snapshot, rma_snapshot),
        model_spec=model_spec,
    )
    return state


def _load_visa_episodes(h_dir: Path, visa_data_path: Path, epochs: int, seed: int):
    """Load and verify the VisA source split and training episodes recorded by Stage H."""
    manifest = read_json(h_dir / "model_manifest.json")
    split = read_json(h_dir / "source_split.json")
    if split != source_split(visa_data_path, seed, float(manifest["validation_fraction_used"])):
        raise ValueError("Saved VisA source_split.json does not match deterministic source_split().")

    queries = {path_key(visa_data_path / r["img_path"]): r for r in split["train_queries"]}
    supports = {
        cat: {r["img_path"] for r in pool}
        for cat, pool in split["training_support_pool"].items()
    }
    grouped = defaultdict(list)
    for row in read_csv(h_dir / "training_episodes.csv"):
        ep, step, shot = int(row["epoch"]), int(row["step"]), int(row["shot"])
        qpath = path_key(row["query"])
        cat = row["category"]
        refs = row["references"].split(" | ")
        if (
            ep not in range(1, epochs + 1)
            or step < 1
            or shot not in (1, 2, 4)
            or qpath not in queries
            or queries[qpath]["cls_name"] != cat
            or len(set(refs)) != shot
            or not set(refs) <= supports[cat]
        ):
            raise ValueError(f"Invalid VisA Stage-H training episode at epoch={ep}, step={step}.")
        grouped[ep, step].append(row)

    for ep in range(1, epochs + 1):
        step_ids = sorted(s for e, s in grouped if e == ep)
        if not step_ids or step_ids != list(range(1, len(step_ids) + 1)):
            raise ValueError(f"Non-contiguous episode steps in VisA Stage-H epoch {ep}.")
        batches = [grouped[ep, s] for s in step_ids]
        if Counter(path_key(r["query"]) for b in batches for r in b) != Counter(queries.keys()):
            raise ValueError(f"Incomplete query coverage in VisA Stage-H epoch {ep}.")
    return manifest, split, grouped


def _pixel_select_score(rows, condition: str) -> float:
    """Category-macro pixel-3-metric mean across 1/2/4-shot (matches O & P select_source)."""
    selected = [r for r in rows if r["Category"] == "Mean" and r["Condition"] == condition]
    if sorted(int(r["Shot"]) for r in selected) != [1, 2, 4]:
        raise ValueError(f"Source pixel selection requires all three shots for {condition!r}.")
    values = [float(r[f]) for r in selected for f in FIELDS[3:]]
    if not all(math.isfinite(v) and -1e-8 <= v <= 100.0 + 1e-8 for v in values):
        raise ValueError(f"Invalid source pixel selection values for {condition!r}.")
    return sum(values) / len(values)


# =============================================================================
# Stage H: New-D (4 fresh adapters: VA, TA, PQA, RMA) on VisA
# =============================================================================

def train_stage_h(args):
    import torch
    from adaptcliplib import BinaryDiceLoss, FocalLoss
    from dataset import Dataset
    from fusion_ablation_utils import RecordedPromptDataset
    from rma_control_resume import capture_rng, restore_rng
    from rma_joint_utils import FullBatchSampler, adapter_states, joint_forward, require_joint_gradients
    from rma_scratch_common import checkpoint_selection, initialize_fresh, source_validation, training_losses
    from test import build_prompt_memory
    from tools import get_transform, setup_seed
    from tqdm import tqdm

    output = stage_output_dir("H", args.seed)
    if not args.force and stage_is_complete(output):
        print(f"[SKIP] VisA Stage H already complete: {output / 'best.pth'}", flush=True)
        return output / "best.pth"

    output.mkdir(parents=True, exist_ok=True)
    logger, handlers = _setup_logger(output, "exp_v_visa_H")
    try:
        setup_seed(args.seed)
        config = _build_visa_config(args.visa_data_path, args.pretrained_model, seed=args.seed, batch_size=2, k_shots=1)
        scratch_args = SimpleNamespace(
            train_data_path=args.visa_data_path,
            pretrained_model=args.pretrained_model,
            epochs=args.epochs,
            batch_size=2,
            accumulation=4,
            learning_rate=1e-4,
            weight_decay=1e-4,
            betas=[0.9, 0.999],
            optimizer="adamw",
            train_reference_shots=[1, 2, 4],
            fusion_weight=1.0,
            gradient_clip=1.0,
            num_workers=0,
            validation_fraction=0.2,
            hidden_dim=128,
            top_k=8,
            match_chunk=128,
            matching="learned",
            flow="new",
            seed=args.seed,
            three_adapter_control=False,
            matching_control=False,
        )
        model, adapters, rma = initialize_fresh(scratch_args, config)
        frozen = freeze_base([None, model])
        modules = (*adapters, rma)
        parameters = [p for m in modules for p in m.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(
            parameters,
            lr=scratch_args.learning_rate,
            betas=tuple(scratch_args.betas),
            weight_decay=scratch_args.weight_decay,
        )
        check_frozen(frozen, optimizer)

        transform, target_transform = get_transform(image_size=config.image_size)
        data = Dataset(
            root=str(args.visa_data_path),
            transform=transform,
            target_transform=target_transform,
            dataset_name="visa",
            k_shots=0,
            save_dir=str(output),
            mode="test",
            seed=args.seed,
        )
        meta = read_json(args.visa_data_path / "meta.json")
        if any(int(r["anomaly"]) != 0 for pool in meta["train"].values() for r in pool):
            raise ValueError("VisA source train reference pools must contain only normal images.")
        write_json(output / "training_reference_pool.json", meta["train"])

        split = source_split(args.visa_data_path, args.seed, scratch_args.validation_fraction)
        write_json(output / "source_split.json", split)

        val_data = copy.copy(data)
        val_data.data_all, val_data.length = split["validation_queries"], len(split["validation_queries"])
        val_loader = torch.utils.data.DataLoader(val_data, batch_size=scratch_args.batch_size, shuffle=False, num_workers=0)

        data.data_all, data.length = split["train_queries"], len(split["train_queries"])
        write_json(output / "training_queries.json", data.data_all)

        supports = RecordedPromptDataset(
            str(args.visa_data_path), split["validation_supports"], split["classes"], transform, target_transform
        )
        support_loader = torch.utils.data.DataLoader(supports, batch_size=scratch_args.batch_size, shuffle=False)
        memory = build_prompt_memory(model, support_loader, "cuda", data.obj_list, data.view_list, config.features_list, 20)
        memory = (
            {k: v.cpu() for k, v in memory[0].items()},
            {k: [v.cpu() for v in vs] for k, vs in memory[1].items()},
        )
        sampler = FullBatchSampler(torch.utils.data.RandomSampler(data), scratch_args.batch_size)
        loader = torch.utils.data.DataLoader(data, batch_sampler=sampler, num_workers=0)

        metadata = dict(
            format=H_FORMAT,
            flow="new",
            source_dataset="visa",
            initialization="CLIP pretrained; all four adapters fresh",
            training_scheme="scratch_new_visa",
            model_spec=rma.spec,
            base_protocol=vars(config),
            base_sha256="",
            pretrained_sha256=digest(args.pretrained_model),
            train_options={k: str(v) if isinstance(v, Path) else v for k, v in vars(scratch_args).items()},
            source_meta_sha256=digest(args.visa_data_path / "meta.json"),
            seed=args.seed,
            matched_new_flow_three_adapter_control=False,
            matched_cosine_weighting_control=False,
            source_validation_used=True,
            validation_fraction_used=scratch_args.validation_fraction,
            selection_rule="best held-out VisA source six-metric / 1,2,4-shot mean",
        )
        write_json(
            output / "model_manifest.json",
            dict(
                **metadata,
                train_query_count=len(data),
                validation_query_count=len(val_loader.dataset),
                frozen_modules=["CLIP"],
                trainable_modules=["VA", "TA", "PQA", "RMA"],
                trainable_parameters=sum(p.numel() for p in parameters),
            ),
        )
        write_json(output / "experiment_config.json", metadata["train_options"])

        focal, dice, rng = FocalLoss(), BinaryDiceLoss(), random.Random(args.seed)
        history, steps, episodes, validation_rows = [], [], [], []
        best_value, best_epoch = -math.inf, None
        first_epoch = 1

        last_path = output / "last.pth"
        if not args.force and last_path.is_file():
            last = torch.load(last_path, map_location="cpu", weights_only=False)
            if last.get("format") == H_FORMAT and last.get("source_dataset") == "visa" and last.get("complete_epoch"):
                for key, mod in (("textual_learner", adapters[0]), ("visual_learner", adapters[1]), ("pq_learner", adapters[2])):
                    mod.load_state_dict(last[key], strict=True)
                rma.load_state_dict(last["rma"], strict=True)
                optimizer.load_state_dict(last["optimizer"])
                if "resume_rng" in last:
                    restore_rng(last["resume_rng"], rng)
                history = list(last["history"])
                steps = list(last["steps"])
                episodes = list(last["episodes"])
                validation_rows = list(last["validation_rows"])
                best_value = float(last["best_score"])
                best_epoch = int(last["best_epoch"])
                first_epoch = int(last["epoch"]) + 1
                logger.info("Resuming VisA Stage H from epoch %d (best_epoch=%d, best_score=%.4f)", first_epoch, best_epoch, best_value)

        for epoch in range(first_epoch, args.epochs + 1):
            for m in modules:
                m.train()
            optimizer.zero_grad(set_to_none=True)
            epoch_rows = []
            for step, items in enumerate(tqdm(loader, desc=f"VisA H (New-D) epoch {epoch}/{args.epochs}")):
                batch = len(items["img_path"])
                shot = scratch_args.train_reference_shots[len(steps) % len(scratch_args.train_reference_shots)]
                refs = []
                for qpath, cat in zip(items["img_path"], items["cls_name"]):
                    chosen = rng.sample(split["training_support_pool"][cat], shot)
                    refs.extend(chosen)
                    episodes.append(
                        dict(
                            epoch=epoch,
                            step=step + 1,
                            query=qpath,
                            category=cat,
                            shot=shot,
                            references=" | ".join(r["img_path"] for r in chosen),
                        )
                    )
                support_data = RecordedPromptDataset(
                    str(args.visa_data_path), refs, split["classes"], transform, target_transform
                )
                prompt_images = torch.stack([support_data[i]["img"] for i in range(len(support_data))]).cuda()
                with torch.no_grad():
                    features, patches = model.encode_image(items["img"].cuda(), config.features_list, DPAM_layer=20)
                    pf, pp = model.encode_image(prompt_images, config.features_list, DPAM_layer=20)
                    pf = pf.reshape(batch, shot, -1)
                    pp = [p.reshape(batch, shot, *p.shape[1:]) for p in pp]
                globals_, pixels, raw = joint_forward(model, adapters, rma, features, patches, pf, pp)
                masks = (items["img_mask"][:, 0] > 0.5).float().cuda()
                loss, parts = training_losses(
                    "new", globals_, pixels, raw, items["anomaly"].cuda(), masks, focal, dice, scratch_args.fusion_weight
                )
                if not torch.isfinite(loss):
                    raise ValueError("Nonfinite training loss in VisA Stage H.")
                size = min(scratch_args.accumulation, len(loader) - (step // scratch_args.accumulation) * scratch_args.accumulation)
                (loss / size).backward()
                if (step + 1) % scratch_args.accumulation == 0 or step + 1 == len(loader):
                    require_joint_gradients(adapters, rma)
                    torch.nn.utils.clip_grad_norm_(parameters, scratch_args.gradient_clip, error_if_nonfinite=True)
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                row = dict(
                    epoch=epoch,
                    step=step + 1,
                    shot=shot,
                    batch_size=batch,
                    learning_rate=scratch_args.learning_rate,
                    **{k: float(v.detach()) for k, v in parts.items()},
                )
                steps.append(row)
                epoch_rows.append(row)
                del loss, parts, globals_, pixels, raw, prompt_images, features, patches, pf, pp

            check_frozen(frozen, optimizer)
            val_dir = output / "validation" / f"epoch_{epoch:03d}"
            if val_dir.exists():
                import shutil
                shutil.rmtree(val_dir)
            score, val_rows = source_validation(config, model, adapters, rma, val_loader, memory, output, epoch)
            validation_rows.extend(val_rows)
            write_csv(output / "validation_metrics.csv", ["epoch", "shot", "Category", "Condition", *FIELDS], validation_rows)

            summary = dict(
                epoch=epoch,
                **{k: sum(r[k] for r in epoch_rows) / len(epoch_rows) for k in epoch_rows[0] if k not in ("epoch", "step", "shot", "batch_size")},
                validation_score=score,
            )
            history.append(summary)
            selection_value, improved = checkpoint_selection("new", summary, best_value)
            if improved:
                best_value, best_epoch = selection_value, epoch

            payload = dict(
                **metadata,
                **adapter_states(adapters),
                rma=rma.state_dict(),
                epoch=epoch,
                validation_score=score,
                best_epoch=best_epoch,
                best_score=best_value,
                best_training_loss=None,
            )
            atomic_checkpoint(output / f"epoch_{epoch}.pth", payload)
            if improved:
                atomic_checkpoint(output / "best.pth", payload)
            atomic_checkpoint(
                last_path,
                dict(
                    **payload,
                    optimizer=optimizer.state_dict(),
                    resume_rng=capture_rng(rng),
                    history=history,
                    steps=steps,
                    episodes=episodes,
                    validation_rows=validation_rows,
                    complete_epoch=True,
                ),
            )
            write_csv(output / "training_history.csv", list(history[0]), history)
            write_csv(output / "training_steps.csv", list(steps[0]), steps)
            write_csv(output / "training_episodes.csv", list(episodes[0]), episodes)
            curves(output, history)
            logger.info(
                "VisA H epoch=%d/%d total_loss=%.6f val_score=%.4f best_epoch=%d best_score=%.4f",
                epoch, args.epochs, summary["total_loss"], score, best_epoch, best_value,
            )
            write_json(
                output / "run_status.json",
                dict(
                    status="running",
                    complete=False,
                    stage="H",
                    source_dataset="visa",
                    epoch=epoch,
                    completed_epochs=epoch,
                    best_epoch=best_epoch,
                    best_score=best_value,
                    selected_checkpoint=str(output / "best.pth"),
                ),
            )
            cleanup()

        final_status = dict(
            status="completed",
            complete=True,
            stage="H",
            source_dataset="visa",
            epochs=args.epochs,
            completed_epochs=args.epochs,
            best_epoch=best_epoch,
            best_score=best_value,
            selected_checkpoint=str(output / "best.pth"),
            selected_checkpoint_sha256=digest(output / "best.pth"),
            frozen_integrity_passed=True,
            four_adapter_gradient_checks_passed=True,
        )
        write_json(output / "run_status.json", final_status)
        write_complete_flag(output, "H", best_epoch, best_value)
        print(f"[DONE] VisA Stage H complete: best_epoch={best_epoch} (val={best_value:.4f}) -> {output / 'best.pth'}", flush=True)
        return output / "best.pth"
    finally:
        cleanup()
        _close_logger(logger, handlers)


# =============================================================================
# Stage O: fresh_joint (H-init PQA full heads + fresh zero-gated CRA) on VisA
# =============================================================================

class VisaFreshJointOEngine:
    """Self-contained fresh_joint O engine on VisA H without MVTec CRA donor dependency."""

    def __init__(self, state, seed: int = 10):
        import torch
        from cra_model import ContextResidualAggregation, PQAResidualHook
        from pqa_cra_joint_model import _copied_state, _equal_state, _unique_parameters

        self.state = state
        self.arm = "fresh_joint"
        self._training = False
        self.cra_initialization = f"fresh_zero_gated_seed{seed}"
        self._copied_state = _copied_state
        self._equal_state = _equal_state
        self._unique_parameters = _unique_parameters

        original_pq = state.adapters[2]
        if any(bn._forward_pre_hooks for bn in original_pq.sharebn):
            raise ValueError("H PQA already has a CRA hook installed.")
        self.candidate_pq = copy.deepcopy(original_pq).eval().requires_grad_(False)
        with torch.random.fork_rng(devices=[]):
            torch.set_rng_state(torch.Generator(device="cpu").manual_seed(seed).get_state())
            self.candidate_cra = ContextResidualAggregation(dim=768, layers=4, kernel=3)
        ref_param = next(self.candidate_pq.parameters())
        self.candidate_cra.to(device=ref_param.device, dtype=ref_param.dtype)
        if bool(torch.count_nonzero(self.candidate_cra.gates)):
            raise ValueError("Fresh CRA must begin with exactly zero gates.")
        self.candidate_hook = PQAResidualHook(self.candidate_pq, self.candidate_cra)

        for heads in (self.candidate_pq.local_adapter, self.candidate_pq.global_adapter):
            if len(heads) != 4 or any(h is not heads[0] for h in heads):
                raise ValueError("Expected four-layer shared PQA heads.")
            heads.requires_grad_(True)
        self.candidate_cra.requires_grad_(True)

        self._initial_frozen_pq = {
            k: v for k, v in _copied_state(self.candidate_pq).items() if k.startswith("sharebn.")
        }
        self._frozen_snapshot = freeze_base([None, self.candidate_pq.sharebn])
        self.set_training(False)
        self.check_integrity()

    def parameters(self):
        return self._unique_parameters(
            (self.candidate_pq.local_adapter, self.candidate_pq.global_adapter, self.candidate_cra)
        )

    def set_training(self, training: bool):
        self._training = bool(training)
        self.candidate_pq.eval()
        self.candidate_pq.local_adapter.train(self._training)
        self.candidate_pq.global_adapter.train(self._training)
        self.candidate_pq.sharebn.eval()
        self.candidate_cra.train(self._training)

    def candidate_state(self):
        return dict(pq=self._copied_state(self.candidate_pq), cra=self._copied_state(self.candidate_cra))

    def load_candidate(self, saved):
        if set(saved) != {"pq", "cra"}:
            raise ValueError("Unexpected O candidate state keys.")
        frozen = {k: v for k, v in saved["pq"].items() if k.startswith("sharebn.")}
        if not self._equal_state(frozen, self._initial_frozen_pq):
            raise ValueError("O checkpoint modified frozen PQA sharebn.")
        self.candidate_pq.load_state_dict(saved["pq"], strict=True)
        self.candidate_cra.load_state_dict(saved["cra"], strict=True)
        self._frozen_snapshot = freeze_base([None, self.candidate_pq.sharebn])
        self.set_training(self._training)
        self.check_integrity()

    def check_integrity(self, optimizer=None):
        for snap in self.state.snapshots:
            check_frozen(snap, optimizer)
        check_frozen(self._frozen_snapshot, optimizer)
        expected = {id(p) for p in self.parameters()}
        if any(not p.requires_grad for p in self.parameters()):
            raise RuntimeError("Trainable O parameter unexpectedly frozen.")
        if optimizer is not None:
            actual = [id(p) for g in optimizer.param_groups for p in g["params"]]
            if len(actual) != len(set(actual)) or set(actual) != expected:
                raise RuntimeError("O optimizer scope mismatch.")
        return True

    def require_gradients(self):
        import torch
        for name, mod in (
            ("PQA local_adapter", self.candidate_pq.local_adapter),
            ("PQA global_adapter", self.candidate_pq.global_adapter),
            ("CRA", self.candidate_cra),
        ):
            grads = [p.grad for p in self._unique_parameters((mod,)) if p.grad is not None]
            if not grads or not all(torch.isfinite(g).all() for g in grads) or not any(bool(torch.count_nonzero(g)) for g in grads):
                raise RuntimeError(f"{name} has no finite nonzero gradient.")
        return True

    def train_forward(self, features, patches, pf, pp):
        import torch
        from rma_joint_utils import joint_forward

        if not torch.is_grad_enabled() or not self._training:
            raise RuntimeError("O train_forward requires training mode and grad.")
        adapters = (*self.state.adapters[:2], self.candidate_pq)
        before = self.candidate_hook.calls
        with self.candidate_hook.active(True):
            result = joint_forward(self.state.model, adapters, self.state.rma, features, patches, pf, pp)
        if self.candidate_hook.calls - before != 4:
            raise RuntimeError("CRA must run on all 4 PQA layers during training.")
        return result

    def predict(self, features, patches, pf, pp, paths):
        import torch
        from fusion_ablation import infer_batch
        from h_inference import select_score
        from rma_fixed_fusion_utils import gated_output
        from rma_output_ablation_utils import route_outputs

        prior = self._training
        self.set_training(False)
        try:
            with torch.no_grad():
                global_logits, local_logits = self.state.rma(patches, pp)
                before = self.candidate_hook.calls
                with self.candidate_hook.active(True):
                    old, maps, scores, _, _, native, extra = infer_batch(
                        self.state.config,
                        features,
                        patches,
                        pf,
                        pp,
                        *self.state.adapters[:2],
                        self.candidate_pq,
                        self.state.text,
                        paths,
                    )
                if self.candidate_hook.calls - before != 4:
                    raise RuntimeError("CRA must run on all 4 PQA layers during prediction.")
                raw, routed, scored, _ = route_outputs(
                    old, maps, scores, native, extra, global_logits, local_logits, self.state.config.sigma
                )
                _, localization, _, _ = gated_output(
                    old, native, extra, local_logits, None, 0.125, self.state.config.sigma,
                    (raw["G0_L1"], routed["G0_L1"], scored["G0_L1"]),
                )
                image_score = select_score(scored["G0_L1"], native.detach().cpu(), "H")
                return localization, image_score
        finally:
            self.set_training(prior)

    def close(self):
        if self.candidate_hook is not None:
            self.candidate_hook.close()
            self.candidate_hook = None


def _validate_candidate_on_visa(state, engine, val_loader, split, output: Path, epoch: int, condition: str):
    """Evaluate candidate on VisA held-out queries across 1/2/4-shot; returns pixel macro score."""
    import shutil
    import torch
    from rma_utils import MetricsBuffer
    from test import prompt_association

    val_epoch_dir = output / "validation" / f"epoch_{epoch:03d}"
    if val_epoch_dir.exists():
        shutil.rmtree(val_epoch_dir)
    val_epoch_dir.mkdir(parents=True)

    rows = []
    engine.set_training(False)
    with torch.no_grad():
        for shot in (1, 2, 4):
            shot_dir = val_epoch_dir / f"{shot}shot"
            shot_dir.mkdir()
            pixels, images, buf = [], [], None
            for items in val_loader:
                features, patches = state.model.encode_image(
                    items["img"].to(state.device), state.config.features_list, DPAM_layer=20
                )
                pf, pp = prompt_association(*state.memory, items["cls_name"])
                pf = pf[:, :shot].to(state.device)
                pp = [p[:, :shot].to(state.device) for p in pp]
                loc_map, img_score = engine.predict(features, patches, pf, pp, items["img_path"])
                for idx, cat in enumerate(items["cls_name"]):
                    if buf is None or buf.category != cat:
                        if buf is not None:
                            p_rows, i_rows = buf.finish(state.device)
                            pixels.extend(p_rows)
                            images.extend(i_rows)
                        buf = MetricsBuffer(cat, conditions=(condition,))
                    buf.append(
                        items["img_mask"][idx, 0] > 0.5,
                        int(items["anomaly"][idx]),
                        {condition: loc_map},
                        {condition: img_score},
                        idx,
                    )
                del features, patches, pf, pp, loc_map, img_score
            if buf is None:
                raise ValueError("Empty VisA source validation set.")
            p_rows, i_rows = buf.finish(state.device)
            pixels.extend(p_rows)
            images.extend(i_rows)
            table = save_tables(shot_dir, pixels, images)
            rows.extend(dict(Shot=shot, **r) for r in table)
            cleanup()
    score = _pixel_select_score(rows, condition)
    write_csv(val_epoch_dir / "metrics.csv", list(rows[0]), rows)
    engine.check_integrity()
    return score, str(val_epoch_dir)


def train_stage_o(args):
    import torch
    from adaptcliplib import BinaryDiceLoss, FocalLoss
    from fusion_ablation_utils import RecordedPromptDataset
    from pqa_cra_joint_train import _head_bn_counters, state_digest
    from pqa_cra_joint_utils import SETTINGS as O_SETTINGS
    from rma_control_resume import capture_rng, restore_rng
    from rma_joint_utils import joint_losses
    from tqdm import tqdm

    h_dir = stage_output_dir("H", args.seed)
    if not stage_is_complete(h_dir):
        raise RuntimeError(f"VisA Stage H must complete before Stage O: {h_dir}")

    output = stage_output_dir("O", args.seed)
    if not args.force and stage_is_complete(output):
        print(f"[SKIP] VisA Stage O already complete: {output / 'best.pth'}", flush=True)
        return output / "best.pth"

    output.mkdir(parents=True, exist_ok=True)
    logger, handlers = _setup_logger(output, "exp_v_visa_O")
    state = engine = None
    try:
        manifest, split, grouped = _load_visa_episodes(h_dir, args.visa_data_path, args.epochs, args.seed)
        h_ckpt = h_dir / "best.pth"
        h_sha = digest(h_ckpt)
        settings = dict(O_SETTINGS, seed=args.seed, epochs=args.epochs)
        plan = dict(
            arm="fresh_joint",
            source_dataset="visa",
            seed=args.seed,
            epochs=args.epochs,
            settings=settings,
            h_checkpoint=str(h_ckpt),
            h_checkpoint_sha256=h_sha,
            cra_checkpoint_sha256="none_fresh_zero_gated",
        )
        write_json(output / "campaign_config.json", plan)
        write_json(output / "source_split.json", split)
        campaign_sha = digest(output / "campaign_config.json")

        state = _load_visa_h_state(h_dir, args.visa_data_path, args.pretrained_model, split, args.seed)
        engine = VisaFreshJointOEngine(state, seed=args.seed)

        initial_state = engine.candidate_state()
        initial_sha = state_digest(initial_state)
        initial_head_sha = state_digest(
            {k: v for k, v in initial_state["pq"].items() if k.startswith(("local_adapter.", "global_adapter."))}
        )
        initial_cra_sha = state_digest(initial_state["cra"])
        del initial_state

        parameters = list(engine.parameters())
        optimizer = torch.optim.AdamW(
            parameters,
            lr=settings["learning_rate"],
            betas=tuple(settings["betas"]),
            weight_decay=settings["weight_decay"],
        )
        engine.check_integrity(optimizer)
        param_count = sum(p.numel() for p in parameters)
        write_json(
            output / "trainable_scope.json",
            dict(
                arm="fresh_joint",
                source_dataset="visa",
                trainable_parameters=param_count,
                initial_state_sha256=initial_sha,
                initial_head_state_sha256=initial_head_sha,
                initial_cra_state_sha256=initial_cra_sha,
                head_initialization="visa_H_best",
                cra_initialization=engine.cra_initialization,
                cra_trainable=True,
                sharebn_frozen=True,
                internal_head_bn_updates=True,
            ),
        )

        base = state.loader.dataset
        train_data, val_data = copy.copy(base), copy.copy(base)
        train_data.data_all, train_data.length = split["train_queries"], len(split["train_queries"])
        val_data.data_all, val_data.length = split["validation_queries"], len(split["validation_queries"])
        val_loader = torch.utils.data.DataLoader(val_data, batch_size=2, shuffle=False, num_workers=0)

        root = args.visa_data_path
        indices = {path_key(root / r["img_path"]): idx for idx, r in enumerate(train_data.data_all)}
        supports = {r["img_path"]: r for pool in split["training_support_pool"].values() for r in pool}
        focal, dice, rng = FocalLoss(), BinaryDiceLoss(), random.Random(args.seed)

        history, best_score, best_epoch, best_file, first_epoch = [], -math.inf, None, None, 0
        gradients_passed = False
        last_path = output / "last.pth"
        if not args.force and last_path.is_file():
            last = torch.load(last_path, map_location="cpu", weights_only=False)
            if last.get("format") == O_FORMAT and last.get("source_dataset") == "visa" and last.get("complete_epoch"):
                engine.load_candidate(last["candidate"])
                optimizer.load_state_dict(last["optimizer"])
                engine.check_integrity(optimizer)
                if "resume_rng" in last:
                    restore_rng(last["resume_rng"], rng)
                history = list(last["history"])
                best_score = float(last["best_score"])
                best_epoch = int(last["best_epoch"])
                best_file = str(last["best_file"])
                gradients_passed = bool(last.get("gradient_checks_passed", False))
                first_epoch = int(last["epoch"]) + 1
                logger.info("Resuming VisA Stage O from epoch %d (best_epoch=%d, best_score=%.4f)", first_epoch, best_epoch, best_score)

        for epoch in range(first_epoch, args.epochs + 1):
            work = output / "epochs" / f"epoch_{epoch:03d}"
            work.mkdir(parents=True, exist_ok=True)
            step_rows = []
            engine.set_training(bool(epoch))
            optimizer.zero_grad(set_to_none=True)
            if epoch:
                bn_counters = _head_bn_counters(engine)
                step_ids = sorted(s for e, s in grouped if e == epoch)
                batches = [grouped[epoch, s] for s in step_ids]
                sampler = [[indices[path_key(r["query"])] for r in b] for b in batches]
                loader = torch.utils.data.DataLoader(train_data, batch_sampler=sampler, num_workers=0)
                for step, items in enumerate(tqdm(loader, desc=f"VisA O (fresh_joint) epoch {epoch}/{args.epochs}"), 1):
                    episode = batches[step - 1]
                    shot = int(episode[0]["shot"])
                    refs = [supports[p] for r in episode for p in r["references"].split(" | ")]
                    support_data = RecordedPromptDataset(
                        str(root), refs, split["classes"], train_data.transform, train_data.target_transform
                    )
                    prompt = torch.stack([support_data[i]["img"] for i in range(len(support_data))]).to(state.device)
                    bsz = len(items["cls_name"])
                    with torch.no_grad():
                        features, patches = state.model.encode_image(
                            items["img"].to(state.device), state.config.features_list, DPAM_layer=20
                        )
                        pf, pp = state.model.encode_image(prompt, state.config.features_list, DPAM_layer=20)
                        pf = pf.reshape(bsz, shot, -1)
                        pp = [p.reshape(bsz, shot, *p.shape[1:]) for p in pp]
                    globals_, pixels, raw = engine.train_forward(features, patches, pf, pp)
                    loss, parts = joint_losses(
                        globals_,
                        pixels,
                        raw,
                        items["anomaly"].to(state.device),
                        (items["img_mask"][:, 0] > 0.5).float().to(state.device),
                        focal,
                        dice,
                        settings["fusion_weight"],
                    )
                    if not torch.isfinite(loss) or not loss.requires_grad:
                        raise ValueError("Invalid VisA Stage O training loss.")
                    accum = settings["accumulation"]
                    gsize = min(accum, len(loader) - ((step - 1) // accum) * accum)
                    (loss / gsize).backward()
                    if step % accum == 0 or step == len(loader):
                        engine.require_gradients()
                        gradients_passed = True
                        torch.nn.utils.clip_grad_norm_(parameters, settings["gradient_clip"], error_if_nonfinite=True)
                        optimizer.step()
                        optimizer.zero_grad(set_to_none=True)
                    step_rows.append(
                        dict(epoch=epoch, batch=step, shot=shot, **{k: float(v.detach()) for k, v in parts.items()})
                    )
                    del globals_, pixels, raw, loss, parts, prompt, features, patches, pf, pp
                if any(int(m.num_batches_tracked) <= prev for m, prev in bn_counters.values()):
                    raise ValueError("A PQA prediction-head BN failed to update during VisA Stage O.")
                write_csv(work / "training_steps.csv", list(step_rows[0]), step_rows)

            score, val_dir = _validate_candidate_on_visa(state, engine, val_loader, split, output, epoch, "O_dual")
            engine.check_integrity(optimizer)
            payload = dict(
                format=O_FORMAT,
                arm="fresh_joint",
                source_dataset="visa",
                epoch=epoch,
                validation_score=score,
                settings=settings,
                h_checkpoint_sha256=h_sha,
                cra_checkpoint_sha256="none_fresh_zero_gated",
                initial_state_sha256=initial_sha,
                initial_head_state_sha256=initial_head_sha,
                initial_cra_state_sha256=initial_cra_sha,
                head_initialization="visa_H_best",
                cra_initialization=engine.cra_initialization,
                campaign_sha256=campaign_sha,
                candidate=engine.candidate_state(),
            )
            ep_weight = work / "weights.pth"
            atomic_checkpoint(ep_weight, payload)
            if score > best_score:
                best_score, best_epoch, best_file = score, epoch, str(ep_weight)
                atomic_checkpoint(output / "best.pth", payload)
            summary = dict(
                epoch=epoch,
                validation_score=score,
                best_epoch=best_epoch,
                **{
                    k: sum(r[k] for r in step_rows) / len(step_rows) if step_rows else None
                    for k in ("total_loss", "global_loss", "local_loss", "fusion_loss")
                },
                validation_directory=val_dir,
                checkpoint=str(ep_weight),
            )
            history.append(summary)
            atomic_checkpoint(
                last_path,
                dict(
                    payload,
                    optimizer=optimizer.state_dict(),
                    history=history,
                    best_score=best_score,
                    best_epoch=best_epoch,
                    best_file=best_file,
                    complete_epoch=True,
                    gradient_checks_passed=gradients_passed,
                    resume_rng=capture_rng(rng),
                ),
            )
            write_csv(output / "training_history.csv", list(history[0]), history)
            write_json(
                output / "run_status.json",
                dict(
                    complete=False,
                    stage="O",
                    arm="fresh_joint",
                    source_dataset="visa",
                    completed_epochs=epoch,
                    best_epoch=best_epoch,
                    best_score=best_score,
                    selected_checkpoint=str(output / "best.pth"),
                ),
            )
            logger.info("VisA O epoch=%d/%d val_pixel_score=%.4f best_epoch=%d best=%.4f", epoch, args.epochs, score, best_epoch, best_score)
            cleanup()

        final_status = dict(
            complete=True,
            stage="O",
            arm="fresh_joint",
            source_dataset="visa",
            completed_epochs=args.epochs,
            best_epoch=best_epoch,
            best_score=best_score,
            selected_checkpoint=str(output / "best.pth"),
            selected_checkpoint_sha256=digest(output / "best.pth"),
            frozen_integrity_passed=True,
            gradient_checks_passed=gradients_passed,
        )
        write_json(output / "run_status.json", final_status)
        write_complete_flag(output, "O", best_epoch, best_score)
        print(f"[DONE] VisA Stage O complete: best_epoch={best_epoch} (val={best_score:.4f}) -> {output / 'best.pth'}", flush=True)
        return output / "best.pth"
    finally:
        if engine is not None:
            engine.close()
        state = engine = None
        cleanup()
        _close_logger(logger, handlers)


# =============================================================================
# Stage P: five_scratch (5 fresh adapters: VA, TA, PQA, RMA, CRA) on VisA
# =============================================================================

def train_stage_p(args):
    import torch
    from adaptcliplib import BinaryDiceLoss, FocalLoss
    from fusion_ablation_utils import RecordedPromptDataset
    from pqa_cra_joint_train import _head_bn_counters, state_digest
    from pqa_training_routes_model import TrainingRouteEngine
    from pqa_training_routes_utils import SETTINGS as P_SETTINGS
    from rma_control_resume import capture_rng, restore_rng
    from rma_joint_utils import joint_losses
    from tqdm import tqdm

    h_dir = stage_output_dir("H", args.seed)
    if not stage_is_complete(h_dir):
        raise RuntimeError(f"VisA Stage H must complete before Stage P: {h_dir}")

    output = stage_output_dir("P", args.seed)
    if not args.force and stage_is_complete(output):
        print(f"[SKIP] VisA Stage P already complete: {output / 'best.pth'}", flush=True)
        return output / "best.pth"

    output.mkdir(parents=True, exist_ok=True)
    logger, handlers = _setup_logger(output, "exp_v_visa_P")
    state = engine = None
    try:
        manifest, split, grouped = _load_visa_episodes(h_dir, args.visa_data_path, args.epochs, args.seed)
        h_ckpt = h_dir / "best.pth"
        h_sha = digest(h_ckpt)
        rma_spec = dict(manifest["model_spec"])
        settings = dict(P_SETTINGS, seed=args.seed, epochs=args.epochs)
        init_meta = dict(
            candidate="OpenAI CLIP frozen; VA/TA/PQA/RMA/CRA all freshly initialized",
            trainable="VA, TA, entire PQA including sharebn and both complete heads, RMA, CRA",
            frozen="CLIP",
            head_initialization="fresh",
            cra_initialization=f"fresh_zero_gated_seed{args.seed}",
            source_dataset="visa",
        )
        plan = dict(
            route="five_scratch",
            source_dataset="visa",
            seed=args.seed,
            epochs=args.epochs,
            settings=settings,
            rma_spec=rma_spec,
            initialization=init_meta,
            h_checkpoint=str(h_ckpt),
            h_checkpoint_sha256=h_sha,
        )
        write_json(output / "campaign_config.json", plan)
        write_json(output / "source_split.json", split)
        campaign_sha = digest(output / "campaign_config.json")

        state = _load_visa_h_state(h_dir, args.visa_data_path, args.pretrained_model, split, args.seed)
        engine = TrainingRouteEngine(state, "five_scratch", model_spec=rma_spec)
        engine.check_initialization()

        initial_state = engine.candidate_state()
        initial_sha = state_digest(initial_state)
        initial_head_sha = state_digest(
            {k: v for k, v in engine.candidate_pq.state_dict().items() if k.startswith(("local_adapter.", "global_adapter."))}
        )
        del initial_state

        parameters = list(engine.parameters())
        optimizer = torch.optim.AdamW(
            parameters,
            lr=settings["learning_rate"],
            betas=tuple(settings["betas"]),
            weight_decay=settings["weight_decay"],
        )
        engine.check_integrity(optimizer)
        param_count = sum(p.numel() for p in parameters)
        write_json(
            output / "trainable_scope.json",
            dict(
                route="five_scratch",
                source_dataset="visa",
                trainable_parameters=param_count,
                initial_state_sha256=initial_sha,
                initial_head_state_sha256=initial_head_sha,
                initialization=init_meta,
                engine_initialization=engine.initialization_metadata,
                full_five_modules=True,
                cra_trainable=True,
                sharebn_frozen=False,
                internal_head_bn_updates=True,
            ),
        )

        base = state.loader.dataset
        train_data, val_data = copy.copy(base), copy.copy(base)
        train_data.data_all, train_data.length = split["train_queries"], len(split["train_queries"])
        val_data.data_all, val_data.length = split["validation_queries"], len(split["validation_queries"])
        val_loader = torch.utils.data.DataLoader(val_data, batch_size=settings["batch_size"], shuffle=False, num_workers=0)

        root = args.visa_data_path
        indices = {path_key(root / r["img_path"]): idx for idx, r in enumerate(train_data.data_all)}
        supports = {r["img_path"]: r for pool in split["training_support_pool"].values() for r in pool}
        focal, dice, rng = FocalLoss(), BinaryDiceLoss(), random.Random(args.seed)

        history, best_score, best_epoch, best_file, first_epoch = [], -math.inf, None, None, 0
        gradients_passed = False
        last_path = output / "last.pth"
        if not args.force and last_path.is_file():
            last = torch.load(last_path, map_location="cpu", weights_only=False)
            if last.get("format") == P_FORMAT and last.get("source_dataset") == "visa" and last.get("complete_epoch"):
                engine.load_candidate(last["candidate"])
                optimizer.load_state_dict(last["optimizer"])
                engine.check_integrity(optimizer)
                if "resume_rng" in last:
                    restore_rng(last["resume_rng"], rng)
                history = list(last["history"])
                best_score = float(last["best_score"])
                best_epoch = int(last["best_epoch"])
                best_file = str(last["best_file"])
                gradients_passed = bool(last.get("gradient_checks_passed", False))
                first_epoch = int(last["epoch"]) + 1
                logger.info("Resuming VisA Stage P from epoch %d (best_epoch=%d, best_score=%.4f)", first_epoch, best_epoch, best_score)

        for epoch in range(first_epoch, args.epochs + 1):
            work = output / "epochs" / f"epoch_{epoch:03d}"
            work.mkdir(parents=True, exist_ok=True)
            step_rows = []
            engine.set_training(bool(epoch))
            optimizer.zero_grad(set_to_none=True)
            if epoch:
                bn_counters = _head_bn_counters(engine)
                step_ids = sorted(s for e, s in grouped if e == epoch)
                batches = [grouped[epoch, s] for s in step_ids]
                sampler = [[indices[path_key(r["query"])] for r in b] for b in batches]
                loader = torch.utils.data.DataLoader(train_data, batch_sampler=sampler, num_workers=0)
                for step, items in enumerate(tqdm(loader, desc=f"VisA P (five_scratch) epoch {epoch}/{args.epochs}"), 1):
                    episode = batches[step - 1]
                    shot = int(episode[0]["shot"])
                    refs = [supports[p] for r in episode for p in r["references"].split(" | ")]
                    support_data = RecordedPromptDataset(
                        str(root), refs, split["classes"], train_data.transform, train_data.target_transform
                    )
                    prompt = torch.stack([support_data[i]["img"] for i in range(len(support_data))]).to(state.device)
                    bsz = len(items["cls_name"])
                    with torch.no_grad():
                        features, patches = state.model.encode_image(
                            items["img"].to(state.device), state.config.features_list, DPAM_layer=20
                        )
                        pf, pp = state.model.encode_image(prompt, state.config.features_list, DPAM_layer=20)
                        pf = pf.reshape(bsz, shot, -1)
                        pp = [p.reshape(bsz, shot, *p.shape[1:]) for p in pp]
                    globals_, pixels, raw = engine.train_forward(features, patches, pf, pp)
                    loss, parts = joint_losses(
                        globals_,
                        pixels,
                        raw,
                        items["anomaly"].to(state.device),
                        (items["img_mask"][:, 0] > 0.5).float().to(state.device),
                        focal,
                        dice,
                        settings["fusion_weight"],
                    )
                    if not torch.isfinite(loss) or not loss.requires_grad:
                        raise ValueError("Invalid VisA Stage P training loss.")
                    accum = settings["accumulation"]
                    gsize = min(accum, len(loader) - ((step - 1) // accum) * accum)
                    (loss / gsize).backward()
                    if step % accum == 0 or step == len(loader):
                        engine.require_gradients()
                        gradients_passed = True
                        torch.nn.utils.clip_grad_norm_(parameters, settings["gradient_clip"], error_if_nonfinite=True)
                        optimizer.step()
                        optimizer.zero_grad(set_to_none=True)
                    step_rows.append(
                        dict(epoch=epoch, batch=step, shot=shot, **{k: float(v.detach()) for k, v in parts.items()})
                    )
                    del globals_, pixels, raw, loss, parts, prompt, features, patches, pf, pp
                if any(int(m.num_batches_tracked) <= prev for m, prev in bn_counters.values()):
                    raise ValueError("A PQA prediction-head BN failed to update during VisA Stage P.")
                write_csv(work / "training_steps.csv", list(step_rows[0]), step_rows)

            score, val_dir = _validate_candidate_on_visa(state, engine, val_loader, split, output, epoch, "candidate")
            engine.check_integrity(optimizer)
            payload = dict(
                format=P_FORMAT,
                route="five_scratch",
                source_dataset="visa",
                epoch=epoch,
                validation_score=score,
                settings=settings,
                campaign_sha256=campaign_sha,
                initial_state_sha256=initial_sha,
                initial_head_state_sha256=initial_head_sha,
                initialization=init_meta,
                engine_initialization=engine.initialization_metadata,
                model_spec=rma_spec,
                candidate=engine.candidate_state(),
            )
            ep_weight = work / "weights.pth"
            atomic_checkpoint(ep_weight, payload)
            if score > best_score:
                best_score, best_epoch, best_file = score, epoch, str(ep_weight)
                atomic_checkpoint(output / "best.pth", payload)
            summary = dict(
                epoch=epoch,
                validation_score=score,
                best_epoch=best_epoch,
                **{
                    k: sum(r[k] for r in step_rows) / len(step_rows) if step_rows else None
                    for k in ("total_loss", "global_loss", "local_loss", "fusion_loss")
                },
                validation_directory=val_dir,
                checkpoint=str(ep_weight),
            )
            history.append(summary)
            atomic_checkpoint(
                last_path,
                dict(
                    payload,
                    optimizer=optimizer.state_dict(),
                    history=history,
                    best_score=best_score,
                    best_epoch=best_epoch,
                    best_file=best_file,
                    complete_epoch=True,
                    gradient_checks_passed=gradients_passed,
                    resume_rng=capture_rng(rng),
                ),
            )
            write_csv(output / "training_history.csv", list(history[0]), history)
            write_json(
                output / "run_status.json",
                dict(
                    complete=False,
                    stage="P",
                    route="five_scratch",
                    source_dataset="visa",
                    completed_epochs=epoch,
                    best_epoch=best_epoch,
                    best_score=best_score,
                    selected_checkpoint=str(output / "best.pth"),
                ),
            )
            logger.info("VisA P epoch=%d/%d val_pixel_score=%.4f best_epoch=%d best=%.4f", epoch, args.epochs, score, best_epoch, best_score)
            cleanup()

        final_status = dict(
            complete=True,
            stage="P",
            route="five_scratch",
            source_dataset="visa",
            completed_epochs=args.epochs,
            best_epoch=best_epoch,
            best_score=best_score,
            selected_checkpoint=str(output / "best.pth"),
            selected_checkpoint_sha256=digest(output / "best.pth"),
            frozen_integrity_passed=True,
            gradient_checks_passed=gradients_passed,
        )
        write_json(output / "run_status.json", final_status)
        write_complete_flag(output, "P", best_epoch, best_score)
        print(f"[DONE] VisA Stage P complete: best_epoch={best_epoch} (val={best_score:.4f}) -> {output / 'best.pth'}", flush=True)
        return output / "best.pth"
    finally:
        if engine is not None:
            engine.close()
        state = engine = None
        cleanup()
        _close_logger(logger, handlers)


def parse_args(argv=None):
    parser = argparse.ArgumentParser("Train Experiment V VisA-source weights (H -> O -> P)")
    parser.add_argument("--stage", choices=("H", "O", "P", "all"), default="all")
    parser.add_argument("--visa_data_path", type=str, default=str(DEFAULT_VISA_PATH))
    parser.add_argument("--pretrained_model", type=str, default=str(DEFAULT_PRETRAINED_MODEL))
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--seed", type=int, default=10)
    parser.add_argument("--force", action="store_true", help="Re-train even if stage is already complete")
    parser.add_argument("--dry-run", action="store_true", help="Print planned stages and output paths only")
    args = parser.parse_args(argv)
    args.visa_data_path = project_path(args.visa_data_path, ROOT)
    args.pretrained_model = project_path(args.pretrained_model, ROOT)
    return args


def main(argv=None):
    args = parse_args(argv)
    stages = ("H", "O", "P") if args.stage == "all" else (args.stage,)
    if args.dry_run:
        print("=== Experiment V VisA-Source Training Plan ===")
        for st in stages:
            out = stage_output_dir(st, args.seed)
            done = stage_is_complete(out)
            tag = "SKIP(done)" if (done and not args.force) else "RUN"
            print(f"  Stage {st}: [{tag:10s}] -> {out / 'best.pth'}")
        return

    if not (args.visa_data_path / "meta.json").is_file():
        raise FileNotFoundError(f"VisA meta.json not found: {args.visa_data_path / 'meta.json'}")
    if not args.pretrained_model.is_file():
        raise FileNotFoundError(f"CLIP pretrained model not found: {args.pretrained_model}")

    if args.stage == "all":
        for st in ("H", "O", "P"):
            cmd = [
                sys.executable,
                str(Path(__file__).resolve()),
                "--stage", st,
                "--visa_data_path", str(args.visa_data_path),
                "--pretrained_model", str(args.pretrained_model),
                "--epochs", str(args.epochs),
                "--seed", str(args.seed),
            ]
            if args.force:
                cmd.append("--force")
            print(f"\n>>> Launching isolated subprocess for VisA Stage {st}...", flush=True)
            rc = subprocess.call(cmd, cwd=str(ROOT))
            if rc != 0:
                raise RuntimeError(f"VisA Stage {st} failed with exit code {rc}.")
        return

    if args.stage == "H":
        train_stage_h(args)
    elif args.stage == "O":
        train_stage_o(args)
    elif args.stage == "P":
        train_stage_p(args)


if __name__ == "__main__":
    main()
