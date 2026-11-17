"""Local path adaptation for the downloaded official DictAS entry points.

This module uses only the standard library. It neither imports AdaptCLIP's
train.py nor downloads weights, and leaves DictAS's model/evaluation unchanged.
"""

import json
import os
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DICTAS_ROOT = PROJECT_ROOT / "Reference" / "DictAS"
# Same OpenAI backbone file as the stable AdaptCLIP train.py; not adapter weights.
DEFAULT_PRETRAINED_PATH = (
    "E:/projects/FSAD/AdaptCLIP/checkpoint/train_base/ViT-L-14-336px.pt"
)


def dictas_path(value):
    """Resolve an upstream input path relative to Reference/DictAS."""
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (DICTAS_ROOT / path).resolve()


def reserve_output(value, phase, dataset, seed, shot=None):
    """Create a fresh results directory, preserving all previous run contents."""
    results_root = (DICTAS_ROOT / "results").resolve()
    if value is None:
        condition = f"{dataset}_seed{seed}"
        if phase == "test":
            condition = f"{dataset}_{shot}shot_seed{seed}"
        base = results_root / phase / condition
    else:
        base = Path(value).expanduser()
        if not base.is_absolute():
            base = DICTAS_ROOT / base
        base = base.resolve()
    if base == results_root or results_root not in base.parents:
        raise ValueError(f"DictAS outputs must be in a subdirectory of {results_root}: {base}")
    base.parent.mkdir(parents=True, exist_ok=True)
    index = 1
    while True:
        candidate = base if index == 1 else base.with_name(f"{base.name}_run{index:02d}")
        try:
            candidate.mkdir()
            return candidate
        except FileExistsError:
            index += 1


def prepare_local_paths(args, phase):
    """Resolve CLI paths, require local weights, and allocate an isolated run.

    Relative input and output paths use the DictAS root. The child process
    works in the DictAS directory for its hard-coded fix_few_path lookups.
    """
    if phase not in ("train", "test"):
        raise ValueError(f"Unsupported DictAS phase: {phase}")
    from local_data import (canonical_dataset, default_dataset_path, load_metadata,
                            training_source_for_target)
    args.dataset = canonical_dataset(args.dataset)
    if phase == "train":
        args.train_data_path = args.train_data_path or str(default_dataset_path(args.dataset))
        # Restore the upstream cross-dataset validation policy, not same-source validation.
        default_validation = "visa" if args.dataset == "mvtec" else "mvtec"
        args.validation_dataset = canonical_dataset(args.validation_dataset or default_validation)
        args.validation_data_path = args.validation_data_path or (
            args.train_data_path if args.validation_dataset == args.dataset
            else str(default_dataset_path(args.validation_dataset)))
    else:
        if args.reference_csv and args.random_references:
            raise ValueError("Use --reference_csv or --random_references, not both.")
        args.data_path = args.data_path or str(default_dataset_path(args.dataset))
        args.expected_training_dataset = training_source_for_target(args.dataset)
        args.checkpoint_path = args.checkpoint_path or str(
            DICTAS_ROOT / "DictAS_weight" / f"train_{args.expected_training_dataset}.pth")
    for name in ("pretrained_path", "config_path", "anomaly_source_path",
                 "train_data_path", "validation_data_path", "data_path", "checkpoint_path",
                 "resume_path", "reference_csv"):
        value = getattr(args, name, None)
        if value is not None:
            setattr(args, name, str(dictas_path(value)))
    required_files = ["pretrained_path", "config_path"]
    if phase == "test":
        required_files.append("checkpoint_path")
    if getattr(args, "resume_path", None):
        required_files.append("resume_path")
    for name in required_files:
        if not Path(getattr(args, name)).is_file():
            raise FileNotFoundError(
                f"--{name}: local file not found: {getattr(args, name)}. "
                "This entry point does not download missing weights."
            )
    data_jobs = [("train_data_path", args.dataset, "training_metadata_path"),
                 ("validation_data_path", args.validation_dataset, "validation_metadata_path")] if phase == "train" else [
                     ("data_path", args.dataset, "metadata_path")]
    for name, dataset, receipt in data_jobs:
        image_root, metadata_path, _ = load_metadata(
            getattr(args, name), dataset, official=args.data_protocol == "official")
        setattr(args, name, image_root)
        setattr(args, receipt, str(metadata_path))
    if phase == "train":
        textures = list(Path(args.anomaly_source_path).glob("*/*.jpg"))
        if not textures:
            raise FileNotFoundError(
                "No raw DTD texture JPEGs found under --anomaly_source_path: "
                f"{args.anomaly_source_path}. Expected images/<texture_category>/*.jpg "
                "from dtd-r1.0.1.tar.gz, not the anomaly-detection DTD folder."
            )
    output = reserve_output(args.save_path, phase, args.dataset, args.seed,
                            getattr(args, "k_shot", None))
    args.save_path = str(output)
    with (output / "experiment_config.json").open("w", encoding="utf-8") as stream:
        json.dump(vars(args), stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    os.chdir(DICTAS_ROOT)
    print(f"DictAS local CLIP: {args.pretrained_path}", flush=True)
    print(f"DictAS output: {output}", flush=True)
    return args
