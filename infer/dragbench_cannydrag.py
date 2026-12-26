"""Shared command-line runner for DragBench, DragBench-Line and DragBench-Region.

The three launchers select a task. Dataset order, loading, result paths and
evaluation are shared so a separate evaluation run sees the same edits.
"""

import argparse
import hashlib
import json
import os
import pickle
import sys
from dataclasses import asdict
from pathlib import Path

import cv2  # noqa: F401  Import before torch for Conda OpenCV builds.
import numpy as np
from PIL import Image

# Support both direct execution from scripts/ and imports from the project root.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utils.canny_drag_utils import TASKS, Protocol, Sample

DATASETS = {"point": "dragbench", "line": "dragbench_line", "region": "dragbench_region"}
EXPECTED_SAMPLES = {"point": 205, "line": 100, "region": 100}
RESULT_NAME = "dragged_image.png"

# DIFT draws noise from one seeded stream. Sample order therefore affects MD.
CATEGORIES = (
    "art_work",
    "land_scape",
    "building_city_view",
    "building_countryside_view",
    "animals",
    "human_head",
    "human_upper_body",
    "human_full_body",
    "interior_design",
    "other_objects",
)

# The order here controls --help. Types and defaults come from the task protocol.
PARAMETER_HELP = {
    "optim_end_step": (
        "tracking",
        "Maximum number of initial denoising steps with latent optimization.",
    ),
    "canny_end_step": ("guidance", "Number of initial denoising steps with canny guidance."),
    "inv_strength": ("guidance", "Fraction of the 50 DDIM steps to invert, in (0, 1]."),
    "controlnet_condition_scale": ("guidance", "Scale applied to the ControlNet residuals."),
    "canny_low_threshold": ("guidance", "Lower threshold for Canny edge detection."),
    "canny_high_threshold": ("guidance", "Upper threshold for Canny edge detection."),
    "seed": ("guidance", "Seed for editing. Training and evaluation use separate seeds."),
    "lam": ("tracking", "Weight of the loss outside the editable mask."),
    "latent_lr": ("tracking", "Learning rate for latent optimization."),
    "feature_idx": (
        "tracking",
        "U-Net block for tracking. Use 0 for the middle block or 1 to 4 for upsampling.",
    ),
    "r1": ("tracking", "Radius of the motion supervision patch in feature pixels."),
    "r2": ("tracking", "Search radius for handle tracking in feature pixels."),
    "d": ("tracking", "Maximum displacement per move in feature pixels."),
    "track_per_step": ("tracking", "Maximum tracking rounds per denoising step."),
    "max_drag_per_track": ("tracking", "Maximum latent updates between tracking rounds."),
    "max_track_no_change": (
        "tracking",
        "Stop optimization after this many rounds without movement.",
    ),
    "drag_loss_threshold": (
        "tracking",
        "Track early when the sum of patch L1 losses reaches this value or lower.",
    ),
    "train_lora": ("lora", "Train and save per-image adapters."),
    "use_lora": (
        "lora",
        "Load adapters for editing. Disable both training and loading to skip LoRA.",
    ),
    "train_controlnet_lora": ("lora", "Train ControlNet adapters alongside the U-Net adapters."),
    "infer_controlnet_lora": (
        "lora",
        "Load the ControlNet adapter when available and LoRA is enabled.",
    ),
    "lora_steps": ("lora", "LoRA updates per image."),
    "lora_lr": ("lora", "LoRA learning rate."),
    "lora_batch_size": ("lora", "LoRA training batch size."),
    "lora_rank": ("lora", "Rank of the LoRA adapters."),
}


def dataset_root(task: str) -> Path:
    """Resolve the folder directly containing category subfolders."""
    base = Path(__file__).resolve().parents[2] / "dataset"
    if task == "point":
        default = base / "DragBench"
        if not default.is_dir() and (base / "dragbench").is_dir():
            default = base / "dragbench"
        return Path(os.getenv("DRAGBENCH_ROOT", default))
    root = Path(os.getenv("CANNYDRAG_DATASETS", base))
    folder = root / f"DragBench-{task.title()}"
    legacy = root / "CannyDrag" / folder.name
    return legacy if not folder.is_dir() and legacy.is_dir() else folder


def sample_ids(root: Path) -> list[str]:
    """Return category/sample keys in evaluation order, with unknown categories last."""
    keys = [path.parent.relative_to(root).as_posix() for path in root.glob("*/*/meta_data.pkl")]
    order = {category: index for index, category in enumerate(CATEGORIES)}
    return sorted(keys, key=lambda key: (order.get(key.split("/")[0], len(order)), key))


def load_sample(task: str, root: Path, key: str) -> Sample:
    """Read the source image and trusted pickle metadata. The preview is optional.

    Line and region controls drive the edge transform. Their sampled point pairs
    drive tracking and evaluation. Point editing uses the same pairs for both.
    """
    folder = root / key
    with Image.open(folder / "original_image.png") as im:
        image = np.array(im.convert("RGB"))
    with (folder / "meta_data.pkl").open("rb") as f:
        meta = pickle.load(f)
    required = {"prompt", "points", "mask"}
    if task != "point":
        required.update(("point_origin", task + "_area"))
    if not required.issubset(meta) or (task == "point" and "point_origin" in meta):
        raise ValueError(f"{folder} does not contain {task} metadata. Check the dataset path.")
    return Sample(
        task=task,
        image=image,
        prompt=meta["prompt"],
        mask=np.asarray(meta["mask"]),
        points=meta["points"],
        controls=meta.get("point_origin", meta["points"]),
        area=meta.get(task + "_area"),
    )


def parse_bool(value: str) -> bool:
    if value.lower() in ("true", "1", "yes", "on"):
        return True
    if value.lower() in ("false", "0", "no", "off"):
        return False
    raise argparse.ArgumentTypeError("expected true or false")


def parse_args(task: str, argv=None):
    """Validate the selected task's settings before loading any model weights."""
    parser = argparse.ArgumentParser(
        description=f"Run CannyDrag {task} editing or evaluate saved images.",
        epilog="For separate evaluation, repeat the inference options with --stage evaluate.",
        allow_abbrev=False,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--data",
        "--dragbench_root",
        type=Path,
        default=dataset_root(task),
        metavar="PATH",
        help="Dataset directory containing the category folders.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("output"),
        metavar="PATH",
        help="Base directory for edits, adapters and metrics.",
    )
    parser.add_argument(
        "--stage",
        choices=("run", "infer", "evaluate"),
        default="run",
        help="Edit and evaluate (run), edit only (infer), or score saved edits (evaluate).",
    )

    defaults = asdict(TASKS[task])
    groups = {
        "guidance": parser.add_argument_group("Inversion and Canny guidance"),
        "tracking": parser.add_argument_group("Latent optimization and tracking"),
        "lora": parser.add_argument_group("Per-image LoRA training and loading"),
    }
    for name, (section, description) in PARAMETER_HELP.items():
        default = defaults[name]
        kind = parse_bool if isinstance(default, bool) else type(default)
        groups[section].add_argument(
            "--" + name,
            type=kind,
            default=default,
            help=description,
            metavar={parse_bool: "BOOL", int: "INT", float: "FLOAT"}[kind],
        )

    args = parser.parse_args(argv)
    try:
        protocol = Protocol(**{name: getattr(args, name) for name in defaults})
    except ValueError as exc:
        parser.error(str(exc))
    return parser, args, protocol


def settings_id(settings: dict) -> str:
    """Keep experiment paths stable across option orderings."""
    encoded = json.dumps(settings, sort_keys=True).encode()
    return hashlib.sha256(encoded).hexdigest()[:12]


def adapter_id(protocol: Protocol) -> str:
    """Only settings that affect adapter training belong in the cache key."""
    settings = {
        "lora_steps": protocol.lora_steps,
        "lora_lr": protocol.lora_lr,
        "lora_batch_size": protocol.lora_batch_size,
        "lora_rank": protocol.lora_rank,
        "train_controlnet_lora": protocol.train_controlnet_lora,
    }
    if protocol.train_controlnet_lora or protocol.infer_controlnet_lora:
        settings.update(
            inversion_steps=protocol.inversion_steps,
            # Preserve the cache key for adapters trained with the same guidance schedule.
            drag_steps=protocol.canny_steps,
            controlnet_condition_scale=protocol.controlnet_condition_scale,
            canny_low_threshold=protocol.canny_low_threshold,
            canny_high_threshold=protocol.canny_high_threshold,
        )
    return settings_id(settings)


def _select_samples(task, args, parser):
    """Check the benchmark size and required files before loading any models."""
    if not args.data.is_dir():
        parser.error(f"Dataset directory not found at {args.data}. Check --data.")

    keys = sample_ids(args.data)
    if not keys:
        parser.error(
            f"No samples found under {args.data}. Expected <category>/<sample>/meta_data.pkl."
        )
    if len(keys) != EXPECTED_SAMPLES[task]:
        parser.error(
            f"Expected {EXPECTED_SAMPLES[task]} samples for {task} editing, found {len(keys)}. "
            "Check the dataset path and make sure the benchmark is complete."
        )

    for key in keys:
        for name in ("original_image.png", "meta_data.pkl"):
            path = args.data / key / name
            if not path.is_file():
                parser.error(f"Missing {path}")
    return keys


def _output_paths(task, args, protocol) -> tuple[Path, Path]:
    """Share adapters across compatible runs, but keep their edited images separate."""
    root = args.output / DATASETS[task] / "cannydrag"
    weights = root / "lora" / adapter_id(protocol)
    settings = asdict(protocol)
    if protocol == TASKS[task]:
        manifest = root / "run.json"
        if not manifest.exists():
            return root, weights
        saved = json.loads(manifest.read_text())
        saved.setdefault("canny_end_step", saved.get("optim_end_step"))
        if all(saved.get(key) == value for key, value in settings.items()):
            return root, weights
    root = root / ("run-" + settings_id(settings))
    return root, weights


def _infer(task, args, protocol, keys, root, weights, parser):
    """Resume completed samples and save one final RGB image per new edit."""
    from cannydrag_pipeline import edit

    manifest = {"task": task, "samples": keys, **asdict(protocol)}
    (root / "run.json").write_text(json.dumps(manifest, indent=2) + "\n")
    # Scores from an earlier, possibly incomplete run no longer describe these edits.
    for filename in ("metrics.json", "per_sample.json"):
        (root / filename).unlink(missing_ok=True)

    for index, key in enumerate(keys, 1):
        folder = root / key
        folder.mkdir(parents=True, exist_ok=True)
        result = folder / RESULT_NAME
        if result.exists():
            print(f"[{index}/{len(keys)}] Skipping completed sample {key}")
            continue

        print(f"[{index}/{len(keys)}] {key}", flush=True)
        directory = weights / key
        unet_weights = directory / "unet" / "pytorch_lora_weights.safetensors"
        if protocol.use_lora and not protocol.train_lora and not unet_weights.is_file():
            parser.error(
                f"No saved U-Net LoRA at {directory}. Train first with the same --output "
                "and training settings, or pass --use_lora false."
            )

        sample = load_sample(task, args.data, key)
        image, _, _ = edit(sample, protocol, directory)
        # Resume checks the final filename, so rename only after the PNG is complete.
        pending = folder / "pending.png"
        Image.fromarray(image).save(pending)
        pending.replace(result)


def _evaluate(task, data, keys, root, parser):
    """Require a complete set of edits before loading the evaluation models."""
    for key in keys:
        if not (root / key / RESULT_NAME).is_file():
            parser.error(
                f"Missing result for {key} in {root}. Run inference with the same options first."
            )
    from eval.dragbench_similarity import evaluate

    samples = ((key, load_sample(task, data, key)) for key in keys)
    metrics = evaluate(task, root, samples, len(keys))
    print(json.dumps(metrics, indent=2))
    (root / "metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n")


def run(task: str) -> None:
    """Run the selected benchmark stages with one consistent sample order."""
    parser, args, protocol = parse_args(task)
    keys = _select_samples(task, args, parser)
    root, weights = _output_paths(task, args, protocol)
    root.mkdir(parents=True, exist_ok=True)
    print(f"{task}: {len(keys)} samples -> {root}", flush=True)

    if args.stage != "evaluate":
        _infer(task, args, protocol, keys, root, weights, parser)
    if args.stage != "infer":
        _evaluate(task, args.data, keys, root, parser)


if __name__ == "__main__":
    run("point")
