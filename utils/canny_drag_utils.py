"""Experiment settings, sample validation and edge operations shared by all tasks."""

import json
import math
import os
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

STEPS = 50


@dataclass(frozen=True)
class Protocol:
    """Per-image settings shared by adapter training, inversion and editing.

    The command line reads field types and task defaults from these instances.
    The same settings are recorded in run.json for every benchmark run.
    """

    optim_end_step: int
    canny_end_step: int
    lora_steps: int
    controlnet_condition_scale: float = 0.1
    train_lora: bool = True
    use_lora: bool = True
    inv_strength: float = 0.75
    track_per_step: int = 10
    train_controlnet_lora: bool = True
    infer_controlnet_lora: bool = True
    seed: int = 42
    canny_low_threshold: int = 100
    canny_high_threshold: int = 200
    lam: float = 0.1
    latent_lr: float = 0.02
    r1: int = 4
    r2: int = 12
    d: int = 4
    max_drag_per_track: int = 3
    max_track_no_change: int = 10
    feature_idx: int = 3
    drag_loss_threshold: float = 0.0
    lora_lr: float = 0.0005
    lora_batch_size: int = 4
    lora_rank: int = 16

    @property
    def inversion_steps(self) -> int:
        """Number of active steps in the 50-step DDIM schedule."""
        return max(1, round(self.inv_strength * STEPS))

    @property
    def canny_steps(self) -> int:
        """Number of guided steps within the active DDIM schedule."""
        return min(self.canny_end_step, self.inversion_steps)

    def __post_init__(self):
        for key, value in vars(self).items():
            if isinstance(value, float) and not math.isfinite(value):
                raise ValueError(f"--{key} must be finite.")
        if not 0 < self.inv_strength <= 1:
            raise ValueError("--inv_strength must be in (0, 1].")
        if not 0 <= self.seed < 2**32:
            raise ValueError("--seed must be between 0 and 4294967295.")
        if not 0 <= self.canny_low_threshold <= self.canny_high_threshold:
            raise ValueError("Canny thresholds must satisfy 0 <= low <= high.")
        if self.feature_idx not in range(5):
            raise ValueError(
                "--feature_idx must be 0 (middle block) or 1 to 4 (upsampling blocks)."
            )
        for key in (
            "optim_end_step",
            "canny_end_step",
            "lam",
            "controlnet_condition_scale",
            "drag_loss_threshold",
            "r2",
        ):
            if getattr(self, key) < 0:
                raise ValueError(f"--{key} must be nonnegative.")
        for key in (
            "lora_steps",
            "track_per_step",
            "latent_lr",
            "r1",
            "d",
            "max_drag_per_track",
            "max_track_no_change",
            "lora_lr",
            "lora_batch_size",
            "lora_rank",
        ):
            if getattr(self, key) <= 0:
                raise ValueError(f"--{key} must be positive.")


TASKS = {
    "point": Protocol(optim_end_step=10, canny_end_step=7, lora_steps=70),
    "line": Protocol(optim_end_step=15, canny_end_step=15, lora_steps=80),
    "region": Protocol(optim_end_step=10, canny_end_step=10, lora_steps=100),
}


def _cached_file(path: Path) -> bool:
    """Ignore empty files and broken links in an interrupted download."""
    return path.is_file() and path.stat().st_size > 0


def _has_model_files(folder: Path, *, transformer: bool = False) -> bool:
    """Check one Diffusers or Transformers component in a cached snapshot."""
    weights = (
        ("model.safetensors", "pytorch_model.bin")
        if transformer
        else ("diffusion_pytorch_model.safetensors", "diffusion_pytorch_model.bin")
    )
    return _cached_file(folder / "config.json") and any(
        _cached_file(folder / name) for name in weights
    )


def _has_pipeline_files(folder: Path) -> bool:
    """Require all components used by the SD 1.5 editor or the SD 2.1 evaluator."""
    try:
        index = json.loads((folder / "model_index.json").read_text())
    except (OSError, ValueError):
        return False
    required = ("scheduler", "tokenizer", "text_encoder", "unet", "vae")
    if not isinstance(index, dict):
        return False
    if any(index.get(key) in (None, [None, None]) for key in required):
        return False

    files = [
        "scheduler/scheduler_config.json",
        "tokenizer/tokenizer_config.json",
        "tokenizer/vocab.json",
        "tokenizer/merges.txt",
        "tokenizer/special_tokens_map.json",
    ]
    if index.get("feature_extractor") not in (None, [None, None]):
        files.append("feature_extractor/preprocessor_config.json")
    if index.get("safety_checker") not in (None, [None, None]):
        if not _has_model_files(folder / "safety_checker", transformer=True):
            return False
    return (
        all(_cached_file(folder / name) for name in files)
        and _has_model_files(folder / "text_encoder", transformer=True)
        and _has_model_files(folder / "unet")
        and _has_model_files(folder / "vae")
    )


def checkpoint(variable: str, repo: str, *, legacy: str | None = None) -> str:
    """Prefer explicit paths and complete snapshots. Let the Hub fetch missing files."""
    if os.getenv(variable):
        return os.environ[variable]
    from huggingface_hub import try_to_load_from_cache

    pipeline = variable in ("CANNYDRAG_SD", "CANNYDRAG_DIFT")
    config = "model_index.json" if pipeline else "config.json"
    for name in (legacy, repo) if legacy else (repo,):
        path = try_to_load_from_cache(name, config)
        if isinstance(path, str):
            folder = Path(path).parent
            complete = _has_pipeline_files(folder) if pipeline else _has_model_files(folder)
            if complete:
                return str(folder)
    return repo


@dataclass
class Sample:
    """One RGB image and its drag instruction, in original image coordinates.

    Both lists alternate handle and target positions as (x, y). The user's
    controls define the edge transform. The editor tracks the sampled points
    used for evaluation. These two lists coincide for point editing.

    The mask marks all editable pixels. The optional area marks just the
    original curve or object to move. Both masks have shape (height, width).
    """

    task: str
    image: np.ndarray
    prompt: str
    mask: np.ndarray
    points: list
    controls: list
    area: np.ndarray | None = None

    def __post_init__(self):
        if self.task not in TASKS or self.image.ndim != 3 or self.image.shape[2] != 3:
            raise ValueError("Expected an RGB image and a valid task.")
        height, width = self.image.shape[:2]
        if self.mask.shape != (height, width) or not np.any(self.mask):
            raise ValueError("Draw the editable mask on the source image.")
        if self.task != "point" and (
            self.area is None or self.area.shape != (height, width) or not np.any(self.area)
        ):
            raise ValueError("Draw the structure to move on the second canvas.")
        for points in (self.points, self.controls):
            if not points or len(points) % 2:
                raise ValueError("Select a handle and a target for every pair.")
            if any(not (0 <= x < width and 0 <= y < height) for x, y in points):
                raise ValueError("Point outside the image.")


def canny_edges(image_rgb, protocol=TASKS["point"]):
    """Extract an 8-bit, single-channel edge map. The editor repeats it across channels."""
    if image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
        raise ValueError(f"Expected RGB image of shape (H, W, 3), got {image_rgb.shape}")
    canny = cv2.Canny(image_rgb, protocol.canny_low_threshold, protocol.canny_high_threshold)
    return canny.astype(np.uint8)


def _prepare_binary_mask(mask, out_h, out_w):
    """Match the edge resolution with nearest-neighbor sampling and return a 0/1 mask."""
    if mask is None:
        return None
    mask_np = np.array(mask)
    if mask_np.ndim == 3:
        mask_np = mask_np[..., 0]
    mask_bin = (mask_np > 0).astype(np.uint8)
    if mask_bin.shape != (out_h, out_w):
        mask_bin = cv2.resize(mask_bin, (out_w, out_h), interpolation=cv2.INTER_NEAREST)
        mask_bin = (mask_bin > 0).astype(np.uint8)
    return mask_bin


def split_pairs(points: list[list[int]]) -> tuple[np.ndarray, np.ndarray]:
    """Split alternating clicks into two (N, 2) arrays, ignoring an unmatched last click."""
    arr = np.asarray(points, dtype=np.float32)
    if arr.size == 0:
        return np.zeros((0, 2), dtype=np.float32), np.zeros((0, 2), dtype=np.float32)
    if arr.ndim >= 2 and arr.shape[-1] > 2:
        arr = arr[..., :2]
    if arr.ndim != 2 or arr.shape[1] != 2:
        arr = arr.reshape(-1, 2)
    if len(arr) % 2 != 0:
        arr = arr[:-1]
    return arr[0::2], arr[1::2]


def _thin_binary_mask(binary_mask: np.ndarray) -> np.ndarray:
    """Thin a binary stroke to a one-pixel centerline, preserving the 0/1 convention."""
    mask = (binary_mask > 0).astype(np.uint8)
    if not np.any(mask > 0):
        return mask
    if not hasattr(cv2, "ximgproc"):
        raise ImportError("Install opencv-contrib-python-headless for ximgproc.thinning.")
    return cv2.ximgproc.thinning(mask * 255) // 255


def _interleave_point_pairs(src_pts: np.ndarray, tgt_pts: np.ndarray) -> list[list[int]]:
    """Round paired coordinates to integer pixels in handle, target order."""
    n = min(len(src_pts), len(tgt_pts))
    out: list[list[int]] = []
    for i in range(n):
        sx, sy = int(round(float(src_pts[i, 0]))), int(round(float(src_pts[i, 1])))
        tx, ty = int(round(float(tgt_pts[i, 0]))), int(round(float(tgt_pts[i, 1])))
        out.append([sx, sy])
        out.append([tx, ty])
    return out


def intermediate_pairs(controls, steps):
    """Yield line or region controls from 1/steps to the full displacement.

    Interpolate from the original clicks each time to avoid accumulating
    rounding errors across frames.
    """
    pairs = np.asarray(controls, dtype=np.float64)
    start, end = pairs[::2], pairs[1::2]
    for i in range(1, steps + 1):
        frame = pairs.copy()
        frame[1::2] = start + (i / steps) * (end - start)
        yield np.rint(frame).astype(int).tolist()
