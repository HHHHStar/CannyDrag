"""Evaluate saved DragBench edits and aggregate point and image metrics."""

import json
from statistics import mean

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F

from utils.canny_drag_utils import checkpoint

from .dragbench_dai import RADII, dai
from .dragbench_point_matching import distances


def thumbnail(image):
    """Prepare a 224 × 224 RGB batch in [-1, 1] for AlexNet LPIPS."""
    tensor = (torch.from_numpy(np.array(image)).float() / 127.5 - 1).permute(2, 0, 1)[None].cuda()
    return F.interpolate(tensor, (224, 224), mode="bilinear")


def embed(model, preprocess, image):
    """Return a unit-length CLIP image embedding for cosine similarity."""
    vector = model.encode_image(preprocess(image)[None].cuda())
    return vector / vector.norm(dim=-1, keepdim=True)


def evaluate(task, root, samples, count):
    """Write per-sample scores to root/per_sample.json and return the aggregate metrics.

    Each (key, sample) identifies a saved edit under root/key/dragged_image.png.
    Sample order determines which random draws DIFT uses for each image.
    """
    import clip
    import lpips
    import torch
    from accelerate.utils import set_seed
    from torchvision.transforms.functional import to_tensor
    from tqdm import tqdm

    from eval.dift_sd import SDFeaturizer

    perceptual = lpips.LPIPS(net="alex").cuda().eval()
    model, preprocess = clip.load("ViT-B/32", device="cuda", jit=False)
    dift = SDFeaturizer(checkpoint("CANNYDRAG_DIFT", "sd2-community/stable-diffusion-2-1"))
    set_seed(42)

    per_sample = {}
    with torch.no_grad():
        for key, sample in tqdm(samples, total=count, desc="Evaluate"):
            source = Image.fromarray(sample.image)
            with Image.open(root / key / "dragged_image.png") as saved_image:
                edited = saved_image.convert("RGB").resize(source.size, Image.Resampling.BILINEAR)
            pairs = list(zip(sample.points[::2], sample.points[1::2]))
            source_rgb, edited_rgb = (
                to_tensor(image).permute(1, 2, 0).numpy() for image in (source, edited)
            )

            per_sample[key] = {
                "distances": distances(dift, source, edited, sample.prompt, pairs),
                "lpips": perceptual(thumbnail(source), thumbnail(edited)).item(),
                "clip_sim": (
                    (embed(model, preprocess, source) * embed(model, preprocess, edited))
                    .sum()
                    .item()
                ),
                **{
                    f"DAI_r{radius}": dai(source_rgb, edited_rgb, pairs, radius) for radius in RADII
                },
            }

    (root / "per_sample.json").write_text(json.dumps(per_sample, indent=2, allow_nan=False) + "\n")

    # MD pools all point pairs. LPIPS, CLIP and DAI give each image equal weight.
    point_errors = [distance for row in per_sample.values() for distance in row["distances"]]
    metrics = {
        "num_samples": len(per_sample),
        "num_points": len(point_errors),
        "mean_distance_md": mean(point_errors),
    }
    for name in ("lpips", "clip_sim", *(f"DAI_r{radius}" for radius in RADII)):
        metrics[f"avg_{name}"] = mean(row[name] for row in per_sample.values())
    metrics["IF"] = 100 * (1 - metrics["avg_lpips"])

    # Keep raw DAI averages above and report the paper's display units separately.
    scale = 100 if task == "point" else 1000
    metrics["scaled_DAI"] = {
        f"DAI_{radius}": scale * metrics[f"avg_DAI_r{radius}"] for radius in RADII
    }
    return metrics
