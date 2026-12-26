"""Measure drag accuracy by matching DIFT descriptors across images."""

import numpy as np


def distances(dift, source, edited, prompt, pairs):
    """Return one Euclidean distance in pixels per (handle, target) pair.

    Each source handle queries all locations in the edited image. The target
    is used only to measure the error of the highest-scoring match.
    """
    import torch
    from torch.nn import functional as F
    from torchvision.transforms.functional import pil_to_tensor

    def features(image):
        """Upsample DIFT descriptors to the image grid in (height, width) order."""
        tensor = (pil_to_tensor(image) / 255.0 - 0.5) * 2
        return F.interpolate(dift.forward(tensor, prompt=prompt), image.size[::-1], mode="bilinear")

    source_features = features(source)
    edited_features = features(edited)
    errors = []
    for (x, y), (target_x, target_y) in pairs:
        query = source_features[0, :, y, x].view(1, -1, 1, 1)
        similarity = F.cosine_similarity(query, edited_features, dim=1)[0].cpu().numpy()
        # NumPy returns (row, column), while the annotations use (x, y).
        match_yx = np.unravel_index(similarity.argmax(), similarity.shape)
        errors.append(
            (torch.tensor([target_y, target_x]) - torch.tensor(match_yx)).float().norm().item()
        )
    return errors
