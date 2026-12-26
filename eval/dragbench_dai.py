"""Compute DragBench DAI from paired source and edited RGB patches."""

import numpy as np

RADII = (1, 10, 20)


def patch(image, point, radius):
    """Crop around (x, y) and zero-pad the bottom and right to restore the patch size."""
    x, y = point
    crop = image[max(0, y - radius) : y + radius + 1, max(0, x - radius) : x + radius + 1]
    side = 2 * radius + 1
    return np.pad(crop, ((0, side - crop.shape[0]), (0, side - crop.shape[1]), (0, 0)))


def dai(source, edited, pairs, radius):
    """Compare source handles with edited targets using RGB arrays in [0, 1]."""
    total = sum(
        float(np.square(patch(source, handle, radius) - patch(edited, target, radius)).sum())
        for handle, target in pairs
    )
    # DragBench sums over RGB channels and divides twice by the number of pairs.
    return total / len(pairs) / (2 * radius + 1) ** 2 / len(pairs)
