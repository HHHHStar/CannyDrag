"""Interpolate a point drag using one local warp field for the full trajectory."""

import numpy as np

from utils.canny_drag_utils_point import calculate_lwf, warp_points


def point_maps(edges, sample, steps):
    """Yield each step's Canny map by warping the original edges with a fraction of the field."""
    h, w = edges.shape
    # Round through feature space exactly as in point tracking.
    size = np.array([w, h])
    feature_points = np.array(sample.points) / size * (size // 2)
    image_pairs = np.rint(np.rint(feature_points) * (size / (size // 2))).astype(int).tolist()
    map_x, map_y = calculate_lwf(sample.mask, image_pairs, h, w)
    x, y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    dx, dy = map_x - x, map_y - y
    for i in range(1, steps + 1):
        fraction = i / steps
        yield warp_points(edges, sample.mask, x + dx * fraction, y + dy * fraction)
