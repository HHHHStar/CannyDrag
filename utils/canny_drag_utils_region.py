"""Transform region edges and generate tracking pairs in image coordinates.

Controls and sampled points use (x, y) order. The painted region selects
source pixels and does not restrict the destination of the motion.
"""

import cv2
import numpy as np

from .canny_drag_utils import _interleave_point_pairs, _prepare_binary_mask, split_pairs


def similarity_transform(src_pts: np.ndarray, tgt_pts: np.ndarray):
    """Fit a 2-by-3 matrix mapping source controls to their targets.

    One pair specifies a translation. With more pairs the fit also permits
    rotation and uniform scaling. If fitting fails, use the mean translation.
    Return None when no pair is available.
    """
    src = np.asarray(src_pts, dtype=np.float32)
    tgt = np.asarray(tgt_pts, dtype=np.float32)

    if src.size == 0 or tgt.size == 0:
        return None
    if src.ndim != 2 or src.shape[1] != 2:
        src = src.reshape(-1, 2)
    if tgt.ndim != 2 or tgt.shape[1] != 2:
        tgt = tgt.reshape(-1, 2)

    n = min(len(src), len(tgt))
    if n == 0:
        return None
    src = np.ascontiguousarray(src[:n], dtype=np.float32)
    tgt = np.ascontiguousarray(tgt[:n], dtype=np.float32)

    if n == 1:
        dx, dy = (tgt[0] - src[0]).tolist()
        return np.array([[1.0, 0.0, dx], [0.0, 1.0, dy]], dtype=np.float32)
    try:
        matrix, _ = cv2.estimateAffinePartial2D(src, tgt, method=cv2.LMEDS)
    except cv2.error:
        matrix = None
    if matrix is None:
        translation = np.mean(tgt - src, axis=0)
        matrix = np.array(
            [[1.0, 0.0, float(translation[0])], [0.0, 1.0, float(translation[1])]], dtype=np.float32
        )
    return np.asarray(matrix, dtype=np.float32)


def _warp_region_edges(
    canny_binary: np.ndarray,
    area_mask: np.ndarray,
    affine_2x3: np.ndarray,
    preserve_boundary_connections: bool,
):
    """Transform the selected Canny pixels and reconnect original neighbors.

    Discard destinations outside the image. When requested, also reconnect
    moved pixels to adjacent edges that stayed outside the source region.
    """
    h, w = canny_binary.shape[:2]
    area_bin = (area_mask > 0).astype(np.uint8)
    edge_bin = (canny_binary > 0).astype(np.uint8)
    src_inside = (edge_bin > 0) & (area_bin > 0)
    src_y, src_x = np.where(src_inside)
    if src_y.size == 0:
        return canny_binary.astype(np.uint8)

    src_xy = np.stack([src_x.astype(np.float32), src_y.astype(np.float32)], axis=1).reshape(
        -1, 1, 2
    )
    dst_xy = cv2.transform(src_xy, affine_2x3).reshape(-1, 2)
    dst_x = np.rint(dst_xy[:, 0]).astype(np.int32)
    dst_y = np.rint(dst_xy[:, 1]).astype(np.int32)
    valid_dst = (dst_x >= 0) & (dst_x < w) & (dst_y >= 0) & (dst_y < h)

    warped_bin = edge_bin.copy()
    warped_bin[area_bin > 0] = 0
    if np.any(valid_dst):
        warped_bin[dst_y[valid_dst], dst_x[valid_dst]] = 1

    # Index the moved pixels by their source positions to recover original adjacency.
    index_map = -np.ones((h, w), dtype=np.int32)
    index_map[src_y, src_x] = np.arange(src_y.size, dtype=np.int32)
    bridge = np.zeros((h, w), dtype=np.uint8)
    neighbor_offsets = (
        (-1, -1),
        (-1, 0),
        (-1, 1),
        (0, -1),
        (0, 1),
        (1, -1),
        (1, 0),
        (1, 1),
    )
    for i in range(src_y.size):
        if not valid_dst[i]:
            continue
        y0 = int(src_y[i])
        x0 = int(src_x[i])
        p0 = (int(dst_x[i]), int(dst_y[i]))
        for dy, dx in neighbor_offsets:
            yn = y0 + dy
            xn = x0 + dx
            if yn < 0 or yn >= h or xn < 0 or xn >= w:
                continue
            if edge_bin[yn, xn] == 0:
                continue
            neighbor_in_area = area_bin[yn, xn] > 0
            if (not neighbor_in_area) and (not preserve_boundary_connections):
                continue
            j = index_map[yn, xn]
            if j >= 0:
                if not valid_dst[j]:
                    continue
                p1 = (int(dst_x[j]), int(dst_y[j]))
                cv2.line(bridge, p0, p1, 1, 1, lineType=cv2.LINE_8)
            elif preserve_boundary_connections:
                p1 = (int(xn), int(yn))
                cv2.line(bridge, p0, p1, 1, 1, lineType=cv2.LINE_8)

    warped_bin = np.maximum(warped_bin, bridge)
    out = (warped_bin * 255).astype(np.uint8)
    return out


def warp_region(
    edges: np.ndarray,
    region_area_mask: np.ndarray,
    points: list[list[int]],
) -> np.ndarray:
    """Warp the selected edges with a transform fitted to the original controls.

    A single pair lets the translated region separate from its surroundings.
    With two or more pairs, reconnect edges across the source boundary.
    """
    handles, targets = split_pairs(points)
    pair_count = min(len(handles), len(targets))
    if pair_count <= 0:
        return edges.copy()
    preserve_boundary_connections = pair_count >= 2

    matrix = similarity_transform(handles, targets)
    if matrix is None:
        return edges.copy()

    h, w = edges.shape[:2]
    area = _prepare_binary_mask(region_area_mask, h, w)
    if area is None or not np.any(area > 0):
        return edges.copy()

    warped_edges = _warp_region_edges(
        canny_binary=edges,
        area_mask=area,
        affine_2x3=matrix,
        preserve_boundary_connections=preserve_boundary_connections,
    )
    return warped_edges


def _sample_points_region_cover(region_area: np.ndarray, num_points: int) -> np.ndarray:
    """Choose well-spaced handles by farthest-point sampling.

    Start near the centroid of the candidate pixels. Each subsequent handle
    maximizes the distance to its nearest previously selected handle.
    """
    area = (region_area > 0).astype(np.uint8)
    ys, xs = np.where(area > 0)
    if ys.size == 0:
        return np.zeros((0, 2), dtype=np.float32)
    pixels = np.stack([xs.astype(np.float32), ys.astype(np.float32)], axis=1)
    sample_count = int(max(1, num_points))
    if pixels.shape[0] <= sample_count:
        return pixels

    # Subsample the row-major list to limit the cost of distance updates.
    step = max(1, pixels.shape[0] // 5000)
    candidates = pixels[::step]
    if candidates.shape[0] <= sample_count:
        return candidates

    selected = []
    center = np.mean(candidates, axis=0)
    first = int(np.argmin(np.sum((candidates - center) ** 2, axis=1)))
    selected.append(first)
    nearest_dist2 = np.sum((candidates - candidates[first : first + 1]) ** 2, axis=1)
    for _ in range(1, sample_count):
        next_index = int(np.argmax(nearest_dist2))
        selected.append(next_index)
        dist2 = np.sum((candidates - candidates[next_index : next_index + 1]) ** 2, axis=1)
        nearest_dist2 = np.minimum(nearest_dist2, dist2)
    return candidates[np.array(selected, dtype=np.int32)]


def _apply_affine_to_points(
    points_xy: np.ndarray, affine_2x3: np.ndarray, w: int, h: int
) -> np.ndarray:
    """Transform (x, y) points and clip each coordinate to the image bounds."""
    if points_xy.size == 0:
        return np.zeros((0, 2), dtype=np.float32)
    src = points_xy.astype(np.float32).reshape(-1, 1, 2)
    dst = cv2.transform(src, affine_2x3).reshape(-1, 2)
    dst[:, 0] = np.clip(dst[:, 0], 0, max(0, w - 1))
    dst[:, 1] = np.clip(dst[:, 1], 0, max(0, h - 1))
    return dst.astype(np.float32)


def region_pairs(controls, area):
    """Convert a painted region and user controls to ten interleaved tracking pairs."""
    src, dst = split_pairs(controls)
    h, w = area.shape
    matrix = similarity_transform(src, dst)
    if matrix is None or not np.isfinite(matrix).all() or np.linalg.det(matrix[:, :2]) == 0:
        raise ValueError("Select distinct handles and targets for a valid region transform.")
    handles = _sample_points_region_cover(area, 10)
    if len(handles) != 10:
        raise ValueError("Outline a larger object on the second canvas.")
    return _interleave_point_pairs(handles, _apply_affine_to_points(handles, matrix, w, h))
