"""Bend a painted line and sample corresponding points for tracking.

The stroke mask determines the source centerline. Both Canny guidance
and point sampling use the same spline deformation in (x, y) coordinates.
"""

from collections import deque

import cv2
import numpy as np

from .canny_drag_utils import (
    _interleave_point_pairs,
    _prepare_binary_mask,
    _thin_binary_mask,
    split_pairs,
)


def _largest_component(binary_mask: np.ndarray) -> np.ndarray:
    """Keep the largest 8-connected foreground component."""
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        binary_mask.astype(np.uint8), connectivity=8
    )
    if num_labels <= 1:
        return binary_mask.astype(np.uint8)
    areas = stats[1:, cv2.CC_STAT_AREA]
    best = int(np.argmax(areas)) + 1
    return (labels == best).astype(np.uint8)


def _farthest_pair_indices(points_xy: np.ndarray) -> tuple[int, int]:
    """Return the indices of the two points with the greatest Euclidean separation."""
    n = int(points_xy.shape[0])
    if n <= 1:
        return 0, 0
    diff = points_xy[:, None, :] - points_xy[None, :, :]
    dist2 = np.sum(diff * diff, axis=2)
    idx = int(np.argmax(dist2))
    i = idx // n
    j = idx % n
    return int(i), int(j)


def _extract_ordered_centerline_from_area(line_area_mask: np.ndarray) -> np.ndarray | None:
    """Trace an ordered (x, y) path through the largest thinned stroke.

    Use the two most distant endpoints when possible. For a loop or a stroke
    with fewer than two endpoints, consider all skeleton pixels instead.
    """
    area = (line_area_mask > 0).astype(np.uint8)
    if not np.any(area > 0):
        return None
    thin = _thin_binary_mask(area)
    if not np.any(thin > 0):
        return None
    thin = _largest_component(thin)
    ys, xs = np.where(thin > 0)
    if ys.size < 2:
        return None

    # Build an 8-connected graph in array order, then return the path in (x, y) order.
    coords_yx = np.stack([ys, xs], axis=1).astype(np.int32)
    n = int(coords_yx.shape[0])
    index_of = {(int(y), int(x)): i for i, (y, x) in enumerate(coords_yx.tolist())}
    neighbors = [[] for _ in range(n)]
    offsets = (
        (-1, -1),
        (-1, 0),
        (-1, 1),
        (0, -1),
        (0, 1),
        (1, -1),
        (1, 0),
        (1, 1),
    )
    for i, (y, x) in enumerate(coords_yx.tolist()):
        for dy, dx in offsets:
            j = index_of.get((y + dy, x + dx), None)
            if j is not None:
                neighbors[i].append(int(j))

    degree = np.array([len(nb) for nb in neighbors], dtype=np.int32)
    endpoint_ids = np.where(degree <= 1)[0]
    if endpoint_ids.size >= 2:
        endpoint_xy = np.stack(
            [coords_yx[endpoint_ids, 1], coords_yx[endpoint_ids, 0]], axis=1
        ).astype(np.float32)
        a, b = _farthest_pair_indices(endpoint_xy)
        start = int(endpoint_ids[a])
        end = int(endpoint_ids[b])
    else:
        coords_xy = np.stack([coords_yx[:, 1], coords_yx[:, 0]], axis=1).astype(np.float32)
        a, b = _farthest_pair_indices(coords_xy)
        start = int(a)
        end = int(b)

    # Breadth-first search gives a path with the fewest pixel hops between endpoints.
    predecessor = np.full((n,), -1, dtype=np.int32)
    seen = np.zeros((n,), dtype=np.uint8)
    queue = deque([start])
    seen[start] = 1
    found = False
    while queue:
        u = int(queue.popleft())
        if u == end:
            found = True
            break
        for v in neighbors[u]:
            if seen[v] == 0:
                seen[v] = 1
                predecessor[v] = u
                queue.append(v)
    if not found:
        return None

    path_ids = []
    current = end
    while current != -1:
        path_ids.append(int(current))
        if current == start:
            break
        current = int(predecessor[current])
    path_ids.reverse()
    if len(path_ids) < 2:
        return None

    path_yx = coords_yx[np.array(path_ids, dtype=np.int32)]
    path_xy = np.stack([path_yx[:, 1], path_yx[:, 0]], axis=1).astype(np.float32)
    return path_xy


def _curve_arclength_param(curve_xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the curve and its cumulative arc length normalized to [0, 1]."""
    if curve_xy.shape[0] < 2:
        arc_length = np.zeros((curve_xy.shape[0],), dtype=np.float32)
        return curve_xy.astype(np.float32), arc_length
    segment_lengths = np.linalg.norm(curve_xy[1:] - curve_xy[:-1], axis=1).astype(np.float32)
    cumulative = np.concatenate([[0.0], np.cumsum(segment_lengths)]).astype(np.float32)
    total = float(cumulative[-1])
    if total <= 1e-6:
        arc_length = np.zeros_like(cumulative, dtype=np.float32)
    else:
        arc_length = (cumulative / total).astype(np.float32)
    return curve_xy.astype(np.float32), arc_length


def _project_points_to_curve_samples(
    points_xy: np.ndarray,
    curve_xy: np.ndarray,
    s_curve: np.ndarray,
):
    """Find the closest sampled vertex to each point.

    Return the vertex coordinates, normalized arc lengths and vertex indices.
    """
    points = np.asarray(points_xy, dtype=np.float32)
    curve = np.asarray(curve_xy, dtype=np.float32)
    if points.size == 0 or curve.size == 0:
        return (
            np.zeros((0, 2), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
            np.zeros((0,), dtype=np.int32),
        )
    diff = points[:, None, :] - curve[None, :, :]
    dist2 = np.sum(diff * diff, axis=2)
    idx = np.argmin(dist2, axis=1).astype(np.int32)
    nearest_xy = curve[idx]
    nearest_s = s_curve[idx]
    return nearest_xy.astype(np.float32), nearest_s.astype(np.float32), idx


def _natural_cubic_spline_eval_1d(
    x_nodes: np.ndarray, y_nodes: np.ndarray, x_eval: np.ndarray
) -> np.ndarray:
    """Evaluate a natural cubic spline at the requested positions.

    Solve for the second derivatives in float64 and return float32 samples.
    The spline expects strictly increasing knot positions.
    """
    x = np.asarray(x_nodes, dtype=np.float64)
    y = np.asarray(y_nodes, dtype=np.float64)
    t = np.asarray(x_eval, dtype=np.float64)

    n = int(x.shape[0])
    if n == 0:
        return np.zeros_like(t, dtype=np.float32)
    if n == 1:
        return np.full_like(t, y[0], dtype=np.float32)
    if n == 2:
        # Two distinct knots define a straight line.
        h = x[1] - x[0]
        if abs(h) < 1e-12:
            return np.full_like(t, y[0], dtype=np.float32)
        alpha = (t - x[0]) / h
        return (y[0] * (1.0 - alpha) + y[1] * alpha).astype(np.float32)

    h = np.diff(x)
    if np.any(h <= 1e-12):
        # Fall back to linear interpolation for nearly coincident knots.
        return np.interp(t, x, y).astype(np.float32)

    # Natural boundary conditions fix both endpoint second derivatives at zero.
    second_derivatives = np.zeros((n,), dtype=np.float64)
    k = n - 2
    system = np.zeros((k, k), dtype=np.float64)
    rhs = np.zeros((k,), dtype=np.float64)
    for i in range(1, n - 1):
        row = i - 1
        left_step = h[i - 1]
        step_width = h[i]
        system[row, row] = 2.0 * (left_step + step_width)
        if row - 1 >= 0:
            system[row, row - 1] = left_step
        if row + 1 < k:
            system[row, row + 1] = step_width
        rhs[row] = 6.0 * ((y[i + 1] - y[i]) / step_width - (y[i] - y[i - 1]) / left_step)
    if k > 0:
        second_derivatives[1:-1] = np.linalg.solve(system, rhs)

    # Locate the interval containing each query before evaluating the cubic.
    t_clamped = np.clip(t, x[0], x[-1])
    idx = np.searchsorted(x, t_clamped, side="right") - 1
    idx = np.clip(idx, 0, n - 2)

    x0 = x[idx]
    x1 = x[idx + 1]
    y0 = y[idx]
    y1 = y[idx + 1]
    m0 = second_derivatives[idx]
    m1 = second_derivatives[idx + 1]
    step_width = x1 - x0

    a = (x1 - t_clamped) / step_width
    b = (t_clamped - x0) / step_width
    s = (
        a * y0
        + b * y1
        + ((a * a * a - a) * m0 + (b * b * b - b) * m1) * (step_width * step_width) / 6.0
    )
    return s.astype(np.float32)


def _build_cubic_spline_displacement(
    s_curve: np.ndarray,
    s_ctrl: np.ndarray,
    disp_ctrl: np.ndarray,
) -> np.ndarray:
    """Interpolate the horizontal and vertical displacements along the centerline.

    Controls are positioned by normalized arc length. When multiple controls
    fall on the same knot, the last displacement takes precedence.
    """
    s = np.asarray(s_ctrl, dtype=np.float32).reshape(-1)
    d = np.asarray(disp_ctrl, dtype=np.float32)
    if s.size == 0 or d.size == 0:
        return np.zeros((len(s_curve), 2), dtype=np.float32)

    # Stable sort keeps the original order among equal knots.
    order = np.argsort(s, kind="mergesort")
    s = s[order]
    d = d[order]

    # Group nearly coincident controls to keep the knot positions strictly increasing.
    knot_positions = []
    knot_displacements = []
    tolerance = 1e-6
    i = 0
    n = int(s.shape[0])
    while i < n:
        j = i + 1
        while j < n and abs(float(s[j] - s[i])) <= tolerance:
            j += 1
        knot_positions.append(float(s[i]))
        knot_displacements.append(d[j - 1].astype(np.float32))
        i = j

    s_nodes = np.asarray(knot_positions, dtype=np.float32)
    d_nodes = np.asarray(knot_displacements, dtype=np.float32)
    if s_nodes.shape[0] == 1:
        return np.repeat(d_nodes[0:1], len(s_curve), axis=0).astype(np.float32)

    dx = _natural_cubic_spline_eval_1d(s_nodes, d_nodes[:, 0], s_curve)
    dy = _natural_cubic_spline_eval_1d(s_nodes, d_nodes[:, 1], s_curve)
    return np.stack([dx, dy], axis=1).astype(np.float32)


def _build_curve_target_by_control_points(
    curve_xy: np.ndarray,
    s_curve: np.ndarray,
    src_pts_xy: np.ndarray,
    tgt_pts_xy: np.ndarray,
) -> np.ndarray:
    """Apply the user displacements along the curve while keeping both endpoints fixed."""
    n_ctrl = min(len(src_pts_xy), len(tgt_pts_xy))
    if n_ctrl <= 0:
        return curve_xy.astype(np.float32)
    src = np.asarray(src_pts_xy[:n_ctrl], dtype=np.float32)
    tgt = np.asarray(tgt_pts_xy[:n_ctrl], dtype=np.float32)

    # Project only the handle location. Keep the original drag vector intact.
    _, control_s, _ = _project_points_to_curve_samples(src, curve_xy, s_curve)
    displacement = (tgt - src).astype(np.float32)

    # Append zero displacements last so both endpoints stay fixed on an exact tie.
    pinned_s = np.concatenate(
        [control_s.astype(np.float32), np.array([0.0, 1.0], dtype=np.float32)],
        axis=0,
    )
    pinned_displacements = np.concatenate(
        [displacement.astype(np.float32), np.zeros((2, 2), dtype=np.float32)],
        axis=0,
    )

    curve_displacement = _build_cubic_spline_displacement(
        s_curve=s_curve.astype(np.float32),
        s_ctrl=pinned_s.astype(np.float32),
        disp_ctrl=pinned_displacements.astype(np.float32),
    )

    return (curve_xy + curve_displacement).astype(np.float32)


def _curve_tangents_and_normals(curve_xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Estimate tangent and normal directions at each sampled vertex."""
    n = int(curve_xy.shape[0])
    if n == 0:
        return np.zeros((0, 2), dtype=np.float32), np.zeros((0, 2), dtype=np.float32)
    tangents = np.zeros((n, 2), dtype=np.float32)
    if n == 1:
        tangents[0] = np.array([1.0, 0.0], dtype=np.float32)
    else:
        tangents[0] = curve_xy[1] - curve_xy[0]
        tangents[-1] = curve_xy[-1] - curve_xy[-2]
        if n > 2:
            tangents[1:-1] = curve_xy[2:] - curve_xy[:-2]
    norm = np.linalg.norm(tangents, axis=1, keepdims=True) + 1e-6
    tangents = tangents / norm
    normals = np.stack([-tangents[:, 1], tangents[:, 0]], axis=1).astype(np.float32)
    return tangents.astype(np.float32), normals.astype(np.float32)


def warp_line(
    edges: np.ndarray,
    line_area_mask: np.ndarray,
    points: list[list[int]],
) -> np.ndarray:
    """Bend Canny edges within the painted stroke using the user's control pairs.

    Each selected pixel follows its nearest centerline vertex and keeps its
    signed offset along the deformed normal. The stroke selects source pixels,
    so their destinations may lie outside the original stroke.
    """
    h, w = edges.shape[:2]

    area_bin = _prepare_binary_mask(line_area_mask, h, w)
    if area_bin is None or not np.any(area_bin > 0):
        return edges.copy()

    src_pts, tgt_pts = split_pairs(points)
    n_ctrl = min(len(src_pts), len(tgt_pts))
    if n_ctrl <= 0:
        return edges.copy()
    src_pts = src_pts[:n_ctrl].astype(np.float32)
    tgt_pts = tgt_pts[:n_ctrl].astype(np.float32)

    curve_xy = _extract_ordered_centerline_from_area(area_bin)
    if curve_xy is None or curve_xy.shape[0] < 2:
        return edges.copy()

    curve_xy, s_curve = _curve_arclength_param(curve_xy)
    target_curve_xy = _build_curve_target_by_control_points(curve_xy, s_curve, src_pts, tgt_pts)
    _, source_normals = _curve_tangents_and_normals(curve_xy)
    _, target_normals = _curve_tangents_and_normals(target_curve_xy)

    edge_bin = (edges > 0).astype(np.uint8)
    src_inside = (edge_bin > 0) & (area_bin > 0)
    src_y, src_x = np.where(src_inside)
    if src_y.size == 0:
        return edges.copy()

    edge_xy = np.stack([src_x.astype(np.float32), src_y.astype(np.float32)], axis=1)
    _, _, idx = _project_points_to_curve_samples(edge_xy, curve_xy, s_curve)
    source_base = curve_xy[idx]
    target_base = target_curve_xy[idx]
    source_normal = source_normals[idx]
    target_normal = target_normals[idx]

    offset = edge_xy - source_base
    normal_distance = np.sum(offset * source_normal, axis=1)
    dst_xy = target_base + normal_distance[:, None] * target_normal

    # Clip before bridging so edges that touch the image boundary stay connected.
    dst_x = np.clip(np.rint(dst_xy[:, 0]).astype(np.int32), 0, w - 1)
    dst_y = np.clip(np.rint(dst_xy[:, 1]).astype(np.int32), 0, h - 1)

    warped_bin = edge_bin.copy()
    warped_bin[area_bin > 0] = 0
    if dst_y.size > 0:
        warped_bin[dst_y, dst_x] = 1

    # Reconnect only edges that were neighbors inside the original stroke.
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
            if area_bin[yn, xn] == 0:
                continue
            j = index_map[yn, xn]
            if j >= 0:
                p1 = (int(dst_x[j]), int(dst_y[j]))
                cv2.line(bridge, p0, p1, 1, 1, lineType=cv2.LINE_8)

    warped_bin = np.maximum(warped_bin, bridge)
    warped_edges = (warped_bin * 255).astype(np.uint8)

    # Clear the source handles first so a coincident target remains visible.
    for p in src_pts:
        x, y = int(round(float(p[0]))), int(round(float(p[1])))
        if 0 <= x < warped_edges.shape[1] and 0 <= y < warped_edges.shape[0]:
            cv2.circle(warped_edges, (x, y), 2, 0, thickness=-1)
    for p in tgt_pts:
        x, y = int(round(float(p[0]))), int(round(float(p[1])))
        if 0 <= x < warped_edges.shape[1] and 0 <= y < warped_edges.shape[0]:
            cv2.circle(warped_edges, (x, y), 1, 255, thickness=-1)

    return warped_edges


def _sample_points_line_curve_from_area(
    line_area: np.ndarray,
    src_ctrl_pts: np.ndarray,
    tgt_ctrl_pts: np.ndarray,
    num_points: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample corresponding vertices on the original and deformed centerlines.

    Select indices by source arc length and reuse them on the target curve
    to preserve the correspondence through the bend.
    """
    area = (line_area > 0).astype(np.uint8)
    if not np.any(area > 0):
        return np.zeros((0, 2), dtype=np.float32), np.zeros((0, 2), dtype=np.float32)

    curve_xy = _extract_ordered_centerline_from_area(area)
    if curve_xy is None or curve_xy.shape[0] < 2:
        return np.zeros((0, 2), dtype=np.float32), np.zeros((0, 2), dtype=np.float32)
    curve_xy, s_curve = _curve_arclength_param(curve_xy.astype(np.float32))
    target_curve_xy = _build_curve_target_by_control_points(
        curve_xy,
        s_curve,
        np.asarray(src_ctrl_pts, dtype=np.float32),
        np.asarray(tgt_ctrl_pts, dtype=np.float32),
    )

    sample_count = int(max(2, num_points))
    if curve_xy.shape[0] <= sample_count:
        idx = np.arange(curve_xy.shape[0], dtype=np.int32)
    else:
        total_len = float(s_curve[-1]) if s_curve.size > 0 else 0.0
        if total_len <= 1e-6:
            idx = np.linspace(0, curve_xy.shape[0] - 1, sample_count).round().astype(np.int32)
        else:
            targets = np.linspace(0.0, total_len, sample_count).astype(np.float32)
            idx = np.searchsorted(s_curve, targets, side="left").astype(np.int32)
            idx = np.clip(idx, 0, curve_xy.shape[0] - 1)
    handles = curve_xy[idx].astype(np.float32)
    targets_xy = target_curve_xy[idx].astype(np.float32)
    return handles, targets_xy


def line_pairs(controls, area):
    """Convert a painted stroke and user controls to five interleaved tracking pairs."""
    src, dst = split_pairs(controls)
    h, w = area.shape
    handles, targets = _sample_points_line_curve_from_area(area, src, dst, 5)
    if len(handles) != 5:
        raise ValueError("Draw a longer, connected line through the structure.")
    return _interleave_point_pairs(handles, np.clip(targets, [0, 0], [w - 1, h - 1]))
