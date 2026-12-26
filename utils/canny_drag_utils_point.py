"""Mask-aware local warp fields for point editing.

The UI supplies alternating handles and targets in (x, y) order. Field
calculations use (row, column) order to index the mask directly.
"""

import cv2
import numpy as np

from .canny_drag_utils import _prepare_binary_mask, _thin_binary_mask


def _compute_lambda_mask_boundary(mask_bin, p, handles, diff, dist, eps=1e-6):
    """Return a weight for every masked pixel and handle.

    From each pixel, step away from the handle until the ray leaves the mask.
    The weight is the remaining distance to that exit divided by the full
    distance from the handle to the exit. A pixel at the handle gets weight 1.
    """
    n, k = dist.shape
    weights = np.zeros((n, k), dtype=np.float32)
    h, w = mask_bin.shape
    max_steps = int(np.hypot(h, w)) + 4

    for i in range(k):
        directions = diff[:, i, :] / np.maximum(dist[:, i : i + 1], eps)
        active = dist[:, i] > eps
        at_handle = ~active
        if not np.any(active):
            # No direction is defined for a pixel at the handle.
            weights[at_handle, i] = 1.0
            continue

        qy = p[:, 0].copy()
        qx = p[:, 1].copy()
        qy_exit = qy.copy()
        qx_exit = qx.copy()

        for _ in range(max_steps):
            if not np.any(active):
                break
            qy[active] += directions[active, 0]
            qx[active] += directions[active, 1]
            yi = np.rint(qy).astype(np.int32)
            xi = np.rint(qx).astype(np.int32)

            in_bounds = (yi >= 0) & (yi < h) & (xi >= 0) & (xi < w)
            inside_mask = np.zeros_like(in_bounds)
            valid_idx = np.where(in_bounds)[0]
            if valid_idx.size > 0:
                inside_mask[valid_idx] = mask_bin[yi[valid_idx], xi[valid_idx]] > 0

            inside = active & in_bounds & inside_mask
            just_exit = active & (~inside)
            if np.any(just_exit):
                qy_exit[just_exit] = qy[just_exit]
                qx_exit[just_exit] = qx[just_exit]
            active = inside

        # Use the last sample for rays that hit the step limit.
        if np.any(active):
            qy_exit[active] = qy[active]
            qx_exit[active] = qx[active]

        handle_to_exit = np.sqrt(
            (qy_exit - handles[i, 0]) * (qy_exit - handles[i, 0])
            + (qx_exit - handles[i, 1]) * (qx_exit - handles[i, 1])
        )
        pixel_to_exit = np.sqrt(
            (qy_exit - p[:, 0]) * (qy_exit - p[:, 0]) + (qx_exit - p[:, 1]) * (qx_exit - p[:, 1])
        )
        handle_weights = np.clip(pixel_to_exit / np.maximum(handle_to_exit, eps), 0.0, 1.0)
        # A coincident handle contributes its full displacement.
        handle_weights[at_handle] = 1.0
        weights[:, i] = handle_weights
    return weights


def _compute_lwf_displacement(mask_bin, points, eps=1e-6):
    """Blend handle motions at each pixel in the editable mask.

    Return row indices, column indices and an array of (dy, dx) displacements.
    The displacement is None if the mask is empty or no complete pair exists.
    """
    ys, xs = np.where(mask_bin > 0)
    valid_pairs = len(points) // 2
    if valid_pairs == 0 or ys.size == 0:
        return ys, xs, None

    handles = []
    targets = []
    for i in range(0, len(points) - 1, 2):
        handle = points[i]
        target = points[i + 1]
        # Convert UI coordinates to array order once, before computing distances.
        handles.append([float(handle[1]), float(handle[0])])
        targets.append([float(target[1]), float(target[0])])
    handles = np.asarray(handles, dtype=np.float32)
    targets = np.asarray(targets, dtype=np.float32)
    deltas = targets - handles

    p = np.stack([ys.astype(np.float32), xs.astype(np.float32)], axis=1)

    # Normalize the inverse distances over handles for each masked pixel.
    diff = p[:, None, :] - handles[None, :, :]
    dist = np.linalg.norm(diff, axis=2) + eps
    inv_dist = 1.0 / dist
    weights = inv_dist / np.sum(inv_dist, axis=1, keepdims=True)

    # Attenuate each motion independently before blending across handles.
    boundary_weights = _compute_lambda_mask_boundary(mask_bin, p, handles, diff, dist, eps=eps)
    attenuated = boundary_weights[:, :, None] * deltas[None, :, :]
    displacement = np.sum(weights[:, :, None] * attenuated, axis=1)
    return ys, xs, displacement


def calculate_lwf(mask, points, out_h, out_w, eps=1e-6):
    """Return the backward sampling maps (map_x, map_y) at image resolution.

    Each map gives a source coordinate for every destination pixel. Outside
    the editable mask the source and destination coordinates coincide.
    """
    map_y, map_x = np.meshgrid(
        np.arange(out_h, dtype=np.float32),
        np.arange(out_w, dtype=np.float32),
        indexing="ij",
    )
    if mask is None:
        return map_x, map_y

    mask_bin = _prepare_binary_mask(mask, out_h, out_w)
    ys, xs, displacement = _compute_lwf_displacement(mask_bin, points, eps=eps)
    if displacement is None:
        return map_x, map_y

    p = np.stack([ys.astype(np.float32), xs.astype(np.float32)], axis=1)
    src_y = np.clip(p[:, 0] - displacement[:, 0], 0, out_h - 1)
    src_x = np.clip(p[:, 1] - displacement[:, 1], 0, out_w - 1)
    map_y[ys, xs] = src_y
    map_x[ys, xs] = src_x
    return map_x, map_y


def warp_points(edges, mask, map_x, map_y):
    """Move Canny pixels inside the mask and reconnect their original neighbors.

    The backward maps encode the displacement at each pixel. Recover the
    displacement there and apply it forward to the source edge pixels.
    """
    h, w = edges.shape[:2]
    mask_bin = _prepare_binary_mask(mask, h, w)
    if mask_bin is None:
        return edges.copy()

    edge_bin = (edges > 0).astype(np.uint8)
    edge_in_mask = (edge_bin > 0) & (mask_bin > 0)
    src_y, src_x = np.where(edge_in_mask)
    if src_y.size == 0:
        return edges.copy()

    # The backward map stores the identity grid minus the displacement.
    disp_y = np.arange(h, dtype=np.float32)[:, None] - map_y
    disp_x = np.arange(w, dtype=np.float32)[None, :] - map_x

    dst_y = np.rint(src_y.astype(np.float32) + disp_y[src_y, src_x]).astype(np.int32)
    dst_x = np.rint(src_x.astype(np.float32) + disp_x[src_y, src_x]).astype(np.int32)
    dst_y = np.clip(dst_y, 0, h - 1)
    dst_x = np.clip(dst_x, 0, w - 1)

    warped_bin = edge_bin.copy()
    warped_bin[mask_bin > 0] = 0
    valid_dst = mask_bin[dst_y, dst_x] > 0
    warped_bin[dst_y[valid_dst], dst_x[valid_dst]] = 1

    # Reconnect edges that were neighbors before the warp. A negative index
    # identifies a neighbor outside the mask that stays at its original position.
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
            j = index_map[yn, xn]
            if j >= 0:
                if not valid_dst[j]:
                    continue
                p1 = (int(dst_x[j]), int(dst_y[j]))
                cv2.line(bridge, p0, p1, 1, 1, lineType=cv2.LINE_8)
            else:
                p1 = (int(xn), int(yn))
                cv2.line(bridge, p0, p1, 1, 1, lineType=cv2.LINE_8)

    warped_bin = np.maximum(warped_bin, bridge)

    # Thin only the editable part of the reconnected edge map.
    warped_in_mask = (warped_bin & (mask_bin > 0).astype(np.uint8)).astype(np.uint8)
    warped_in_mask = _thin_binary_mask(warped_in_mask)
    warped_bin[mask_bin > 0] = 0
    warped_bin[warped_in_mask > 0] = 1

    warped_edges = (warped_bin * 255).astype(np.uint8)
    return warped_edges
