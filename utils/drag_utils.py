"""Track handles and sample feature patches in (row, column) coordinates."""

import torch
import torch.nn.functional as F


def calculate_l1_distance(tensor1: torch.Tensor, tensor2: torch.Tensor) -> torch.Tensor:
    """Sum absolute feature differences over channels at each spatial location."""
    return torch.sum(torch.abs(tensor1 - tensor2), dim=1)


def _clamp_point(point: torch.Tensor, h: int, w: int):
    """Convert a feature coordinate to a valid pair of integer indices."""
    y = max(0, min(int(point[0]), h - 1))
    x = max(0, min(int(point[1]), w - 1))
    return y, x


def update_handle_points(
    handle_points: torch.Tensor,
    all_dist: torch.Tensor,
    row_start: int,
    col_start: int,
    h: int,
    w: int,
) -> torch.Tensor:
    """Map the best local match back to the full feature grid."""
    if all_dist.numel() == 0:
        return handle_points

    row, col = divmod(all_dist.argmin().item(), all_dist.shape[-1])
    new_y = max(0, min(row_start + row, h - 1))
    new_x = max(0, min(col_start + col, w - 1))
    updated_point = torch.tensor(
        [new_y, new_x],
        device=handle_points.device,
        dtype=handle_points.dtype,
    )
    return updated_point


def point_tracking(
    F0: torch.Tensor,
    F1: torch.Tensor,
    handle_points: list[torch.Tensor],
    handle_points_init: list[torch.Tensor],
    r2,
) -> list[torch.Tensor]:
    """Update handle_points in place using local nearest-neighbor matches.

    F0 and F1 are reference and edited features of shape (1, C, H, W).
    Each reference descriptor stays anchored at its initial handle. The search
    window in F1 follows the current handle and extends r2 cells in each direction.
    """
    with torch.no_grad():
        ref_height, ref_width = F0.shape[-2], F0.shape[-1]
        height, width = F1.shape[-2], F1.shape[-1]

        for i in range(len(handle_points)):
            initial, handle = handle_points_init[i], handle_points[i]
            initial_y, initial_x = _clamp_point(initial, ref_height, ref_width)
            handle_y, handle_x = _clamp_point(handle, height, width)

            reference = F0[:, :, initial_y, initial_x]
            descriptor = reference.unsqueeze(dim=-1).unsqueeze(dim=-1)

            row_start = max(0, handle_y - r2)
            row_end = min(height, handle_y + r2 + 1)
            col_start = max(0, handle_x - r2)
            col_end = min(width, handle_x + r2 + 1)
            if row_start >= row_end or col_start >= col_end:
                continue

            neighborhood = F1[:, :, row_start:row_end, col_start:col_end]
            if neighborhood.numel() == 0:
                continue

            distances = calculate_l1_distance(descriptor, neighborhood)
            distances = distances.squeeze(dim=0)
            handle_points[i] = update_handle_points(
                handle,
                distances,
                row_start=row_start,
                col_start=col_start,
                h=height,
                w=width,
            )

    return handle_points


def interpolate_feature_patch(feat: torch.Tensor, y: float, x: float, r: int) -> torch.Tensor:
    """Sample a square patch of side 2r + 1 around a fractional center (y, x)."""
    h, w = feat.shape[-2], feat.shape[-1]
    center_y = torch.as_tensor(y, device=feat.device, dtype=torch.float32).clamp(0, h - 1)
    center_x = torch.as_tensor(x, device=feat.device, dtype=torch.float32).clamp(0, w - 1)
    x0, y0 = torch.floor(center_x).long(), torch.floor(center_y).long()
    x1, y1 = x0 + 1, y0 + 1

    weights = torch.stack(
        [
            (x1.float() - center_x) * (y1.float() - center_y),
            (x1.float() - center_x) * (center_y - y0.float()),
            (center_x - x0.float()) * (y1.float() - center_y),
            (center_x - x0.float()) * (center_y - y0.float()),
        ]
    ).to(dtype=feat.dtype, device=feat.device)

    # The extra pixel keeps the x1 and y1 patches full-sized at the image border.
    pad = r + 1
    padded = F.pad(feat, (pad, pad, pad, pad), mode="replicate")
    left, top = int(x0.item()) + pad, int(y0.item()) + pad
    right, bottom = int(x1.item()) + pad, int(y1.item()) + pad

    # Keep the four corner patches in the same order as their bilinear weights.
    patches = torch.stack(
        [
            padded[:, :, top - r : top + r + 1, left - r : left + r + 1],
            padded[:, :, bottom - r : bottom + r + 1, left - r : left + r + 1],
            padded[:, :, top - r : top + r + 1, right - r : right + r + 1],
            padded[:, :, bottom - r : bottom + r + 1, right - r : right + r + 1],
        ]
    )

    return torch.sum(weights.view(-1, 1, 1, 1, 1) * patches, dim=0)


def check_handle_reach_target(handle_points: list, target_points: list) -> bool:
    """Return whether every handle is within two feature cells of its target."""
    all_dists = torch.tensor([(p - q).norm().item() for p, q in zip(handle_points, target_points)])
    return (all_dists < 2.0).all().item()
