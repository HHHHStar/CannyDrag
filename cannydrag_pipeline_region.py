"""Progressive Canny guidance for region editing."""

from utils.canny_drag_utils import intermediate_pairs
from utils.canny_drag_utils_region import warp_region


def region_maps(edges, sample, steps):
    """Yield one transformation of the source edges per step.

    Fit each transform from the user's controls. The ten sampled pairs guide
    latent optimization separately.
    """
    for pairs in intermediate_pairs(sample.controls, steps):
        yield warp_region(edges, sample.area, pairs)
