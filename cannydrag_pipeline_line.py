"""Progressive Canny guidance for line editing."""

from utils.canny_drag_utils import intermediate_pairs
from utils.canny_drag_utils_line import warp_line


def line_maps(edges, sample, steps):
    """Yield one deformation of the source edges per step.

    Use the user's original handle pairs to bend the line. The five sampled
    pairs guide latent optimization separately.
    """
    for pairs in intermediate_pairs(sample.controls, steps):
        yield warp_line(edges, sample.area, pairs)
