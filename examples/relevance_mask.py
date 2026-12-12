"""Decide which prediction intervals still need a pairwise conflict check."""

from collections.abc import Callable
from dataclasses import replace
import math
from operator import index

import numpy as np
from numpy.typing import NDArray

from geometric_safety import (
    CombinedHeadingAssuranceResult,
    HeadingAssuranceResult,
    HeadingMotion,
    certify_heading_separation,
)
from geometric_safety.util import KT_TO_MPS, NMI_TO_M

FOLLOWER = HeadingMotion(
    heading0_deg=0.0,
    target_heading_deg=0.0,
    turn_rate_deg_s=0.0,
    speed_min_mps=300.0 * KT_TO_MPS,
    speed_max_mps=370.0 * KT_TO_MPS,
)
LEADER = replace(FOLLOWER, speed_min_mps=250.0 * KT_TO_MPS, speed_max_mps=350.0 * KT_TO_MPS)


def relevance_mask(
    check: Callable[[float], HeadingAssuranceResult | CombinedHeadingAssuranceResult],
    *,
    steps: int,
    step_s: float,
) -> NDArray[np.bool_]:
    """Return True for intervals that still need assessment.

    Each call must check the same pair from the same initial state up to the
    supplied time. Entry i covers the entire interval from i to i+1 steps.
    Only skip intervals covered by an actual certificate. Conservative checks
    may retain extra intervals, including all intervals after a close pass.
    """
    steps, step_s = index(steps), float(step_s)
    if steps < 1 or not math.isfinite(step_s) or step_s <= 0:
        raise ValueError("Supply a positive step count and a finite positive step duration")

    if check(steps * step_s).status == "certified_safe":
        return np.zeros(steps, dtype=np.bool_)

    # Search whole intervals from time zero. A check at the end of an
    # interval alone could miss a loss of separation between samples.
    clear, upper = 0, steps
    while upper - clear > 1:
        middle = (clear + upper) // 2
        if check(middle * step_s).status == "certified_safe":
            clear = middle
        else:
            upper = middle
    return np.arange(steps) >= clear


def overtaking_pair(horizon_s: float) -> HeadingAssuranceResult:
    """The aircraft start 12 NM apart. The fastest permitted closure is 120 kt."""
    return certify_heading_separation(
        (0.0, -12.0 * NMI_TO_M), FOLLOWER, LEADER, separation_threshold_m=6.0 * NMI_TO_M, horizon_s=horizon_s
    )


if __name__ == "__main__":
    step_s = 12.0
    mask = relevance_mask(overtaking_pair, steps=60, step_s=step_s)
    # The pair can reach 6 NM at 180 s. The numerical guard retains the
    # interval ending exactly at that boundary, so checking starts at 168 s.
    print(f"Skip the first {np.count_nonzero(~mask) * step_s:g} seconds.")
