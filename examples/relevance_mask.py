"""Find the initial prediction intervals over which separation is assured."""

import numpy as np

from geometric_safety import NMI_TO_M, HeadingMotion, HeadingPair


def overtaking_pair() -> HeadingPair:
    """Two aircraft start 12 NM apart with a maximum closing speed of 120 kt."""
    follower = HeadingMotion.from_knots(heading0_deg=0.0, speed_min_kt=300.0, speed_max_kt=370.0)
    leader = HeadingMotion.from_knots(heading0_deg=0.0, speed_min_kt=250.0, speed_max_kt=350.0)
    return HeadingPair(
        follower, leader, relative_position_m=(0.0, -12.0 * NMI_TO_M), separation_threshold_m=6.0 * NMI_TO_M
    )


if __name__ == "__main__":
    pair = overtaking_pair()
    step_s = 12.0
    mask = pair.relevance_mask(steps=60, step_s=step_s)
    # At 120 kt the gap reaches 6 NM after 180 s. The numerical margin retains the
    # interval ending exactly at that boundary, so checking starts at 168 s.
    print(f"Skip the first {np.count_nonzero(~mask) * step_s:g} seconds.")
