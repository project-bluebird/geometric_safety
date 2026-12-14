"""Find the complete prediction intervals that can skip further assessment."""

import numpy as np

from geometric_safety import HeadingMotion, HeadingPair
from geometric_safety.util import NMI_TO_M


def overtaking_pair() -> HeadingPair:
    """The aircraft start 12 NM apart. The fastest permitted closure is 120 kt."""
    follower = HeadingMotion.from_knots(heading0_deg=0.0, speed_min_kt=300.0, speed_max_kt=370.0)
    leader = HeadingMotion.from_knots(heading0_deg=0.0, speed_min_kt=250.0, speed_max_kt=350.0)
    return HeadingPair(
        follower, leader, relative_position_m=(0.0, -12.0 * NMI_TO_M), separation_threshold_m=6.0 * NMI_TO_M
    )


if __name__ == "__main__":
    pair = overtaking_pair()
    step_s = 12.0
    mask = pair.relevance_mask(steps=60, step_s=step_s)
    # The pair can reach 6 NM at 180 s. The numerical guard retains the
    # interval ending exactly at that boundary, so checking starts at 168 s.
    print(f"Skip the first {np.count_nonzero(~mask) * step_s:g} seconds.")
