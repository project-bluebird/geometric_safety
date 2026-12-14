"""Fixed-rate turns and speed bounds shared by the separation calculations.

Angles follow the aviation convention, clockwise from north. Preparing a turn
once fixes the signed sweep, including the choice at an exact half-turn, for
every sample and interval in the calculation.
"""

import math
from typing import NamedTuple

import numba
import numpy as np
from numpy.typing import NDArray

from geometric_safety.util import (
    DEG_TO_RAD,
    HeadingDegrees,
    _reduced_heading_deg,
    clip_value,
    heading_to_unit_vector,
    shortest_turn_parameters,
    speed_bounds_mps,
)


class Turn(NamedTuple):
    """A shortest turn followed by flight on the target heading."""

    start_deg: float
    target_deg: float
    angle_deg: float
    rate_deg_s: float
    duration_s: float
    start_rad: float
    rate_rad_s: float


class Motion(NamedTuple):
    """The heading law and the admissible speed interval in metres per second."""

    turn: Turn
    min_mps: float
    max_mps: float


@numba.njit(cache=True, fastmath=False)
def prepare_turn(heading_deg: HeadingDegrees, target_deg: HeadingDegrees, rate_deg_s: float) -> Turn:
    # The compensated heading difference preserves small sweeps and the
    # direction of turns close to 180 degrees.
    angle, rate, duration = shortest_turn_parameters(heading_deg, target_deg, rate_deg_s)
    start = _reduced_heading_deg(heading_deg)
    target = _reduced_heading_deg(target_deg)
    # Round the radian values here, before adding the partial sweep. Fusing
    # the conversion into that sum can change which sample is closest on a
    # constant-distance arc.
    return Turn(start, target, angle, rate, duration, start * DEG_TO_RAD, rate * DEG_TO_RAD)


@numba.njit(cache=True, fastmath=False)
def motion_from_mps(heading_deg: float, target_deg: float, rate_deg_s: float, min_mps: float, max_mps: float) -> Motion:
    """Prepare the turn and retain the two supplied speed limits."""
    return Motion(prepare_turn(heading_deg, target_deg, rate_deg_s), min_mps, max_mps)


@numba.njit(cache=True, fastmath=False)
def motion_from_knots(turn: Turn, speed_kt: float, half_width_kt: float) -> Motion:
    """Apply a symmetric knot allowance to a prepared turn."""
    lower, upper = speed_bounds_mps(speed_kt, half_width_kt)
    return Motion(turn, lower, upper)


@numba.njit(cache=True, fastmath=True)
def heading_at_time_deg(turn: Turn, time_s: float) -> float:
    """Keep the heading continuous through north for interval calculations."""
    if turn.angle_deg == 0.0:
        return turn.target_deg
    return turn.start_deg + turn.rate_deg_s * clip_value(time_s, 0.0, turn.duration_s)


@numba.njit(cache=True, fastmath=False)
def heading_range_rad(turn: Turn, left_s: float, right_s: float) -> tuple[float, float]:
    """The unwrapped heading is monotone, including the straight continuation."""
    left = heading_at_time_deg(turn, left_s) * DEG_TO_RAD
    right = heading_at_time_deg(turn, right_s) * DEG_TO_RAD
    return min(left, right), max(left, right)


@numba.njit(cache=True, fastmath=True)
def displacement_basis(turn: Turn, time_s: float) -> NDArray[np.float64]:
    """Integrate the unit heading vector. Multiplying by a constant speed gives displacement."""
    out = np.empty(2, dtype=np.float64)
    if turn.angle_deg == 0.0:
        direction = heading_to_unit_vector(turn.target_deg)
        out[0] = direction[0] * time_s
        out[1] = direction[1] * time_s
        return out

    active_s = clip_value(time_s, 0.0, turn.duration_s)
    half_sweep = 0.5 * turn.rate_rad_s * active_s
    # The chord points along the midpoint heading. Its sinc form avoids
    # cancellation and division by a vanishing turn rate.
    sinc = math.sin(half_sweep) / half_sweep if half_sweep != 0.0 else 1.0
    chord = active_s * sinc
    middle = turn.start_rad + half_sweep
    out[0] = chord * math.sin(middle)
    out[1] = chord * math.cos(middle)
    if time_s > turn.duration_s:
        direction = heading_to_unit_vector(turn.target_deg)
        straight_s = time_s - turn.duration_s
        out[0] += direction[0] * straight_s
        out[1] += direction[1] * straight_s
    return out
