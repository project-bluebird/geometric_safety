"""Lower bounds between samples of the relative-position hull.

Bound the distance directly using the maximum closing speed, or project
each corner onto a fixed direction. See docs/motion-models.md for the
derivations.
"""

import math

import numba
import numpy as np
from numpy.typing import NDArray

from geometric_safety._motion import Motion, heading_at_time_deg, heading_range_rad
from geometric_safety.util import DEG_TO_RAD, closest_point_on_convex_polygon, convex_hull


@numba.njit(cache=True, fastmath=True)
def _relative_speed_mps(a_speed_mps: float, b_speed_mps: float, delta_heading_deg: float) -> float:
    """
    Return the instantaneous relative speed magnitude for one speed pair.

    If the current headings differ by `delta`, then

        ||s_A u_A - s_B u_B||^2 = s_A^2 + s_B^2 - 2 s_A s_B cos(delta).

    This quantity controls how quickly any one speed-corner trajectory can move inside
    the turn-aware reachable set.
    """
    half_sine = math.sin(0.5 * delta_heading_deg * DEG_TO_RAD)
    sq = (a_speed_mps - b_speed_mps) ** 2 + 4.0 * a_speed_mps * b_speed_mps * half_sine**2
    return math.sqrt(max(0.0, sq))


@numba.njit(cache=True, fastmath=True)
def _max_relative_speed_on_linear_heading_interval(
    a_speed_mps: float,
    b_speed_mps: float,
    delta_start_deg: float,
    delta_end_deg: float,
) -> float:
    """
    Maximise relative speed for one speed-corner pair over a linear heading interval.

    On any interval where both aircraft headings are linear in time, the relative
    heading is also linear in time. The relative speed depends only on `cos(delta)`, so
    the maximum over the interval occurs either:

    - at one endpoint, or
    - at an internal anti-parallel crossing `delta = (2k + 1) * 180 deg`,
      where the relative speed is exactly `a_speed_mps + b_speed_mps`.
    """
    best = max(
        _relative_speed_mps(a_speed_mps, b_speed_mps, delta_start_deg),
        _relative_speed_mps(a_speed_mps, b_speed_mps, delta_end_deg),
    )

    delta_lo = min(delta_start_deg, delta_end_deg)
    delta_hi = max(delta_start_deg, delta_end_deg)
    first_odd_multiple = 180.0 + 360.0 * math.ceil((delta_lo - 180.0) / 360.0)

    if first_odd_multiple <= delta_hi:
        best = max(best, a_speed_mps + b_speed_mps)

    return best


@numba.njit(cache=True, fastmath=True)
def _interval_local_lipschitz_mps(
    a: Motion,
    b: Motion,
    t0_s: float,
    t1_s: float,
    global_lipschitz_mps: float,
) -> float:
    """Bound the hull speed by its fastest corner between turn completions.

    On each piece the relative heading is linear. Its most adverse value
    occurs at an endpoint or where the aircraft point in opposite directions.
    """
    if t1_s <= t0_s:
        return 0.0

    # The two turn completions are the only possible interior breakpoints.
    # Clip each to the interval and skip duplicates without a time tolerance.
    first = min(a.turn.duration_s, b.turn.duration_s)
    last = max(a.turn.duration_s, b.turn.duration_s)
    best = 0.0
    left = t0_s
    delta_left_deg = heading_at_time_deg(a.turn, left) - heading_at_time_deg(b.turn, left)
    for end in (first, last, t1_s):
        right = min(end, t1_s)
        if right <= left:
            continue
        delta_right_deg = heading_at_time_deg(a.turn, right) - heading_at_time_deg(b.turn, right)
        for a_speed_mps in (a.min_mps, a.max_mps):
            for b_speed_mps in (b.min_mps, b.max_mps):
                cand = _max_relative_speed_on_linear_heading_interval(
                    a_speed_mps,
                    b_speed_mps,
                    delta_left_deg,
                    delta_right_deg,
                )
                if cand > best:
                    best = cand
                    if best >= global_lipschitz_mps:
                        return global_lipschitz_mps
        left = right
        delta_left_deg = delta_right_deg

    return min(best, global_lipschitz_mps)


@numba.njit(cache=True, fastmath=False)
def _interval_distance_lower_bound(start_dist_m: float, end_dist_m: float, lipschitz_mps: float, dt_s: float) -> float:
    """
    Lower bound the minimum of an L-Lipschitz distance function over an interval.

    If `d(t)` is `L`-Lipschitz on `[t0, t1]`, then the minimum achievable value on the
    interval is at least `(d(t0) + d(t1) - L * (t1 - t0)) / 2`.

    When this bound exceeds the required separation, the turn calculation
    needs no further samples in the interval.
    """
    # Keep the product and subtraction separate so the two compiled entry
    # points round the reported bound in the same way.
    return max(0.0, 0.5 * (start_dist_m + end_dist_m - lipschitz_mps * dt_s))


@numba.njit(cache=True, fastmath=False)
def _projected_heading_range(angles: tuple[float, float], normal: NDArray[np.float64]) -> tuple[float, float]:
    """Extrema of the projected unit velocity over an unwrapped heading range."""
    lo, hi = angles
    v0 = normal[0] * math.sin(lo) + normal[1] * math.cos(lo)
    v1 = normal[0] * math.sin(hi) + normal[1] * math.cos(hi)
    lower, upper = min(v0, v1), max(v0, v1)
    phase = math.atan2(normal[0], normal[1])
    amplitude = math.hypot(normal[0], normal[1])
    # The prescribed heading is monotone and then constant. Its complete range
    # includes both endpoints and any stationary projections between them.
    if phase + 2.0 * math.pi * math.ceil((lo - phase) / (2.0 * math.pi)) <= hi:
        upper = max(upper, amplitude)
    minimum_phase = phase + math.pi
    if minimum_phase + 2.0 * math.pi * math.ceil((lo - minimum_phase) / (2.0 * math.pi)) <= hi:
        lower = min(lower, -amplitude)
    return lower, upper


@numba.njit(cache=True, fastmath=False)
def _projected_motion_lower_bound(qa: float, qb: float, lower: float, upper: float, duration: float) -> float:
    """Minimise the two affine lower bounds obtained from the interval ends."""
    best = min(max(qa, qb - upper * duration), max(qa + lower * duration, qb))
    if upper > lower:
        crossing = (qa - qb + upper * duration) / (upper - lower)
        if 0.0 < crossing < duration:
            best = min(best, max(qa + lower * crossing, qb - upper * (duration - crossing)))
    return best


@numba.njit(cache=True, fastmath=False)
def _directional_lower_bound_from_samples(
    points: NDArray[np.float64],
    closest_points: NDArray[np.float64],
    a: Motion,
    b: Motion,
    left_s: float,
    right_s: float,
    required_m: float,
    include_hull: bool,
) -> float:
    """Evaluate projected-motion bounds using cached endpoint geometry."""
    angles_a = heading_range_rad(a.turn, left_s, right_s)
    angles_b = heading_range_rad(b.turn, left_s, right_s)
    best = 0.0
    for index in range(3 if include_hull else 2):
        if index < 2:
            closest = closest_points[index]
        else:
            closest, _ = closest_point_on_convex_polygon(np.zeros(2), convex_hull(points.reshape((8, 2))))
        length = math.hypot(closest[0], closest[1])
        if length == 0.0:
            continue
        normal = closest / length
        al, au = _projected_heading_range(angles_a, normal)
        bl, bu = _projected_heading_range(angles_b, normal)
        directional = math.inf
        for corner in range(4):
            # Match _speed_rectangle_corner_points: (min,min), (max,min),
            # (max,max), (min,max). Hull construction must not reorder these samples.
            sa = a.max_mps if corner == 1 or corner == 2 else a.min_mps
            sb = b.max_mps if corner >= 2 else b.min_mps
            qa = points[0, corner, 0] * normal[0] + points[0, corner, 1] * normal[1]
            qb = points[1, corner, 0] * normal[0] + points[1, corner, 1] * normal[1]
            directional = min(
                directional,
                _projected_motion_lower_bound(
                    qa,
                    qb,
                    sa * al - sb * bu,
                    sa * au - sb * bl,
                    right_s - left_s,
                ),
            )
        best = max(best, directional)
        if best >= required_m:
            break
    return best
