"""Trajectory sampling shared by the web and standalone visualisers."""

from __future__ import annotations

import numba
import numpy as np
from numpy.typing import NDArray

from geometric_safety._motion import Motion, displacement_basis, prepare_turn
from geometric_safety.relevant_aircraft import _sample_relative_hull_at_time
from geometric_safety.util import shortest_turn_parameters


def turn_duration_s(heading0_deg: float, target_heading_deg: float, turn_rate_deg_sec: float) -> float:
    """Return the deterministic duration of a commanded constant-rate turn."""
    return float(shortest_turn_parameters(heading0_deg, target_heading_deg, turn_rate_deg_sec)[2])


def heading_summary(
    heading0_deg: float,
    target_heading_deg: float,
    turn_rate_deg_sec: float,
    speed_kt: float,
) -> str:
    """Format one aircraft's lateral plan for debug text overlays and tooltips."""
    angle, _, _ = shortest_turn_parameters(heading0_deg, target_heading_deg, turn_rate_deg_sec)
    if angle == 0.0:
        return f"{heading0_deg:.0f} deg straight @ {speed_kt:.0f} kt"
    return f"{heading0_deg:.0f}->{target_heading_deg:.0f} deg @ {abs(turn_rate_deg_sec):.1f} deg/s, {speed_kt:.0f} kt"


@numba.njit(cache=True, fastmath=False)
def sample_trajectory_xy(
    start_xy: NDArray[np.float64],
    heading0_deg: float,
    target_heading_deg: float,
    speed_mps: float,
    turn_rate_deg_sec: float,
    times_s: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Sample one exact turn-then-straight trajectory in local XY."""
    turn = prepare_turn(heading0_deg, target_heading_deg, turn_rate_deg_sec)
    xy = np.empty((times_s.shape[0], 2), dtype=np.float64)
    for idx in range(times_s.shape[0]):
        basis = displacement_basis(turn, times_s[idx])
        xy[idx, 0] = start_xy[0] + speed_mps * basis[0]
        xy[idx, 1] = start_xy[1] + speed_mps * basis[1]
    return xy


def speed_segment_at_time(
    start_xy: NDArray[np.float64],
    heading0_deg: float,
    target_heading_deg: float,
    turn_rate_deg_sec: float,
    nominal_speed_mps: float,
    min_speed_mps: float,
    max_speed_mps: float,
    t_s: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Return the min/nominal/max positions for one aircraft at time `t_s`."""
    basis = displacement_basis(prepare_turn(heading0_deg, target_heading_deg, turn_rate_deg_sec), t_s)
    pos_min = start_xy + min_speed_mps * basis
    pos_nom = start_xy + nominal_speed_mps * basis
    pos_max = start_xy + max_speed_mps * basis
    return pos_min, pos_nom, pos_max


@numba.njit(cache=True, fastmath=False)
def envelope_distance_curve(
    rel_pos0: NDArray[np.float64],
    a: Motion,
    b: Motion,
    times_s: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Sample the exact fixed-time envelope distance `d(t)` over a time grid."""
    distances_m = np.empty(times_s.shape[0], dtype=np.float64)
    for idx in range(times_s.shape[0]):
        distances_m[idx] = _sample_relative_hull_at_time(rel_pos0, a, b, times_s[idx])[0]
    return distances_m


def corridor_polygon(traj_min: NDArray[np.float64], traj_max: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return a closed polygon spanning the min/max speed trajectory corridor."""
    return np.vstack((traj_min, traj_max[::-1]))
