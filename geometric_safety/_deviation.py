"""Displacement allowances for deviations from constant-speed turns.

The solver evaluates these nondecreasing envelopes at the right endpoint
of each interval. See docs/motion-models.md for the combined bound.
"""

import math
from typing import NamedTuple

import numba
import numpy as np

from geometric_safety._motion import Motion
from geometric_safety.util import DEG_TO_RAD, KT_TO_MPS


@numba.njit(cache=True, fastmath=True)
def _turn_speed_schedule_envelope_m(
    motion: Motion,
    t_s: float,
    delta_mps: float,
) -> float:
    """
    Return the one-aircraft deviation envelope for bounded in-turn speed variation.

    The perturbed class holds the realised constant speed everywhere except during the
    active turn, where the instantaneous speed may follow any measurable speed profile inside
    `[s - delta, s + delta]` intersected with the admissible interval. The intersection
    is essential: excursions beyond the admissible interval cannot be absorbed along
    track and admit no envelope of this shape.

    For an instructed sweep `|dH| <= pi/2` the proven envelope is

        delta * t_active * (1 - cos(theta_a)) / theta_a,

    which never exceeds the coarser `delta * t_active * sin(theta_a / 2)`
    bound and is approached by extreme speed profiles in the long-horizon limit. For
    larger instructed sweeps the unconditional fallback

        min(2 * delta, width) * 4 * t_active * (1 - cos(theta_a / 2)) / theta_a

    applies, where `width` is the admissible interval width. The form is selected
    once per aircraft from the TOTAL instructed sweep, not from the sweep completed
    by the query time: a per-time switch could step downward at the pi/2 crossing
    when `width < ~0.854 * delta`, breaking the nondecreasing-envelope hypothesis
    of the inflated interval certificate. Each form on its own is nondecreasing in
    `t_s` (it grows with the completed sweep and freezes at turn completion), so
    the per-aircraft selection keeps the total envelope monotone.
    """
    if t_s <= 0.0 or delta_mps <= 0.0:
        return 0.0

    turn_angle_deg = abs(motion.turn.angle_deg)
    if turn_angle_deg == 0.0:
        return 0.0

    active_turn_time_s = min(t_s, motion.turn.duration_s)
    sweep_rad = abs(motion.turn.rate_rad_s) * active_turn_time_s
    if active_turn_time_s <= 0.0 or sweep_rad == 0.0:
        return 0.0

    if turn_angle_deg <= 90.0:
        return delta_mps * active_turn_time_s * 2.0 * math.sin(0.5 * sweep_rad) ** 2 / sweep_rad

    width_mps = max(motion.max_mps - motion.min_mps, 0.0)
    amplitude_mps = min(2.0 * delta_mps, width_mps)
    return amplitude_mps * 8.0 * active_turn_time_s * math.sin(0.25 * sweep_rad) ** 2 / sweep_rad


@numba.njit(cache=True, fastmath=True)
def _turn_execution_envelope_m(
    motion: Motion,
    t_s: float,
    turn_delay_max_s: float,
    turn_rate_error_max: float,
) -> float:
    """
    Return the one-aircraft deviation envelope for bounded turn execution error.

    The perturbed class delays turn initiation by up to `turn_delay_max_s` seconds and
    scales the turn rate by `(1 + e)` with `|e| <= turn_rate_error_max < 1`, ending at
    the instructed absolute target heading. The envelope bounds the integrated
    direction error using the maximum speed. With E = turn_rate_error_max,

        s_max * [ min(|omega| t_d, |dH|) * min(t, tau + t_d)
                  + E * |dH| * min(t, tau / (1 - E)) ].

    See docs/motion-models.md for how this combines with in-turn speed variation.
    """
    if t_s <= 0.0 or (turn_delay_max_s <= 0.0 and turn_rate_error_max <= 0.0):
        return 0.0

    turn_angle_deg = abs(motion.turn.angle_deg)
    if turn_angle_deg == 0.0:
        return 0.0

    omega_rad_s = abs(motion.turn.rate_rad_s)
    turn_angle_rad = turn_angle_deg * DEG_TO_RAD

    phi_delay = 0.0
    if turn_delay_max_s > 0.0:
        heading_gap_rad = min(omega_rad_s * turn_delay_max_s, turn_angle_rad)
        phi_delay = heading_gap_rad * min(t_s, motion.turn.duration_s + turn_delay_max_s)

    phi_rate = 0.0
    if 0.0 < turn_rate_error_max < 1.0:
        phi_rate = turn_rate_error_max * turn_angle_rad * min(t_s, motion.turn.duration_s / (1.0 - turn_rate_error_max))

    return motion.max_mps * (phi_delay + phi_rate)


class DeviationBounds(NamedTuple):
    """Additional errors applied to the pair's constant-speed hull."""

    eta_const_m: float
    eta_rate_mps: float
    schedule_mps: float
    delay_s: float
    rate_error: float


NO_DEVIATION = DeviationBounds(0.0, 0.0, 0.0, 0.0, 0.0)


@numba.njit(cache=True, fastmath=True)
def _deviation_envelope_m(t_s: float, a: Motion, b: Motion, bounds: DeviationBounds) -> float:
    """
    Return the total deviation envelope eta(t) for the configured perturbation classes.

    `eta_const_m` covers constant offsets such as relative-position estimation error.
    A differential wind bound contributes its magnitude to `eta_rate_mps`.
    A direction error bounded by `eps_i` radians throughout the motion contributes
    `s_i_max * eps_i` per aircraft. The remaining terms are the closed-form in-turn
    schedule and turn-execution envelopes. The total is nondecreasing in `t_s`, which
    the inflated interval certificate relies on.
    """
    eta_m = bounds.eta_const_m + bounds.eta_rate_mps * max(t_s, 0.0)
    eta_m += _turn_speed_schedule_envelope_m(a, t_s, bounds.schedule_mps)
    eta_m += _turn_speed_schedule_envelope_m(b, t_s, bounds.schedule_mps)
    eta_m += _turn_execution_envelope_m(a, t_s, bounds.delay_s, bounds.rate_error)
    eta_m += _turn_execution_envelope_m(b, t_s, bounds.delay_s, bounds.rate_error)
    return eta_m


@numba.njit(cache=True, fastmath=False)
def _prepare_deviation_bounds(
    eta_const_m: float,
    eta_rate_mps: float,
    turn_speed_schedule_uncertainty_kt: float,
    turn_delay_max_s: float,
    turn_rate_error_max: float,
) -> DeviationBounds:
    """Check bounds before fast arithmetic and convert the schedule allowance to m/s."""
    # Cast before mixing integer, float32 and float64 inputs. Validate the
    # schedule in the units supplied by the caller.
    offset = np.float64(eta_const_m)
    rate = np.float64(eta_rate_mps)
    schedule = np.float64(turn_speed_schedule_uncertainty_kt)
    delay = np.float64(turn_delay_max_s)
    error = np.float64(turn_rate_error_max)
    for value in (offset, rate, schedule, delay, error):
        if not math.isfinite(value) or value < 0.0:
            raise ValueError("Deviation envelope bounds must be finite and nonnegative")
    if error >= 1.0:
        raise ValueError("The turn-rate envelope fraction must be less than one")
    return DeviationBounds(offset, rate, schedule * KT_TO_MPS, delay, error)
