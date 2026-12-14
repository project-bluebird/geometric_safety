"""Check lateral separation when each aircraft's speed can vary during a turn.

Each aircraft turns immediately at a fixed rate along the shorter arc, then
maintains its target heading. Positions are in metres east and north. Headings
are measured clockwise from north.

At any time, each aircraft's mean speed so far lies within its speed limits.
The constant-speed hull contains the relative displacement obtained by flying
at those mean speeds. An allowance bounds the change in displacement due to
speed variation during the turn. A second check bounds the projections of the
variable-speed trajectories directly. Both checks include the specified errors.

The relative velocity must have the form

    s_A(t) u(psi_A(t) + delta_A(t)) - s_B(t) u(psi_B(t) + delta_B(t)) + e(t).

Here u is the unit vector along a heading and psi is the prescribed heading.
Each speed s may be any measurable function within the given limits. The
angular error delta must stay within heading_deviation_max_deg for each
aircraft, and ||e(t)|| must stay within relative_velocity_error_mps. The
initial relative position error is bounded by relative_position_error_m.

The bounds in docs/motion-models.md assume exact arithmetic. The numerical
margins have been tested empirically. A general bound on floating-point
error remains unproved.
"""

from dataclasses import dataclass, replace
import math
from typing import Literal, Never, Self

import numba
import numpy as np
from numpy.typing import NDArray

from geometric_safety._deviation import NO_DEVIATION
from geometric_safety._motion import Motion, motion_from_mps
from geometric_safety._speed_profiles import certify_speed_profiles
from geometric_safety.relevant_aircraft import (
    DIAGNOSTIC_INTERVAL_BOUND,
    DIAGNOSTIC_SAMPLED_MINIMUM,
    DIAGNOSTIC_STRAIGHT_MINIMUM,
    DIAGNOSTIC_UNAVAILABLE,
    NUMERICAL_SCALAR_LIMIT,
    TURN_TIME_CERT_MIN_INTERVAL_S,
    TURN_USE_INTERVAL_LOCAL_LIPSCHITZ_DEFAULT,
    _geometry_within_numerical_domain,
    _relative_position_corners_at_time,
    _solve_turns,
    _straight_displacement_hull,
    _straight_hull_projection_interval,
)
from geometric_safety.util import KT_TO_MPS, heading_diff

# Even a short interval can require different separating directions.
# Limit the total number of extra subdivisions for close encounters.
TURN_EXTRA_SPLITS = 16

# Matches the exclusion band used to validate the profile refinement.
# It is additional required clearance, not a proved bound on rounding error.
PROFILE_REFINEMENT_MARGIN_M = 25.0
PROFILE_REFINEMENT_MAX_CELLS = 4096

type RealScalar = float | np.floating | np.integer


def _finite_float(name: str, value: RealScalar, *, nonnegative: bool = False) -> float:
    """A lossy conversion can reverse a turn or shrink a required gap."""
    if type(value) is float:
        result = value
    else:
        # A zero-dimensional array can compare equal to a rounded float even
        # when its integer value has changed.
        if isinstance(value, np.ndarray):
            raise ValueError(f"{name} must be a real scalar")
        if isinstance(value, (bool, np.bool_)):
            raise ValueError(f"{name} must be a number, not a boolean")
        # NumPy can round a wide integer when comparing it with a float.
        if isinstance(value, np.integer):
            value = int(value)
        try:
            result = float(value)
        except OverflowError as exc:
            raise ValueError(f"{name} must be finite in binary64") from exc
        if math.isfinite(result) and value != result:
            raise ValueError(f"{name} must be exactly representable in binary64")
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    if nonnegative and result < 0.0:
        raise ValueError(f"{name} must be nonnegative")
    return result


def _heading_degrees(name: str, value: RealScalar) -> float:
    if isinstance(value, (int, np.integer)) and abs(int(value)) > 2**53:
        value = int(value) % 360
    return _finite_float(name, value)


def _speed_limits(lower: RealScalar, upper: RealScalar, unit: Literal["kt", "mps"]) -> tuple[float, float]:
    lo = _finite_float(f"speed_min_{unit}", lower, nonnegative=True)
    hi = _finite_float(f"speed_max_{unit}", upper, nonnegative=True)
    if lo > hi:
        raise ValueError(f"speed_max_{unit} must be at least speed_min_{unit}")
    return lo, hi


@dataclass(frozen=True, slots=True, kw_only=True)
class HeadingMotion:
    """Describe an immediate turn followed by flight on the target heading.

    Parameters
    ----------
    heading0_deg : float
        Initial heading in degrees clockwise from north.
    target_heading_deg : float
        Heading to maintain after the turn. Use the initial heading for
        straight flight.
    turn_rate_deg_s : float
        Nonnegative turn-rate magnitude in degrees per second. A change
        of heading requires a positive rate.
    speed_min_mps, speed_max_mps : float
        Nonnegative lower and upper speed limits in m/s, valid throughout
        the turn and subsequent flight. Speed may vary within the limits.
    turn_direction : {'shortest', 'left', 'right'}, optional
        Only 'shortest' is supported. A 180-degree tie turns left.
    heading_law : {'fixed_rate', 'speed_dependent', 'route_turn'}, optional
        Only 'fixed_rate' is supported.
    turn_delay_s : float, optional
        Time until the turn starts. Only zero is supported.
    heading_deviation_max_deg : float, optional
        Bound in [0, 180] on the angular difference between the actual and
        prescribed directions at every instant.

    Raises
    ------
    ValueError
        If the speed limits are reversed, a numeric field is non-finite or
        a magnitude is outside its range.

    Notes
    -----
    A motion outside the supported class gives an 'unsupported' result
    when a lateral check is required. A heading deviation bounds the
    instantaneous direction, including during the turn. It cannot be
    inferred from the target-heading error alone.
    """

    heading0_deg: float
    target_heading_deg: float
    turn_rate_deg_s: float
    speed_min_mps: float
    speed_max_mps: float
    turn_direction: Literal["shortest", "left", "right"] = "shortest"
    heading_law: Literal["fixed_rate", "speed_dependent", "route_turn"] = "fixed_rate"
    turn_delay_s: float = 0.0
    heading_deviation_max_deg: float = 0.0

    def __init__(
        self,
        *,
        heading0_deg: RealScalar,
        target_heading_deg: RealScalar,
        turn_rate_deg_s: RealScalar,
        speed_min_mps: RealScalar,
        speed_max_mps: RealScalar,
        turn_direction: Literal["shortest", "left", "right"] = "shortest",
        heading_law: Literal["fixed_rate", "speed_dependent", "route_turn"] = "fixed_rate",
        turn_delay_s: RealScalar = 0.0,
        heading_deviation_max_deg: RealScalar = 0.0,
    ) -> None:
        # Store binary64 values so NumPy inputs cannot change the precision
        # of subsequent speed and displacement calculations.
        lower, upper = _speed_limits(speed_min_mps, speed_max_mps, "mps")
        rate = _finite_float("turn_rate_deg_s", turn_rate_deg_s, nonnegative=True)
        delay = _finite_float("turn_delay_s", turn_delay_s, nonnegative=True)
        deviation = _finite_float("heading_deviation_max_deg", heading_deviation_max_deg, nonnegative=True)
        if deviation > 180.0:
            raise ValueError("heading_deviation_max_deg must be at most 180")
        object.__setattr__(self, "heading0_deg", _heading_degrees("heading0_deg", heading0_deg))
        object.__setattr__(self, "target_heading_deg", _heading_degrees("target_heading_deg", target_heading_deg))
        object.__setattr__(self, "turn_rate_deg_s", rate)
        object.__setattr__(self, "speed_min_mps", lower)
        object.__setattr__(self, "speed_max_mps", upper)
        object.__setattr__(self, "turn_direction", turn_direction)
        object.__setattr__(self, "heading_law", heading_law)
        object.__setattr__(self, "turn_delay_s", delay)
        object.__setattr__(self, "heading_deviation_max_deg", deviation)

    @classmethod
    def from_knots(
        cls,
        *,
        heading0_deg: RealScalar,
        speed_min_kt: RealScalar,
        speed_max_kt: RealScalar,
        target_heading_deg: RealScalar | None = None,
        turn_rate_deg_s: RealScalar = 0.0,
        turn_direction: Literal["shortest", "left", "right"] = "shortest",
        heading_law: Literal["fixed_rate", "speed_dependent", "route_turn"] = "fixed_rate",
        turn_delay_s: RealScalar = 0.0,
        heading_deviation_max_deg: RealScalar = 0.0,
    ) -> Self:
        """Construct a motion from lower and upper speed limits in knots.

        Parameters
        ----------
        heading0_deg : float
            Initial heading in degrees clockwise from north.
        speed_min_kt, speed_max_kt : float
            Nonnegative lower and upper speeds throughout the horizon.
        target_heading_deg : float, optional
            Target heading in degrees. Omit to maintain the initial heading.
        turn_rate_deg_s : float, optional
            Nonnegative turn-rate magnitude in degrees per second. A change
            of heading requires a positive rate.
        turn_direction : {'shortest', 'left', 'right'}, optional
            Only 'shortest' is supported. A 180-degree tie turns left.
        heading_law : {'fixed_rate', 'speed_dependent', 'route_turn'}, optional
            Only 'fixed_rate' is supported.
        turn_delay_s : float, optional
            Time until the turn starts. Only zero is supported.
        heading_deviation_max_deg : float, optional
            Bound in [0, 180] on the angular difference between the actual and
            prescribed directions at every instant.

        Returns
        -------
        HeadingMotion
            Motion with both speed limits converted to m/s using 1852/3600.

        Raises
        ------
        ValueError
            If the speed interval or any other numeric field is invalid.

        Examples
        --------
        >>> from geometric_safety import HeadingMotion
        >>> turn = HeadingMotion.from_knots(heading0_deg=90, target_heading_deg=110,
        ...                                 turn_rate_deg_s=1, speed_min_kt=340, speed_max_kt=360)
        >>> round(turn.speed_max_mps, 1)
        185.2
        """
        lower, upper = _speed_limits(speed_min_kt, speed_max_kt, "kt")
        return cls(
            heading0_deg=heading0_deg,
            target_heading_deg=heading0_deg if target_heading_deg is None else target_heading_deg,
            turn_rate_deg_s=turn_rate_deg_s,
            speed_min_mps=lower * KT_TO_MPS,
            speed_max_mps=upper * KT_TO_MPS,
            turn_direction=turn_direction,
            heading_law=heading_law,
            turn_delay_s=turn_delay_s,
            heading_deviation_max_deg=heading_deviation_max_deg,
        )


@dataclass(frozen=True, slots=True)
class _HeadingDecision:
    status: Literal["certified_safe", "unresolved", "unsupported"]
    reason: str

    def __bool__(self) -> Never:
        raise TypeError('Check result.status == "certified_safe" explicitly')


@dataclass(frozen=True, slots=True)
class HeadingAssuranceResult(_HeadingDecision):
    """Decision and distance diagnostics for a lateral check.

    Attributes
    ----------
    status : {'certified_safe', 'unresolved', 'unsupported'}
        'certified_safe' confirms separation throughout the requested horizon.
        'unresolved' means that the aircraft may lose separation or that the
        bound was inconclusive. 'unsupported' means the required lateral check
        falls outside the motion model.
    reason : str
        Description of the result. Use ``status`` for decisions in code.
    inflation_m : float
        Displacement allowance added to the threshold for the constant-speed
        hull check, in metres. Zero for unsupported motion.
    diagnostic_kind : {'straight_minimum', 'sampled_minimum', 'interval_bound'} or None
        Source of the base distance. None when no diagnostic is available.
    base_min_distance_m : float or None
        Distance in metres before the allowance. Depending on the kind, this
        is the straight-hull minimum, the smallest sampled distance during a
        turning check, or a lower bound on one interval.
    base_closest_time_s : float or None
        Reconstructed straight-hull time or sample time in seconds, if
        available. An interval bound has no closest time.
    base_bound_interval_s : tuple of float or None
        Endpoints in seconds for an interval bound.
    profile_min_distance_lower_bound_m : float or None
        If direct speed-profile refinement certified separation, its lower
        bound over the entire horizon, including declared errors, in metres.
    profile_bound_interval_s : tuple of float or None
        Interval in seconds that supplied the weakest direct bound.

    Notes
    -----
    A sampled minimum can miss a closer approach between samples. A
    numerical fallback can also enclose the hull in a rectangle whose
    nearest point is unreachable. Use the status for the decision.
    """

    inflation_m: float
    base_min_distance_m: float | None = None
    base_closest_time_s: float | None = None
    diagnostic_kind: Literal["straight_minimum", "sampled_minimum", "interval_bound"] | None = None
    base_bound_interval_s: tuple[float, float] | None = None
    profile_min_distance_lower_bound_m: float | None = None
    profile_bound_interval_s: tuple[float, float] | None = None


def _validated_heading_inputs(
    relative_position_m: tuple[RealScalar, RealScalar],
    separation_threshold_m: RealScalar,
    relative_position_error_m: RealScalar,
    relative_velocity_error_mps: RealScalar,
) -> tuple[tuple[float, float], float, float, float]:
    """Validate the time-independent inputs before either separation shortcut."""
    if len(relative_position_m) != 2:
        raise ValueError("relative_position_m must contain two finite coordinates")
    east, north = relative_position_m
    return (
        (_finite_float("relative_position_m[0]", east), _finite_float("relative_position_m[1]", north)),
        _finite_float("separation_threshold_m", separation_threshold_m, nonnegative=True),
        _finite_float("relative_position_error_m", relative_position_error_m, nonnegative=True),
        _finite_float("relative_velocity_error_mps", relative_velocity_error_mps, nonnegative=True),
    )


def _turn_angle_deg(motion: HeadingMotion) -> float:
    if motion.heading0_deg == motion.target_heading_deg:
        return 0.0
    # Passing abs_diff explicitly avoids repeated Numba dispatch after JIT warm-up.
    # heading_diff preserves the exact input-difference side at wrap boundaries.
    return float(heading_diff(motion.heading0_deg, motion.target_heading_deg, False))


def _unsupported_reason(motion: HeadingMotion) -> str | None:
    if motion.turn_direction != "shortest":
        return "directed turns are unsupported; declare a shortest turn"
    if motion.heading_law != "fixed_rate":
        return "only a prescribed fixed-rate heading law is supported"
    if motion.turn_delay_s != 0.0:
        return "heading-response delay is unsupported"
    if motion.turn_rate_deg_s == 0.0 and _turn_angle_deg(motion) != 0.0:
        return "a changed heading with zero turn rate is unsupported"
    return None


def _rate_underflows(motion: HeadingMotion) -> bool:
    """A positive turn rate may round to zero when converted to radians."""
    return (
        motion.turn_rate_deg_s > 0.0 and math.radians(motion.turn_rate_deg_s) == 0.0 and _turn_angle_deg(motion) != 0.0
    )


def _prepare_motion(motion: HeadingMotion) -> Motion:
    return motion_from_mps(
        motion.heading0_deg,
        motion.target_heading_deg,
        motion.turn_rate_deg_s,
        motion.speed_min_mps,
        motion.speed_max_mps,
    )


def _mean_speed_envelope_m(motion: Motion, horizon_s: float) -> float:
    """Horizon maximum of the mean-speed position envelope, stable near zero."""
    rho = motion.max_mps - motion.min_mps
    if rho == 0.0 or horizon_s == 0.0 or motion.turn.angle_deg == 0.0:
        return 0.0
    active_time = min(horizon_s, motion.turn.duration_s)
    theta = abs(motion.turn.rate_deg_s) * active_time * (math.pi / 180.0)
    quarter_theta = 0.25 * theta
    sinc = math.sin(quarter_theta) / quarter_theta if quarter_theta != 0.0 else 1.0
    # Split pairs of times according to whether both fall in the turn
    # or the later time falls on the straight continuation. The first
    # term uses the arc length, the second the chord to the final heading.
    fraction = active_time / horizon_s
    return (rho * active_time) * (0.5 * theta) * (fraction / 3.0 + (1.0 - fraction) * sinc * sinc)


def _heading_error_m(motion: HeadingMotion, horizon_s: float) -> float:
    if motion.heading_deviation_max_deg == 0.0:
        return 0.0
    chord = 2.0 * math.sin(math.radians(motion.heading_deviation_max_deg) * 0.5)
    return (motion.speed_max_mps * horizon_s) * chord


@numba.njit(cache=True, fastmath=False)
def _base_turn_query(
    relative_position: NDArray[np.float64],
    a: Motion,
    b: Motion,
    threshold: float,
    horizon_s: float,
    diagnostic_out: NDArray[np.float64],
) -> tuple[bool, float, float]:
    """Check the constant-speed hull with the full displacement allowance."""
    return _solve_turns(
        rel_pos0=relative_position,
        a=a,
        b=b,
        separation_threshold_m=threshold,
        projection_time_s=horizon_s,
        use_interval_local_lipschitz=TURN_USE_INTERVAL_LOCAL_LIPSCHITZ_DEFAULT,
        bounds=NO_DEVIATION,
        min_cert_interval_s=TURN_TIME_CERT_MIN_INTERVAL_S,
        directional_mode=2,
        diagnostic_out=diagnostic_out,
        extra_splits=TURN_EXTRA_SPLITS,
    )


def _straight_query(
    relative_position: NDArray[np.float64],
    a: HeadingMotion,
    b: HeadingMotion,
    threshold_m: float,
    horizon_s: float,
) -> tuple[bool, float, float]:
    hull = _straight_displacement_hull(
        a.target_heading_deg,
        a.speed_min_mps,
        a.speed_max_mps,
        b.target_heading_deg,
        b.speed_min_mps,
        b.speed_max_mps,
        horizon_s,
    )
    return _straight_hull_projection_interval(relative_position, hull, threshold_m, horizon_s)


def certify_heading_separation(
    relative_position_m: tuple[RealScalar, RealScalar],
    a: HeadingMotion,
    b: HeadingMotion,
    *,
    separation_threshold_m: RealScalar,
    horizon_s: RealScalar,
    relative_position_error_m: RealScalar = 0.0,
    relative_velocity_error_mps: RealScalar = 0.0,
) -> HeadingAssuranceResult:
    """Check lateral separation over a closed time interval.

    Parameters
    ----------
    relative_position_m : tuple of float
        Initial position of A minus B in metres, east first and north second.
    a, b : HeadingMotion
        Motions of aircraft A and B from the same initial time.
    separation_threshold_m : float
        Required horizontal separation in metres.
    horizon_s : float
        Time in seconds from the common start, including both endpoints.
    relative_position_error_m : float, optional
        Upper bound on the magnitude of the initial relative-position error, in metres.
    relative_velocity_error_mps : float, optional
        Upper bound on the magnitude of any additional relative-velocity error
        throughout the check, in m/s. Common additive drift cancels.

    Returns
    -------
    HeadingAssuranceResult
        Decision and distance diagnostics. Exclude the pair only when
        ``result.status == "certified_safe"``.

    Raises
    ------
    ValueError
        If a numeric input is invalid, for example a negative separation
        threshold or a non-finite position.

    Notes
    -----
    Straight flight needs one projection. For turns, the first check
    compares the constant-speed hull with the threshold plus a displacement
    allowance. A second check can bound varying speeds directly and requires
    25 m of additional clearance. The numerical margins are empirical.
    Queries outside the numerical range return 'unresolved'.

    See Also
    --------
    HeadingPair : Reuse the same inputs across multiple horizons.
    certify_heading_separation_with_vertical : Include guaranteed vertical progress.
    """
    horizon = _finite_float("horizon_s", horizon_s, nonnegative=True)
    position, threshold, position_error, velocity_error = _validated_heading_inputs(
        relative_position_m,
        separation_threshold_m,
        relative_position_error_m,
        relative_velocity_error_mps,
    )
    return _certify_heading_separation(
        position,
        a,
        b,
        separation_threshold_m=threshold,
        horizon_s=horizon,
        relative_position_error_m=position_error,
        relative_velocity_error_mps=velocity_error,
    )


@numba.njit(cache=True, fastmath=False)
def _has_conflicting_speed_corner(
    position: NDArray[np.float64], a: Motion, b: Motion, time_s: float, threshold_m: float
) -> bool:
    """Check the four pairs of declared speed limits at the sampled time."""
    for corner in _relative_position_corners_at_time(position, a, b, time_s):
        if math.hypot(corner[0], corner[1]) < threshold_m:
            return True
    return False


def _certify_heading_separation(
    relative_position_m: tuple[float, float],
    a: HeadingMotion,
    b: HeadingMotion,
    separation_threshold_m: float,
    horizon_s: float,
    relative_position_error_m: float,
    relative_velocity_error_mps: float,
) -> HeadingAssuranceResult:
    """Evaluate a validated lateral query over the required horizon."""
    for label, motion in (("a", a), ("b", b)):
        reason = _unsupported_reason(motion)
        if reason is not None:
            return HeadingAssuranceResult("unsupported", f"{label}: {reason}", 0.0)

    if _rate_underflows(a):
        return HeadingAssuranceResult("unresolved", "a: angular rate is below numerical range", 0.0)
    if _rate_underflows(b):
        return HeadingAssuranceResult("unresolved", "b: angular rate is below numerical range", 0.0)

    # Equivalent headings can be represented by different full revolutions.
    stationary = horizon_s == 0.0 or a.speed_max_mps == b.speed_max_mps == 0.0
    motions = None
    if not stationary and (a.heading0_deg != a.target_heading_deg or b.heading0_deg != b.target_heading_deg):
        prepared_a, prepared_b = _prepare_motion(a), _prepare_motion(b)
        if prepared_a.turn.angle_deg != 0.0 or prepared_b.turn.angle_deg != 0.0:
            motions = (prepared_a, prepared_b)

    position_errors = (relative_position_error_m, relative_velocity_error_mps * horizon_s)
    heading_errors = (_heading_error_m(a, horizon_s), _heading_error_m(b, horizon_s))
    speed_errors = (
        ()
        if motions is None
        else (
            _mean_speed_envelope_m(motions[0], horizon_s),
            _mean_speed_envelope_m(motions[1], horizon_s),
        )
    )
    inflation = sum((*position_errors, *speed_errors, *heading_errors))
    threshold = separation_threshold_m + inflation
    max_scale = max(a.speed_max_mps, b.speed_max_mps, horizon_s)
    relative_position = np.asarray(relative_position_m, dtype=np.float64)
    travel_m = (a.speed_max_mps + b.speed_max_mps) * horizon_s
    if max_scale > NUMERICAL_SCALAR_LIMIT or not _geometry_within_numerical_domain(
        relative_position, travel_m, threshold
    ):
        return HeadingAssuranceResult("unresolved", "geometry or envelope exceeds numerical range", inflation)

    diagnostic_kind: Literal["straight_minimum", "sampled_minimum", "interval_bound"] = "straight_minimum"
    bound_interval: tuple[float, float] | None = None
    base_closest_time: float | None = None
    if motions is None:
        safe, distance, closest_time = _straight_query(relative_position, a, b, threshold, horizon_s)
        base_closest_time = float(closest_time)
    else:
        diagnostic_out = np.array((DIAGNOSTIC_UNAVAILABLE, math.nan, math.nan), dtype=np.float64)
        safe, distance, closest_time = _base_turn_query(
            relative_position, motions[0], motions[1], threshold, horizon_s, diagnostic_out
        )
        if diagnostic_out[0] == DIAGNOSTIC_INTERVAL_BOUND:
            diagnostic_kind = "interval_bound"
            bound_interval = (float(diagnostic_out[1]), float(diagnostic_out[2]))
        elif diagnostic_out[0] == DIAGNOSTIC_SAMPLED_MINIMUM:
            diagnostic_kind = "sampled_minimum"
            base_closest_time = float(closest_time)
        elif diagnostic_out[0] == DIAGNOSTIC_STRAIGHT_MINIMUM:
            base_closest_time = float(closest_time)
        else:
            return HeadingAssuranceResult("unresolved", "base kernel returned unavailable diagnostics", inflation)
    if not math.isfinite(distance) or (bound_interval is None and not math.isfinite(closest_time)):
        return HeadingAssuranceResult("unresolved", "base kernel returned nonfinite diagnostics", inflation)
    if bound_interval is not None and (
        not all(math.isfinite(value) for value in bound_interval)
        or not 0.0 <= bound_interval[0] <= bound_interval[1] <= horizon_s
    ):
        return HeadingAssuranceResult("unresolved", "base kernel returned invalid diagnostic interval", inflation)
    status: Literal["certified_safe", "unresolved"] = "certified_safe" if safe else "unresolved"
    reason = "declared motion enclosure certified" if safe else "base hull and envelope did not certify separation"
    result = HeadingAssuranceResult(
        status,
        reason,
        inflation,
        float(distance),
        base_closest_time,
        diagnostic_kind=diagnostic_kind,
        base_bound_interval_s=bound_interval,
    )
    # The straight hull is already exact for bounded speed profiles. Refinement
    # with a larger clearance requirement cannot add a straight acceptance.
    if safe or motions is None:
        return result
    # The hull calculation can fall back to an enclosing rectangle.
    # Check an attainable pair of speeds before skipping refinement.
    if (
        base_closest_time is not None
        and distance < separation_threshold_m
        and _has_conflicting_speed_corner(
            relative_position, motions[0], motions[1], base_closest_time, separation_threshold_m
        )
    ):
        return result
    additional_error_m = sum((*position_errors, *heading_errors))
    # Explicit arguments avoid the dispatch overhead of omitted Numba defaults.
    refined, lower, left, right = certify_speed_profiles(
        relative_position,
        motions[0],
        motions[1],
        horizon_s,
        separation_threshold_m + additional_error_m + PROFILE_REFINEMENT_MARGIN_M,
        TURN_TIME_CERT_MIN_INTERVAL_S,
        PROFILE_REFINEMENT_MAX_CELLS,
    )
    if not refined or not all(math.isfinite(value) for value in (lower, left, right)):
        return result
    lower_after_error = lower - additional_error_m
    if (
        lower_after_error < separation_threshold_m + PROFILE_REFINEMENT_MARGIN_M
        or not 0.0 <= left <= right <= horizon_s
    ):
        return result
    return replace(
        result,
        status="certified_safe",
        reason="directional speed-profile separation certified",
        profile_min_distance_lower_bound_m=float(lower_after_error),
        profile_bound_interval_s=(left, right),
    )
