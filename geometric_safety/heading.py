"""Assurance for a prescribed heading law with speed varying over the whole horizon.

The nominal law is one immediate, fixed-rate shortest turn, followed by its target
heading. Speeds may be any measurable profiles inside the declared intervals.
Coordinates are Cartesian east/north metres, headings are clockwise from north.

At each time, the mean speed of each aircraft lies in its declared interval.
The constant-speed hull therefore contains the displacement at those means.
A displacement allowance covers the difference between that approximation
and the actual speed profiles. A separate refinement bounds speed-profile
projections directly. Both checks include the declared position, velocity
and heading errors. See docs/motion-models.md for the enclosure derivation.

The executed relative velocity must admit the decomposition
s_A(t) u(psi_A(t) + delta_A(t)) - s_B(t) u(psi_B(t) + delta_B(t)) + e(t).
Here psi is the prescribed law, each s is in its declared interval, each
circular direction deviation delta is bounded by heading_deviation_max_deg,
and ||e(t)|| is bounded by relative_velocity_error_mps. The initial relative
position error is bounded by relative_position_error_m. Bounds hold pointwise.

This is an exact-real enclosure argument, using the existing numerical kernel.
Its empirical floating-point guard is not a proved error bound for all inputs.
A certified_safe result inherits that numerical limitation and assumes the
caller's motion declarations and deviation bounds hold throughout the horizon.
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
# Share the extra bisections across the query to limit the cost of close passes.
TURN_EXTRA_SPLITS = 16

# Matches the exclusion band used to validate the profile refinement.
# It is additional required clearance, not a proved bound on rounding error.
PROFILE_REFINEMENT_MARGIN_M = 25.0
PROFILE_REFINEMENT_MAX_CELLS = 4096


type _Scalar = float | np.floating | np.integer


def _finite_float(name: str, value: _Scalar, *, nonnegative: bool = False) -> float:
    """A lossy conversion can reverse a turn or shrink a required gap."""
    if type(value) is float:
        result = value
    else:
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


def _speed_limits(lower: _Scalar, upper: _Scalar, unit: Literal["kt", "mps"]) -> tuple[float, float]:
    lo = _finite_float(f"speed_min_{unit}", lower, nonnegative=True)
    hi = _finite_float(f"speed_max_{unit}", upper, nonnegative=True)
    if lo > hi:
        raise ValueError(f"speed_max_{unit} must be at least speed_min_{unit}")
    return lo, hi


@dataclass(frozen=True, slots=True, kw_only=True)
class HeadingMotion:
    """Declare one aircraft's horizontal motion, in degrees, seconds and m/s.

    speed_min_mps <= s(t) <= speed_max_mps must hold for the complete horizon,
    including any climb/descent and the maintained-heading continuation. No
    acceleration law is required. turn_rate_deg_s is a nonnegative magnitude;
    the shortest signed heading difference selects direction, with -180 at a tie.

    heading_deviation_max_deg bounds the circular direction difference of each
    speed-bounded velocity component from the prescribed law at every instant, not a
    target-heading or turn-rate tolerance. A separate relative_velocity_error_mps
    can bound additive relative velocity disturbances, including residual wind.
    These declarations do not establish that an arbitrary wind/heading model
    conforms. Directed turns, delays and speed-dependent laws are unsupported.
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

    def __post_init__(self) -> None:
        # NumPy scalars can otherwise select integer or single-precision
        # arithmetic when forming speed intervals and displacement bounds.
        for name in (
            "heading0_deg",
            "target_heading_deg",
            "turn_rate_deg_s",
            "turn_delay_s",
            "heading_deviation_max_deg",
        ):
            value = getattr(self, name)
            angle = name in ("heading0_deg", "target_heading_deg")
            if angle and isinstance(value, (int, np.integer)) and abs(int(value)) > 2**53:
                value = int(value) % 360
            converted = _finite_float(name, value, nonnegative=not angle)
            if type(value) is not float:
                object.__setattr__(self, name, converted)
        lower, upper = _speed_limits(self.speed_min_mps, self.speed_max_mps, "mps")
        object.__setattr__(self, "speed_min_mps", lower)
        object.__setattr__(self, "speed_max_mps", upper)
        if self.heading_deviation_max_deg > 180.0:
            raise ValueError("heading_deviation_max_deg must be at most 180")

    @classmethod
    def from_knots(
        cls,
        *,
        heading0_deg: float,
        speed_min_kt: _Scalar,
        speed_max_kt: _Scalar,
        target_heading_deg: float | None = None,
        turn_rate_deg_s: float = 0.0,
        turn_direction: Literal["shortest", "left", "right"] = "shortest",
        heading_law: Literal["fixed_rate", "speed_dependent", "route_turn"] = "fixed_rate",
        turn_delay_s: float = 0.0,
        heading_deviation_max_deg: float = 0.0,
    ) -> Self:
        """Declare speed limits in knots. Omit the target to maintain heading.

        For a turn, supply the target and a positive rate in degrees per second.
        The two limits are absolute speeds, converted to m/s using 1852/3600.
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
    """An acceptance decision and surrogate constant-speed hull diagnostics.

    unresolved does not assert a conflict. unsupported means no certificate was
    attempted for the declared motion class; its inflation_m is zero.

    diagnostic_kind identifies how base_min_distance_m was calculated. A
    straight_minimum comes from the straight hull projection. A sampled_minimum
    is the smallest sampled turn-hull distance, not a continuous-time minimum.
    An interval_bound is a lower bound over base_bound_interval_s and has no
    base_closest_time_s. Otherwise base_closest_time_s is the time reconstructed
    from the straight hull projection or the sample time. A numerical fallback
    can replace the hull by an enclosing rectangle, whose closest point may
    be unreachable. The base diagnostics describe the constant-speed hull
    before applying the envelope. Queries with no diagnostics have kind None.

    When profile_min_distance_lower_bound_m is present, a separate speed-profile
    certificate established acceptance. This lower bound includes the declared
    displacement errors and covers the whole horizon; profile_bound_interval_s
    identifies its weakest interval. The base diagnostics retain their original
    constant-speed meaning and may not establish separation on their own.
    """

    inflation_m: float
    base_min_distance_m: float | None = None
    base_closest_time_s: float | None = None
    diagnostic_kind: Literal["straight_minimum", "sampled_minimum", "interval_bound"] | None = None
    base_bound_interval_s: tuple[float, float] | None = None
    profile_min_distance_lower_bound_m: float | None = None
    profile_bound_interval_s: tuple[float, float] | None = None


def _validated_heading_inputs(
    relative_position_m: tuple[float, float],
    separation_threshold_m: float,
    relative_position_error_m: float,
    relative_velocity_error_mps: float,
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
    relative_position_m: tuple[float, float],
    a: HeadingMotion,
    b: HeadingMotion,
    *,
    separation_threshold_m: float,
    horizon_s: float,
    relative_position_error_m: float = 0.0,
    relative_velocity_error_mps: float = 0.0,
) -> HeadingAssuranceResult:
    """Certify separation over [0, horizon_s] for the declared horizontal class.

    relative_position_m is A minus B in one Cartesian east/north frame. The
    separation threshold and initial relative-position error are metres; the
    additive relative-velocity error is m/s. Common additive drift cancels in
    relative motion; otherwise the caller must supply a valid disturbance bound.

    Straight flight needs only a single hull projection. For turns, the
    first check compares a constant-speed enclosure with the threshold plus
    the maximum deviation envelope. If that check is inconclusive, the solver
    can test the speed profiles directly. This second check includes all
    declared errors and requires 25 m of additional clearance, matching the
    exclusion band used in its numerical validation.

    Only certified_safe permits excluding the pair. Motion outside the
    prescribed class returns unsupported. If the solver cannot certify
    separation, including when the geometry exceeds its numerical range,
    it returns unresolved. The floating-point guard is empirical. For a combined
    lateral and vertical check, use certify_heading_separation_with_vertical.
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
