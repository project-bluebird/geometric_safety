"""Check aircraft separation using lateral motion and changes of level."""

from dataclasses import dataclass, field
import math
from numbers import Integral

import numba
import numpy as np

from geometric_safety._deviation import _prepare_deviation_bounds
from geometric_safety.heading import (
    HeadingAssuranceResult,
    HeadingMotion,
    RealScalar,
    _certify_heading_separation,
    _finite_float,
    _HeadingDecision,
    _validated_heading_inputs,
)
from geometric_safety.relevant_aircraft import (
    TURN_SPEED_SCHEDULE_UNCERTAINTY_KT_DEFAULT,
    TURN_USE_INTERVAL_LOCAL_LIPSCHITZ_DEFAULT,
    _geometry_within_numerical_domain,
    _lateral_parameters_within_numerical_range,
    catch_up_projection_interval,
    catch_up_projection_interval_with_turns,
)
from geometric_safety.util import _validate_heading_and_rate, latlon_to_local_xy
from geometric_safety.vertical import (
    DEFAULT_VERTICAL_RATE_FPM,
    DEFAULT_VERTICAL_ROUNDING_FL,
    DEFAULT_VERTICAL_SEPARATION_FL,
    VERTICAL_OVERLAP_NEVER_RESOLVES_S,
    _conservative_vertical_resolution_time_s,
    time_to_vertical_overlap_resolution,
)


@dataclass(frozen=True, slots=True, kw_only=True)
class VerticalSeparation:
    """Describe the change of level for each aircraft and the required vertical gap.

    Parameters
    ----------
    a_current_fl, a_selected_fl, b_current_fl, b_selected_fl : float
        Current and selected flight levels of each aircraft (one FL is 100 ft).
    minimum_vertical_rate_fpm : float
        Minimum climb or descent magnitude in ft/min, shared by both aircraft.
        A value of zero allows either aircraft to remain at its current level.
    required_vertical_gap_fl : float, optional
        Required gap between the remaining altitude bands in flight levels.
        Zero permits coincident levels.
    vertical_rounding_fl : int, optional
        Flight-level grid for conservative rounding. Zero disables rounding.

    Attributes
    ----------
    resolution_time_s : float or None
        Time after which the bands remain separated, measured from the
        initial state. None requires checking the full lateral horizon.

    Raises
    ------
    ValueError
        If a level is non-finite, a magnitude is negative or the rounding
        grid is invalid.

    Notes
    -----
    Each aircraft must move towards its selected level immediately at or
    above the minimum rate, without overshoot, then maintain that level.
    The levels are treated as exact. The horizontal speed bounds must include
    any changes during the climb or descent.
    """

    a_current_fl: float
    a_selected_fl: float
    b_current_fl: float
    b_selected_fl: float
    minimum_vertical_rate_fpm: float
    required_vertical_gap_fl: float = DEFAULT_VERTICAL_SEPARATION_FL
    vertical_rounding_fl: int = DEFAULT_VERTICAL_ROUNDING_FL
    resolution_time_s: float | None = field(init=False)

    def __init__(
        self,
        *,
        a_current_fl: RealScalar,
        a_selected_fl: RealScalar,
        b_current_fl: RealScalar,
        b_selected_fl: RealScalar,
        minimum_vertical_rate_fpm: RealScalar,
        required_vertical_gap_fl: RealScalar = DEFAULT_VERTICAL_SEPARATION_FL,
        vertical_rounding_fl: int | np.integer = DEFAULT_VERTICAL_ROUNDING_FL,
    ) -> None:
        if (
            isinstance(vertical_rounding_fl, bool)
            or not isinstance(vertical_rounding_fl, Integral)
            or vertical_rounding_fl < 0
        ):
            raise ValueError("vertical_rounding_fl must be a nonnegative integer")

        # Cache the time for the same binary64 levels and rate that the pair exposes.
        rate = _finite_float("minimum_vertical_rate_fpm", minimum_vertical_rate_fpm, nonnegative=True)
        gap = _finite_float("required_vertical_gap_fl", required_vertical_gap_fl, nonnegative=True)
        object.__setattr__(self, "a_current_fl", _finite_float("a_current_fl", a_current_fl))
        object.__setattr__(self, "a_selected_fl", _finite_float("a_selected_fl", a_selected_fl))
        object.__setattr__(self, "b_current_fl", _finite_float("b_current_fl", b_current_fl))
        object.__setattr__(self, "b_selected_fl", _finite_float("b_selected_fl", b_selected_fl))
        object.__setattr__(self, "minimum_vertical_rate_fpm", rate)
        object.__setattr__(self, "required_vertical_gap_fl", gap)
        object.__setattr__(self, "vertical_rounding_fl", int(vertical_rounding_fl))
        resolution = _conservative_vertical_resolution_time_s(
            self.a_current_fl,
            self.a_selected_fl,
            self.b_current_fl,
            self.b_selected_fl,
            rate,
            gap,
            self.vertical_rounding_fl,
        )
        object.__setattr__(self, "resolution_time_s", resolution)


@dataclass(frozen=True, slots=True, kw_only=True)
class CombinedHeadingAssuranceResult(_HeadingDecision):
    """Decision for the requested horizon and the checks supporting it.

    Attributes
    ----------
    status : {'certified_safe', 'unresolved', 'unsupported'}
        'certified_safe' confirms separation throughout the requested horizon.
        'unresolved' means that the aircraft may lose separation or that the
        bound was inconclusive. 'unsupported' means the required lateral check
        falls outside the motion model.
    reason : str
        Description of the result. Use ``status`` for decisions in code.
    vertical_resolution_time_s : float or None
        Time after which the altitude bands remain separated, in seconds.
        It may exceed the horizon. None means the lateral check must cover
        the full horizon.
    lateral_horizon_s : float
        End of the required lateral check in seconds from the initial state.
    lateral_result : HeadingAssuranceResult or None
        Diagnostics for the lateral interval. None only when the verified
        vertical resolution time is zero.
    """

    vertical_resolution_time_s: float | None
    lateral_horizon_s: float
    lateral_result: HeadingAssuranceResult | None


def certify_heading_separation_with_vertical(
    relative_position_m: tuple[RealScalar, RealScalar],
    a: HeadingMotion,
    b: HeadingMotion,
    *,
    a_current_fl: RealScalar,
    a_selected_fl: RealScalar,
    b_current_fl: RealScalar,
    b_selected_fl: RealScalar,
    minimum_vertical_rate_fpm: RealScalar,
    separation_threshold_m: RealScalar,
    horizon_s: RealScalar,
    required_vertical_gap_fl: RealScalar = DEFAULT_VERTICAL_SEPARATION_FL,
    vertical_rounding_fl: int | np.integer = DEFAULT_VERTICAL_ROUNDING_FL,
    relative_position_error_m: RealScalar = 0.0,
    relative_velocity_error_mps: RealScalar = 0.0,
) -> CombinedHeadingAssuranceResult:
    """Check lateral or vertical separation throughout the horizon.

    Parameters
    ----------
    relative_position_m : tuple of float
        Initial position of A minus B in metres, east first and north second.
    a, b : HeadingMotion
        Motions of aircraft A and B from the same initial time.
    a_current_fl, a_selected_fl, b_current_fl, b_selected_fl : float
        Current and selected flight levels of each aircraft (one FL is 100 ft).
    minimum_vertical_rate_fpm : float
        Minimum climb or descent magnitude in ft/min, shared by both aircraft.
        A value of zero allows either aircraft to remain at its current level.
    separation_threshold_m : float
        Required horizontal separation in metres.
    horizon_s : float
        Time in seconds from the common start, including both endpoints.
    required_vertical_gap_fl : float, optional
        Required gap between the remaining altitude bands in flight levels.
        Zero permits coincident levels.
    vertical_rounding_fl : int, optional
        Flight-level grid for conservative rounding. Zero disables rounding.
    relative_position_error_m : float, optional
        Upper bound on the magnitude of the initial relative-position error, in metres.
    relative_velocity_error_mps : float, optional
        Upper bound on the magnitude of any additional relative-velocity error
        throughout the check, in m/s. Common additive drift cancels.

    Returns
    -------
    CombinedHeadingAssuranceResult
        Decision, vertical resolution time and any required lateral check.
        Exclude the pair only when ``result.status == "certified_safe"``.

    Raises
    ------
    ValueError
        If any numeric input is invalid, even when vertical separation
        alone suffices.

    Notes
    -----
    Each aircraft must move towards its selected level immediately at or
    above the minimum rate, without overshoot, then maintain that level.
    The levels are treated as exact. The horizontal speed bounds must include
    any changes during the climb or descent.

    The remaining altitude bands shrink as the aircraft progress. The solver
    verifies the unrounded gap before shortening the lateral check. If
    the bands are separated from the start, even an unsupported lateral
    motion needs no further check. Otherwise the lateral check covers the
    time to vertical resolution or the full horizon, whichever is shorter.
    """
    horizon = _finite_float("horizon_s", horizon_s, nonnegative=True)
    position, threshold, position_error, velocity_error = _validated_heading_inputs(
        relative_position_m,
        separation_threshold_m,
        relative_position_error_m,
        relative_velocity_error_mps,
    )
    vertical = VerticalSeparation(
        a_current_fl=a_current_fl,
        a_selected_fl=a_selected_fl,
        b_current_fl=b_current_fl,
        b_selected_fl=b_selected_fl,
        minimum_vertical_rate_fpm=minimum_vertical_rate_fpm,
        required_vertical_gap_fl=required_vertical_gap_fl,
        vertical_rounding_fl=vertical_rounding_fl,
    )
    return _certify_combined_heading(
        position,
        a,
        b,
        threshold=threshold,
        horizon=horizon,
        position_error=position_error,
        velocity_error=velocity_error,
        resolution_s=vertical.resolution_time_s,
    )


def _certify_combined_heading(
    relative_position_m: tuple[float, float],
    a: HeadingMotion,
    b: HeadingMotion,
    *,
    threshold: float,
    horizon: float,
    position_error: float,
    velocity_error: float,
    resolution_s: float | None,
) -> CombinedHeadingAssuranceResult:
    """Check a validated pair using the verified time for its altitude bands."""
    if resolution_s == 0.0:
        return CombinedHeadingAssuranceResult(
            status="certified_safe",
            reason="declared altitude bands are separated throughout the horizon",
            vertical_resolution_time_s=0.0,
            lateral_horizon_s=0.0,
            lateral_result=None,
        )
    lateral_horizon_s = float(
        _combined_projection_horizon_s(
            horizon, VERTICAL_OVERLAP_NEVER_RESOLVES_S if resolution_s is None else resolution_s
        )
    )
    lateral_result = _certify_heading_separation(
        relative_position_m,
        a,
        b,
        separation_threshold_m=threshold,
        horizon_s=lateral_horizon_s,
        relative_position_error_m=position_error,
        relative_velocity_error_mps=velocity_error,
    )
    if lateral_result.status != "certified_safe":
        reason = f"required lateral check: {lateral_result.reason}"
    elif lateral_horizon_s < horizon:
        reason = "lateral separation certified until the altitude bands separate"
    else:
        reason = "lateral separation certified throughout the requested horizon"
    return CombinedHeadingAssuranceResult(
        status=lateral_result.status,
        reason=reason,
        vertical_resolution_time_s=resolution_s,
        lateral_horizon_s=lateral_horizon_s,
        lateral_result=lateral_result,
    )


@numba.njit(cache=True, fastmath=True)
def _combined_projection_horizon_s(projection_time_s: float, vertical_resolution_time_s: float) -> float:
    """Return the lateral horizon that must remain clear before vertical resolution."""
    # If vertical never resolves, the lateral solver has to certify the whole requested
    # projection window. Otherwise it only needs to certify up to vertical resolution.
    if vertical_resolution_time_s == VERTICAL_OVERLAP_NEVER_RESOLVES_S:
        return projection_time_s
    if vertical_resolution_time_s < projection_time_s:
        return vertical_resolution_time_s
    return projection_time_s


@numba.njit(cache=True, fastmath=False)
def catch_up_projection_interval_with_vertical(
    a_lat: float,
    a_lon: float,
    a_heading: float,
    a_speed_kt: float,
    a_current_fl: float,
    a_selected_fl: float,
    b_lat: float,
    b_lon: float,
    b_heading: float,
    b_speed_kt: float,
    b_current_fl: float,
    b_selected_fl: float,
    separation_threshold_m: float,
    speed_diff_kt: float,
    projection_time_s: float,
    vertical_rate_fpm: float = DEFAULT_VERTICAL_RATE_FPM,
    required_vertical_gap_fl: float = DEFAULT_VERTICAL_SEPARATION_FL,
    vertical_rounding_fl: int = DEFAULT_VERTICAL_ROUNDING_FL,
) -> tuple[bool, float, float, float]:
    """Check separation during straight flight and changes of level.

    The lateral check runs until the remaining altitude bands are at least
    `required_vertical_gap_fl` apart or the horizon ends. If the bands are
    already separated, the result includes lateral diagnostics at `t=0`.
    If they never separate, the check covers the full horizon and
    `vertical_resolution_time_s` is `VERTICAL_OVERLAP_NEVER_RESOLVES_S`.

    Parameters
    ----------
    a_lat, a_lon : float
        Aircraft A latitude and longitude in degrees.
    a_heading : float
        Aircraft A heading in degrees.
    a_speed_kt : float
        Aircraft A nominal speed in knots.
    a_current_fl : float
        Aircraft A current flight level.
    a_selected_fl : float
        Aircraft A selected flight level.
    b_lat, b_lon : float
        Aircraft B latitude and longitude in degrees.
    b_heading : float
        Aircraft B heading in degrees.
    b_speed_kt : float
        Aircraft B nominal speed in knots.
    b_current_fl : float
        Aircraft B current flight level.
    b_selected_fl : float
        Aircraft B selected flight level.
    separation_threshold_m : float
        Required lateral spacing in metres.
    speed_diff_kt : float
        Symmetric lateral speed uncertainty in knots.
    projection_time_s : float
        Total projection horizon in seconds.
    vertical_rate_fpm : float, optional
        Shared climb/descent rate magnitude in feet per minute, used for both
        aircraft. Negative values are treated as magnitudes.
    required_vertical_gap_fl : float, optional
        Required gap between the two remaining vertical bands, in flight levels.
    vertical_rounding_fl : int, optional
        Flight-level rounding step used before measuring the vertical gap. The lower
        compared level is rounded upward and the higher compared level downward.
        Values less than or equal to zero use unrounded floating-point band edges.

    Returns
    -------
    is_safe : bool
        Whether the checks cover the requested horizon.
    lateral_min_distance_m : float
        Distance diagnostic for the shortened lateral horizon, in metres.
        If the bands are already resolved, this is the initial distance.
    lateral_closest_time_s : float
        Time associated with the diagnostic in seconds, or NaN if unavailable.
        A loss of separation can occur before this time.
    vertical_resolution_time_s : float
        Estimated time until the bands resolve. The sentinel
        ``VERTICAL_OVERLAP_NEVER_RESOLVES_S`` means they never resolve.

    Raises
    ------
    ValueError
        If a vertical input is non-finite or a rounding index exceeds the
        supported numerical range.

    Notes
    -----
    The lateral horizon ends at the estimated vertical resolution time, or at the
    full projection horizon if the bands do not resolve. The timing calculation
    uses floating-point band edges and, with rounding enabled, a 1e-9 FL tolerance
    per edge. It does not independently verify the unrounded gap. Use
    `certify_heading_separation_with_vertical` for exact verification of that gap
    before shortening the horizon.

    Both aircraft must maintain at least the specified vertical rate from
    the start of the manoeuvre until they reach their selected levels. Each
    must level off without overshooting. The lateral speed limits must cover
    any changes in speed during the climb or descent.
    """
    if not _lateral_parameters_within_numerical_range(
        a_speed_kt, b_speed_kt, speed_diff_kt, projection_time_s, separation_threshold_m
    ):
        return False, math.nan, math.nan, math.nan
    if not math.isfinite(a_heading) or not math.isfinite(b_heading):
        return False, math.nan, math.nan, math.nan
    vertical_resolution_time_s = time_to_vertical_overlap_resolution(
        a_current_fl=a_current_fl,
        a_selected_fl=a_selected_fl,
        b_current_fl=b_current_fl,
        b_selected_fl=b_selected_fl,
        vertical_rate_fpm=vertical_rate_fpm,
        required_gap_fl=required_vertical_gap_fl,
        rounded=vertical_rounding_fl,
    )

    # If the bands are already distinct by the required gap, the pair is vertically
    # safe from the start. Only the current positions are needed for diagnostics.
    if vertical_resolution_time_s == 0.0:
        position = latlon_to_local_xy(b_lat, b_lon, a_lat, a_lon)
        if not _geometry_within_numerical_domain(position, 0.0, separation_threshold_m):
            return False, math.nan, math.nan, vertical_resolution_time_s
        return True, math.hypot(position[0], position[1]), 0.0, vertical_resolution_time_s

    # Otherwise ask the existing straight-line lateral solver only about the period
    # before vertical resolution. If vertical never resolves, this becomes the full
    # projection horizon.
    lateral_horizon_s = _combined_projection_horizon_s(projection_time_s, vertical_resolution_time_s)
    lateral_is_separated, min_distance_m, closest_time_s = catch_up_projection_interval(
        a_lat=a_lat,
        a_lon=a_lon,
        a_heading=a_heading,
        a_speed_kt=a_speed_kt,
        b_lat=b_lat,
        b_lon=b_lon,
        b_heading=b_heading,
        b_speed_kt=b_speed_kt,
        separation_threshold_m=separation_threshold_m,
        speed_diff_kt=speed_diff_kt,
        projection_time_s=lateral_horizon_s,
    )
    return lateral_is_separated, min_distance_m, closest_time_s, vertical_resolution_time_s


@numba.njit(cache=True, fastmath=True)
def catch_up_projection_interval_with_turns_and_vertical(
    a_lat: float,
    a_lon: float,
    a_heading0_deg: float,
    a_target_heading_deg: float,
    a_speed_kt: float,
    a_turn_rate_deg_sec: float,
    a_current_fl: float,
    a_selected_fl: float,
    b_lat: float,
    b_lon: float,
    b_heading0_deg: float,
    b_target_heading_deg: float,
    b_speed_kt: float,
    b_turn_rate_deg_sec: float,
    b_current_fl: float,
    b_selected_fl: float,
    separation_threshold_m: float,
    speed_diff_kt: float,
    projection_time_s: float,
    vertical_rate_fpm: float = DEFAULT_VERTICAL_RATE_FPM,
    required_vertical_gap_fl: float = DEFAULT_VERTICAL_SEPARATION_FL,
    vertical_rounding_fl: int = DEFAULT_VERTICAL_ROUNDING_FL,
    use_interval_local_lipschitz: bool = TURN_USE_INTERVAL_LOCAL_LIPSCHITZ_DEFAULT,
    turn_speed_schedule_uncertainty_kt: float = TURN_SPEED_SCHEDULE_UNCERTAINTY_KT_DEFAULT,
) -> tuple[bool, float, float, float]:
    """Check separation during fixed-rate turns and changes of level.

    As in `catch_up_projection_interval_with_vertical`, the lateral check
    runs until the remaining altitude bands are separated or the horizon
    ends. Either aircraft may turn during this interval.

    Parameters
    ----------
    a_lat, a_lon : float
        Aircraft A latitude and longitude in degrees.
    a_heading0_deg : float
        Aircraft A current heading (start of turn, or straight heading).
    a_target_heading_deg : float
        Aircraft A heading after turn (== heading0 if straight).
    a_speed_kt : float
        Aircraft A nominal speed in knots.
    a_turn_rate_deg_sec : float
        Aircraft A turn rate in degrees per second. Use zero for straight flight.
    a_current_fl : float
        Aircraft A current flight level.
    a_selected_fl : float
        Aircraft A selected flight level.
    b_lat, b_lon : float
        Aircraft B latitude and longitude in degrees.
    b_heading0_deg : float
        Aircraft B current heading.
    b_target_heading_deg : float
        Aircraft B heading after turn.
    b_speed_kt : float
        Aircraft B nominal speed in knots.
    b_turn_rate_deg_sec : float
        Aircraft B turn rate in degrees per second. Use zero for straight flight.
    b_current_fl : float
        Aircraft B current flight level.
    b_selected_fl : float
        Aircraft B selected flight level.
    separation_threshold_m : float
        Required lateral spacing in metres.
    speed_diff_kt : float
        Symmetric lateral speed uncertainty in knots.
    projection_time_s : float
        Total projection horizon in seconds.
    vertical_rate_fpm : float, optional
        Shared climb/descent rate magnitude in feet per minute, used for both
        aircraft. Negative values are treated as magnitudes.
    required_vertical_gap_fl : float, optional
        Required gap between the two remaining vertical bands, in flight levels.
    vertical_rounding_fl : int, optional
        Flight-level rounding step used before measuring the vertical gap. The lower
        compared level is rounded upward and the higher compared level downward.
        Values less than or equal to zero use unrounded floating-point band edges.
    use_interval_local_lipschitz : bool, optional
        If True, use the tighter interval-local Lipschitz bound in the turn-aware
        lateral solver. If False, use its simpler global bound.
    turn_speed_schedule_uncertainty_kt : float, optional
        Maximum deviation in knots during the turn from the constant speed
        maintained afterwards. Both speeds must stay within the declared bounds.

    Returns
    -------
    is_safe : bool
        Whether the checks cover the requested horizon.
    lateral_min_distance_m : float
        Distance diagnostic for the shortened lateral horizon, in metres.
        If the bands are already resolved, this is the initial distance.
    lateral_closest_time_s : float
        Diagnostic time in seconds, or NaN if unavailable. At the subdivision
        limit this can be an interval midpoint with no corresponding closest
        approach.
    vertical_resolution_time_s : float
        Estimated time until the bands resolve. The sentinel
        ``VERTICAL_OVERLAP_NEVER_RESOLVES_S`` means they never resolve.

    Raises
    ------
    ValueError
        If a heading, rate or vertical input is non-finite, the speed
        allowance during a turn is invalid or a rounding index overflows.
        A changed heading with zero turn rate also raises when the
        lateral check is needed.

    Notes
    -----
    The vertical timing estimate has the rounding tolerance and floating-point
    limitations described in `catch_up_projection_interval_with_vertical`. It does
    not independently verify the unrounded gap. Use
    `certify_heading_separation_with_vertical` for that verification.

    The turn-aware solver checks the resulting lateral horizon. Both aircraft must
    meet or exceed the minimum vertical rate while progressing immediately towards
    their selected levels, without overshoot, and remain there on arrival. Lateral
    speed bounds must hold throughout climb/descent.
    """
    _validate_heading_and_rate(a_heading0_deg, a_target_heading_deg, a_turn_rate_deg_sec)
    _validate_heading_and_rate(b_heading0_deg, b_target_heading_deg, b_turn_rate_deg_sec)
    _prepare_deviation_bounds(0.0, 0.0, turn_speed_schedule_uncertainty_kt, 0.0, 0.0)
    if not _lateral_parameters_within_numerical_range(
        a_speed_kt, b_speed_kt, speed_diff_kt, projection_time_s, separation_threshold_m
    ):
        return False, math.nan, math.nan, math.nan
    vertical_resolution_time_s = time_to_vertical_overlap_resolution(
        a_current_fl=a_current_fl,
        a_selected_fl=a_selected_fl,
        b_current_fl=b_current_fl,
        b_selected_fl=b_selected_fl,
        vertical_rate_fpm=vertical_rate_fpm,
        required_gap_fl=required_vertical_gap_fl,
        rounded=vertical_rounding_fl,
    )

    # A changed target with zero turn rate is allowed when no lateral check is needed.
    if vertical_resolution_time_s == 0.0:
        position = latlon_to_local_xy(b_lat, b_lon, a_lat, a_lon)
        if not _geometry_within_numerical_domain(position, 0.0, separation_threshold_m):
            return False, math.nan, math.nan, vertical_resolution_time_s
        return True, math.hypot(position[0], position[1]), 0.0, vertical_resolution_time_s

    # Certify turn-aware lateral separation only until vertical resolution. The turn
    # solver remains conservative in time, so this preserves its existing safety meaning.
    lateral_horizon_s = _combined_projection_horizon_s(projection_time_s, vertical_resolution_time_s)
    lateral_is_separated, min_distance_m, closest_time_s = catch_up_projection_interval_with_turns(
        a_lat=a_lat,
        a_lon=a_lon,
        a_heading0_deg=a_heading0_deg,
        a_target_heading_deg=a_target_heading_deg,
        a_speed_kt=a_speed_kt,
        a_turn_rate_deg_sec=a_turn_rate_deg_sec,
        b_lat=b_lat,
        b_lon=b_lon,
        b_heading0_deg=b_heading0_deg,
        b_target_heading_deg=b_target_heading_deg,
        b_speed_kt=b_speed_kt,
        b_turn_rate_deg_sec=b_turn_rate_deg_sec,
        separation_threshold_m=separation_threshold_m,
        speed_diff_kt=speed_diff_kt,
        projection_time_s=lateral_horizon_s,
        use_interval_local_lipschitz=use_interval_local_lipschitz,
        turn_speed_schedule_uncertainty_kt=turn_speed_schedule_uncertainty_kt,
    )
    return lateral_is_separated, min_distance_m, closest_time_s, vertical_resolution_time_s
