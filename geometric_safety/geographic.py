"""Heading checks from geographic positions in a shared local planar model."""

import math

import numpy as np

from geometric_safety.combined import CombinedHeadingAssuranceResult, certify_heading_separation_with_vertical
from geometric_safety.heading import (
    HeadingAssuranceResult,
    HeadingMotion,
    RealScalar,
    _finite_float,
    certify_heading_separation,
)
from geometric_safety.util import latlon_to_local_xy
from geometric_safety.vertical import DEFAULT_VERTICAL_ROUNDING_FL, DEFAULT_VERTICAL_SEPARATION_FL


def _relative_position_from_latlon(
    a_lat: RealScalar, a_lon: RealScalar, b_lat: RealScalar, b_lon: RealScalar
) -> tuple[float, float]:
    """Return A minus B, in metres east/north with A as the local origin."""
    a_lat, b_lat = _finite_float("a_lat", a_lat), _finite_float("b_lat", b_lat)
    a_lon, b_lon = _finite_float("a_lon", a_lon), _finite_float("b_lon", b_lon)
    for name, latitude in (("a_lat", a_lat), ("b_lat", b_lat)):
        if not -90.0 < latitude < 90.0:
            raise ValueError(f"{name} must be finite and strictly between -90 and 90 degrees")
    for name, longitude in (("a_lon", a_lon), ("b_lon", b_lon)):
        if not -180.0 <= longitude <= 180.0:
            raise ValueError(f"{name} must be finite and between -180 and 180 degrees")

    # Subtraction alone can round a unique shorter arc onto the half-turn.
    difference = b_lon - a_lon
    if abs(difference) == 180.0 and math.fsum((b_lon, -a_lon, -difference)) == 0.0:
        raise ValueError("positions 180 degrees apart in longitude have no unique local longitude difference")

    b_from_a = latlon_to_local_xy(lat=b_lat, lon=b_lon, ref_lat=a_lat, ref_lon=a_lon)
    return -float(b_from_a[0]), -float(b_from_a[1])


def certify_heading_separation_from_latlon(
    a: HeadingMotion,
    b: HeadingMotion,
    *,
    a_lat: RealScalar,
    a_lon: RealScalar,
    b_lat: RealScalar,
    b_lon: RealScalar,
    separation_threshold_m: RealScalar,
    horizon_s: RealScalar,
    relative_position_error_m: RealScalar = 0.0,
    relative_velocity_error_mps: RealScalar = 0.0,
) -> HeadingAssuranceResult:
    """Check lateral separation from simultaneous geographic positions.

    Parameters
    ----------
    a, b : HeadingMotion
        Motions of aircraft A and B from the same initial time.
    a_lat, a_lon, b_lat, b_lon : float
        Simultaneous positions in degrees, with east-positive longitudes.
        Latitudes must lie strictly between the poles and longitudes in
        [-180, 180]. A longitude difference of exactly 180 degrees is ambiguous.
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
        If a coordinate is out of range, the longitude difference is ambiguous
        or another numeric input is invalid.

    Notes
    -----
    The projection is local to A and uses the shorter longitude difference.
    Both headings refer to the same north axis. Include any projection and
    heading-frame errors in the declared bounds.
    Use ``certify_heading_separation`` for positions already in a common plane.
    """
    relative_position_m = _relative_position_from_latlon(a_lat, a_lon, b_lat, b_lon)
    return certify_heading_separation(
        relative_position_m,
        a,
        b,
        separation_threshold_m=separation_threshold_m,
        horizon_s=horizon_s,
        relative_position_error_m=relative_position_error_m,
        relative_velocity_error_mps=relative_velocity_error_mps,
    )


def certify_heading_separation_with_vertical_from_latlon(
    a: HeadingMotion,
    b: HeadingMotion,
    *,
    a_lat: RealScalar,
    a_lon: RealScalar,
    b_lat: RealScalar,
    b_lon: RealScalar,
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
    """Check lateral or vertical separation from geographic positions.

    Parameters
    ----------
    a, b : HeadingMotion
        Motions of aircraft A and B from the same initial time.
    a_lat, a_lon, b_lat, b_lon : float
        Simultaneous positions in degrees, with east-positive longitudes.
        Latitudes must lie strictly between the poles and longitudes in
        [-180, 180]. A longitude difference of exactly 180 degrees is ambiguous.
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
        If a coordinate is out of range, the longitude difference is ambiguous
        or another numeric input is invalid.
        Positions are validated even if altitude bands already suffice.

    Notes
    -----
    The projection is local to A and uses the shorter longitude difference.
    Both headings refer to the same north axis. Include any projection and
    heading-frame errors in the declared bounds.

    Each aircraft must move towards its selected level immediately at or
    above the minimum rate, without overshoot, then maintain that level.
    The levels are treated as exact. The horizontal speed bounds must include
    any changes during the climb or descent.
    The lateral check need only cover the time until the altitude bands
    remain separated, capped at the requested horizon.
    """
    relative_position_m = _relative_position_from_latlon(a_lat, a_lon, b_lat, b_lon)
    return certify_heading_separation_with_vertical(
        relative_position_m,
        a,
        b,
        a_current_fl=a_current_fl,
        a_selected_fl=a_selected_fl,
        b_current_fl=b_current_fl,
        b_selected_fl=b_selected_fl,
        minimum_vertical_rate_fpm=minimum_vertical_rate_fpm,
        separation_threshold_m=separation_threshold_m,
        horizon_s=horizon_s,
        required_vertical_gap_fl=required_vertical_gap_fl,
        vertical_rounding_fl=vertical_rounding_fl,
        relative_position_error_m=relative_position_error_m,
        relative_velocity_error_mps=relative_velocity_error_mps,
    )
