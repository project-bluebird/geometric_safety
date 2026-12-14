"""Continuous-time lateral separation for straight flight and fixed-rate turns.

Straight flight needs one projection onto the full displacement hull. During
turns the solver constructs relative-position hulls at selected times and
bounds the distance between samples. The heading interface also allows speed
to vary throughout the manoeuvre.

See docs/motion-models.md for the derivations and numerical limits. A failed
check can mean either a loss of separation or an inconclusive bound. Use
the heading interface to distinguish the different distance diagnostics.
"""

import math
from typing import TypedDict

import numba
import numpy as np
from numpy.typing import NDArray

from geometric_safety._deviation import NO_DEVIATION, DeviationBounds, _deviation_envelope_m, _prepare_deviation_bounds
from geometric_safety._intervals import (
    _directional_lower_bound_from_samples,
    _interval_distance_lower_bound,
    _interval_local_lipschitz_mps,
)
from geometric_safety._motion import (
    Motion,
    displacement_basis,
    motion_from_knots,
    motion_from_mps,
    prepare_turn,
)
from geometric_safety._numeric import _difference_of_products
from geometric_safety.util import (
    _project_point_on_convex_polygon,
    closest_point_on_convex_polygon,
    heading_to_unit_vector,
    latlon_to_local_xy,
    small_convex_hull,
    speed_bounds_mps,
)

# The nominal-speed functions stop subdividing at this interval width.
# The heading interface allows a limited number of finer subdivisions.
TURN_TIME_CERT_MIN_INTERVAL_S = 3.0

# Extra numerical margin on lateral certification comparisons. This is a precaution,
# not a proved bound on the complete floating-point evaluation chain. The mathematical
# safety theorem assumes exact arithmetic; numerical regression checks do not extend
# that theorem to every floating-point input.
TURN_CERT_FP_GUARD_M = 1e-6

# Supported numerical domain: retain at least 512 binary64 relative-resolution
# units within the comparison margin at the largest evaluated length scale.
# This engineering policy is not a proved error bound for the evaluation chain.
TURN_CERT_GUARD_RESOLUTION_FACTOR = 512.0
NUMERICAL_GEOMETRY_LIMIT_M = TURN_CERT_FP_GUARD_M / (TURN_CERT_GUARD_RESOLUTION_FACTOR * 2.0**-52)
NUMERICAL_SCALAR_LIMIT = math.sqrt(np.finfo(np.float64).max) / 64.0

DIAGNOSTIC_STRAIGHT_MINIMUM = 0
DIAGNOSTIC_SAMPLED_MINIMUM = 1
DIAGNOSTIC_INTERVAL_BOUND = 2
DIAGNOSTIC_UNAVAILABLE = 3


@numba.njit(cache=True, fastmath={"contract"})
def _geometry_within_numerical_domain(
    relative_position: NDArray[np.float64], travel_m: float, threshold_m: float
) -> bool:
    """Bound initial position plus total travel and the inflated threshold.

    Every evaluated relative position and displacement then has length at most
    NUMERICAL_GEOMETRY_LIMIT_M. Nonfinite or negative bounds are unsupported.
    """
    if not math.isfinite(relative_position[0]) or not math.isfinite(relative_position[1]):
        return False
    if not math.isfinite(travel_m) or travel_m < 0.0 or not math.isfinite(threshold_m) or threshold_m < 0.0:
        return False
    return (
        math.hypot(relative_position[0], relative_position[1]) + travel_m <= NUMERICAL_GEOMETRY_LIMIT_M
        and threshold_m <= NUMERICAL_GEOMETRY_LIMIT_M
    )


@numba.njit(cache=True, fastmath={"contract"})
def _scalar_within_numerical_range(value: float) -> bool:
    """Keep speed and time products away from overflow in the reused kernel."""
    return math.isfinite(value) and 0.0 <= value <= NUMERICAL_SCALAR_LIMIT


@numba.njit(cache=True)
def _record_solver_diagnostic(
    diagnostic_out: NDArray[np.float64] | None, kind: int, left_s: float, right_s: float
) -> None:
    """Fill optional provenance without changing the legacy solver return tuple."""
    if diagnostic_out is not None:
        diagnostic_out[0] = kind
        diagnostic_out[1] = left_s
        diagnostic_out[2] = right_s


# The turn-aware certifier defaults to an interval-local Lipschitz bound because it is
# less conservative than the simple global closing-rate bound while remaining easy to
# justify. Passing `use_interval_local_lipschitz=False` switches to the simpler global
# bound `a_max + b_max` for comparison or debugging.
TURN_USE_INTERVAL_LOCAL_LIPSCHITZ_DEFAULT = True

# Maximum speed change during a turn relative to the speed flown outside it.
TURN_SPEED_SCHEDULE_UNCERTAINTY_KT_DEFAULT = 0.0


@numba.njit(cache=True, fastmath=True)
def _speed_rectangle_corner_points(
    base: NDArray[np.float64],
    a_basis: NDArray[np.float64],
    a_min_speed: float,
    a_max_speed: float,
    b_basis: NDArray[np.float64],
    b_min_speed: float,
    b_max_speed: float,
    include_origin: bool = False,
) -> NDArray[np.float64]:
    """
    Map a 2-D speed rectangle to its four relative-space corner points.

    For both the straight and turn-aware methods, the reachable relative displacement or
    position set has the affine form

        base + s_A a_basis - s_B b_basis,

    with `s_A` and `s_B` drawn from closed speed intervals. The four speed-corner
    combinations therefore determine the entire convex set. Their order is
    (A minimum, B minimum), (A maximum, B minimum), (A maximum, B maximum),
    (A minimum, B maximum). Directional certification retains these identities
    when matching an endpoint position to its speed pair. For straight flight,
    append the origin to include the whole displacement interval in one hull.
    """
    pts = np.empty((5 if include_origin else 4, 2), dtype=np.float64)
    if include_origin:
        pts[4, 0] = 0.0
        pts[4, 1] = 0.0
    anchor_x = base[0] + a_min_speed * a_basis[0] - b_min_speed * b_basis[0]
    anchor_y = base[1] + a_min_speed * a_basis[1] - b_min_speed * b_basis[1]
    delta_a_x = (a_max_speed - a_min_speed) * a_basis[0]
    delta_a_y = (a_max_speed - a_min_speed) * a_basis[1]
    delta_b_x = -(b_max_speed - b_min_speed) * b_basis[0]
    delta_b_y = -(b_max_speed - b_min_speed) * b_basis[1]

    pts[0, 0] = anchor_x
    pts[0, 1] = anchor_y
    pts[1, 0] = anchor_x + delta_a_x
    pts[1, 1] = anchor_y + delta_a_y
    pts[2, 0] = anchor_x + delta_a_x + delta_b_x
    pts[2, 1] = anchor_y + delta_a_y + delta_b_y
    pts[3, 0] = anchor_x + delta_b_x
    pts[3, 1] = anchor_y + delta_b_y

    return pts


@numba.njit(cache=True, fastmath=False)
def _closest_time_from_projection(closest_vec: NDArray[np.float64], hull: NDArray[np.float64], T: float) -> float:
    """
    Map a reachable straight-line displacement back to the earliest elapsed time.

    The straight reachable set is `S(T) = conv({0} U {T v_i})`. For a point `p in S(T)`,
    the earliest achievable time is the smallest `alpha in [0, 1]` such that

        p in alpha S(T).

    In 2-D, Caratheodory's theorem implies that this earliest representation can be
    expressed using the origin and at most two outer hull vertices, so the code searches
    all one- and two-vertex combinations and returns `t = alpha T`.

    Parameters
    ----------
    closest_vec : NDArray[np.float64]
        A point in the reachable displacement set (on or inside the hull).
    hull : NDArray[np.float64]
        Convex hull vertices of the reachable set.
    T : float
        Projection horizon in seconds.

    Returns
    -------
    float
        The time `t in [0, T]` at which this displacement is achieved in the straight
        constant-heading model, or NaN if no numerical representation is verified.
    """
    # The origin corresponds to zero elapsed time.
    if closest_vec[0] == 0.0 and closest_vec[1] == 0.0:
        return 0.0

    source_hull = np.asarray(hull, dtype=np.float64)
    n = source_hull.shape[0]
    if n == 0:
        return math.nan

    # A common power-of-two scale preserves each represented direction and all
    # barycentric coefficients while keeping uniformly tiny hulls out of underflow.
    scale = max(abs(closest_vec[0]), abs(closest_vec[1]))
    for vertex in source_hull:
        scale = max(scale, abs(vertex[0]), abs(vertex[1]))
    if not math.isfinite(scale):
        return math.nan
    _, exponent = math.frexp(scale)
    point = np.empty(2, dtype=np.float64)
    hull_arr = np.empty((n, 2), dtype=np.float64)
    for coordinate in range(2):
        point[coordinate] = math.ldexp(closest_vec[coordinate], -exponent)
        if closest_vec[coordinate] != 0.0 and point[coordinate] == 0.0:
            return math.nan
        for i in range(n):
            hull_arr[i, coordinate] = math.ldexp(source_hull[i, coordinate], -exponent)
            if source_hull[i, coordinate] != 0.0 and hull_arr[i, coordinate] == 0.0:
                return math.nan
    closest_vec = point

    # A truly one-dimensional hull has no competing nearby direction. Rounded
    # segment projections may use the coordinate reconstruction check there.
    one_dimensional = True
    direction_x, direction_y = 0.0, 0.0
    for vertex in hull_arr:
        if direction_x == 0.0 and direction_y == 0.0:
            direction_x, direction_y = vertex[0], vertex[1]
        elif _difference_of_products(direction_x, vertex[1], direction_y, vertex[0]) != 0.0:
            one_dimensional = False
            break

    # For p=u*a+v*b with nonnegative weights, the candidate time is T*(u+v).
    # The finite sentinel remains distinct under fastmath callers. All arithmetic
    # here is strict, including the compensated determinant calculations.
    best_alpha = 2.0
    # Each reconstructed coordinate uses at most two products, one addition and
    # one subtraction. gamma(8) also allows rounding in coefficient formation.
    # Bounds use those operation magnitudes, never an angular tolerance that could
    # collapse distinct rays. This checks reconstruction, not the preceding hull
    # and projection arithmetic or a validated interval enclosure.
    unit_roundoff = 2.0**-53
    reconstruction_factor = 8.0 * unit_roundoff / (1.0 - 8.0 * unit_roundoff)

    # Degenerate ray case: if `p` lies on the segment from the origin to a hull vertex,
    # then only one outer vertex is needed in the representation.
    for i in range(n):
        a = hull_arr[i]
        coordinate = 0 if abs(a[0]) >= abs(a[1]) else 1
        if a[coordinate] == 0.0:
            continue
        # Even a one-ulp transverse difference can change the earliest time
        # substantially on a thin hull. Reconstruction tolerance alone must not
        # turn a nearby ray into a collinear one.
        if not one_dimensional and _difference_of_products(a[0], closest_vec[1], a[1], closest_vec[0]) != 0.0:
            continue
        alpha = closest_vec[coordinate] / a[coordinate]
        if not 0.0 <= alpha <= 1.0:
            continue
        reconstructed_x = alpha * a[0]
        reconstructed_y = alpha * a[1]
        tolerance_x = reconstruction_factor * (abs(reconstructed_x) + abs(closest_vec[0]))
        tolerance_y = reconstruction_factor * (abs(reconstructed_y) + abs(closest_vec[1]))
        if abs(reconstructed_x - closest_vec[0]) > tolerance_x:
            continue
        if abs(reconstructed_y - closest_vec[1]) > tolerance_y:
            continue
        if alpha < best_alpha:
            best_alpha = alpha

    # General 2-D case: solve `closest_vec = u a + v b` for each vertex pair. On
    # nearly parallel vertex pairs the solve is ill-conditioned, so every candidate
    # must also reconstruct `closest_vec` before it is accepted; without this guard
    # a cancellation-corrupted solution can slip through the sign tests.
    for i in range(n):
        a = hull_arr[i]
        for j in range(i + 1, n):
            b = hull_arr[j]
            det = _difference_of_products(a[0], b[1], a[1], b[0])
            if not math.isfinite(det) or det == 0.0:
                continue
            u = _difference_of_products(closest_vec[0], b[1], closest_vec[1], b[0]) / det
            v = _difference_of_products(a[0], closest_vec[1], a[1], closest_vec[0]) / det
            if not math.isfinite(u) or not math.isfinite(v):
                continue
            if u < 0.0 or v < 0.0:
                continue
            alpha = u + v
            if alpha > 1.0:
                continue
            term_ax, term_ay = u * a[0], u * a[1]
            term_bx, term_by = v * b[0], v * b[1]
            residual_x = term_ax + term_bx - closest_vec[0]
            residual_y = term_ay + term_by - closest_vec[1]
            tolerance_x = reconstruction_factor * (abs(term_ax) + abs(term_bx) + abs(closest_vec[0]))
            tolerance_y = reconstruction_factor * (abs(term_ay) + abs(term_by) + abs(closest_vec[1]))
            if abs(residual_x) > tolerance_x or abs(residual_y) > tolerance_y:
                continue
            if alpha < best_alpha:
                best_alpha = alpha

    # A support projection is not a radial intersection and cannot recover a valid
    # time when reconstruction fails. Keep diagnostics unavailable in that case.
    return T * best_alpha if best_alpha <= 1.0 else math.nan


@numba.njit(cache=True, fastmath=False)
def _lateral_parameters_within_numerical_range(
    a_speed_kt: float,
    b_speed_kt: float,
    speed_diff_kt: float,
    projection_time_s: float,
    separation_threshold_m: float = 0.0,
) -> bool:
    """Check individual bounds before forming speed intervals or taking shortcuts."""
    return (
        _scalar_within_numerical_range(a_speed_kt)
        and _scalar_within_numerical_range(b_speed_kt)
        and _scalar_within_numerical_range(speed_diff_kt)
        and _scalar_within_numerical_range(projection_time_s)
        and _scalar_within_numerical_range(separation_threshold_m)
    )


@numba.njit(cache=True, fastmath=False)
def compute_relative_velocity_hull(
    a_heading: float,
    a_speed_kt: float,
    b_heading: float,
    b_speed_kt: float,
    speed_diff_kt: float,
    projection_time_s: float,
) -> NDArray[np.float64]:
    """Build a relative-displacement hull for fixed headings.

    Parameters
    ----------
    a_heading, b_heading : float
        Headings in degrees clockwise from north.
    a_speed_kt, b_speed_kt : float
        Nominal speeds in knots.
    speed_diff_kt : float
        Symmetric speed allowance in knots for each aircraft.
    projection_time_s : float
        Projection horizon in seconds.

    Returns
    -------
    numpy.ndarray
        Hull vertices in metres (east, north), including the origin in
        the enclosed set. Invalid heading or speed and time inputs give
        a single row of NaNs.

    Notes
    -----
    The hull covers every time from zero to the horizon. Recompute it
    if either heading, either speed interval or the horizon changes.
    """
    if (
        not math.isfinite(a_heading)
        or not math.isfinite(b_heading)
        or not _lateral_parameters_within_numerical_range(a_speed_kt, b_speed_kt, speed_diff_kt, projection_time_s)
    ):
        return np.full((1, 2), np.nan)
    a_min, a_max = speed_bounds_mps(a_speed_kt, speed_diff_kt)
    b_min, b_max = speed_bounds_mps(b_speed_kt, speed_diff_kt)
    return _straight_displacement_hull(a_heading, a_min, a_max, b_heading, b_min, b_max, projection_time_s)


@numba.njit(cache=True, fastmath=False)
def _straight_displacement_hull(
    a_heading: float,
    a_min: float,
    a_max: float,
    b_heading: float,
    b_min: float,
    b_max: float,
    projection_time_s: float,
) -> NDArray[np.float64]:
    """Hull for independent m/s intervals. The origin includes all times up to the horizon."""
    reachable_points = _speed_rectangle_corner_points(
        base=np.zeros(2, dtype=np.float64),
        a_basis=projection_time_s * heading_to_unit_vector(a_heading),
        a_min_speed=a_min,
        a_max_speed=a_max,
        b_basis=projection_time_s * heading_to_unit_vector(b_heading),
        b_min_speed=b_min,
        b_max_speed=b_max,
        include_origin=True,
    )
    return small_convex_hull(reachable_points)


@numba.njit(cache=True, fastmath=False)
def _straight_hull_projection_interval(
    relative_position_m: NDArray[np.float64],
    displacement_hull: NDArray[np.float64],
    separation_threshold_m: float,
    projection_time_s: float,
) -> tuple[bool, float, float]:
    """Validate and project a Cartesian straight-flight displacement hull.

    The hull contains the origin and the horizon's reachable speed corners, in
    metres. The relative position is A minus B in the same frame. Both the legacy
    geographic adapter and independent-speed heading queries use this calculation.
    An unverified time makes the diagnostics unavailable and cannot certify safety.
    """
    if not _scalar_within_numerical_range(projection_time_s) or displacement_hull.shape[0] == 0:
        return False, math.nan, math.nan
    hull_travel_m = 0.0
    for vertex in displacement_hull:
        radius_m = math.hypot(vertex[0], vertex[1])
        if not math.isfinite(radius_m):
            return False, math.nan, math.nan
        hull_travel_m = max(hull_travel_m, radius_m)
    if not _geometry_within_numerical_domain(relative_position_m, hull_travel_m, separation_threshold_m):
        return False, math.nan, math.nan

    closest_vec, _, left, right, fraction = _project_point_on_convex_polygon(-relative_position_m, displacement_hull)
    rel_after = relative_position_m + closest_vec
    min_distance_m = float(np.linalg.norm(rel_after))
    closest_time_s = math.nan
    if left >= 0:
        a, b = displacement_hull[left], displacement_hull[right]
        a_is_origin = a[0] == 0.0 and a[1] == 0.0
        b_is_origin = b[0] == 0.0 and b[1] == 0.0
        # Keep the actual segment projection rather than reconstructing its ray
        # from rounded coordinates. A radial boundary gives its elapsed fraction;
        # a nonradial boundary consists of horizon-time speed combinations.
        if left == right:
            closest_time_s = 0.0 if a_is_origin else projection_time_s
        elif a_is_origin:
            closest_time_s = fraction * projection_time_s
        elif b_is_origin:
            closest_time_s = (1.0 - fraction) * projection_time_s
        else:
            _, exponent = math.frexp(max(abs(a[0]), abs(a[1]), abs(b[0]), abs(b[1])))
            cross = _difference_of_products(
                math.ldexp(a[0], -exponent),
                math.ldexp(b[1], -exponent),
                math.ldexp(a[1], -exponent),
                math.ldexp(b[0], -exponent),
            )
            if math.isfinite(cross) and cross != 0.0:
                closest_time_s = projection_time_s
    if not math.isfinite(closest_time_s):
        closest_time_s = _closest_time_from_projection(closest_vec, displacement_hull, projection_time_s)
    if not math.isfinite(min_distance_m) or not math.isfinite(closest_time_s):
        return False, math.nan, math.nan
    return min_distance_m >= separation_threshold_m + TURN_CERT_FP_GUARD_M, min_distance_m, closest_time_s


@numba.njit(cache=True, fastmath=False)
def catch_up_projection_interval(
    a_lat: float,
    a_lon: float,
    a_heading: float,
    a_speed_kt: float,
    b_lat: float,
    b_lon: float,
    b_heading: float,
    b_speed_kt: float,
    separation_threshold_m: float,
    speed_diff_kt: float,
    projection_time_s: float,
    rel_pos_override: NDArray[np.floating | np.integer] | None = None,
    velocity_hull: NDArray[np.float64] | None = None,
) -> tuple[bool, float, float]:
    """Check horizontal separation throughout a fixed-heading encounter.

    Parameters
    ----------
    a_lat, a_lon, b_lat, b_lon : float
        Latitude and longitude of each aircraft in degrees.
    a_heading, b_heading : float
        Headings in degrees clockwise from north.
    a_speed_kt, b_speed_kt : float
        Nominal speeds in knots.
    separation_threshold_m : float
        Required horizontal separation in metres.
    speed_diff_kt : float
        Symmetric speed allowance in knots for each aircraft.
    projection_time_s : float
        Projection horizon in seconds.
    rel_pos_override : numpy.ndarray, optional
        A minus B in metres (east, north). Overrides the geographic positions.
    velocity_hull : numpy.ndarray, optional
        Relative displacements in metres from ``compute_relative_velocity_hull``.
        The solver relies on the caller to supply the matching hull.

    Returns
    -------
    is_separated : bool
        Whether the computed lower bound meets the guarded threshold.
    min_distance_m : float
        Minimum distance to the displacement hull in metres. A numerical
        fallback can give a conservative distance that no trajectory attains.
    closest_time_s : float
        Time of closest approach on the computed hull. Separation can
        be lost earlier. Outside the supported range or when the time
        cannot be verified, the result is (False, NaN, NaN).
    """
    if not math.isfinite(a_heading) or not math.isfinite(b_heading):
        return False, math.nan, math.nan
    if rel_pos_override is None:
        rel_pos0 = -latlon_to_local_xy(b_lat, b_lon, ref_lat=a_lat, ref_lon=a_lon)
    else:
        rel_pos0 = np.asarray(rel_pos_override, dtype=np.float64)

    if not _lateral_parameters_within_numerical_range(
        a_speed_kt, b_speed_kt, speed_diff_kt, projection_time_s, separation_threshold_m
    ):
        return False, math.nan, math.nan
    # A cached hull only records relative travel. Nearly equal displacements
    # can cancel even when the individual lengths exceed the numerical limit.
    a_min, a_max = speed_bounds_mps(a_speed_kt, speed_diff_kt)
    b_min, b_max = speed_bounds_mps(b_speed_kt, speed_diff_kt)
    if not _scalar_within_numerical_range(a_max + b_max):
        return False, math.nan, math.nan
    travel_m = (a_max + b_max) * projection_time_s
    if not _geometry_within_numerical_domain(rel_pos0, travel_m, separation_threshold_m):
        return False, math.nan, math.nan
    if velocity_hull is None:
        hull = _straight_displacement_hull(a_heading, a_min, a_max, b_heading, b_min, b_max, projection_time_s)
    else:
        hull = np.asarray(velocity_hull, dtype=np.float64)

    return _straight_hull_projection_interval(rel_pos0, hull, separation_threshold_m, projection_time_s)


@numba.njit(cache=True, fastmath=True)
def _turn_displacement_basis(
    heading0_deg: float,
    target_heading_deg: float,
    turn_rate_deg_sec: float,
    t_s: float,
) -> NDArray[np.float64]:
    """Evaluate one displacement for the pointwise analysis and plotting tools."""
    return displacement_basis(prepare_turn(heading0_deg, target_heading_deg, turn_rate_deg_sec), t_s)


@numba.njit(cache=True, fastmath=True)
def _relative_position_corners_at_time(
    rel_pos0: NDArray[np.float64],
    a: Motion,
    b: Motion,
    t_s: float,
) -> NDArray[np.float64]:
    """Build the four speed corners at a single time `t_s`, retaining their order.

    With fixed turn-rate profiles, each aircraft position is linear in its constant
    speed. The relative position set is therefore the affine image of a speed rectangle,
    i.e. a segment or parallelogram represented by up to four corner points.

    Returns
    -------
    np.ndarray
        Four speed corners, including duplicates or collinear points.
    """
    return _speed_rectangle_corner_points(
        base=rel_pos0,
        a_basis=displacement_basis(a.turn, t_s),
        a_min_speed=a.min_mps,
        a_max_speed=a.max_mps,
        b_basis=displacement_basis(b.turn, t_s),
        b_min_speed=b.min_mps,
        b_max_speed=b.max_mps,
        include_origin=False,
    )


@numba.njit(cache=True, fastmath=True)
def _relative_position_hull_at_time(
    rel_pos0: NDArray[np.float64], a: Motion, b: Motion, t_s: float
) -> NDArray[np.float64]:
    """Fixed-time hull with duplicate and collinear corners removed."""
    return small_convex_hull(_relative_position_corners_at_time(rel_pos0, a, b, t_s))


@numba.njit(cache=True, fastmath=True)
def _sample_relative_hull_at_time(
    rel_pos0: NDArray[np.float64],
    a: Motion,
    b: Motion,
    t_s: float,
) -> tuple[float, NDArray[np.float64], NDArray[np.float64]]:
    """Retain the corners and closest point for interval certification."""
    points = _relative_position_corners_at_time(rel_pos0, a, b, t_s)
    closest, distance = closest_point_on_convex_polygon(np.zeros(2), small_convex_hull(points))
    return distance, points, closest


@numba.njit(cache=True, fastmath=True)
def _min_distance_to_relative_hull_at_time(
    rel_pos0: NDArray[np.float64],
    a_heading0_deg: float,
    a_target_heading_deg: float,
    a_turn_rate_deg_sec: float,
    a_min_speed_mps: float,
    a_max_speed_mps: float,
    b_heading0_deg: float,
    b_target_heading_deg: float,
    b_turn_rate_deg_sec: float,
    b_min_speed_mps: float,
    b_max_speed_mps: float,
    t_s: float,
) -> float:
    """Evaluate one constant-speed hull with scalar inputs from Python.

    Keep preparation inside the compiled call for isolated samples. Sweeps
    over a time grid reuse the motions in _sample_relative_hull_at_time.
    """
    a = motion_from_mps(a_heading0_deg, a_target_heading_deg, a_turn_rate_deg_sec, a_min_speed_mps, a_max_speed_mps)
    b = motion_from_mps(b_heading0_deg, b_target_heading_deg, b_turn_rate_deg_sec, b_min_speed_mps, b_max_speed_mps)
    return _sample_relative_hull_at_time(rel_pos0, a, b, t_s)[0]


@numba.njit(cache=True, fastmath=False)
def _interval_directional_lower_bound(
    rel_pos0: NDArray[np.float64],
    a_heading0_deg: float,
    a_target_heading_deg: float,
    a_turn_rate_deg_sec: float,
    a_min_speed_mps: float,
    a_max_speed_mps: float,
    b_heading0_deg: float,
    b_target_heading_deg: float,
    b_turn_rate_deg_sec: float,
    b_min_speed_mps: float,
    b_max_speed_mps: float,
    left_s: float,
    right_s: float,
    required_m: float,
    include_hull: bool = True,
) -> float:
    """Certify a whole interval using fixed directions and projected velocities.

    Each speed corner has q(t) >= max(q(a)+m*(t-a), q(b)-M*(b-t)),
    where m and M bound its projected derivative throughout the interval.
    The minimum over corners also bounds every convex combination. Candidate
    directions come from the two endpoint hulls and their combined hull.
    Direction selection need not be exact: validity follows from evaluating
    all four corners along the same fixed direction, normalised to unit length.

    Stop once required_m is reached. Passing infinity evaluates all directions.
    The caller applies the deviation envelope and numerical comparison margin.
    """
    a = motion_from_mps(a_heading0_deg, a_target_heading_deg, a_turn_rate_deg_sec, a_min_speed_mps, a_max_speed_mps)
    b = motion_from_mps(b_heading0_deg, b_target_heading_deg, b_turn_rate_deg_sec, b_min_speed_mps, b_max_speed_mps)
    points = np.empty((2, 4, 2))
    closest_points = np.empty((2, 2))
    for index, t_s in enumerate((left_s, right_s)):
        _, points[index], closest_points[index] = _sample_relative_hull_at_time(rel_pos0, a, b, t_s)
    return _directional_lower_bound_from_samples(
        points, closest_points, a, b, left_s, right_s, required_m, include_hull
    )


@numba.njit(cache=True, fastmath=True)
def _catch_up_projection_interval_with_turns_local(
    rel_pos0: NDArray[np.float64],
    a_heading0_deg: float,
    a_target_heading_deg: float,
    a_speed_kt: float,
    a_turn_rate_deg_sec: float,
    b_heading0_deg: float,
    b_target_heading_deg: float,
    b_speed_kt: float,
    b_turn_rate_deg_sec: float,
    separation_threshold_m: float,
    speed_diff_kt: float,
    projection_time_s: float,
    use_interval_local_lipschitz: bool = TURN_USE_INTERVAL_LOCAL_LIPSCHITZ_DEFAULT,
    turn_speed_schedule_uncertainty_kt: float = TURN_SPEED_SCHEDULE_UNCERTAINTY_KT_DEFAULT,
    min_cert_interval_s: float = TURN_TIME_CERT_MIN_INTERVAL_S,
    eta_const_m: float = 0.0,
    eta_rate_mps: float = 0.0,
    turn_delay_max_s: float = 0.0,
    turn_rate_error_max: float = 0.0,
    directional_mode: int = 2,
    diagnostic_out: NDArray[np.float64] | None = None,
) -> tuple[bool, float, float]:
    """Check a pair in local coordinates.

    For verification and timing, directional_mode selects the scalar bound
    alone (0), adds endpoint directions (1) or also tests the combined hull (2).
    diagnostic_out optionally receives [kind, left_s, right_s]. Codes distinguish
    a straight minimum, a sampled minimum, an interval bound and unavailable
    diagnostics. The legacy return tuple remains unchanged.
    """
    if diagnostic_out is not None and diagnostic_out.size < 3:
        raise ValueError("diagnostic_out must contain at least three elements")
    _record_solver_diagnostic(diagnostic_out, DIAGNOSTIC_UNAVAILABLE, math.nan, math.nan)
    bounds = _prepare_deviation_bounds(
        eta_const_m, eta_rate_mps, turn_speed_schedule_uncertainty_kt, turn_delay_max_s, turn_rate_error_max
    )
    turn_a = prepare_turn(a_heading0_deg, a_target_heading_deg, a_turn_rate_deg_sec)
    turn_b = prepare_turn(b_heading0_deg, b_target_heading_deg, b_turn_rate_deg_sec)
    if not _lateral_parameters_within_numerical_range(
        a_speed_kt, b_speed_kt, speed_diff_kt, projection_time_s, separation_threshold_m
    ) or not _scalar_within_numerical_range(min_cert_interval_s):
        return False, math.nan, math.nan

    return _solve_turns(
        rel_pos0,
        motion_from_knots(turn_a, a_speed_kt, speed_diff_kt),
        motion_from_knots(turn_b, b_speed_kt, speed_diff_kt),
        separation_threshold_m,
        np.float64(projection_time_s),
        use_interval_local_lipschitz,
        bounds,
        min_cert_interval_s,
        directional_mode,
        diagnostic_out,
        extra_splits=0,
    )


@numba.njit(cache=True, fastmath=True)
def _solve_turns(
    rel_pos0: NDArray[np.float64],
    a: Motion,
    b: Motion,
    separation_threshold_m: float,
    projection_time_s: float,
    use_interval_local_lipschitz: bool,
    bounds: DeviationBounds,
    min_cert_interval_s: float,
    directional_mode: int,
    diagnostic_out: NDArray[np.float64] | None,
    extra_splits: int,
) -> tuple[bool, float, float]:
    """Check the prepared pair over the whole horizon, using metres and seconds.

    Callers validate their input model and initialise the optional diagnostic
    buffer to unavailable. The sum of the maximum speeds bounds the closing
    rate globally. The interval calculation tightens this using both turns.
    """
    global_lipschitz_mps = a.max_mps + b.max_mps
    if not _scalar_within_numerical_range(projection_time_s) or not _scalar_within_numerical_range(
        global_lipschitz_mps
    ):
        return False, math.nan, math.nan
    if not _geometry_within_numerical_domain(
        rel_pos0, global_lipschitz_mps * projection_time_s, separation_threshold_m + bounds.eta_const_m
    ):
        return False, math.nan, math.nan

    # Constant and linear envelope terms apply to straight motion too, so the exact
    # straight delegation is only taken when no envelope is configured. The turn-only
    # envelope terms vanish without an instructed turn.
    if a.turn.angle_deg == 0.0 and b.turn.angle_deg == 0.0 and bounds.eta_const_m <= 0.0 and bounds.eta_rate_mps <= 0.0:
        hull = _straight_displacement_hull(
            a.turn.target_deg,
            a.min_mps,
            a.max_mps,
            b.turn.target_deg,
            b.min_mps,
            b.max_mps,
            projection_time_s,
        )
        result = _straight_hull_projection_interval(rel_pos0, hull, separation_threshold_m, projection_time_s)
        if _scalar_within_numerical_range(result[1]) and _scalar_within_numerical_range(result[2]):
            _record_solver_diagnostic(diagnostic_out, DIAGNOSTIC_STRAIGHT_MINIMUM, result[2], result[2])
        return result

    has_envelope = bounds != NO_DEVIATION

    if projection_time_s <= 0.0:
        min_dist_now = float(np.linalg.norm(rel_pos0))
        _record_solver_diagnostic(diagnostic_out, DIAGNOSTIC_SAMPLED_MINIMUM, 0.0, 0.0)
        return min_dist_now >= separation_threshold_m + bounds.eta_const_m + TURN_CERT_FP_GUARD_M, min_dist_now, 0.0

    if min_cert_interval_s <= 0.0:
        min_cert_interval_s = TURN_TIME_CERT_MIN_INTERVAL_S

    # Always check the horizon endpoints explicitly before doing any interval logic.
    # At t = 0 only the constant envelope term is active.
    start_dist_m = float(np.linalg.norm(rel_pos0))
    if start_dist_m < separation_threshold_m + bounds.eta_const_m:
        _record_solver_diagnostic(diagnostic_out, DIAGNOSTIC_SAMPLED_MINIMUM, 0.0, 0.0)
        return False, start_dist_m, 0.0

    end_dist_m, end_points, end_closest = _sample_relative_hull_at_time(rel_pos0, a, b, projection_time_s)

    # The closest sample need not be the one that fails an increasing threshold.
    best_sample_dist_m = start_dist_m
    best_sample_time_s = 0.0
    if end_dist_m < best_sample_dist_m:
        best_sample_dist_m = end_dist_m
        best_sample_time_s = projection_time_s

    eta_horizon_m = _deviation_envelope_m(projection_time_s, a, b, bounds) if has_envelope else 0.0
    if not _geometry_within_numerical_domain(
        rel_pos0, global_lipschitz_mps * projection_time_s, separation_threshold_m + eta_horizon_m
    ):
        return False, math.nan, math.nan
    if not _scalar_within_numerical_range(end_dist_m):
        return False, math.nan, math.nan
    if end_dist_m < separation_threshold_m + eta_horizon_m + TURN_CERT_FP_GUARD_M:
        _record_solver_diagnostic(diagnostic_out, DIAGNOSTIC_SAMPLED_MINIMUM, best_sample_time_s, best_sample_time_s)
        return False, best_sample_dist_m, best_sample_time_s

    initial_lipschitz_mps = (
        _interval_local_lipschitz_mps(a, b, 0.0, projection_time_s, global_lipschitz_mps)
        if use_interval_local_lipschitz
        else global_lipschitz_mps
    )
    initial_lower_bound_m = _interval_distance_lower_bound(
        start_dist_m, end_dist_m, initial_lipschitz_mps, projection_time_s
    )
    if initial_lower_bound_m >= separation_threshold_m + eta_horizon_m + TURN_CERT_FP_GUARD_M:
        _record_solver_diagnostic(diagnostic_out, DIAGNOSTIC_SAMPLED_MINIMUM, best_sample_time_s, best_sample_time_s)
        return True, best_sample_dist_m, best_sample_time_s

    # Each extra bisection can add one pending sibling in a depth-first search.
    stack_capacity = 4 + extra_splits
    span_s = projection_time_s
    while span_s > min_cert_interval_s:
        stack_capacity += 1
        span_s *= 0.5

    # Each interval inherits the envelope at its right endpoint. Monotonicity
    # makes this an upper bound over the interval, including after subdivision.
    intervals = np.empty((stack_capacity, 5))
    point_stack = np.empty((stack_capacity, 2, 4, 2))
    closest_stack = np.empty((stack_capacity, 2, 2))
    intervals[0] = 0.0, projection_time_s, start_dist_m, end_dist_m, eta_horizon_m
    point_stack[0, 0] = rel_pos0
    point_stack[0, 1] = end_points
    closest_stack[0, 0] = rel_pos0
    closest_stack[0, 1] = end_closest
    top = 1

    # If subdivision stops before separation is confirmed, report the
    # smallest interval bound. The sample distances may all be much larger.
    most_critical_lower_bound_m = initial_lower_bound_m
    most_critical_time_s = 0.5 * projection_time_s
    most_critical_left_s = 0.0
    most_critical_right_s = projection_time_s

    while top > 0:
        top -= 1
        left_t_s, right_t_s = intervals[top, 0], intervals[top, 1]
        left_dist_m, right_dist_m = intervals[top, 2], intervals[top, 3]
        interval_eta_m = intervals[top, 4]
        interval_points = point_stack[top]
        interval_closest = closest_stack[top]
        dt_s = right_t_s - left_t_s
        if left_t_s == 0.0 and right_t_s == projection_time_s:
            interval_lower_bound_m = initial_lower_bound_m
        else:
            interval_lipschitz_mps = (
                _interval_local_lipschitz_mps(a, b, left_t_s, right_t_s, global_lipschitz_mps)
                if use_interval_local_lipschitz
                else global_lipschitz_mps
            )
            interval_lower_bound_m = _interval_distance_lower_bound(
                left_dist_m, right_dist_m, interval_lipschitz_mps, dt_s
            )
        if interval_lower_bound_m < most_critical_lower_bound_m:
            most_critical_lower_bound_m = interval_lower_bound_m
            most_critical_time_s = 0.5 * (left_t_s + right_t_s)
            most_critical_left_s = left_t_s
            most_critical_right_s = right_t_s

        if interval_lower_bound_m >= separation_threshold_m + interval_eta_m + TURN_CERT_FP_GUARD_M:
            continue

        if directional_mode:
            directional_lower_bound_m = _directional_lower_bound_from_samples(
                interval_points,
                interval_closest,
                a,
                b,
                left_t_s,
                right_t_s,
                separation_threshold_m + interval_eta_m + TURN_CERT_FP_GUARD_M,
                directional_mode >= 2,
            )
            if directional_lower_bound_m >= separation_threshold_m + interval_eta_m + TURN_CERT_FP_GUARD_M:
                continue

        at_limit = dt_s <= min_cert_interval_s
        if at_limit and extra_splits == 0:
            if best_sample_dist_m < separation_threshold_m:
                _record_solver_diagnostic(
                    diagnostic_out, DIAGNOSTIC_SAMPLED_MINIMUM, best_sample_time_s, best_sample_time_s
                )
                return False, best_sample_dist_m, best_sample_time_s
            _record_solver_diagnostic(
                diagnostic_out, DIAGNOSTIC_INTERVAL_BOUND, most_critical_left_s, most_critical_right_s
            )
            return False, most_critical_lower_bound_m, most_critical_time_s

        if at_limit:
            extra_splits -= 1

        # Both children inherit the same midpoint sample.
        mid_t_s = 0.5 * (left_t_s + right_t_s)
        if not left_t_s < mid_t_s < right_t_s:
            # Timestamp spacing can exceed the stopping width. Repeating this split
            # would not shrink a child and could overrun the fixed-depth stack.
            _record_solver_diagnostic(
                diagnostic_out, DIAGNOSTIC_INTERVAL_BOUND, most_critical_left_s, most_critical_right_s
            )
            return False, most_critical_lower_bound_m, math.nan
        mid_dist_m, mid_points, mid_closest = _sample_relative_hull_at_time(rel_pos0, a, b, mid_t_s)
        if mid_dist_m < best_sample_dist_m:
            best_sample_dist_m = mid_dist_m
            best_sample_time_s = mid_t_s

        mid_eta_m = _deviation_envelope_m(mid_t_s, a, b, bounds) if has_envelope else 0.0
        if mid_dist_m < separation_threshold_m + mid_eta_m:
            _record_solver_diagnostic(
                diagnostic_out, DIAGNOSTIC_SAMPLED_MINIMUM, best_sample_time_s, best_sample_time_s
            )
            return False, best_sample_dist_m, best_sample_time_s

        # Save the left child first, then reuse the parent slot for the right
        # child. Its right endpoint and envelope are unchanged.
        intervals[top + 1] = left_t_s, mid_t_s, left_dist_m, mid_dist_m, mid_eta_m
        point_stack[top + 1, 0], point_stack[top + 1, 1] = interval_points[0], mid_points
        closest_stack[top + 1, 0], closest_stack[top + 1, 1] = interval_closest[0], mid_closest
        intervals[top, 0] = mid_t_s
        intervals[top, 2] = mid_dist_m
        point_stack[top, 0] = mid_points
        closest_stack[top, 0] = mid_closest
        top += 2

    _record_solver_diagnostic(diagnostic_out, DIAGNOSTIC_SAMPLED_MINIMUM, best_sample_time_s, best_sample_time_s)
    return True, best_sample_dist_m, best_sample_time_s


class TurnInputs(TypedDict):
    """Required keyword inputs to the geographic turn-aware projection."""

    a_lat: float
    a_lon: float
    a_heading0_deg: float
    a_target_heading_deg: float
    a_speed_kt: float
    a_turn_rate_deg_sec: float
    b_lat: float
    b_lon: float
    b_heading0_deg: float
    b_target_heading_deg: float
    b_speed_kt: float
    b_turn_rate_deg_sec: float
    separation_threshold_m: float
    speed_diff_kt: float
    projection_time_s: float


@numba.njit(cache=True, fastmath=True)
def catch_up_projection_interval_with_turns(
    a_lat: float,
    a_lon: float,
    a_heading0_deg: float,
    a_target_heading_deg: float,
    a_speed_kt: float,
    a_turn_rate_deg_sec: float,
    b_lat: float,
    b_lon: float,
    b_heading0_deg: float,
    b_target_heading_deg: float,
    b_speed_kt: float,
    b_turn_rate_deg_sec: float,
    separation_threshold_m: float,
    speed_diff_kt: float,
    projection_time_s: float,
    use_interval_local_lipschitz: bool = TURN_USE_INTERVAL_LOCAL_LIPSCHITZ_DEFAULT,
    turn_speed_schedule_uncertainty_kt: float = TURN_SPEED_SCHEDULE_UNCERTAINTY_KT_DEFAULT,
    eta_const_m: float = 0.0,
    eta_rate_mps: float = 0.0,
    turn_delay_max_s: float = 0.0,
    turn_rate_error_max: float = 0.0,
) -> tuple[bool, float, float]:
    """Check horizontal separation when each aircraft may execute one turn.

    By default each aircraft has a single unknown speed for the whole
    horizon. The optional allowances cover specific deviations. Use
    ``HeadingPair`` for speeds varying freely within the declared intervals.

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
    separation_threshold_m : float
        Required spacing in metres.
    speed_diff_kt : float
        Symmetric speed uncertainty in knots.
    projection_time_s : float
        Total projection horizon in seconds.
    use_interval_local_lipschitz : bool, optional
        If True, use the tighter interval-local Lipschitz bound derived from the
        instructed heading profiles. If False, use the simpler global bound
        `a_max + b_max`. Directional certification is applied after either scalar
        bound fails.
    turn_speed_schedule_uncertainty_kt : float, optional
        Maximum deviation during the executed turn, in knots, from the one
        constant speed flown before and after it. All speeds must lie in
        the declared interval. Zero requires a constant speed throughout.
    eta_const_m : float, optional
        Constant deviation-envelope term in metres, covering a bounded
        relative-position estimation error.
    eta_rate_mps : float, optional
        Linear deviation-envelope rate in metres per second. A differential wind bound
        contributes its magnitude directly. A direction error bounded at every
        instant by `eps_i` radians contributes `s_i_max * eps_i` per aircraft.
        An initial heading error alone can reverse a near-180-degree turn.
    turn_delay_max_s : float, optional
        Deviation-envelope bound on turn-initiation delay in seconds.
    turn_rate_error_max : float, optional
        Deviation-envelope bound on the relative turn-rate error, as a fraction
        strictly below one.

    Returns
    -------
    is_separated : bool
        Whether the interval checks cover the whole horizon, including
        any declared deviations.
    min_distance_m : float
        Straight-hull minimum, smallest sampled distance or an interval
        bound, in metres, before the deviation allowances.
    closest_time_s : float
        Time of the straight minimum or sample in seconds. At the subdivision
        limit an interval bound is paired with the interval midpoint, which
        need not minimise distance. If the midpoint cannot be represented
        between consecutive timestamps, the time is NaN.

    Raises
    ------
    ValueError
        If a heading or rate is non-finite, a changed heading has zero
        turn rate or a deviation bound is invalid.

    Notes
    -----
    The solver bounds each interval using the speed of the hull corners
    and fixed separating directions. If subdivision reaches the stopping
    width without certifying the interval, the decision is False.
    """
    rel_pos0 = -latlon_to_local_xy(b_lat, b_lon, ref_lat=a_lat, ref_lon=a_lon)
    return _catch_up_projection_interval_with_turns_local(
        rel_pos0=rel_pos0,
        a_heading0_deg=a_heading0_deg,
        a_target_heading_deg=a_target_heading_deg,
        a_speed_kt=a_speed_kt,
        a_turn_rate_deg_sec=a_turn_rate_deg_sec,
        b_heading0_deg=b_heading0_deg,
        b_target_heading_deg=b_target_heading_deg,
        b_speed_kt=b_speed_kt,
        b_turn_rate_deg_sec=b_turn_rate_deg_sec,
        separation_threshold_m=np.float64(separation_threshold_m),
        speed_diff_kt=speed_diff_kt,
        projection_time_s=np.float64(projection_time_s),
        use_interval_local_lipschitz=use_interval_local_lipschitz,
        turn_speed_schedule_uncertainty_kt=turn_speed_schedule_uncertainty_kt,
        min_cert_interval_s=TURN_TIME_CERT_MIN_INTERVAL_S,
        eta_const_m=np.float64(eta_const_m),
        eta_rate_mps=np.float64(eta_rate_mps),
        turn_delay_max_s=np.float64(turn_delay_max_s),
        turn_rate_error_max=np.float64(turn_rate_error_max),
    )
