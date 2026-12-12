"""Continuous-time lateral separation under bounded speed uncertainty.

The straight-heading solver projects onto one displacement hull over the full
horizon. The turn-aware solver constructs fixed-time relative-position hulls and
certifies the intervals between samples. Each aircraft may make one fixed-rate
shortest turn, then continue on its target heading. These low-level functions use
constant speeds during turns; the heading interface adds envelopes for bounded
speed variation. See docs/motion-models.md for interface assumptions and limits.

The derivation below uses exact real arithmetic. The implementation uses floating
point and a comparison margin, TURN_CERT_FP_GUARD_M. That margin is not a proved
error bound for the complete calculation. A False result can mean a separation
loss or an interval that could not be certified; it does not establish a conflict.

Straight-heading geometry
-------------------------
In local east/north coordinates, let r_0 = p_A(0) - p_B(0), with speeds in closed
intervals [s_A^-, s_A^+] and [s_B^-, s_B^+]. For fixed unit headings u_A and u_B,

    r(t) = r_0 + t (s_A u_A - s_B u_B).

The relative-velocity set is the affine image of the speed rectangle:

    V = {s_A u_A - s_B u_B : s_A in [s_A^-, s_A^+], s_B in [s_B^-, s_B^+]}.

Its four speed-corner velocities v_i determine the full displacement set:

    S(T) = {t v : t in [0, T], v in V} = conv({0} union {T v_i}).

Convexity of V gives the second equality. Projecting -r_0 onto S(T) therefore
finds the worst-case separation over every admissible speed pair and time:

    d_* = min_{d in S(T)} ||r_0 + d||.

The same reachable set covers measurable time-varying speeds within the fixed
bounds: at each time, their average speeds lie in those intervals. The helper
_closest_time_from_projection recovers a time from the displacement geometry
when that recovery is numerically available.

One fixed-rate turn, then straight
---------------------------------
For initial heading h_0, target h_T and nonzero rate magnitude omega, the turn
lasts tau = |Delta h| / omega. The shortest signed heading change determines its
direction. Equal headings give straight flight regardless of the supplied rate;
a nonzero heading change requires a nonzero rate.

With u(h) = (sin h, cos h), position at a fixed speed s is

    p(t; s) = p(0) + s b(t),
    b(t) = integral_0^t u(h(xi)) d xi.

The heading changes linearly during the turn and stays fixed afterwards.
_turn_displacement_basis integrates the rotating unit vector analytically,
then adds (t - tau) u(h_T) after the turn. Position is affine in speed, so the
relative-position set at a chosen time is

    R(t) = r_0 + {s_A b_A(t) - s_B b_B(t)
                 : s_A in [s_A^-, s_A^+], s_B in [s_B^-, s_B^+]}.

This is a point, segment or parallelogram described by four speed corners.
Projecting the origin onto it gives d(t) = dist(0, R(t)). Continuous-time
certification must then bound d_* = min_{t in [0, T]} d(t).

Interval certificates
---------------------
Each corner trajectory has velocity s_A u_A(t) - s_B u_B(t). A valid Lipschitz
constant for d(t) on I = [t_0, t_1] is

    L_I = sup_{t in I} max_i ||s_A u_A(t) - s_B u_B(t)||.

The hull cannot move faster in Hausdorff distance than its fastest corner, and
distance to a set is 1-Lipschitz in that distance. The global bound
s_A^+ + s_B^+ is also valid and remains available for scalar ablations.

For a speed-corner pair and relative heading delta(t),

    ||s_A u_A(t) - s_B u_B(t)||^2
        = s_A^2 + s_B^2 - 2 s_A s_B cos(delta(t)).

Between turn-completion events delta(t) is linear. Its maximum relative speed
occurs at an endpoint or an anti-parallel crossing, delta(t) = (2k + 1) pi.
_interval_local_lipschitz_mps checks these candidates on each piece.

Given endpoint distances d_0 and d_1, every time in the interval satisfies

    d(t) >= (d_0 + d_1 - L_I (t_1 - t_0)) / 2.

If this lower bound reaches the required separation, it certifies the interval.
Otherwise the solver tests fixed separating directions obtained from the endpoint
hulls and their combined hull. For each speed corner, its projection q(t) obeys

    q(t) >= max(q(t_0) + m (t - t_0), q(t_1) - M (t_1 - t)),

where m and M bound its projected velocity. The minimum over all four corners
also bounds every convex combination. A direction whose bound reaches the
threshold therefore certifies the entire reachable hull over the interval.
_directional_lower_bound_from_samples reuses the cached endpoint geometry.

The search starts with [0, T]. When neither certificate succeeds, it samples the
midpoint and subdivides. A sampled distance below the threshold rejects the
query immediately. An interval still uncertified at the minimum width also
returns False. Deviation envelopes inflate the threshold; their nondecreasing
bounds are evaluated at the right endpoint to cover the whole interval.

Numerical geometry and diagnostics
----------------------------------
_speed_rectangle_corner_points constructs the shared affine geometry. Both
convex_hull and its small_convex_hull alias use the same monotone-chain builder
with filtered orientation predicates and exact expansion arithmetic for uncertain
signs. If an orientation cannot be resolved, the builder returns an enclosing
rectangle. Its distance can underestimate the true hull distance, preserving the
conservative direction of the geometric check.

In turning cases, min_distance_m and closest_time_s describe a sampled minimum
or an interval bound encountered during certification, not necessarily the global
closest approach. Unavailable times are NaN. The straight result can also carry a
conservative distance after the enclosing-rectangle fallback. Callers requiring
explicit diagnostic kinds should use the heading interface.
"""

import math
from typing import TypedDict

import numba
import numpy as np
from numpy.typing import NDArray

from geometric_safety._numeric import _difference_of_products
from geometric_safety.util import (
    DEG_TO_RAD,
    KT_TO_MPS,
    _project_point_on_convex_polygon,
    clip_value,
    closest_point_on_convex_polygon,
    convex_hull,
    heading_to_unit_vector,
    latlon_to_local_xy,
    shortest_turn_parameters,
    small_convex_hull,
    speed_bounds_mps,
)

# The adaptive certifier stops subdividing once an interval is this short. We use 3 s
# because radar updates arrive every 6 s in practice, so certifying below half a scan
# interval is usually a good speed/precision balance.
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

# Optional robustness assumption for the turn-aware solver: during an active turn, an
# aircraft may vary its instantaneous speed within `nominal +/- this value` even though
# the core reachable-set model still uses one constant speed over the horizon. The code
# converts this to a conservative additive separation buffer and keeps it disabled by
# default.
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
    closest_vec : np.ndarray
        A point in the reachable displacement set (on or inside the hull).
    hull : np.ndarray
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
) -> np.ndarray:
    """
    Build the straight-line reachable relative-displacement hull over the projection window.

    Parameters
    ----------
    a_heading / b_heading: float
        Headings of aircraft A and B in degrees.
    a_speed_kt / b_speed_kt: float
        Nominal speeds in knots.
    speed_diff_kt: float
        Symmetric speed uncertainty used for both aircraft.
    projection_time_s: float
        Projection horizon in seconds.

    Returns
    -------
    np.ndarray
        Convex hull vertices spanning all admissible relative displacements in `[0, T]`.

    Notes
    -----
    The returned hull is `conv({0} U {T v_i})`, not just the outer velocity polygon
    scaled by `T`. Including the origin makes the hull represent all intermediate times
    in one object rather than only the exact-time slice at `t = T`.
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
    rel_pos_override: np.ndarray | None = None,
    velocity_hull: np.ndarray | None = None,
) -> tuple[bool, float, float]:
    """
    Evaluate straight-line horizontal separation over a finite projection horizon.

    Parameters
    ----------
    a_lat / a_lon: float
        Aircraft A latitude/longitude in degrees.
    a_heading: float
        Aircraft A heading in degrees.
    a_speed_kt: float
        Aircraft A nominal speed in knots.
    b_lat / b_lon: float
        Aircraft B latitude/longitude in degrees.
    b_heading: float
        Aircraft B heading in degrees.
    b_speed_kt: float
        Aircraft B nominal speed in knots.
    separation_threshold_m: float
        Required spacing (metres).
    speed_diff_kt: float
        Speed uncertainty (knots) applied symmetrically.
    projection_time_s: float
        Projection horizon in seconds.
    rel_pos_override: np.ndarray | None
        A minus B in metres (east, north). Overrides the geographic positions.
    velocity_hull: np.ndarray | None
        Relative-displacement hull in metres from compute_relative_velocity_hull.
        It must cover the same headings, speed bounds and horizon, including
        the origin. The solver uses it without checking those inputs match.

    Returns
    -------
    tuple[bool, float, float]
        `(is_separated, min_distance_m, closest_time_s)`. Unsupported numerical
        geometry or unverified closest-time reconstruction returns `(False, NaN, NaN)`.
        The time refers to closest approach on the computed hull. Separation
        can be lost earlier. The numerical rectangle fallback can give a
        conservative distance that no admissible trajectory attains.

    Notes
    -----
    This is the exact fixed-heading method described in the module docstring. The whole
    speed-and-time envelope is reduced to one convex reachable-displacement hull, and
    the result follows from projecting `-rel_pos0` onto that hull.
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
    if velocity_hull is None:
        a_min, a_max = speed_bounds_mps(a_speed_kt, speed_diff_kt)
        b_min, b_max = speed_bounds_mps(b_speed_kt, speed_diff_kt)
        if not _scalar_within_numerical_range(a_max + b_max):
            return False, math.nan, math.nan
        travel_m = (a_max + b_max) * projection_time_s
        if not _geometry_within_numerical_domain(rel_pos0, travel_m, separation_threshold_m):
            return False, math.nan, math.nan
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
) -> np.ndarray:
    """
    Return the unit-speed displacement basis up to time `t_s`.

    The returned vector has units of seconds; multiplying by a speed in m/s gives a
    displacement in metres. Every nonzero instructed turn is retained. A changed
    target with a zero turn rate is invalid.

    Notes
    -----
    If the aircraft turns at fixed rate until the target heading is reached and then
    flies straight, its position can be written as

        p(t; s) = p(0) + s b(t),

    where `s` is the chosen constant speed and `b(t)` is this basis vector. This
    separation between speed and heading profile is what makes the fixed-time reachable
    set affine in speed.
    """
    out = np.empty(2, dtype=np.float64)
    turn_angle_deg, signed_turn_rate_deg_sec, turn_duration_s = shortest_turn_parameters(
        heading0_deg, target_heading_deg, turn_rate_deg_sec
    )

    if turn_angle_deg == 0.0:
        d = heading_to_unit_vector(target_heading_deg)
        out[0] = d[0] * t_s
        out[1] = d[1] * t_s
        return out

    # The sign of the heading difference chooses left vs. right turn; the magnitude of
    # the supplied turn rate gives the angular speed.
    signed_turn_rate_rad_per_s = signed_turn_rate_deg_sec * DEG_TO_RAD
    turn_time_s = clip_value(t_s, 0.0, turn_duration_s)
    heading0_rad = np.fmod(heading0_deg, 360.0) * DEG_TO_RAD
    half_sweep = 0.5 * signed_turn_rate_rad_per_s * turn_time_s
    # The chord has the midpoint heading and length t * sinc(half_sweep).
    # This avoids subtracting almost equal trigonometric values or dividing by rate.
    sinc = math.sin(half_sweep) / half_sweep if half_sweep != 0.0 else 1.0
    chord_length = turn_time_s * sinc
    out[0] = chord_length * math.sin(heading0_rad + half_sweep)
    out[1] = chord_length * math.cos(heading0_rad + half_sweep)

    # If the requested time extends past the turn, append the straight segment flown
    # on the target heading.
    if t_s > turn_duration_s:
        d = heading_to_unit_vector(target_heading_deg)
        straight_time_s = t_s - turn_duration_s
        out[0] += d[0] * straight_time_s
        out[1] += d[1] * straight_time_s

    return out


@numba.njit(cache=True, fastmath=True)
def _heading_at_time_from_turn_parameters(
    heading0_deg: float,
    target_heading_deg: float,
    signed_turn_rate_deg_sec: float,
    turn_duration_s: float,
    t_s: float,
) -> float:
    """Continue a reduced initial heading without wrapping during the turn."""
    if signed_turn_rate_deg_sec == 0.0:
        return np.fmod(target_heading_deg, 360.0)
    return np.fmod(heading0_deg, 360.0) + signed_turn_rate_deg_sec * clip_value(t_s, 0.0, turn_duration_s)


@numba.njit(cache=True, fastmath=True)
def _unwrapped_heading_deg_at_time(
    heading0_deg: float,
    target_heading_deg: float,
    turn_rate_deg_sec: float,
    t_s: float,
) -> float:
    """
    Return the deterministic heading profile value at time `t_s` without angle wrapping.

    The unwrapped representation is useful for interval-local Lipschitz bounds because
    relative heading then varies piecewise linearly in time. A wrapped heading would
    introduce artificial discontinuities at 0/360 deg.
    """
    _, signed_turn_rate_deg_sec, turn_duration_s = shortest_turn_parameters(
        heading0_deg, target_heading_deg, turn_rate_deg_sec
    )
    return _heading_at_time_from_turn_parameters(
        heading0_deg, target_heading_deg, signed_turn_rate_deg_sec, turn_duration_s, t_s
    )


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
    t0_s: float,
    t1_s: float,
    global_lipschitz_mps: float,
) -> float:
    """
    Return the exact interval-local corner-speed supremum used as a Lipschitz constant.

    Motivation
    ----------
    A simple valid global bound is `a_max + b_max`, the largest possible closing rate
    across the whole horizon. That is always safe, but it is often too pessimistic
    because the two aircraft headings may be far from anti-parallel on most intervals.

    The distance-to-set function is 1-Lipschitz with respect to the Hausdorff motion of
    the reachable relative-position hull. Each hull corner moves with velocity

        v(t) = s_A u_A(t) - s_B u_B(t),

    so a valid interval-local Lipschitz constant for `d(t)` is

        sup_{t in [t0, t1]} max_corners ||v_corner(t)||.

    Because each heading profile is piecewise linear in time, the relative heading on
    each subinterval is linear. Therefore the supremum is attained at a subinterval
    endpoint or at an anti-parallel crossing, which makes the bound quick to compute and
    straightforward to justify.
    """
    if t1_s <= t0_s:
        return 0.0

    breakpoints = np.empty(4, dtype=np.float64)
    breakpoint_count = 0
    breakpoints[breakpoint_count] = t0_s
    breakpoint_count += 1

    a_turn_angle_deg, a_signed_rate_deg_sec, a_turn_end_s = shortest_turn_parameters(
        a_heading0_deg, a_target_heading_deg, a_turn_rate_deg_sec
    )
    if a_turn_angle_deg != 0.0 and t0_s < a_turn_end_s < t1_s:
        breakpoints[breakpoint_count] = a_turn_end_s
        breakpoint_count += 1

    b_turn_angle_deg, b_signed_rate_deg_sec, b_turn_end_s = shortest_turn_parameters(
        b_heading0_deg, b_target_heading_deg, b_turn_rate_deg_sec
    )
    if b_turn_angle_deg != 0.0 and t0_s < b_turn_end_s < t1_s:
        breakpoints[breakpoint_count] = b_turn_end_s
        breakpoint_count += 1

    breakpoints[breakpoint_count] = t1_s
    breakpoint_count += 1

    # Sort and deduplicate the small breakpoint list.
    for i in range(breakpoint_count):
        min_i = i
        for j in range(i + 1, breakpoint_count):
            if breakpoints[j] < breakpoints[min_i]:
                min_i = j
        tmp = breakpoints[i]
        breakpoints[i] = breakpoints[min_i]
        breakpoints[min_i] = tmp

    best = 0.0
    unique_breakpoints = np.empty(4, dtype=np.float64)
    unique_count = 0
    for i in range(breakpoint_count):
        # Every distinct endpoint matters, even when the interval is very short.
        if unique_count == 0 or breakpoints[i] != unique_breakpoints[unique_count - 1]:
            unique_breakpoints[unique_count] = breakpoints[i]
            unique_count += 1

    for i in range(unique_count - 1):
        left_t_s = unique_breakpoints[i]
        right_t_s = unique_breakpoints[i + 1]
        if right_t_s <= left_t_s:
            continue

        delta_left_deg = _heading_at_time_from_turn_parameters(
            a_heading0_deg, a_target_heading_deg, a_signed_rate_deg_sec, a_turn_end_s, left_t_s
        ) - _heading_at_time_from_turn_parameters(
            b_heading0_deg, b_target_heading_deg, b_signed_rate_deg_sec, b_turn_end_s, left_t_s
        )
        delta_right_deg = _heading_at_time_from_turn_parameters(
            a_heading0_deg, a_target_heading_deg, a_signed_rate_deg_sec, a_turn_end_s, right_t_s
        ) - _heading_at_time_from_turn_parameters(
            b_heading0_deg, b_target_heading_deg, b_signed_rate_deg_sec, b_turn_end_s, right_t_s
        )

        for a_speed_mps in (a_min_speed_mps, a_max_speed_mps):
            for b_speed_mps in (b_min_speed_mps, b_max_speed_mps):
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

    return min(best, global_lipschitz_mps)


@numba.njit(cache=True, fastmath=True)
def _relative_position_corners_at_time(
    rel_pos0: np.ndarray,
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
) -> np.ndarray:
    """
    Build the four speed corners at a single time `t_s`, retaining their order.

    With fixed turn-rate profiles, each aircraft position is linear in its constant
    speed. The relative position set is therefore the affine image of a speed rectangle,
    i.e. a segment or parallelogram represented by up to four corner points.

    Returns
    -------
    np.ndarray
        Four speed corners, including duplicates or collinear points.
    """
    a_basis = _turn_displacement_basis(a_heading0_deg, a_target_heading_deg, a_turn_rate_deg_sec, t_s)
    b_basis = _turn_displacement_basis(b_heading0_deg, b_target_heading_deg, b_turn_rate_deg_sec, t_s)
    return _speed_rectangle_corner_points(
        base=rel_pos0,
        a_basis=a_basis,
        a_min_speed=a_min_speed_mps,
        a_max_speed=a_max_speed_mps,
        b_basis=b_basis,
        b_min_speed=b_min_speed_mps,
        b_max_speed=b_max_speed_mps,
        include_origin=False,
    )


@numba.njit(cache=True, fastmath=True)
def _relative_position_hull_at_time(
    rel_pos0: np.ndarray,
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
) -> np.ndarray:
    """Exact fixed-time hull with duplicate and collinear corners removed."""
    return small_convex_hull(
        _relative_position_corners_at_time(
            rel_pos0,
            a_heading0_deg,
            a_target_heading_deg,
            a_turn_rate_deg_sec,
            a_min_speed_mps,
            a_max_speed_mps,
            b_heading0_deg,
            b_target_heading_deg,
            b_turn_rate_deg_sec,
            b_min_speed_mps,
            b_max_speed_mps,
            t_s,
        )
    )


@numba.njit(cache=True, fastmath=True)
def _sample_relative_hull_at_time(
    rel_pos0: np.ndarray,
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
) -> tuple[float, NDArray[np.float64], NDArray[np.float64]]:
    """Retain the corners and closest point for interval certification."""
    points = _relative_position_corners_at_time(
        rel_pos0,
        a_heading0_deg,
        a_target_heading_deg,
        a_turn_rate_deg_sec,
        a_min_speed_mps,
        a_max_speed_mps,
        b_heading0_deg,
        b_target_heading_deg,
        b_turn_rate_deg_sec,
        b_min_speed_mps,
        b_max_speed_mps,
        t_s,
    )
    closest, distance = closest_point_on_convex_polygon(np.zeros(2), small_convex_hull(points))
    return distance, points, closest


@numba.njit(cache=True, fastmath=True)
def _min_distance_to_relative_hull_at_time(
    rel_pos0: np.ndarray,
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
    """
    Return the exact worst-case relative distance at time `t_s`.

    This is the distance from the origin to the fixed-time reachable relative-position
    hull produced by `_relative_position_hull_at_time`.
    """
    return _sample_relative_hull_at_time(
        rel_pos0,
        a_heading0_deg,
        a_target_heading_deg,
        a_turn_rate_deg_sec,
        a_min_speed_mps,
        a_max_speed_mps,
        b_heading0_deg,
        b_target_heading_deg,
        b_turn_rate_deg_sec,
        b_min_speed_mps,
        b_max_speed_mps,
        t_s,
    )[0]


@numba.njit(cache=True, fastmath=True)
def _interval_distance_lower_bound(start_dist_m: float, end_dist_m: float, lipschitz_mps: float, dt_s: float) -> float:
    """
    Lower bound the minimum of an L-Lipschitz distance function over an interval.

    If `d(t)` is `L`-Lipschitz on `[t0, t1]`, then the minimum achievable value on the
    interval is at least `(d(t0) + d(t1) - L * (t1 - t0)) / 2`.

    This is the certificate used by the turn-aware adaptive search: if the bound is
    still above the separation threshold, the whole interval can be declared safe
    without any additional sampling inside it.
    """
    return max(0.0, 0.5 * (start_dist_m + end_dist_m - lipschitz_mps * dt_s))


@numba.njit(cache=True, fastmath=False)
def _projected_heading_range(
    heading0_deg: float,
    target_heading_deg: float,
    turn_rate_deg_sec: float,
    normal: np.ndarray,
    left_s: float,
    right_s: float,
) -> tuple[float, float]:
    """Range of the unit velocity projected on a fixed separating direction."""
    _, signed_rate_deg_sec, duration_s = shortest_turn_parameters(heading0_deg, target_heading_deg, turn_rate_deg_sec)
    left = (
        _heading_at_time_from_turn_parameters(heading0_deg, target_heading_deg, signed_rate_deg_sec, duration_s, left_s)
        * DEG_TO_RAD
    )
    right = (
        _heading_at_time_from_turn_parameters(
            heading0_deg, target_heading_deg, signed_rate_deg_sec, duration_s, right_s
        )
        * DEG_TO_RAD
    )
    lo, hi = min(left, right), max(left, right)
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
def _interval_directional_lower_bound(
    rel_pos0: np.ndarray,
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
    points = np.empty((2, 4, 2))
    closest_points = np.empty((2, 2))
    for index, t_s in enumerate((left_s, right_s)):
        _, points[index], closest_points[index] = _sample_relative_hull_at_time(
            rel_pos0,
            a_heading0_deg,
            a_target_heading_deg,
            a_turn_rate_deg_sec,
            a_min_speed_mps,
            a_max_speed_mps,
            b_heading0_deg,
            b_target_heading_deg,
            b_turn_rate_deg_sec,
            b_min_speed_mps,
            b_max_speed_mps,
            t_s,
        )
    return _directional_lower_bound_from_samples(
        points,
        closest_points,
        a_heading0_deg,
        a_target_heading_deg,
        a_turn_rate_deg_sec,
        a_min_speed_mps,
        a_max_speed_mps,
        b_heading0_deg,
        b_target_heading_deg,
        b_turn_rate_deg_sec,
        b_min_speed_mps,
        b_max_speed_mps,
        left_s,
        right_s,
        required_m,
        include_hull,
    )


@numba.njit(cache=True, fastmath=False)
def _directional_lower_bound_from_samples(
    points: np.ndarray,
    closest_points: np.ndarray,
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
    include_hull: bool,
) -> float:
    """Evaluate projected-motion bounds using cached endpoint geometry."""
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
        al, au = _projected_heading_range(
            a_heading0_deg,
            a_target_heading_deg,
            a_turn_rate_deg_sec,
            normal,
            left_s,
            right_s,
        )
        bl, bu = _projected_heading_range(
            b_heading0_deg,
            b_target_heading_deg,
            b_turn_rate_deg_sec,
            normal,
            left_s,
            right_s,
        )
        directional = math.inf
        for corner in range(4):
            # Match _speed_rectangle_corner_points: (min,min), (max,min),
            # (max,max), (min,max). Hull construction must not reorder these samples.
            sa = a_max_speed_mps if corner == 1 or corner == 2 else a_min_speed_mps
            sb = b_max_speed_mps if corner >= 2 else b_min_speed_mps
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


@numba.njit(cache=True, fastmath=True)
def _turn_speed_schedule_envelope_m(
    heading0_deg: float,
    target_heading_deg: float,
    turn_rate_deg_sec: float,
    t_s: float,
    schedule_uncertainty_kt: float,
    min_speed_mps: float,
    max_speed_mps: float,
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
    if t_s <= 0.0 or schedule_uncertainty_kt <= 0.0:
        return 0.0

    signed_angle_deg, signed_rate_deg_sec, turn_duration_s = shortest_turn_parameters(
        heading0_deg, target_heading_deg, turn_rate_deg_sec
    )
    turn_angle_deg = abs(signed_angle_deg)
    if turn_angle_deg == 0.0:
        return 0.0

    active_turn_time_s = min(t_s, turn_duration_s)
    sweep_rad = abs(signed_rate_deg_sec) * DEG_TO_RAD * active_turn_time_s
    if active_turn_time_s <= 0.0 or sweep_rad == 0.0:
        return 0.0

    delta_mps = schedule_uncertainty_kt * KT_TO_MPS
    if turn_angle_deg <= 90.0:
        return delta_mps * active_turn_time_s * 2.0 * math.sin(0.5 * sweep_rad) ** 2 / sweep_rad

    width_mps = max(max_speed_mps - min_speed_mps, 0.0)
    amplitude_mps = min(2.0 * delta_mps, width_mps)
    return amplitude_mps * 8.0 * active_turn_time_s * math.sin(0.25 * sweep_rad) ** 2 / sweep_rad


@numba.njit(cache=True, fastmath=True)
def _turn_execution_envelope_m(
    heading0_deg: float,
    target_heading_deg: float,
    turn_rate_deg_sec: float,
    t_s: float,
    max_speed_mps: float,
    turn_delay_max_s: float,
    turn_rate_error_max: float,
) -> float:
    """
    Return the one-aircraft deviation envelope for bounded turn execution error.

    The perturbed class delays turn initiation by up to `turn_delay_max_s` seconds and
    scales the turn rate by `(1 + e)` with `|e| <= turn_rate_error_max < 1`, ending at
    the instructed absolute target heading. The envelope integrates the worst-case
    heading-profile gap and multiplies by the maximum speed:

        s_max * [ min(|omega| t_d, |dH|) * min(t, tau + t_d)
                  + e * |dH| * min(t, tau / (1 - e)) ].

    The value saturates shortly after the instructed turn completes.
    """
    if t_s <= 0.0 or (turn_delay_max_s <= 0.0 and turn_rate_error_max <= 0.0):
        return 0.0

    signed_angle_deg, signed_rate_deg_sec, turn_duration_s = shortest_turn_parameters(
        heading0_deg, target_heading_deg, turn_rate_deg_sec
    )
    turn_angle_deg = abs(signed_angle_deg)
    if turn_angle_deg == 0.0:
        return 0.0

    omega_rad_s = abs(signed_rate_deg_sec) * DEG_TO_RAD
    turn_angle_rad = turn_angle_deg * DEG_TO_RAD

    phi_delay = 0.0
    if turn_delay_max_s > 0.0:
        heading_gap_rad = min(omega_rad_s * turn_delay_max_s, turn_angle_rad)
        phi_delay = heading_gap_rad * min(t_s, turn_duration_s + turn_delay_max_s)

    phi_rate = 0.0
    if 0.0 < turn_rate_error_max < 1.0:
        phi_rate = turn_rate_error_max * turn_angle_rad * min(t_s, turn_duration_s / (1.0 - turn_rate_error_max))

    return max_speed_mps * (phi_delay + phi_rate)


@numba.njit(cache=True, fastmath=True)
def _deviation_envelope_m(
    t_s: float,
    eta_const_m: float,
    eta_rate_mps: float,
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
    turn_speed_schedule_uncertainty_kt: float,
    turn_delay_max_s: float,
    turn_rate_error_max: float,
) -> float:
    """
    Return the total deviation envelope eta(t) for the configured perturbation classes.

    `eta_const_m` covers constant offsets such as relative-position estimation error.
    `eta_rate_mps` covers linear-in-time classes: a differential wind bound contributes
    its magnitude directly, and a heading-estimate bound of `eps_i` radians per aircraft
    contributes `s_i_max * eps_i`. The remaining terms are the closed-form in-turn
    schedule and turn-execution envelopes. The total is nondecreasing in `t_s`, which
    the inflated interval certificate relies on.
    """
    eta_m = eta_const_m + eta_rate_mps * max(t_s, 0.0)
    eta_m += _turn_speed_schedule_envelope_m(
        heading0_deg=a_heading0_deg,
        target_heading_deg=a_target_heading_deg,
        turn_rate_deg_sec=a_turn_rate_deg_sec,
        t_s=t_s,
        schedule_uncertainty_kt=turn_speed_schedule_uncertainty_kt,
        min_speed_mps=a_min_speed_mps,
        max_speed_mps=a_max_speed_mps,
    )
    eta_m += _turn_speed_schedule_envelope_m(
        heading0_deg=b_heading0_deg,
        target_heading_deg=b_target_heading_deg,
        turn_rate_deg_sec=b_turn_rate_deg_sec,
        t_s=t_s,
        schedule_uncertainty_kt=turn_speed_schedule_uncertainty_kt,
        min_speed_mps=b_min_speed_mps,
        max_speed_mps=b_max_speed_mps,
    )
    eta_m += _turn_execution_envelope_m(
        heading0_deg=a_heading0_deg,
        target_heading_deg=a_target_heading_deg,
        turn_rate_deg_sec=a_turn_rate_deg_sec,
        t_s=t_s,
        max_speed_mps=a_max_speed_mps,
        turn_delay_max_s=turn_delay_max_s,
        turn_rate_error_max=turn_rate_error_max,
    )
    eta_m += _turn_execution_envelope_m(
        heading0_deg=b_heading0_deg,
        target_heading_deg=b_target_heading_deg,
        turn_rate_deg_sec=b_turn_rate_deg_sec,
        t_s=t_s,
        max_speed_mps=b_max_speed_mps,
        turn_delay_max_s=turn_delay_max_s,
        turn_rate_error_max=turn_rate_error_max,
    )
    return eta_m


@numba.njit(cache=True, fastmath=False)
def _validate_deviation_envelope(
    eta_const_m: float,
    eta_rate_mps: float,
    turn_speed_schedule_uncertainty_kt: float,
    turn_delay_max_s: float,
    turn_rate_error_max: float,
) -> None:
    """Reject undeclared or impossible deviation bounds before fast arithmetic."""
    # A homogeneous tuple also accepts mixed integer, float32 and float64 callers.
    for value in (
        np.float64(eta_const_m),
        np.float64(eta_rate_mps),
        np.float64(turn_speed_schedule_uncertainty_kt),
        np.float64(turn_delay_max_s),
        np.float64(turn_rate_error_max),
    ):
        if not math.isfinite(value) or value < 0.0:
            raise ValueError("Deviation envelope bounds must be finite and nonnegative")
    if turn_rate_error_max >= 1.0:
        raise ValueError("The turn-rate envelope fraction must be less than one")


@numba.njit(cache=True, fastmath=True)
def _catch_up_projection_interval_with_turns_local(
    rel_pos0: np.ndarray,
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
    """Local solver; directional_mode 0 retains the scalar reference path.

    Mode 1 adds endpoint directions; mode 2 also tests the combined hull.
    These private switches support matched verification and timing.
    diagnostic_out optionally receives [kind, left_s, right_s]. Codes distinguish
    a straight minimum, a sampled minimum, an interval bound and unavailable
    diagnostics. The legacy return tuple remains unchanged.
    """
    if diagnostic_out is not None and diagnostic_out.size < 3:
        raise ValueError("diagnostic_out must contain at least three elements")
    _record_solver_diagnostic(diagnostic_out, DIAGNOSTIC_UNAVAILABLE, math.nan, math.nan)
    _validate_deviation_envelope(
        eta_const_m, eta_rate_mps, turn_speed_schedule_uncertainty_kt, turn_delay_max_s, turn_rate_error_max
    )
    a_turn_angle_deg, _, _ = shortest_turn_parameters(a_heading0_deg, a_target_heading_deg, a_turn_rate_deg_sec)
    b_turn_angle_deg, _, _ = shortest_turn_parameters(b_heading0_deg, b_target_heading_deg, b_turn_rate_deg_sec)
    a_is_turning = a_turn_angle_deg != 0.0
    b_is_turning = b_turn_angle_deg != 0.0

    if not _lateral_parameters_within_numerical_range(
        a_speed_kt, b_speed_kt, speed_diff_kt, projection_time_s, separation_threshold_m
    ) or not _scalar_within_numerical_range(min_cert_interval_s):
        return False, math.nan, math.nan

    # Convert the speed envelope once; the remaining geometry uses metres and seconds.
    a_min_speed_mps, a_max_speed_mps = speed_bounds_mps(a_speed_kt, speed_diff_kt)
    b_min_speed_mps, b_max_speed_mps = speed_bounds_mps(b_speed_kt, speed_diff_kt)
    global_lipschitz_mps = a_max_speed_mps + b_max_speed_mps
    if not _scalar_within_numerical_range(projection_time_s) or not _scalar_within_numerical_range(
        global_lipschitz_mps
    ):
        return False, math.nan, math.nan
    if not _geometry_within_numerical_domain(
        rel_pos0, global_lipschitz_mps * projection_time_s, separation_threshold_m + eta_const_m
    ):
        return False, math.nan, math.nan

    # Constant and linear envelope terms apply to straight motion too, so the exact
    # straight delegation is only taken when no envelope is configured. The turn-only
    # envelope terms vanish without an instructed turn.
    if not a_is_turning and not b_is_turning and eta_const_m <= 0.0 and eta_rate_mps <= 0.0:
        hull = _straight_displacement_hull(
            a_target_heading_deg,
            a_min_speed_mps,
            a_max_speed_mps,
            b_target_heading_deg,
            b_min_speed_mps,
            b_max_speed_mps,
            projection_time_s,
        )
        result = _straight_hull_projection_interval(rel_pos0, hull, separation_threshold_m, projection_time_s)
        if _scalar_within_numerical_range(result[1]) and _scalar_within_numerical_range(result[2]):
            _record_solver_diagnostic(diagnostic_out, DIAGNOSTIC_STRAIGHT_MINIMUM, result[2], result[2])
        return result

    # A conservative global Lipschitz constant for distance is the maximum possible
    # closing rate, bounded by the sum of the two maximum speeds. The default path
    # tightens this per interval using the known heading profiles, but the simple global
    # bound is retained as an opt-out option for debugging and comparison.

    # Deviation envelopes inflate the required threshold per evaluated time. The
    # geometry and certification logic are unchanged, and the zero-envelope fast path
    # skips the envelope evaluation entirely.
    has_envelope = (
        eta_const_m > 0.0
        or eta_rate_mps > 0.0
        or turn_speed_schedule_uncertainty_kt > 0.0
        or turn_delay_max_s > 0.0
        or turn_rate_error_max > 0.0
    )

    if projection_time_s <= 0.0:
        min_dist_now = float(np.linalg.norm(rel_pos0))
        _record_solver_diagnostic(diagnostic_out, DIAGNOSTIC_SAMPLED_MINIMUM, 0.0, 0.0)
        return min_dist_now >= separation_threshold_m + eta_const_m + TURN_CERT_FP_GUARD_M, min_dist_now, 0.0

    if min_cert_interval_s <= 0.0:
        min_cert_interval_s = TURN_TIME_CERT_MIN_INTERVAL_S

    # Always check the horizon endpoints explicitly before doing any interval logic.
    # At t = 0 only the constant envelope term is active.
    start_dist_m = float(np.linalg.norm(rel_pos0))
    if start_dist_m < separation_threshold_m + eta_const_m:
        _record_solver_diagnostic(diagnostic_out, DIAGNOSTIC_SAMPLED_MINIMUM, 0.0, 0.0)
        return False, start_dist_m, 0.0

    end_dist_m, end_points, end_closest = _sample_relative_hull_at_time(
        rel_pos0=rel_pos0,
        a_heading0_deg=a_heading0_deg,
        a_target_heading_deg=a_target_heading_deg,
        a_turn_rate_deg_sec=a_turn_rate_deg_sec,
        a_min_speed_mps=a_min_speed_mps,
        a_max_speed_mps=a_max_speed_mps,
        b_heading0_deg=b_heading0_deg,
        b_target_heading_deg=b_target_heading_deg,
        b_turn_rate_deg_sec=b_turn_rate_deg_sec,
        b_min_speed_mps=b_min_speed_mps,
        b_max_speed_mps=b_max_speed_mps,
        t_s=projection_time_s,
    )

    # These track the smallest sampled distance we have seen. They are useful both for
    # diagnostics and for early conflict detection when a sampled midpoint is already bad.
    best_sample_dist_m = start_dist_m
    best_sample_time_s = 0.0
    if end_dist_m < best_sample_dist_m:
        best_sample_dist_m = end_dist_m
        best_sample_time_s = projection_time_s

    # If the whole horizon already certifies as safe from the endpoint distances, we can
    # return immediately without any subdivision.
    initial_lower_bound_m = _interval_distance_lower_bound(
        start_dist_m=start_dist_m,
        end_dist_m=end_dist_m,
        lipschitz_mps=(
            _interval_local_lipschitz_mps(
                a_heading0_deg=a_heading0_deg,
                a_target_heading_deg=a_target_heading_deg,
                a_turn_rate_deg_sec=a_turn_rate_deg_sec,
                a_min_speed_mps=a_min_speed_mps,
                a_max_speed_mps=a_max_speed_mps,
                b_heading0_deg=b_heading0_deg,
                b_target_heading_deg=b_target_heading_deg,
                b_turn_rate_deg_sec=b_turn_rate_deg_sec,
                b_min_speed_mps=b_min_speed_mps,
                b_max_speed_mps=b_max_speed_mps,
                t0_s=0.0,
                t1_s=projection_time_s,
                global_lipschitz_mps=global_lipschitz_mps,
            )
            if use_interval_local_lipschitz
            else global_lipschitz_mps
        ),
        dt_s=projection_time_s,
    )
    eta_horizon_m = (
        _deviation_envelope_m(
            t_s=projection_time_s,
            eta_const_m=eta_const_m,
            eta_rate_mps=eta_rate_mps,
            a_heading0_deg=a_heading0_deg,
            a_target_heading_deg=a_target_heading_deg,
            a_turn_rate_deg_sec=a_turn_rate_deg_sec,
            a_min_speed_mps=a_min_speed_mps,
            a_max_speed_mps=a_max_speed_mps,
            b_heading0_deg=b_heading0_deg,
            b_target_heading_deg=b_target_heading_deg,
            b_turn_rate_deg_sec=b_turn_rate_deg_sec,
            b_min_speed_mps=b_min_speed_mps,
            b_max_speed_mps=b_max_speed_mps,
            turn_speed_schedule_uncertainty_kt=turn_speed_schedule_uncertainty_kt,
            turn_delay_max_s=turn_delay_max_s,
            turn_rate_error_max=turn_rate_error_max,
        )
        if has_envelope
        else 0.0
    )
    if not _geometry_within_numerical_domain(
        rel_pos0, global_lipschitz_mps * projection_time_s, separation_threshold_m + eta_horizon_m
    ):
        return False, math.nan, math.nan
    if not _scalar_within_numerical_range(end_dist_m):
        return False, math.nan, math.nan
    if end_dist_m < separation_threshold_m + eta_horizon_m + TURN_CERT_FP_GUARD_M:
        _record_solver_diagnostic(diagnostic_out, DIAGNOSTIC_SAMPLED_MINIMUM, best_sample_time_s, best_sample_time_s)
        return False, best_sample_dist_m, best_sample_time_s
    if initial_lower_bound_m >= separation_threshold_m + eta_horizon_m + TURN_CERT_FP_GUARD_M:
        _record_solver_diagnostic(diagnostic_out, DIAGNOSTIC_SAMPLED_MINIMUM, best_sample_time_s, best_sample_time_s)
        return True, best_sample_dist_m, best_sample_time_s

    # Depth-first interval subdivision uses an explicit stack because Numba handles
    # arrays well but not Python recursion.
    stack_capacity = 4
    span_s = projection_time_s
    while span_s > min_cert_interval_s:
        stack_capacity += 1
        span_s *= 0.5

    left_t_stack = np.empty(stack_capacity, dtype=np.float64)
    right_t_stack = np.empty(stack_capacity, dtype=np.float64)
    left_d_stack = np.empty(stack_capacity, dtype=np.float64)
    right_d_stack = np.empty(stack_capacity, dtype=np.float64)
    point_stack = np.empty((stack_capacity, 2, 4, 2))
    closest_stack = np.empty((stack_capacity, 2, 2))

    top = 0
    left_t_stack[top] = 0.0
    right_t_stack[top] = projection_time_s
    left_d_stack[top] = start_dist_m
    right_d_stack[top] = end_dist_m
    point_stack[top, 0] = rel_pos0
    point_stack[top, 1] = end_points
    closest_stack[top, 0] = rel_pos0
    closest_stack[top, 1] = end_closest
    top += 1

    # If we fail to certify a tiny interval, report the most critical lower bound we saw
    # rather than an arbitrary large sampled distance.
    most_critical_lower_bound_m = initial_lower_bound_m
    most_critical_time_s = 0.5 * projection_time_s
    most_critical_left_s = 0.0
    most_critical_right_s = projection_time_s

    while top > 0:
        top -= 1
        left_t_s = left_t_stack[top]
        right_t_s = right_t_stack[top]
        left_dist_m = left_d_stack[top]
        right_dist_m = right_d_stack[top]
        # The left child is stored above the parent before the right child reuses
        # its slot, so these endpoint views need no temporary copies.
        interval_points = point_stack[top]
        interval_closest = closest_stack[top]
        dt_s = right_t_s - left_t_s
        interval_lipschitz_mps = (
            _interval_local_lipschitz_mps(
                a_heading0_deg=a_heading0_deg,
                a_target_heading_deg=a_target_heading_deg,
                a_turn_rate_deg_sec=a_turn_rate_deg_sec,
                a_min_speed_mps=a_min_speed_mps,
                a_max_speed_mps=a_max_speed_mps,
                b_heading0_deg=b_heading0_deg,
                b_target_heading_deg=b_target_heading_deg,
                b_turn_rate_deg_sec=b_turn_rate_deg_sec,
                b_min_speed_mps=b_min_speed_mps,
                b_max_speed_mps=b_max_speed_mps,
                t0_s=left_t_s,
                t1_s=right_t_s,
                global_lipschitz_mps=global_lipschitz_mps,
            )
            if use_interval_local_lipschitz
            else global_lipschitz_mps
        )

        interval_lower_bound_m = _interval_distance_lower_bound(
            start_dist_m=left_dist_m,
            end_dist_m=right_dist_m,
            lipschitz_mps=interval_lipschitz_mps,
            dt_s=dt_s,
        )
        if interval_lower_bound_m < most_critical_lower_bound_m:
            most_critical_lower_bound_m = interval_lower_bound_m
            most_critical_time_s = 0.5 * (left_t_s + right_t_s)
            most_critical_left_s = left_t_s
            most_critical_right_s = right_t_s

        # The envelope is nondecreasing, so evaluating it at the interval's right
        # endpoint bounds it over the whole interval, matching the inflated interval
        # certificate.
        interval_eta_m = (
            _deviation_envelope_m(
                t_s=right_t_s,
                eta_const_m=eta_const_m,
                eta_rate_mps=eta_rate_mps,
                a_heading0_deg=a_heading0_deg,
                a_target_heading_deg=a_target_heading_deg,
                a_turn_rate_deg_sec=a_turn_rate_deg_sec,
                a_min_speed_mps=a_min_speed_mps,
                a_max_speed_mps=a_max_speed_mps,
                b_heading0_deg=b_heading0_deg,
                b_target_heading_deg=b_target_heading_deg,
                b_turn_rate_deg_sec=b_turn_rate_deg_sec,
                b_min_speed_mps=b_min_speed_mps,
                b_max_speed_mps=b_max_speed_mps,
                turn_speed_schedule_uncertainty_kt=turn_speed_schedule_uncertainty_kt,
                turn_delay_max_s=turn_delay_max_s,
                turn_rate_error_max=turn_rate_error_max,
            )
            if has_envelope
            else 0.0
        )

        # This whole interval is certified safe, so there is no need to look inside it.
        if interval_lower_bound_m >= separation_threshold_m + interval_eta_m + TURN_CERT_FP_GUARD_M:
            continue

        if directional_mode:
            directional_lower_bound_m = _directional_lower_bound_from_samples(
                interval_points,
                interval_closest,
                a_heading0_deg,
                a_target_heading_deg,
                a_turn_rate_deg_sec,
                a_min_speed_mps,
                a_max_speed_mps,
                b_heading0_deg,
                b_target_heading_deg,
                b_turn_rate_deg_sec,
                b_min_speed_mps,
                b_max_speed_mps,
                left_t_s,
                right_t_s,
                separation_threshold_m + interval_eta_m + TURN_CERT_FP_GUARD_M,
                directional_mode >= 2,
            )
            if directional_lower_bound_m >= separation_threshold_m + interval_eta_m + TURN_CERT_FP_GUARD_M:
                continue

        # At the minimum certification width we stop refining. If the interval still
        # cannot be certified, we conservatively report it as potentially unsafe.
        if dt_s <= min_cert_interval_s:
            if best_sample_dist_m < separation_threshold_m:
                _record_solver_diagnostic(
                    diagnostic_out, DIAGNOSTIC_SAMPLED_MINIMUM, best_sample_time_s, best_sample_time_s
                )
                return False, best_sample_dist_m, best_sample_time_s
            _record_solver_diagnostic(
                diagnostic_out, DIAGNOSTIC_INTERVAL_BOUND, most_critical_left_s, most_critical_right_s
            )
            return False, most_critical_lower_bound_m, most_critical_time_s

        # Sample the midpoint to tighten both halves of the interval. If the midpoint
        # itself is already within the threshold, we have a direct witness of conflict.
        mid_t_s = 0.5 * (left_t_s + right_t_s)
        if not left_t_s < mid_t_s < right_t_s:
            # Timestamp spacing can exceed the stopping width. Repeating this split
            # would not shrink a child and could overrun the fixed-depth stack.
            _record_solver_diagnostic(
                diagnostic_out, DIAGNOSTIC_INTERVAL_BOUND, most_critical_left_s, most_critical_right_s
            )
            return False, most_critical_lower_bound_m, math.nan
        mid_dist_m, mid_points, mid_closest = _sample_relative_hull_at_time(
            rel_pos0=rel_pos0,
            a_heading0_deg=a_heading0_deg,
            a_target_heading_deg=a_target_heading_deg,
            a_turn_rate_deg_sec=a_turn_rate_deg_sec,
            a_min_speed_mps=a_min_speed_mps,
            a_max_speed_mps=a_max_speed_mps,
            b_heading0_deg=b_heading0_deg,
            b_target_heading_deg=b_target_heading_deg,
            b_turn_rate_deg_sec=b_turn_rate_deg_sec,
            b_min_speed_mps=b_min_speed_mps,
            b_max_speed_mps=b_max_speed_mps,
            t_s=mid_t_s,
        )
        if mid_dist_m < best_sample_dist_m:
            best_sample_dist_m = mid_dist_m
            best_sample_time_s = mid_t_s

        # A midpoint inside the inflated threshold can never be certified, so the
        # search can stop early. With no envelope this is the plain conflict witness.
        mid_eta_m = (
            _deviation_envelope_m(
                t_s=mid_t_s,
                eta_const_m=eta_const_m,
                eta_rate_mps=eta_rate_mps,
                a_heading0_deg=a_heading0_deg,
                a_target_heading_deg=a_target_heading_deg,
                a_turn_rate_deg_sec=a_turn_rate_deg_sec,
                a_min_speed_mps=a_min_speed_mps,
                a_max_speed_mps=a_max_speed_mps,
                b_heading0_deg=b_heading0_deg,
                b_target_heading_deg=b_target_heading_deg,
                b_turn_rate_deg_sec=b_turn_rate_deg_sec,
                b_min_speed_mps=b_min_speed_mps,
                b_max_speed_mps=b_max_speed_mps,
                turn_speed_schedule_uncertainty_kt=turn_speed_schedule_uncertainty_kt,
                turn_delay_max_s=turn_delay_max_s,
                turn_rate_error_max=turn_rate_error_max,
            )
            if has_envelope
            else 0.0
        )
        if mid_dist_m < separation_threshold_m + mid_eta_m:
            _record_solver_diagnostic(
                diagnostic_out, DIAGNOSTIC_SAMPLED_MINIMUM, best_sample_time_s, best_sample_time_s
            )
            return False, best_sample_dist_m, best_sample_time_s

        # Push the two child intervals. DFS keeps memory small and tends to find nearby
        # conflicts quickly once an interval starts looking critical.
        left_t_stack[top + 1] = left_t_s
        right_t_stack[top + 1] = mid_t_s
        left_d_stack[top + 1] = left_dist_m
        right_d_stack[top + 1] = mid_dist_m
        point_stack[top + 1, 0], point_stack[top + 1, 1] = interval_points[0], mid_points
        closest_stack[top + 1, 0], closest_stack[top + 1, 1] = interval_closest[0], mid_closest

        left_t_stack[top] = mid_t_s
        left_d_stack[top] = mid_dist_m
        point_stack[top, 0] = mid_points
        closest_stack[top, 0] = mid_closest
        # The right child's right endpoint already occupies the reused slot.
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
    """
    Evaluate horizontal separation when one or both aircraft may execute one turn.

    For turning cases, this function is exact in speed and conservative in time:
    at each sampled time it computes the exact reachable relative-position hull for
    the constant-speed envelope, then uses scalar Lipschitz and directional
    projected-motion bounds to certify intervals as safe. Intervals that cannot be certified at the
    configured minimum width are treated as unsafe.

    When both target headings equal their initial headings and the constant and
    linear deviation bounds are zero, it uses the exact straight-line hull calculation.
    Nonzero deviation bounds retain the interval certificate and sampled diagnostics.
    A changed target heading
    requires a nonzero turn rate, however small the instructed turn. Headings and
    rates must be finite even for unchanged headings; invalid values raise
    ValueError. Deviation bounds must be finite and nonnegative, and the
    relative turn-rate error must be strictly less than one.

    Parameters
    ----------
    a_lat, a_lon : float
        Aircraft A current position.
    a_heading0_deg : float
        Aircraft A current heading (start of turn, or straight heading).
    a_target_heading_deg : float
        Aircraft A heading after turn (== heading0 if straight).
    a_speed_kt : float
        Aircraft A nominal speed in knots.
    a_turn_rate_deg_sec : float
        Aircraft A rate of turn in deg/s; 0.0 if straight.
    b_lat, b_lon : float
        Aircraft B current position.
    b_heading0_deg : float
        Aircraft B current heading.
    b_target_heading_deg : float
        Aircraft B heading after turn.
    b_speed_kt : float
        Aircraft B nominal speed in knots.
    b_turn_rate_deg_sec : float
        Aircraft B rate of turn in deg/s; 0.0 if straight.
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
        Maximum in-turn deviation in knots from the constant speed flown after
        the turn. Both speeds must remain within the aircraft's admissible
        interval. The default of zero requires a constant speed throughout.
    eta_const_m : float, optional
        Constant deviation-envelope term in metres, covering a bounded
        relative-position estimation error.
    eta_rate_mps : float, optional
        Linear deviation-envelope rate in metres per second. A differential wind bound
        contributes its magnitude directly, and a heading-estimate bound of
        `eps_i` radians per aircraft contributes `s_i_max * eps_i`.
    turn_delay_max_s : float, optional
        Deviation-envelope bound on turn-initiation delay in seconds.
    turn_rate_error_max : float, optional
        Deviation-envelope bound on the relative turn-rate error, as a fraction
        strictly below one.

    Returns
    -------
    tuple[bool, float, float]
        `(is_separated, min_distance_m, closest_time_s)`.

        For turning cases, `min_distance_m` and `closest_time_s` are informative
        sampled/certified estimates. The primary contract is the boolean separation
        result, which is sound with respect to the modelled envelope. If any
        deviation-envelope parameter is positive, the boolean decision also covers
        the corresponding bounded perturbation classes, while the distance/time pair
        remains a raw diagnostic of the constant-speed geometry.

        If timestamp spacing prevents further refinement, the decision is False,
        the distance is an interval lower bound and the time is unavailable (NaN).

    Notes
    -----
    The algorithm is:

    1. Evaluate the exact reachable relative-position hull at the interval endpoints.
    2. Use the endpoint distances and a Lipschitz constant to test whether the whole
       interval is already certified safe. By default this Lipschitz constant is the
       exact interval-local supremum of the corner relative speeds; the simpler global
       bound `a_max + b_max` remains available as an option.
    3. If needed, test projected-motion bounds along fixed directions from the two
       endpoint hulls and their combined hull. All speed corners must satisfy the
       threshold along the same direction throughout the interval.
    4. If neither bound certifies the interval, split it at its midpoint, evaluate that fixed-time hull
       exactly, and continue with the two child intervals using an explicit DFS stack.
    5. Treat any interval at or below `TURN_TIME_CERT_MIN_INTERVAL_S` that still
       cannot be certified as potentially unsafe.

    So the boolean return value is a certificate about the whole horizon, while the
    distance/time pair is a compact summary of the most critical sampled or certified
    point encountered during the search. All deviation envelopes are applied by
    inflating the threshold per evaluated time, not by changing the reachable-set
    geometry.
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
