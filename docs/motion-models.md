# Motion models and numerical limits

The [README](../README.md) provides runnable examples and migration guidance.
This reference describes the motion assumptions behind the separation
decision and the meaning of its diagnostics.

## Prescribed heading motion

`HeadingMotion` describes a velocity direction that follows one immediate,
fixed-rate shortest turn and then stays at the target heading. Initial and
target headings are in degrees clockwise from north. Turn rate is a
nonnegative magnitude in degrees per second. The shortest signed heading
difference determines direction, with a left turn at an exact 180-degree tie.
Equal initial and target headings describe straight flight.

Each aircraft's horizontal speed can be any measurable profile between
`speed_min_mps` and `speed_max_mps`. These bounds must hold throughout the
requested horizon, including climb/descent changes and the straight
continuation. No acceleration law is required. The heading law is prescribed
independently of speed, so a turn whose rate changes with speed does not
satisfy this model.

The interface supports `turn_direction="shortest"`,
`heading_law="fixed_rate"` and `turn_delay_s=0.0`. Other declarations return
`unsupported`. Changing the target heading with zero turn rate also returns
`unsupported`. These fields let adapters describe an unsupported case
explicitly; they do not enable directed turns, route turns or response delays.

## Coordinate frames

The geographic entry points are `certify_heading_separation_from_latlon` and
`certify_heading_separation_with_vertical_from_latlon`. Both accept `a_lat`,
`a_lon`, `b_lat` and `b_lon` in degrees, with east-positive longitude, and use
one shared conversion. Positions and motion descriptions must refer to the
same starting time. `HeadingMotion` contains no position or frame origin, so
it can be reused when checking an aircraft against different neighbours.

Aircraft A is the local origin. The conversion uses `latlon_to_local_xy`,
with the shorter signed longitude difference from A to B. If latitudes and
that longitude difference are expressed in radians, B's coordinates are:

```text
east_B  = R cos(latitude_A) longitude_difference
north_B = R (latitude_B - latitude_A)
```

Here `R = 6378137 m`. A has coordinates `(0, 0)`, so the heading solver receives
`(-east_B, -north_B)`, the position of A minus the position of B. Both aircraft's
headings are used directly as directions clockwise from the common north
axis. The frame is fixed for the query. All distance and time diagnostics
refer to this planar calculation. Swapping A and B changes the reference
latitude and can change the approximation slightly.

Longitude wrapping handles pairs that straddle the date line, including
equivalent `-180` and `180` positions. Latitude must be strictly between
`-90` and `90` degrees, and longitude must be in `[-180, 180]`. Non-finite
coordinates, poles and out-of-range coordinates raise `ValueError`. An
exactly 180-degree longitude difference also raises `ValueError` because its
local direction is ambiguous. The combined function validates coordinates
even when vertical separation would suffice immediately.

The local approximation needs separate error bounds if a caller requires a
guarantee about physical separation. The conversion does not account for
Earth curvature or differences in local north between the aircraft, or
estimate the resulting error. Bounds on these differences must hold throughout
the checked interval and be included in the applicable
[deviation bounds](#deviation-bounds). A bound on the initial position alone
does not cover later projection or heading-frame error. The model is intended
for local encounters; valid coordinates do not establish its accuracy.

For callers that already have positions and headings in a common Cartesian
east/north frame, `certify_heading_separation` and
`certify_heading_separation_with_vertical` accept `relative_position_m`
directly, with A minus B and east before north, in metres. The geographic
functions perform the conversion and call these same solvers with the same
options. The returned types, status meanings, deviation envelopes and
vertical timing rules are identical.

## Speed-profile enclosure

The fixed-time position for a constant speed is linear in that speed. The
two independent speed intervals therefore give an exact relative-position
convex hull at each time for the constant-speed model. The turn-aware core
tests separation between those times using scalar and directional bounds,
subdividing intervals when necessary. A turning encounter can require a
different separating direction near the closest approach. The heading
interface allows up to 16 additional bisections of intervals three seconds
or shorter, shared across the whole query. This limits the work spent on
close encounters. Every interval still requires a separation bound.

To cover varying speed, the heading interface compares each profile at time
`t` with its mean speed over `[0, t]`. That mean lies inside the declared
interval, so the corresponding constant-speed position is already covered
by the hull. A deviation envelope bounds the difference between the two
positions.

### Bounding the displacement error

Consider one aircraft over a time `t > 0`. Let `v` denote its speed, `u` its
unit heading vector, and `rho` the difference between its maximum and
minimum speeds. Subtracting the displacement at the mean speed gives

$$
\int_0^t (v(s)-\bar v)u(s)\,ds =
\frac{1}{t} \int_0^t \int_0^s
(v(s)-v(r))(u(s)-u(r))\,dr\,ds .
$$

Expanding the product and using symmetry gives the identity. It is useful
because the speed difference is at most `rho`, and times on the same
straight leg contribute nothing.

Let `a` be the time spent turning by time `t`, with turn rate `omega` in
radians per second and sweep `theta = omega a`. For two times within the
turn the distance between the unit vectors is at most the arc length
`omega (s - r)`. Integrating this bound over `0 ≤ r ≤ s ≤ a` gives
`omega a³ / 6`. When only the earlier time lies in the turn, the distance
is the chord `2 sin(omega (a - r) / 2)`. Its integral over
`0 ≤ r ≤ a ≤ s ≤ t` is `4 (t - a) (1 - cos(theta / 2)) / omega`.

Multiplying the sum by `rho / t` gives a displacement bound in metres.
The implementation uses the equivalent expression below to avoid
cancellation for small sweeps. Here `f = a / t` and `sinc(x) = sin(x) / x`,
with `sinc(0) = 1`.

$$
E(t) = \frac{\rho a\theta}{2}
\left(\frac{f}{3} + (1-f)\operatorname{sinc}^2(\theta/4)\right).
$$

During the turn this reduces to `rho omega t² / 6`. After the turn,
`a` and `theta` are fixed and `f` decreases. The bound continues to
grow because for a shortest turn `sinc²(theta / 4) ≥ 8 / π² > 1/3`.
The horizon value therefore covers every earlier time. The bound is zero
for straight flight, a single allowed speed or a zero-length horizon.

### Checking the whole horizon

Write $H(t)$ for the relative-position hull obtained from the two
constant-speed intervals. At any time $t \le T$, the two mean speeds give a
point in $H(t)$, even though these means can change with $t$. By the triangle
inequality, the actual relative position $r(t)$ satisfies

$$
\|r(t)\| \ge \operatorname{dist}(0,H(t)) - E_A(T) - E_B(T) - P(T),
$$

where $P(T)$ covers the [additional errors](#deviation-bounds). This is why
the first check adds both displacement bounds and the error allowance to
the required separation. It must bound the hull distance throughout the
horizon.

If the smallest sampled distance falls below the caller's requested
separation, the solver checks the four combinations of minimum and maximum
speeds at that time. Each pair describes an admissible constant-speed
trajectory. If any pair comes closer than the requested distance, the
solver returns `unresolved`. This check matters because a numerical fallback
can enclose the hull in a rectangle whose closest point is unreachable.

### Direct projection of varying speeds

For an inconclusive turn, a second check can avoid the mean-speed allowance.
Fix a unit direction $n$ and write $g_i(s)=n\cdot u_i(s)$ for each aircraft's
projected heading. With speed limits $L_i,U_i$, define

$$
m_i(x)=\min(L_i x,U_i x),\qquad M_i(x)=\max(L_i x,U_i x).
$$

Before additional errors, the smallest attainable projection of A minus B is

$$
q_n(t)=n\cdot r_0+\int_0^t
\big[m_A(g_A(s))-M_B(g_B(s))\big]\,ds.
$$

The speed choices are independent. A takes its lower speed when its
projection is positive and its upper speed when negative. B does the
opposite. These choices attain the minimum because the model permits
measurable speed changes. During the turn each projected heading is
sinusoidal, so the integral can be split at its zeros. After the turn the
integrand for that aircraft is constant.

On $[a,b]$, suppose $\ell_i \le g_i(s) \le h_i$. Both speed functions
above are nondecreasing because the speeds are nonnegative. Hence
$v_-=m_A(\ell_A)-M_B(h_B)$ and $v_+=m_A(h_A)-M_B(\ell_B)$ bound the
derivative of $q_n$ from below and above. Integrating from each end gives

$$
q_n(t)\ge\max\{q_n(a)+v_-(t-a),\ q_n(b)-v_+(b-t)\}.
$$

The minimum of the right-hand side occurs at an endpoint or where the
lines intersect inside the interval. Since $\|r(t)\|\ge n\cdot r(t)$,
subtracting $P(T)$ from this minimum gives a lower bound on separation.
Speed variation is already included in the integral.

The solver tries directions from the constant-speed hull and perpendiculars
to both final tracks. A perpendicular removes that aircraft's speed
uncertainty from the straight continuation while retaining the preceding
turn. Different intervals can use different directions. Acceptance requires
coverage of the entire lateral horizon. An exhausted search remains unresolved.


## Deviation bounds

The caller can declare additional errors through these parameters:

| Parameter | Meaning | Contribution to threshold inflation at horizon `T` |
| --- | --- | --- |
| `relative_position_error_m` on the query | Bound on the norm of the initial relative-position error | The supplied bound |
| `relative_velocity_error_mps` on the query | Pointwise bound on the norm of an additive relative-velocity error | The supplied bound times `T` |
| `heading_deviation_max_deg` on each `HeadingMotion` | Pointwise circular direction difference from that aircraft's prescribed heading law | `2 U T sin(delta / 2)`, with maximum speed `U` and angular bound `delta` in radians |

The initial enclosure adds these contributions to the speed-profile envelopes. The direct refinement subtracts the same additional-error allowance from its projected distance bounds.
`result.inflation_m` reports the threshold increase for the initial enclosure check. For an
unsupported declaration it is zero because no certificate is attempted.

The heading bound applies at every instant. A tolerance on the final heading
or on turn rate alone does not establish it. Bounds must describe the same
reference frame and velocity decomposition as the declared motion.

Common additive drift cancels from relative velocity. Differential wind can
be included through a valid relative-velocity bound, but that bound does not
establish that the executed heading law is unchanged. Any wind-induced
direction change must also be covered by the motion declaration or a valid
heading-deviation bound. The library does not derive these bounds from
weather, aircraft performance or simulator settings.

## Diagnostics

The decision concerns the declared motion enclosure over the complete
horizon. The optional `base_` diagnostics describe the underlying
constant-speed hull before accounting for the deviation envelope.

| `diagnostic_kind` | `base_min_distance_m` | Time information |
| --- | --- | --- |
| `straight_minimum` | Minimum distance to the computed straight-flight hull | `base_closest_time_s` is the time reconstructed from that projection. |
| `sampled_minimum` | Smallest sampled turn-hull distance | `base_closest_time_s` is the sample time. |
| `interval_bound` | Lower bound on hull distance over an interval | `base_bound_interval_s` gives the endpoints; `base_closest_time_s` is `None`. |
| `None` | Unavailable | No distance/time diagnostics are supplied. |

For straight flight the hull normally represents exactly the reachable displacements. If the [numerical fallback](#numerical-limits) replaces it with an enclosing rectangle, the closest point may be unreachable. The reported distance and time then describe the enclosure.

A sampled minimum is not a continuous-time lower bound. Subtracting
`inflation_m` from it does not produce an executed-motion safety margin.
Neither a closest-approach time nor a bound interval identifies first
separation loss. Use `status` for acceptance; computing a conflict-onset time
requires a separate calculation.

When the directional speed-profile check establishes separation, `profile_min_distance_lower_bound_m` gives its lower bound on distance over the whole lateral horizon, after the declared additional displacement errors. `profile_bound_interval_s` identifies the interval with the smallest computed bound; it is not a closest-approach interval. Both fields are `None` for results from the initial enclosure check and for unresolved or unsupported queries. The retained `base_` diagnostics and `inflation_m` still describe the initial enclosure and may not establish separation on their own.

## Numerical limits

The enclosure and geometric arguments use exact real arithmetic. The
implementation uses floating-point arithmetic with an empirical `1e-6 m`
guard. It does not provide validated interval arithmetic or a proved bound
on accumulated rounding error. A `certified_safe` status inherits this
numerical limitation as well as the caller's motion assumptions. The margin
applies to straight and turning checks, including zero-length horizons.
When a computed lower bound is within a rounding step of the guarded
threshold, the decision can depend on whether the compiler combines a
multiplication and subtraction into one operation.

The directional speed-profile refinement requires a further 25 m of clearance, matching the exclusion band used in its independent high-precision validation. This is an additional acceptance requirement; it is not included in the reported distance bound and does not constitute a proved rounding-error bound. The same input-domain restrictions apply to both calculations.

Hull construction uses a shared monotone-chain algorithm with filtered
orientation signs and an exact expansion fallback for ambiguous signs. If
coordinate scaling or product exponents prevent that fallback, it returns an
enclosing rectangle. This preserves containment at the cost of a looser
distance bound. These predicates do not bound the errors in trajectory
construction, distance calculations or time certification.

The numerical domain limits the initial relative distance plus maximum
total travel, and the inflated separation threshold, to about 8.8 million
metres. The shared limit is the guard divided by 512 times binary64 machine
epsilon. It keeps floating-point spacing small relative to the guard; the
factor is an engineering resolution policy. Separate speed and time limits
prevent overflow in intermediate calculations.

Queries outside the supported numerical domain return `unresolved` from
the heading interface. Legacy lateral functions return `False` with
unavailable distance/time diagnostics. These outcomes do not establish a
conflict. The [numerical validation guide](../paper/validation.md) describes
the independent checks and their scope.

## Existing lateral core

Both turning interfaces use the same [fixed-rate motion model](../geometric_safety/_motion.py).
The signed sweep and turn duration determine the path at every speed.
The [interval solver](../geometric_safety/relevant_aircraft.py) works in metres
and seconds. The heading interface also uses the same turns in its
[direct speed-profile calculation](../geometric_safety/_speed_profiles.py).

`catch_up_projection_interval` uses one convex projection for straight
headings. Its exact-real geometry also covers measurable speed variation
within the declared intervals, since each accumulated displacement depends
only on the mean speed over that interval.

If you supply `velocity_hull`, the solver uses it directly. Despite its name, this array contains **relative displacements in metres**, including zero. Recompute it with `compute_relative_velocity_hull` whenever either heading, either speed interval or the horizon changes. The solver cannot detect a hull left over from a different query. A `rel_pos_override` replaces the geographic positions with A minus B in metres, east first and north second.

`catch_up_projection_interval_with_turns` assumes constant speed over the
horizon unless one of its specific deviation envelopes is supplied. It uses
exact fixed-time reachable hulls and sufficient continuous-time interval
checks. A scalar distance bound handles easy intervals, and projected-motion
bounds along separating directions can certify additional intervals before
subdivision.

The optional `turn_speed_schedule_uncertainty_kt` limits the difference between each in-turn speed and the constant speed flown after the turn. Both must lie in the declared speed interval. For example, with a nominal speed of 250 kt, a range of 220–280 kt and a 10 kt allowance, an aircraft that maintains 270 kt after the turn may fly at 260–280 kt during it. Use `certify_heading_separation` when speed may vary throughout the horizon.

## Vertical filtering

The package also provides an independent vertical cleared-band timing
check. It is an engineering extension and is not part of the lateral-only
paper experiments. `certify_heading_separation_with_vertical` applies it to
the heading interface and determines the required lateral horizon internally.
The existing combined functions use the same timing calculation.

`time_to_vertical_overlap_resolution` calculates when the two remaining
current-to-selected flight-level bands become separated by the required
vertical gap. Supply `vertical_rate_fpm` as a shared minimum climb/descent
rate magnitude. Direction is determined by current and selected levels.
Defaults are 1,000 ft/min and a gap of 10 flight levels. Negative rate inputs
are treated as magnitudes.

For a climb, the possible altitude band extends from the level reached at
the minimum rate up to the selected level. For a descent, it extends from
the selected level up to the level reached at the minimum rate. Faster
motion remains inside these bands. For example, a climb from FL100 to FL120
at no less than 1,000 ft/min puts the aircraft somewhere in [FL105, FL120]
after 30 seconds. Once the two bands have the required gap, their subsequent
shrinkage preserves that separation.

This argument permits different, time-varying rates for the two aircraft,
each no less than the supplied minimum until its selected level is reached.
Both must move towards their selected levels without overshoot and then
remain there. The calculation compares whole altitude bands, rather than
assuming that flying both aircraft at the minimum rate gives the smallest
vertical separation. If the aircraft have different guaranteed minimum
rates, use the smaller as the shared lower bound; this may postpone the
calculated resolution time.

Band edges are rounded towards one another to multiples of 10 flight levels
by default. Pass `rounded=0` to the standalone helper, or
`vertical_rounding_fl=0` to a combined function, to disable that rounding.
The standalone and legacy checks raise `ValueError` if the magnitude of an edge's grid index exceeds `2**52`. The combined heading check falls back to the full lateral horizon for levels or grid sizes outside its supported range.
The standalone helpers and existing combined functions apply a tolerance of
`1e-9` flight levels to each compared edge at a grid boundary. An edge within
that tolerance can be treated as lying on the boundary. This can enlarge the
reported gap by up to `2e-9` flight levels, or `2e-7` ft, before accounting for
other floating-point error. The tolerance suppresses changes of grid cell
caused by tiny boundary differences; it is not an error bound on the motion
calculation.

The heading interface's combined check separately verifies the unrounded
gap using exact integer arithmetic on the supplied floating-point values.
The grid tolerance therefore cannot reduce the requested minimum gap for
this interface. If a proposed resolution time is early, the check moves it
later and verifies it again. The returned time is sufficient for separation
and need not be the first possible time.

For example, one aircraft remains at FL100 while the other climbs immediately
from FL100 to FL120 at no less than 1,000 ft/min:

```python
from geometric_safety import time_to_vertical_overlap_resolution

resolution_time_s = time_to_vertical_overlap_resolution(
    a_current_fl=100.0,
    a_selected_fl=100.0,
    b_current_fl=100.0,
    b_selected_fl=120.0,
    vertical_rate_fpm=1000.0,
    required_gap_fl=10.0,
    rounded=10,
)
print(resolution_time_s)
```

Output:

```text
60.0
```

`VERTICAL_OVERLAP_NEVER_RESOLVES_S` is the sentinel `-1.0` returned when
the bands never resolve under the model. A return value of zero means the
bands are already separated.

The combined functions use this calculation to shorten the lateral horizon.
`catch_up_projection_interval_with_vertical` uses straight headings, and
`catch_up_projection_interval_with_turns_and_vertical` includes turns:

```python
from geometric_safety import catch_up_projection_interval_with_turns_and_vertical

is_safe, _, _, resolution_time_s = catch_up_projection_interval_with_turns_and_vertical(
    a_lat=51.0,
    a_lon=-1.0,
    a_heading0_deg=0.0,
    a_target_heading_deg=45.0,
    a_speed_kt=300.0,
    a_turn_rate_deg_sec=1.5,
    a_current_fl=100.0,
    a_selected_fl=100.0,
    b_lat=51.15,
    b_lon=-0.7,
    b_heading0_deg=90.0,
    b_target_heading_deg=90.0,
    b_speed_kt=280.0,
    b_turn_rate_deg_sec=0.0,
    b_current_fl=100.0,
    b_selected_fl=120.0,
    separation_threshold_m=5.0 * 1852.0,
    speed_diff_kt=20.0,
    projection_time_s=120.0,
    vertical_rate_fpm=1000.0,
    required_vertical_gap_fl=10.0,
    vertical_rounding_fl=10,
)
print(bool(is_safe), resolution_time_s)
```

Output:

```text
True 60.0
```

If vertical bands are already resolved, the combined decision is safe and
the returned lateral diagnostics describe the geometry at time zero. If
they never resolve, the lateral solver checks the full requested horizon.
Otherwise, it only checks up to the vertical resolution time, capped at the
requested horizon.

The heading interface's combined function takes `minimum_vertical_rate_fpm`
explicitly. It returns a `CombinedHeadingAssuranceResult` with:

- `status` and `reason` for the whole requested horizon;
- `vertical_resolution_time_s`, or `None` if no usable resolution time was established;
- `lateral_horizon_s`, capped at the requested horizon;
- `lateral_result`, the heading solver's result over that lateral interval.

If the altitude bands are already separated, the combined result is
`certified_safe`, the lateral horizon is zero and `lateral_result` is `None`.
The horizontal law can be unsupported in this case, since vertical
separation alone establishes the condition. Malformed numeric inputs still
raise `ValueError`. Otherwise, a required lateral check retains its normal
`certified_safe`, `unresolved` or `unsupported` status. Its inflation, distance
and time diagnostics describe only the interval actually checked.

Unlike the existing combined functions, this interface rejects negative
minimum rates, negative gaps and negative or non-integer rounding steps.
A zero minimum guarantees no vertical progress. It can still certify bands
that are separated initially. Flight levels describe exact levels within
the model; there is no altitude-error allowance in this interface.

If the vertical calculation cannot supply a verified, representable time,
the combined function retains the full lateral horizon. The numerical guard
and exact verification are shared in `vertical.py`. When a proposed time is
early, the remaining gap deficit divided by the minimum rate gives a
conservative additional delay. At least one compared band edge must keep
moving at that rate until the required gap is reached, provided the selected
levels can supply it. The corrected time is rounded upward to a floating-point
value and checked again. The lateral solver retains its own
[numerical limits](#numerical-limits). See the
[combined example](../README.md#include-vertical-separation) for a complete call.

The minimum rate must bound progress from the start of the interval until
the selected level is reached. An eventual rate does not cover an initial
delay or ramp-up. The lateral speed and turn assumptions must also hold
throughout the lateral check, including during altitude changes.

A zero required vertical gap retains the mathematical nonnegative-gap
criterion in the library. It does not disable vertical checking and can make
coincident, zero-width altitude bands satisfy that criterion. The visualiser
requires a positive gap. When vertical checking is enabled, API requests
must explicitly declare both aircraft's current and selected levels and the
minimum climb/descent rate; omitted values cannot support a certificate.
