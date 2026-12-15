# Motion models and numerical limits

The [worked examples](usage-guide.md) show how to assess a proposed heading instruction. This reference describes which trajectories the calculation covers, how it bounds the distance between the aircraft and how to interpret the result.

## Prescribed heading motion

Each aircraft either maintains its heading or turns immediately at a constant rate and then maintains its target heading. `HeadingMotion` takes headings in degrees clockwise from north and the magnitude of the turn rate in degrees per second. The aircraft turns through the smaller angle. For a change of exactly 180° it turns left.

The heading interface calculates with binary64 values (Python `float`).
It accepts integers and real NumPy scalars that convert exactly. Boolean
values and arrays passed as individual scalar arguments raise `ValueError`.
Large integer headings are reduced modulo 360 before conversion. Inputs
that would lose precision during conversion raise `ValueError`. In particular,
rounding a target just below 180° to 180° can reverse a turn starting from
north, and rounding down a required altitude gap can admit a smaller gap.
Choose bounds that still cover the intended motion when expressed as floats.

The horizontal speed of each aircraft may be any measurable function of time between `speed_min_mps` and `speed_max_mps`. These limits apply throughout the lookahead period, including any climb or descent. The calculation places no limit on acceleration. The turn rate is independent of speed.

`HeadingMotion.from_knots` converts the lower and upper speed limits from knots to m/s using 1852/3600. For straight flight, this constructor allows the target heading and turn rate to be omitted. With `HeadingMotion` set the target equal to the initial heading and the turn rate to zero.

Both constructors support `turn_direction="shortest"`, `heading_law="fixed_rate"` and `turn_delay_s=0.0`. A lateral check returns `unsupported` for an explicitly directed turn, a route turn, a speed-dependent turn, a positive response delay or a change of heading with zero turn rate. If the altitude bands are already sufficiently far apart, the combined check requires no lateral calculation.

## Coordinate frames

The geographic entry points are `HeadingPair.from_latlon`,
`certify_heading_separation_from_latlon` and
`certify_heading_separation_with_vertical_from_latlon`. All accept `a_lat`,
`a_lon`, `b_lat` and `b_lon` in degrees, with east-positive longitude, and use
one shared conversion. Positions and motion descriptions must refer to the
same starting time. `HeadingMotion` contains no position or frame origin, so
it can be reused when checking an aircraft against different neighbours.

Aircraft A is the local origin. The conversion uses `latlon_to_local_xy`,
with the shorter signed longitude difference from A to B. The following
expressions for B's coordinates use latitudes and a longitude difference
in radians.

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

The projection is a local approximation. It neglects the curvature of the Earth and the difference in local north between the two aircraft. The library does not estimate these errors. To draw conclusions about physical separation, the [deviation bounds](#deviation-bounds) must cover the effects of the projection throughout the interval. An initial position error bound alone cannot account for subsequent errors in the direction of flight.

In a common Cartesian frame, `HeadingPair`, `certify_heading_separation` and `certify_heading_separation_with_vertical` take `relative_position_m` directly. It is the position of A minus the position of B in metres, east first and north second. The geographic functions use the same calculation after converting the coordinates.

## Speed-profile enclosure

For a prescribed heading and a constant speed, displacement at any given time is proportional to speed. The four combinations of lower and upper speed limits therefore determine a convex hull of relative positions. At that instant the hull contains exactly the positions attainable at constant speeds.

The [interval calculation](#from-the-speed-intervals-to-a-continuous-time-bound) bounds the distance between samples. If the bound is inconclusive, the solver can subdivide the interval and try a different separating direction on each part. The heading interface allows up to 16 further bisections of intervals lasting three seconds or less, shared across the entire calculation. Confirming separation still requires a bound over every interval.

When speed varies, the mean speed of each aircraft over `[0, t]` lies within its speed limits. The hull therefore includes the relative position the aircraft would reach by flying at those mean speeds. The following calculation bounds the difference between this position and the one reached when speed varies.

### Bounding the displacement error

Consider one aircraft over a time `t > 0`. Let `v` denote its speed, `u` its
unit heading vector, and `rho` the difference between its maximum and
minimum speeds. Subtracting the displacement at the mean speed gives

```math
\int_0^t (v(s)-\bar v)u(s)\,ds =
\frac{1}{t} \int_0^t \int_0^s
(v(s)-v(r))(u(s)-u(r))\,dr\,ds.
```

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

```math
E(t) = \frac{\rho a\theta}{2}
\left(\frac{f}{3} + (1-f)\,\mathrm{sinc}^2(\theta/4)\right).
```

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

```math
\|r(t)\| \ge \mathrm{dist}(0,H(t)) - E_A(T) - E_B(T) - P(T),
```

where $P(T)$ covers the [additional errors](#deviation-bounds). This is why
the first check adds both displacement bounds and the error allowance to
the required separation. It must bound the hull distance throughout the
horizon.

A small sampled distance can arise from a [numerical fallback](#numerical-limits) that encloses the hull in a rectangle. The closest point of the rectangle may be unreachable. If a sample falls below the required separation, the solver therefore tests the four pairs of speed limits at that time. Each pair describes a possible constant-speed trajectory. If any pair gives less than the required separation, the result is `unresolved`.

The [interval bounds](#from-the-speed-intervals-to-a-continuous-time-bound) explain how the solver covers the time between samples.

### Direct projection of varying speeds

For an inconclusive turn, a second check can avoid the mean-speed allowance.
Fix a unit direction $n$ and write $g_i(s)=n\cdot u_i(s)$ for each aircraft's
projected heading. With speed limits $L_i,U_i$, define

```math
m_i(x)=\min(L_i x,U_i x),\qquad M_i(x)=\max(L_i x,U_i x).
```

Before additional errors, the smallest attainable projection of A minus B is

```math
q_n(t)=n\cdot r_0+\int_0^t
\big[m_A(g_A(s))-M_B(g_B(s))\big]\,ds.
```

The speed choices are independent. A takes its lower speed when its
projection is positive and its upper speed when negative. B does the
opposite. These choices attain the minimum because the model permits
measurable speed changes. During the turn each projected heading is
sinusoidal, so the integral can be split at its zeros. After the turn the
integrand for that aircraft is constant.

To see how [the code](../geometric_safety/_speed_profiles.py) evaluates
this expression, write $c_i=(U_i+L_i)/2$ and $w_i=(U_i-L_i)/2$. Then
$m_i(x)=c_i x-w_i|x|$ and $M_i(x)=c_i x+w_i|x|$. Both absolute-value
terms therefore enter $q_n$ with a minus sign. Each aircraft contributes
two integrals, of $g_i$ and of $|g_i|$. For $t$ beyond its turn end $\tau$,
the straight leg adds $(t-\tau)g_i(\tau)$ and $(t-\tau)|g_i(\tau)|$
respectively. Taking the absolute value after integrating would allow
positive and negative contributions to cancel.

On $[a,b]$, suppose $\ell_i \le g_i(s) \le h_i$. Both speed functions
above are nondecreasing because the speeds are nonnegative. Hence
$v_-=m_A(\ell_A)-M_B(h_B)$ and $v_+=m_A(h_A)-M_B(\ell_B)$ bound the
derivative of $q_n$ from below and above. Integrating from each end gives

```math
q_n(t)\ge\max\{q_n(a)+v_-(t-a),\ q_n(b)-v_+(b-t)\}.
```

The minimum of the right-hand side occurs at an endpoint or where the
lines intersect inside the interval. Since $`\|r(t)\|\ge n\cdot r(t)`$,
subtracting $P(T)$ from this minimum gives a lower bound on separation.
Speed variation is already included in the integral.

The solver tries directions from the constant-speed hull and perpendiculars
to both final tracks. A perpendicular removes that aircraft's speed
uncertainty from the straight continuation while retaining the preceding
turn. Different intervals can use different directions. Acceptance requires
coverage of the entire lateral horizon. An exhausted search remains unresolved.

## Deviation bounds

The following bounds account for errors in the initial position and in the subsequent motion.

| Parameter | Meaning | Contribution to threshold inflation at horizon `T` |
| --- | --- | --- |
| `relative_position_error_m` on the query | Bound on the norm of the initial relative-position error | The supplied bound |
| `relative_velocity_error_mps` on the query | Pointwise bound on the norm of an additive relative-velocity error | The supplied bound times `T` |
| `heading_deviation_max_deg` on each `HeadingMotion` | Pointwise circular direction difference from that aircraft's prescribed heading law | `2 U T sin(delta / 2)`, with maximum speed `U` and angular bound `delta` in radians |

The first check adds these errors to the allowance for varying speed. `result.inflation_m` gives the total increase in the separation threshold, in metres. It is zero for unsupported motion. The direct projection calculation instead subtracts the error allowance from the projected distances.

The heading bound applies at every instant. An initial heading error of
one degree can change a left turn from 000° to 180° into a right turn
from 001° to 180°. The resulting directions can differ by nearly 180°
during the manoeuvre. A tolerance on the target or turn rate alone is
also insufficient. Use bounds in the same frame as the declared motion.

Common additive drift cancels from relative velocity. Differential wind can
be included through a valid relative-velocity bound, but that bound does not
establish that the executed heading law is unchanged. Any wind-induced
direction change must also be covered by the motion declaration or a valid
heading-deviation bound. The library does not derive these bounds from
weather, aircraft performance or simulator settings.

## Diagnostics

The status applies to the entire lookahead period. The optional `base_` diagnostics describe the constant-speed hull before any allowance for deviations.

| `diagnostic_kind` | `base_min_distance_m` | Time information |
| --- | --- | --- |
| `straight_minimum` | Minimum distance to the computed straight-flight hull | `base_closest_time_s` is the time reconstructed from that projection. |
| `sampled_minimum` | Smallest sampled turn-hull distance | `base_closest_time_s` is the sample time. |
| `interval_bound` | Lower bound on hull distance over an interval | `base_bound_interval_s` gives the endpoints. `base_closest_time_s` is `None`. |
| `None` | Unavailable | No distance/time diagnostics are supplied. |

For straight flight the hull normally represents exactly the reachable displacements. If the [numerical fallback](#numerical-limits) replaces it with an enclosing rectangle, the closest point may be unreachable. The reported distance and time then describe the enclosure.

The aircraft may come closer between samples. Subtracting `inflation_m` from the smallest sampled distance therefore cannot give a guaranteed margin. The time of closest approach and the endpoints of an interval also give no direct indication of when separation would first be lost.

When the [direct projection calculation](#direct-projection-of-varying-speeds) confirms separation, `profile_min_distance_lower_bound_m` gives a lower bound for the whole lateral check, including the specified errors. `profile_bound_interval_s` identifies the interval with the lowest bound. Closest approach may occur elsewhere. Both fields are `None` in all other cases. The `base_` diagnostics and `inflation_m` still describe the first check, which may have been inconclusive.

## Prediction intervals

`HeadingPair.check(t)` uses the same calculation as the corresponding
single-call function. The relative position and any verified vertical
resolution time are fixed when the pair is created. All horizons start
at the same instant.

Supply an integer `steps` between 1 and `2**53` and a finite positive
`step_s`. The final endpoint must be finite. The mask has one entry per step.

For a grid with step duration $s$, `relevance_mask` first checks the entire
horizon. An unsupported result retains every interval. For an unresolved
result it searches for a shorter prefix by bisection. Once vertical separation
caps the lateral horizon, every later endpoint requires the same lateral
check, so the search skips those repeated evaluations.
A successful check through $ks$ covers every interval $[is,(i+1)s]$ with
$0\le i<k$. Only such a check can mark the first $k$ entries `False`.
The implementation rounds an interval end upwards if the product of the
index and the supplied binary64 duration rounded down.

The search may miss a longer certifiable prefix. In particular, a change
of horizon can affect which directions the finite solver tries. This can
leave extra intervals marked `True` but cannot justify skipping an
unchecked interval. All entries from the first retained interval onwards
remain `True`, even if the aircraft subsequently diverge. See the
[overtaking example](../README.md#filter-prediction-intervals).

## Numerical limits

The enclosure and geometric arguments use exact real arithmetic. The
floating-point implementation uses two separate acceptance margins.

- The initial enclosure check requires `1e-6 m` of clearance beyond the inflated threshold, including for straight flight and zero-length horizons.
- The direct speed-profile check requires 25 m beyond the requested separation after accounting for the declared errors. This matches the exclusion band in the high-precision validation. The reported lower bound includes the errors and leaves the 25 m margin for the comparison.

The [numerical checks](../paper/validation.md) provide empirical evidence for these margins. The accumulated rounding error across all admissible inputs remains unknown. Within one rounding step of the threshold, the decision can depend on whether the compiler combines a multiplication and subtraction into one operation.

Hull construction uses a shared monotone-chain algorithm with filtered
orientation signs and an exact expansion fallback for ambiguous signs. If
coordinate scaling or product exponents prevent that fallback, it returns an
enclosing rectangle. This preserves containment at the cost of a looser
distance bound. These predicates do not bound the errors in trajectory
construction, distance calculations or time certification.

The numerical domain limits the initial relative distance plus maximum
total travel, and the inflated separation threshold, to about 8.8 million
metres. The shared limit is the guard divided by 512 times binary64 machine
epsilon. The factor of 512 keeps the spacing between representable values small
compared with the guard. Separate speed and time limits prevent overflow
in intermediate calculations.

Queries outside the supported numerical domain return `unresolved` from
the heading interface. Legacy lateral functions return `False` with
unavailable distance/time diagnostics. These outcomes do not establish a
conflict. The [numerical validation guide](../paper/validation.md) describes
the independent checks and their scope.

## Lateral separation at constant speeds

Both interfaces use the same [fixed-rate turn model](../geometric_safety/_motion.py). The angle and duration of the turn determine the path at each speed. The [interval solver](../geometric_safety/relevant_aircraft.py) works in metres and seconds. The [direct projection calculation](../geometric_safety/_speed_profiles.py) uses the same heading as a function of time.

`catch_up_projection_interval` uses one convex projection for straight
headings. Its exact-real geometry also covers measurable speed variation
within the declared intervals, since each accumulated displacement depends
only on the mean speed over that interval.

The optional `velocity_hull` contains **relative displacements in metres**, including zero. The solver uses this array directly and cannot detect a hull calculated for a different encounter. Recompute it with `compute_relative_velocity_hull` whenever either heading, either speed interval or the lookahead period changes. An optional `rel_pos_override` replaces the geographic positions with the position of A relative to B in metres, east first and north second.

`catch_up_projection_interval_with_turns` assumes constant speeds unless one of the [deviation bounds for turns](#deviations-during-a-turn) is specified. It bounds separation over each interval, first using the rate at which the distance can change and then, if necessary, by projecting the relative motion onto selected directions.

### From the speed intervals to a continuous-time bound

Let $r_0=p_A(0)-p_B(0)$ and let $u_i(t)$ denote the unit heading vector of aircraft $i$. Write $[L_i,U_i]$ for its speed interval. For fixed headings the relative velocities form the convex set

```math
V=\{s_Au_A-s_Bu_B : s_i\in[L_i,U_i],\ i=A,B\}.
```

Its four corners $v_j$ determine the set of all displacements over a lookahead period $T$.

```math
\{tv:0\le t\le T,\ v\in V\}=\mathrm{conv}\{0,Tv_1,Tv_2,Tv_3,Tv_4\}.
```

The weights of the four terms $Tv_j$ in a convex combination sum to some $\lambda\in[0,1]$. For $\lambda>0$, normalising those weights gives a velocity in $V$ at time $\lambda T$. Conversely, scaling any convex combination of the corners by $t/T$ gives a point in this hull for $T>0$. At $T=0$ the only displacement is zero. Projecting $-r_0$ onto the hull gives the minimum separation as the distance from $-r_0$ to the hull.

For a turn, let $`b_i(t)=\int_0^t u_i(x)\,dx`$. The [motion calculation](../geometric_safety/_motion.py) integrates the rotating heading up to turn completion and adds the straight displacement afterwards. At any fixed time the positions for constant speeds form the hull

```math
H(t)=\{r_0+s_A b_A(t)-s_B b_B(t) : s_i\in[L_i,U_i],\ i=A,B\}.
```

The four pairs of speed limits still determine the hull, even when it reduces to a segment or point. Let $d(t)$ be its distance from the origin. A point with fixed convex weights moves no faster than the fastest corner, so a speed bound $L$ for all four corners on $[a,b]$ gives $|d(t)-d(s)|\le L|t-s|$ on that interval. Adding the lower estimates from the endpoints gives

```math
d(t)\ge \frac{d(a)+d(b)-L(b-a)}{2}.
```

The sum of the maximum speeds is always a valid $L$. A tighter value follows from the squared relative speed $s_A^2+s_B^2-2s_A s_B\cos(\Delta h)$. Between turn completions the heading difference $\Delta h$ is linear, so it suffices to check each endpoint and any crossing of an odd multiple of $\pi$.

If this bound is inconclusive, the [interval calculation](../geometric_safety/_intervals.py) tries directions from the closest points of the two endpoint hulls and their combined hull. For a fixed unit direction, the projection $q$ of a corner with projected velocity in $[m,M]$ satisfies

```math
q(t)\ge\max\{q(a)+m(t-a),\ q(b)-M(b-t)\}.
```

The minimum of the right-hand side occurs at an endpoint or where the two lines meet. A common lower bound for all four corners also holds for every convex combination. The solver applies the deviation allowance at the right endpoint since it is nondecreasing. If neither bound suffices, the solver bisects the interval. A sample below the required distance or an interval left unresolved at the subdivision limit prevents acceptance.

### Deviations during a turn

The optional `turn_speed_schedule_uncertainty_kt` limits the difference between each speed during the executed turn and the single constant speed flown before and after it. All speeds must lie in the declared interval. With a range of 220–280 kt and a 10 kt allowance, an aircraft maintaining 270 kt outside the turn may fly at 260–280 kt during it. Use `HeadingPair` when speed may vary throughout the horizon.

`turn_delay_max_s` bounds the time before the turn starts. The turn then follows the same direction to the same absolute target, at the nominal rate multiplied by $1+e$ for a fixed error $|e|\le E<1$. Supply $E$ as `turn_rate_error_max`. A separate direction error of at most $\varepsilon$ radians throughout the motion contributes at most $U\varepsilon$ to `eta_rate_mps` for an aircraft of maximum speed $U$.

<details>
<summary>Why the speed, delay and rate allowances can be combined</summary>

Consider one aircraft at time $t>0$. Its nominal turn sweeps $\theta>0$
radians at rate $\omega>0$ and lasts $\tau=\theta/\omega$. Write $u(r)$
for its nominal unit direction, held fixed after $\tau$. Speeds lie in
$[L,U]$ and differ from the speed $v_0$ outside the turn by at most $\delta$.
All quantities in this derivation use metres and seconds.

**Removing the delay.** For an actual delay $d$, put $s=\max(0,t-d)$.
Shift the executed speed profile left by $d$ and fill $[s,t]$ with $v_0$.
Compare the actual displacement with this shifted profile $v$ on the nominal
heading. Over $[0,s]$ only the turn rates differ. The remaining difference
is $`v_0\int_s^t (u(0)-u(r))\,dr`$. Its norm is at most

$`\displaystyle U\min(\omega d,\theta)\min(t,\tau+d).`$

Indeed, the integration length is at most $\min(t,d)$ and the direction
difference is at most $\min(\omega t,\theta)$. Their product is at most
both $t\min(\omega d,\theta)$ and $d\theta$, with
$d\theta\le(\tau+d)\min(\omega d,\theta)$. Increasing $d$ to the declared
limit preserves the bound.

**Choosing a constant speed for each time $t$.** Put $a=\min(t,\tau)$
and $\alpha=\omega a$. For $\theta\le\pi/2$, project the displacement
onto $`b=\int_0^t u(r)\,dr`$. The speed matching this projection is an average
with nonnegative weights $b\cdot u(r)$ and therefore belongs to $[L,U]$.
Only the perpendicular component remains. The constant part $v_0 b$ has
none. If $b$ makes angle $\gamma\in[0,\alpha]$ with the initial direction,
the contribution up to $a$ has magnitude at most

$`\displaystyle \frac{\delta}{\omega}\int_0^\alpha |\sin(z-\gamma)|\,dz =\frac{\delta}{\omega}(2-\cos\gamma-\cos(\alpha-\gamma)) \le \frac{\delta}{\omega}(1-\cos\alpha).`$

The maximum occurs at either endpoint because $1-\cos z$ is convex on
$[0,\pi/2]$.

For $\theta>\pi/2$ use the mean speed $\bar v$ over $[0,t]$. Subtract
$u(a)$ inside the displacement integral against $v-\bar v$, whose integral
is zero. The straight leg then contributes nothing, even if the executed
turn lasts longer. Integrating the chord length over the turn gives the bound

$`\displaystyle \min(U-L,2\delta)\frac{4(1-\cos(\alpha/2))}{\omega}.`$

**Allowing for the actual turn rate.** The rate allowance is
$UE\theta\min(t,\tau/k)$ with $k=1-E$. Before $\tau$ the angular difference
is at most $E\omega r$. If $s\le\tau$, its integral times $U$ fits the
allowance and the shifted profile is constant beyond $\tau$.

Otherwise let $x=\min(s,\tau/k)-\tau$. After $\tau$ the directions can
differ by at most $E\theta$ for up to $x$ seconds. The total displacement
error due to the rate is therefore at most $UE\theta(\tau/2+x)$.
Since $\tau+x\le\min(t,\tau/k)$, at least $UE\theta\tau/2$ remains.

For $\theta\le\pi/2$, a slower turn can also leave up to $x$ seconds of
speed variation on the nominal straight leg. Let $h=\theta/2$ and let
$\beta\in[0,h]$ be the angle between $b$ and the final direction. The
turn integral has length $`c=\tau\,\mathrm{sinc}(h)\le\tau`$ and points
halfway through the sweep. Its component perpendicular to $b$ cancels that
of the straight leg, so

$`\displaystyle (t-\tau)\sin\beta=c\sin(h-\beta)\le\tau(h-\beta).`$

Adding $\tau\sin\beta\le\tau\beta$ gives $t\sin\beta\le\tau h$.
Since $x\le E(\tau+x)\le Et$ and $|v-v_0|\le U$, the remaining transverse
displacement is bounded by $Ux\sin\beta\le UE\theta\tau/2$.
This fits the unused rate allowance. Adding the two aircraft's bounds
covers the relative displacement. Each term is nondecreasing in $t$, with
the choice of speed bound fixed by the total sweep $\theta$. Its value at
the right endpoint therefore covers the whole interval, even though the
matching constant speed may change with $t$.

</details>

## Vertical filtering

Vertical separation can reduce the time for which lateral separation is required. Both interfaces use the time at which the remaining altitude bands are first far enough apart. The heading interface also verifies the unrounded gap at that time.

`time_to_vertical_overlap_resolution` estimates this time. The argument `vertical_rate_fpm` gives a common minimum rate of climb or descent. The current and selected levels determine the direction. The defaults are 1,000 ft/min and a gap of 10 flight levels. This helper uses the magnitude of a negative rate.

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
remain there. Flying both aircraft at the minimum rate need not give the
smallest vertical separation, so the calculation compares the full bands.
If the minimum rates differ, use the smaller of the two. This may delay the
time at which the calculation can confirm vertical separation.

By default, band edges are rounded towards one another to multiples of 10 flight levels. Setting `rounded=0` in the standalone helpers or `vertical_rounding_fl=0` in the combined functions disables rounding.

The standalone helpers and the combined functions taking nominal speeds raise `ValueError` if the magnitude of an edge's grid index exceeds `2**52`. The combined heading check uses the full lateral horizon for levels or grid sizes outside its supported range.

The standalone helpers and the combined functions taking nominal speeds apply a tolerance of
`1e-9` flight levels to each compared edge at a grid boundary. An edge within
that tolerance can be treated as lying on the boundary. This can enlarge the
reported gap by up to `2e-9` flight levels, or `2e-7` ft, before accounting for
other floating-point error. The tolerance keeps small differences near a grid
boundary from changing the rounded level. It gives no bound on the error
in the predicted motion.

The heading interface's combined check separately verifies the unrounded
gap using exact integer arithmetic on the supplied floating-point values.
The grid tolerance therefore cannot reduce the requested minimum gap for
this interface. If a proposed resolution time is early, the check moves it
later and verifies it again. The returned time is sufficient for separation
and need not be the first possible time.

In this example A maintains FL100 and B climbs immediately from FL100 to FL120 at a minimum of 1,000 ft/min.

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

```text
60.0
```

`VERTICAL_OVERLAP_NEVER_RESOLVES_S` is the sentinel `-1.0` returned when
the bands never resolve under the model. A return value of zero means the
bands are already separated.

The combined functions use this calculation to shorten the lateral horizon.
`catch_up_projection_interval_with_vertical` uses straight headings, and
`catch_up_projection_interval_with_turns_and_vertical` allows either aircraft to turn.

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

```text
True 60.0
```

The combined functions taking nominal speeds report lateral diagnostics at time zero if the bands are already sufficiently far apart. Otherwise they check lateral separation until the bands separate or the lookahead period ends, whichever comes first.

The heading interface requires an explicit `minimum_vertical_rate_fpm`. Its `CombinedHeadingAssuranceResult` includes the following fields.

| Field | Meaning |
| --- | --- |
| `status`, `reason` | Decision and explanation for the entire lookahead period |
| `vertical_resolution_time_s` | Time from which vertical separation is assured, or `None` if no such time could be verified |
| `lateral_horizon_s` | Duration of the lateral check, capped at the requested horizon |
| `lateral_result` | Result of the lateral check, or `None` if vertical separation suffices from the start |

If vertical separation is assured from the start, the result is `certified_safe` even when the lateral motion is unsupported. Invalid numeric inputs still raise `ValueError`. When a lateral check is required, its status determines the combined result. Its distance and time diagnostics apply only to the interval checked.

The heading interface requires a nonnegative minimum rate, a nonnegative gap and a nonnegative integer rounding step. With a minimum rate of zero, either aircraft may remain at its initial level. The model treats the flight levels as exact and makes no allowance for altitude error.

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

A zero required gap still applies the vertical check. In this case two aircraft maintaining the same flight level would meet the mathematical criterion. The visualiser requires a positive gap. With vertical separation enabled, requests to the visualiser must specify the current and selected levels of both aircraft and the minimum rate of climb or descent.
