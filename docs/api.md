# Python API

`HeadingMotion` describes the horizontal motion of one aircraft. `HeadingPair` combines the motions of two aircraft with their initial relative position and the required lateral separation. A pair can be assessed over several lookahead periods from the same initial state.

The package exports its public interface from `geometric_safety`. The [worked examples](../README.md#check-a-heading-instruction) cover both geographic and Cartesian coordinates. The [changelog](../CHANGELOG.md) lists changes to the public interface.

## Aircraft motion

### `HeadingMotion`

The model allows straight flight or a turn at a constant rate followed by flight on the instructed heading. Speed may vary within the specified bounds at any time.

| Parameter | Meaning |
| --- | --- |
| `heading0_deg` | Initial heading in degrees clockwise from north. |
| `target_heading_deg` | Instructed heading. Equal initial and target headings represent straight flight. |
| `turn_rate_deg_s` | Turn rate in degrees per second. A change of heading requires a positive rate. |
| `speed_min_mps`, `speed_max_mps` | Lower and upper speed limits in m/s, including during the turn. |
| `heading_deviation_max_deg` | Maximum angular error at any instant, in degrees. The default is zero. |

The turn starts immediately and follows the shorter arc, with a left turn for a change of exactly 180°. The supported settings are `turn_direction="shortest"`, `heading_law="fixed_rate"` and `turn_delay_s=0`. Other settings give an `unsupported` result when a lateral check is required.

### `HeadingMotion.from_knots`

This constructor takes `speed_min_kt` and `speed_max_kt` in knots. For straight flight, only the initial heading and the two speed limits are required. For a turn, specify the target heading and turn rate as well.

## Checking a pair

### `HeadingPair` and `HeadingPair.from_latlon`

Both constructors take two `HeadingMotion` objects, `a` and `b`, at a common initial time.

| Constructor | Position inputs |
| --- | --- |
| `HeadingPair` | `relative_position_m=(east, north)` gives the initial position of A relative to B, in metres. |
| `HeadingPair.from_latlon` | `a_lat`, `a_lon`, `b_lat` and `b_lon` give both positions in degrees. The library projects them onto a [local plane centred on A](motion-models.md#coordinate-frames). |

`separation_threshold_m` specifies the minimum lateral separation in metres. The optional arguments `relative_position_error_m` and `relative_velocity_error_mps` bound the initial relative position error and the additional relative velocity error throughout the lookahead period. Both default to zero. A `VerticalSeparation` supplied as `vertical` adds a vertical separation criterion.

### `pair.check(horizon_s)`

Checks separation from the initial time to `horizon_s` seconds later, including both endpoints. Returns a [lateral or combined result](#results).

### `pair.relevance_mask(*, steps, step_s)`

Returns a NumPy Boolean array of length `steps`. Entry `i` covers the interval from `i * step_s` to `(i + 1) * step_s` seconds after the initial time.

- `False` indicates that separation is assured throughout the interval.
- `True` indicates that the interval requires further assessment.

Only consecutive intervals starting at time zero can be excluded. The first `True` entry gives the point at which to resume assessment. It does not predict a loss of separation. See the [overtaking example](../README.md#filter-prediction-intervals).

### `VerticalSeparation`

`a_current_fl`, `a_selected_fl`, `b_current_fl` and `b_selected_fl` specify the current and selected flight levels. Both aircraft must progress towards their selected levels at or above `minimum_vertical_rate_fpm` from the start, without overshoot, and maintain those levels on arrival. A minimum rate of zero allows either aircraft to remain level.

The required gap, `required_vertical_gap_fl`, defaults to 10 FL (1,000 ft). The default rounding grid, `vertical_rounding_fl`, is also 10 FL. Zero disables rounding. The [vertical calculation](motion-models.md#vertical-filtering) verifies the unrounded gap in either case.

`resolution_time_s` gives the time from which the remaining altitude bands stay separated. A value of `None` requires a lateral check over the full lookahead period.

## Functions for a single lookahead period

These functions take the two aircraft motions, positions, separation requirements and `horizon_s` in one call. The combined functions accept the flight levels and minimum vertical rate directly.

| Initial position | Lateral separation | Lateral and vertical separation |
| --- | --- | --- |
| East and north in metres | `certify_heading_separation` | `certify_heading_separation_with_vertical` |
| Latitude and longitude in degrees | `certify_heading_separation_from_latlon` | `certify_heading_separation_with_vertical_from_latlon` |

## Results

`HeadingAssuranceResult` describes a lateral check. `CombinedHeadingAssuranceResult` describes a check in which either lateral or vertical separation must hold at each instant. Both have a `status` and a human-readable `reason`.

| `status` | Interpretation |
| --- | --- |
| `certified_safe` | Separation is assured for the specified aircraft motions, bounds and lookahead period. |
| `unresolved` | Separation could not be confirmed. This outcome alone does not imply a conflict. |
| `unsupported` | The required lateral check falls outside the motion model. |

Application code should test `result.status == "certified_safe"`. Using the result itself as a Boolean raises `TypeError`. The wording of `reason` and the numerical method used to confirm separation may change between releases.

For a lateral check, `diagnostic_kind` identifies the meaning of the reported distance and time. The [diagnostic fields](motion-models.md#diagnostics) distinguish a sampled distance from a lower bound over an interval. The time of closest approach can be later than the first loss of separation.

A combined result reports `vertical_resolution_time_s`, the duration of the lateral check (`lateral_horizon_s`) and its result (`lateral_result`). The latter is `None` only when the verified vertical resolution time is zero.

Invalid inputs such as reversed speed limits raise `ValueError`. A finite calculation outside the [supported numerical range](motion-models.md#numerical-limits) can return `unresolved`.

## Functions taking nominal speeds

The following functions take nominal speeds and a common symmetric speed allowance in knots. They return tuples. For turns, the default assumption is that each aircraft flies at one unknown constant speed. [Choosing between the interfaces](existing-calls.md) explains how this affects the result.

| Motion | Lateral separation | Lateral and vertical separation |
| --- | --- | --- |
| Fixed headings | `catch_up_projection_interval` | `catch_up_projection_interval_with_vertical` |
| Turns followed by straight flight | `catch_up_projection_interval_with_turns` | `catch_up_projection_interval_with_turns_and_vertical` |

`compute_relative_velocity_hull` returns the set of relative **displacements** for straight flight in metres. A change in heading, speed bounds or lookahead period requires a new hull.

## Vertical calculations and units

| Function | Return value |
| --- | --- |
| `level_at_time_fl` | Flight level reached at a specified vertical rate and elapsed time. |
| `vertical_band_gap_fl` | Signed gap between the remaining altitude bands, in flight levels. |
| `vertical_bands_are_resolved` | Whether the calculated gap meets the required vertical separation. |
| `time_to_vertical_overlap_resolution` | Estimated time to vertical separation in seconds, or `VERTICAL_OVERLAP_NEVER_RESOLVES_S` if the bands never separate. |

Multiply a speed in knots by `KT_TO_MPS` to obtain m/s, or a distance in nautical miles by `NMI_TO_M` to obtain metres.

`RealScalar` accepts Python integers and floats, and NumPy integer and floating-point scalars. The heading interface stores [exactly converted values](motion-models.md#prescribed-heading-motion) as Python floats. For a zero-dimensional NumPy array, pass its scalar value with `value[()]`.
