# Choosing between the two interfaces

Both interfaces accept speeds in knots. The choice depends on what is known about each aircraft’s speed during the manoeuvre.

- [`HeadingPair`](../README.md#check-a-heading-instruction) takes separate lower and upper speed limits for each aircraft. Each speed may vary within its limits throughout the turn and the subsequent straight flight. The result includes a status and named diagnostics.
- The [functions taking nominal speeds](api.md#functions-taking-nominal-speeds) apply a common allowance above and below each nominal speed. For a turn, the default assumption is that each aircraft maintains one unknown constant speed. These functions return a tuple containing a decision and numerical diagnostics.

## A turn onto heading 045°

Aircraft A turns right from 000° onto 045° at 1.5°/s. B maintains 090°. The required lateral separation is 5 NM for the next two minutes.

In the first calculation, A maintains a speed between 280 and 320 kt and B maintains a speed between 260 and 300 kt. These ranges correspond to an allowance of 20 kt either side of each nominal speed.

```python
from geometric_safety import NMI_TO_M, catch_up_projection_interval_with_turns

is_separated, _, _ = catch_up_projection_interval_with_turns(
    a_lat=51.0,
    a_lon=-1.0,
    a_heading0_deg=0.0,
    a_target_heading_deg=45.0,
    a_speed_kt=300.0,
    a_turn_rate_deg_sec=1.5,
    b_lat=51.15,
    b_lon=-0.7,
    b_heading0_deg=90.0,
    b_target_heading_deg=90.0,
    b_speed_kt=280.0,
    b_turn_rate_deg_sec=0.0,
    separation_threshold_m=5.0 * NMI_TO_M,
    speed_diff_kt=20.0,
    projection_time_s=120.0,
)
print(bool(is_separated))
```

```text
True
```

In the second calculation the speed limits are unchanged, but both aircraft may change speed at any time. The geographic function takes the same positions and calculates the relative position in the local plane.

```python
from geometric_safety import NMI_TO_M, HeadingMotion, certify_heading_separation_from_latlon

a = HeadingMotion.from_knots(
    heading0_deg=0.0,
    target_heading_deg=45.0,
    turn_rate_deg_s=1.5,
    speed_min_kt=280.0,
    speed_max_kt=320.0,
)
b = HeadingMotion.from_knots(heading0_deg=90.0, speed_min_kt=260.0, speed_max_kt=300.0)

result = certify_heading_separation_from_latlon(
    a_lat=51.0,
    a_lon=-1.0,
    b_lat=51.15,
    b_lon=-0.7,
    a=a,
    b=b,
    separation_threshold_m=5.0 * NMI_TO_M,
    horizon_s=120.0,
)
print(result.status)
```

```text
certified_safe
```

Both calculations confirm separation for this encounter. In general, changing speed during a turn changes the distance flown in each direction. A single constant speed may give the same total distance flown yet put the aircraft in a different position. Widening the range of constant speeds alone need not cover the possible positions.

| Nominal-speed functions | Heading interface |
| --- | --- |
| Geographic positions | The same latitude and longitude inputs. Both interfaces account for longitude differences across the date line. |
| Nominal speeds and `speed_diff_kt` | Separate `speed_min_kt` and `speed_max_kt` for each aircraft with `HeadingMotion.from_knots` |
| `a_turn_rate_deg_sec`, `b_turn_rate_deg_sec` | Each aircraft's `turn_rate_deg_s` |
| `projection_time_s` | `horizon_s` |
| `turn_speed_schedule_uncertainty_kt` | No separate parameter. The [motion model](motion-models.md#speed-profile-enclosure) allows speed to vary within the limits throughout the manoeuvre. |
| `is_separated` | `result.status == "certified_safe"` |
| Distance and time tuple entries | Named diagnostics with `diagnostic_kind` identifying their meaning |

## Fixed headings and asymmetric speed bounds

For straight flight, `HeadingMotion.from_knots` needs only an initial heading and the speed limits. For example, a nominal speed of 300 kt with allowances of 25 kt below and 50 kt above gives a range of 275 to 350 kt.

```python
from geometric_safety import KT_TO_MPS, HeadingMotion

nominal_kt = 300.0
lower_allowance_kt = 25.0
upper_allowance_kt = 50.0

a = HeadingMotion.from_knots(
    heading0_deg=90.0,
    speed_min_kt=max(0.0, nominal_kt - lower_allowance_kt),
    speed_max_kt=nominal_kt + upper_allowance_kt,
)
print(round(a.speed_min_mps / KT_TO_MPS), round(a.speed_max_mps / KT_TO_MPS))
```

```text
275 350
```

The same construction applies to B. The limits must hold throughout the lookahead period (`horizon_s`), including any climb or descent.

## Combined lateral and vertical calls

Both interfaces assume that each aircraft starts towards its selected level immediately, climbs or descends at least as fast as the specified minimum and levels off without overshooting. The rate may vary independently for each aircraft. A positive minimum must hold from the start, including any initial acceleration.

The nominal-speed functions use `vertical_rate_fpm`. [`certify_heading_separation_with_vertical_from_latlon`](../README.md#include-vertical-separation) requires `minimum_vertical_rate_fpm`. The current and selected flight levels determine the direction of the level change. The heading interface requires a nonnegative rate and a nonnegative integer `vertical_rounding_fl`. Zero disables rounding.

The combined result reports when the altitude bands separate, how long lateral separation is required and the result of the lateral check. If the bands never separate, the heading interface reports `None` for the resolution time. The nominal-speed functions return `VERTICAL_OVERLAP_NEVER_RESOLVES_S`.

## Input checks

A change of heading requires a positive turn rate. For a turn with zero rate, the nominal-speed functions raise `ValueError` and the heading interface returns `unsupported` if lateral separation is required. At exactly 180° the shortest turn goes left.

The following rules apply to the functions taking nominal speeds.

- For fixed headings, a non-finite heading gives `False` and NaN diagnostics. The functions that allow turns require finite headings and turn rates even for straight flight.
- Deviation bounds must be finite and nonnegative. A relative turn-rate error must be below one. Invalid bounds raise `ValueError` even when vertical separation alone would suffice.
- The vertical calculations require finite levels, rates, times, gaps and rounding steps.
- A negative or non-finite nominal speed, speed allowance, separation threshold or horizon gives `False` and unavailable distance and time diagnostics in a lateral check. The same applies outside the [numerical domain](motion-models.md#numerical-limits).

For turns, the reported distance may be a sample or a bound over an interval. If the calculation reaches its subdivision limit, the reported time can be the midpoint of that interval. The aircraft may come closest at a different time.
