# Worked examples

The first example selects headings for one aircraft in the presence of two others. The next two examples show how position and velocity errors affect the decision and how a climb can shorten the period for which lateral separation is required.

The speed and error bounds are illustrative. In an application they must cover the aircraft motion and measurement errors throughout the lookahead period.

## Run the examples

The examples require Python 3.13 or 3.14. Run any of the following commands from the repository root. [uv](https://docs.astral.sh/uv/) sets up the environment automatically.

```bash
uv run -m examples.heading_filter
uv run -m examples.uncertainty_bounds
uv run -m examples.vertical_progress
```

Each example is self-contained. Run its code blocks in order. The functions used here assess one lookahead period at a time. For repeated calculations from the same initial state, see [`HeadingPair`](api.md#checking-a-pair). [Installation instructions](../README.md#installation) are available separately.

## 1. Check candidate headings against traffic

Aircraft A and B are flying towards one another. Aircraft C is flying parallel to A, further north. The aim is to identify headings for A that maintain at least 5 NM separation from both B and C for the next 180 s.

![A and C are heading east and B is heading west. All three aircraft fly at 190–210 kt. Candidate headings for A range from 000° to 090° in 10° increments.](figures/heading-setup.svg)

The [heading filter](../examples/heading_filter.py) considers ten headings from 000° to 090° at 10° intervals. Heading 090° corresponds to continuing straight ahead. The positions and headings refer to the same instant, 1,000 s into the simulation. In the code, `opposing` denotes B and `parallel` denotes C.

```python
from dataclasses import replace

from geometric_safety import HeadingMotion, certify_heading_separation_from_latlon

a = HeadingMotion.from_knots(
    heading0_deg=90.0,
    turn_rate_deg_s=3.0,
    speed_min_kt=190.0,
    speed_max_kt=210.0,
)
traffic = {
    # Each entry contains latitude, longitude and declared motion.
    "opposing": (51.0, -1.0, replace(a, heading0_deg=270.0, target_heading_deg=270.0)),
    "parallel": (51.35, -1.40, a),
}
```

For each change of heading, A turns from 090° onto the proposed heading at 3°/s. Only `target_heading_deg` changes between calculations. A heading is retained if the library confirms separation from both B and C.

```python
accepted: list[int] = []
for heading in range(0, 91, 10):
    candidate = replace(a, target_heading_deg=heading)
    pair_results = {
        identifier: certify_heading_separation_from_latlon(
            a=candidate,
            b=motion,
            a_lat=51.0,
            a_lon=-1.40,
            b_lat=latitude,
            b_lon=longitude,
            separation_threshold_m=5.0 * 1852.0,
            horizon_s=180.0,
        )
        for identifier, (latitude, longitude, motion) in traffic.items()
    }
    if pair_results and all(result.status == "certified_safe" for result in pair_results.values()):
        accepted.append(heading)

    statuses = ", ".join(f"{name}={result.status}" for name, result in pair_results.items())
    print(f"{heading:03.0f}°: {statuses}")

print("Retained headings:", ", ".join(f"{heading:03.0f}°" for heading in accepted))
```

Each calculation allows all three aircraft to vary their speeds independently between 190 and 210 kt. The condition `if pair_results` ensures that an empty traffic list cannot lead to a heading being retained without any checks.

```text
000°: opposing=certified_safe, parallel=certified_safe
010°: opposing=certified_safe, parallel=certified_safe
020°: opposing=certified_safe, parallel=certified_safe
030°: opposing=certified_safe, parallel=certified_safe
040°: opposing=certified_safe, parallel=certified_safe
050°: opposing=unresolved, parallel=certified_safe
060°: opposing=unresolved, parallel=certified_safe
070°: opposing=unresolved, parallel=certified_safe
080°: opposing=unresolved, parallel=certified_safe
090°: opposing=unresolved, parallel=certified_safe
Retained headings: 000°, 010°, 020°, 030°, 040°
```

![A's ten possible trajectories. The filter retains headings 000°, 010°, 020°, 030° and 040°. Separation from B remains unresolved for the other five headings.](figures/heading-filter.svg)

Separation from C is assured for all ten headings. The choice of heading is limited by B. The filter retains 000°, 010°, 020°, 030° and 040°. It gives no information about intermediate headings.

The figure shows the paths at a constant 200 kt. The results alongside it cover the full speed range, including during A's turn.

### Interpreting the results

| Outcome | Interpretation |
| --- | --- |
| `certified_safe` | Separation is assured for this aircraft pair throughout the lookahead period. |
| `unresolved` | The filter could not confirm separation. Further assessment is required to determine whether a conflict is possible. |
| `unsupported` | The model does not cover the specified motion. The `reason` field explains why. |
| `ValueError` | An input is invalid, for example a negative lookahead period or reversed speed limits. |

The test `result.status == "certified_safe"` is important. All three status strings are non-empty, so `if result.status:` would retain every heading in this example.

The [distance and time diagnostics](motion-models.md#diagnostics) describe how the result was obtained. For conflict prediction at regular time intervals, the [relevance mask](../README.md#filter-prediction-intervals) identifies intervals that require further assessment.

## 2. Include position and velocity errors

Aircraft A and B are flying east, with A 10 km north of B. The required separation is 5 NM (9.26 km) for the next 120 s. A difference in speed changes their relative positions along track, but the north–south distance remains 10 km. This leaves 740 m to accommodate errors in position and velocity.

![A is 10 km north of B. A flies at 190–210 kt and B at 195–215 kt. Their initial position errors are bounded by 80 m and 120 m respectively, and each residual velocity error is at most 1 kt.](figures/uncertainty-setup.svg)

The [second example](../examples/uncertainty_bounds.py) uses local Cartesian coordinates and specifies the two speed ranges separately.

```python
from geometric_safety import KT_TO_MPS, HeadingMotion, certify_heading_separation

a = HeadingMotion.from_knots(heading0_deg=90.0, speed_min_kt=190.0, speed_max_kt=210.0)
b = HeadingMotion.from_knots(heading0_deg=90.0, speed_min_kt=195.0, speed_max_kt=215.0)
```

The initial position errors are at most 80 m for A and 120 m for B. If the errors act in opposite directions, the relative position error can reach 200 m. Similarly, a residual velocity error of up to 1 kt per aircraft gives a relative velocity error of at most 2 kt. These bounds must cover the magnitude of each error. A standard deviation alone does not provide such a bound.

For comparison, the second calculation increases the initial position error to 400 m per aircraft.

```python
position_budgets_m = {
    "bounded_errors": 80.0 + 120.0,
    "wider_position_bounds": 400.0 + 400.0,
}
relative_velocity_error_mps = (1.0 + 1.0) * KT_TO_MPS

for name, position_bound_m in position_budgets_m.items():
    result = certify_heading_separation(
        relative_position_m=(0.0, 10000.0),  # Position of A minus B: east, north.
        a=a,
        b=b,
        separation_threshold_m=5.0 * 1852.0,
        horizon_s=120.0,
        relative_position_error_m=position_bound_m,
        relative_velocity_error_mps=relative_velocity_error_mps,
    )
    print(f"{position_bound_m:g} m initial error bound, {result.inflation_m:.2f} m total allowance, {result.status}")
```

Over 120 s the relative velocity error can contribute a further 123.47 m of displacement. The total allowances are therefore 323.47 m and 923.47 m.

```text
200 m initial error bound, 323.47 m total allowance, certified_safe
800 m initial error bound, 923.47 m total allowance, unresolved
```

![The 323.47 m error circle lies outside the 5 NM boundary. The 923.47 m circle overlaps it.](figures/uncertainty-bounds.svg)

The smaller allowance lies within the available 740 m margin. With the larger allowance, even the initial position error alone can reduce the distance below 5 NM. The figure shows the two error bounds at 120 s for a common speed of 200 kt. The [calculation](motion-models.md#deviation-bounds) covers the entire interval and both speed ranges.

## 3. Account for a climb

Two aircraft at FL100 are flying towards one another from 60 km apart. A maintains FL100 and B is instructed to climb to FL120. The separation requirement is 5 NM laterally or 1,000 ft vertically throughout the next ten minutes.

![Both aircraft start at FL100, 60 km apart. B heads east and climbs to FL120. A heads west and maintains FL100. Each aircraft flies at 190–210 kt.](figures/vertical-setup.svg)

If B starts climbing immediately at a minimum of 1,000 ft/min, vertical separation is assured after 60 s. B must continue climbing at or above that rate until reaching FL120 and then maintain FL120. The horizontal speed bounds must also hold during the climb.

In this [example](../examples/vertical_progress.py), A is 60 km east of B. The first component of `relative_position_m` is therefore positive.

```python
from geometric_safety import (
    HeadingMotion,
    certify_heading_separation,
    certify_heading_separation_with_vertical,
)

a = HeadingMotion.from_knots(heading0_deg=270.0, speed_min_kt=190.0, speed_max_kt=210.0)
b = HeadingMotion.from_knots(heading0_deg=90.0, speed_min_kt=190.0, speed_max_kt=210.0)
relative_position_m = (60000.0, 0.0)
horizon_s = 600.0
```

The combined function takes the full 600 s lookahead period. It determines how long lateral separation is required from the flight levels and the minimum rate of climb.

```python
combined = certify_heading_separation_with_vertical(
    relative_position_m=relative_position_m,
    a=a,
    b=b,
    a_current_fl=100.0,
    a_selected_fl=100.0,
    b_current_fl=100.0,
    b_selected_fl=120.0,
    minimum_vertical_rate_fpm=1000.0,
    separation_threshold_m=5.0 * 1852.0,
    horizon_s=horizon_s,
    required_vertical_gap_fl=10.0,
)
lateral_s = combined.lateral_horizon_s
print(f"guaranteed_progress: {combined.status}, lateral horizon={lateral_s:.0f} s")
```

If B may delay or interrupt the climb, the assumed minimum rate is no longer justified. A lateral check over the full ten minutes gives the following comparison.

```python
lateral_only = certify_heading_separation(
    relative_position_m=relative_position_m,
    a=a,
    b=b,
    separation_threshold_m=5.0 * 1852.0,
    horizon_s=horizon_s,
)
print(f"no_progress_guarantee: {lateral_only.status}, lateral horizon={horizon_s:.0f} s")
```

```text
guaranteed_progress: certified_safe, lateral horizon=60 s
no_progress_guarantee: unresolved, lateral horizon=600 s
```

![The altitude bands are separated by 10 FL after 60 s. At 200 kt each, the aircraft reach the same horizontal position after approximately 292 s.](figures/vertical-progress.svg)

The aircraft remain more than 5 NM apart for the first 60 s. Vertical separation is then sufficient for the remainder of the lookahead period. At a constant 200 kt each, the aircraft reach the same horizontal position after approximately 292 s, by which time B is at FL120 and A is at FL100. This explains why lateral separation alone is insufficient for the full ten minutes.

The calculation treats the flight levels as exact and accepts fractional values. The [vertical model](motion-models.md#vertical-filtering) describes the rounding rules and the assumptions on climb and descent.

## Applying the examples to other encounters

Positions and headings must refer to a common time and coordinate frame. Errors introduced by time alignment or a [local projection](motion-models.md#coordinate-frames) must be included in the error bounds. Speeds must remain within the specified limits throughout the lookahead period, including during turns and changes of level.

The model covers a single heading instruction per aircraft. A subsequent instruction or an updated aircraft state requires a new assessment. The [model reference](motion-models.md) describes the assumptions and numerical limits. The [timing guide](../paper/validation.md) explains how to separate compilation time from the cost of repeated calculations.
