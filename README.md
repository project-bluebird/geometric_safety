# geometric_safety

`geometric_safety` is a Python library for assessing aircraft separation when future speeds are uncertain. Given a proposed heading instruction, it checks whether two aircraft will remain at least the required distance apart throughout the lookahead period.

Each aircraft either maintains its heading or turns at a constant rate onto an instructed heading. The check covers the turn and the subsequent flight on that heading. The speed of each aircraft may vary independently within specified bounds throughout the manoeuvre.

The [worked examples](docs/usage-guide.md) include a comparison of ten candidate headings for an aircraft approaching opposing traffic. For [conflict prediction](#filter-prediction-intervals), the same calculation can identify the initial period over which an aircraft pair needs no further assessment.

## Installation

The examples require Python 3.13 or 3.14 and the development version of `geometric_safety`. The `v0.4.1` release does not include `HeadingPair`. Run the [overtaking example](#filter-prediction-intervals) from the repository root with [uv](https://docs.astral.sh/uv/).

```bash
uv run -m examples.relevance_mask
```

Numba compiles the numerical routines on first use. This can take several seconds. The example prints `Skip the first 168 seconds.`

For a project in a neighbouring directory, run `uv add ../geometric_safety` from that project. Its `pyproject.toml` must specify a compatible Python version range.

```toml
[project]
requires-python = ">=3.13,<3.15"
```

To install a particular revision from GitHub, replace `<commit>` with its full commit hash.

```bash
uv add "git+https://github.com/project-bluebird/geometric_safety.git@<commit>"
```

Keep the project's `uv.lock` file for reproducibility. For a local installation, record the library revision separately. A file named `geometric_safety.py` in the application directory can hide the installed package.

## Check a heading instruction

Aircraft A is approximately 20 km west and 20 km north of aircraft B. A turns right from 000° to 045° at 1.5°/s, taking 30 s to complete the turn. B maintains heading 090°. The required lateral separation is 5 NM for the next 120 s.

A's speed may vary between 270 and 310 kt, and B's between 250 and 290 kt. These bounds apply both during and after the turn.

```python
from geometric_safety import NMI_TO_M, HeadingMotion, HeadingPair

a = HeadingMotion.from_knots(
    heading0_deg=0.0,
    target_heading_deg=45.0,
    turn_rate_deg_s=1.5,
    speed_min_kt=270.0,
    speed_max_kt=310.0,
)
b = HeadingMotion.from_knots(heading0_deg=90.0, speed_min_kt=250.0, speed_max_kt=290.0)

pair = HeadingPair.from_latlon(
    a,
    b,
    a_lat=51.18,
    a_lon=-1.29,
    b_lat=51.0,
    b_lon=-1.0,
    separation_threshold_m=5.0 * NMI_TO_M,
)
result = pair.check(horizon_s=120.0)

if result.status == "certified_safe":
    print("Lateral separation of at least 5 NM is maintained for 120 s.")
else:
    print(f"Further assessment required ({result.status}).")
```

```text
Lateral separation of at least 5 NM is maintained for 120 s.
```

Both positions refer to the same instant. `HeadingPair.from_latlon` converts them to a local east–north coordinate system centred on A. Latitude and longitude are in degrees, with positive longitudes east of Greenwich. Headings are measured clockwise from north in this common frame.

`HeadingMotion.from_knots` takes lower and upper speed limits in knots. Omitting the target heading represents straight flight. For a change of heading, the turn starts immediately and follows the shorter arc at the specified positive rate. An exact 180° turn is to the left.

The heading and speed describe the direction and magnitude of horizontal velocity. Ground track and ground speed are appropriate when the track follows the assumed turn. A calculation based on aircraft heading and true airspeed must also account for [differential wind](docs/motion-models.md#deviation-bounds).

The example assumes that the local projection is adequate and that the initial positions are known exactly. The library accepts [bounds on position and velocity errors](docs/usage-guide.md#2-include-position-and-velocity-errors). It does not estimate [projection errors](docs/motion-models.md#coordinate-frames).

The model excludes pilot response delays, subsequent route turns and turns whose rate depends on speed. The [model reference](docs/motion-models.md) details these assumptions and the [numerical limits](docs/motion-models.md#numerical-limits) of the calculation.

### Positions already in a local frame

For positions in a common Cartesian frame, `relative_position_m` is the position of A relative to B (A minus B), in metres east and north. The `HeadingMotion` constructor takes speeds in m/s. In this example both aircraft maintain the same heading and speed, so their separation remains constant.

```python
from geometric_safety import NMI_TO_M, HeadingMotion, HeadingPair

motion = HeadingMotion(
    heading0_deg=0.0,
    target_heading_deg=0.0,
    turn_rate_deg_s=0.0,
    speed_min_mps=150.0,
    speed_max_mps=150.0,
)
pair = HeadingPair(
    motion,
    motion,
    relative_position_m=(-20_000.0, 20_000.0),
    separation_threshold_m=5.0 * NMI_TO_M,
)
print(pair.check(horizon_s=120.0).status)
```

```text
certified_safe
```

## Use the result

The lateral check considers every instant of the lookahead period. With [vertical separation](#include-vertical-separation) included, at least one of the lateral and vertical separation minima must be met at each instant.

| `result.status` | Interpretation |
| --- | --- |
| `certified_safe` | The required separation is maintained for all motions within the specified bounds, subject to the [numerical limits](docs/motion-models.md#numerical-limits). |
| `unresolved` | The calculation could not confirm separation. A loss of separation is possible, but a conservative bound or a numerical limit can also give this result. |
| `unsupported` | The specified motion falls outside the model. |

An instruction can be retained on separation grounds only if `result.status == "certified_safe"` for every relevant aircraft pair. Both `unresolved` and `unsupported` require further assessment. Testing `if result:` raises `TypeError`. Invalid inputs, such as a negative lookahead period or reversed speed limits, raise `ValueError`.

The [Python API reference](docs/api.md#results) describes the results and their [distance and time diagnostics](docs/motion-models.md#diagnostics). The reported time of closest approach can be much later than the first loss of separation. `result.reason` provides an explanation for display.

## Filter prediction intervals

A conflict prediction system may evaluate each aircraft pair at regular intervals. `pair.relevance_mask` identifies the initial intervals over which separation is assured. **A `True` entry indicates that the interval still requires assessment.**

In the [overtaking example](examples/relevance_mask.py), the aircraft are 12 NM apart on the same track. At the maximum closing speed of 120 kt, the distance between them falls to the required 6 NM after three minutes. The prediction covers 60 intervals of 12 s each.

```python
from geometric_safety import NMI_TO_M, HeadingMotion, HeadingPair

follower = HeadingMotion.from_knots(heading0_deg=0, speed_min_kt=300, speed_max_kt=370)
leader = HeadingMotion.from_knots(heading0_deg=0, speed_min_kt=250, speed_max_kt=350)
pair = HeadingPair(
    follower,
    leader,
    relative_position_m=(0.0, -12.0 * NMI_TO_M),
    separation_threshold_m=6.0 * NMI_TO_M,
)
mask = pair.relevance_mask(steps=60, step_s=12.0)
print((~mask).sum())
```

```text
14
```

The first 14 intervals cover 168 s. The interval from 168 to 180 s ends exactly at the separation minimum, so the numerical margin prevents its exclusion. The mask retains this interval and all subsequent intervals. The first `True` entry therefore indicates where to resume conflict assessment, even if the aircraft never lose separation.

The same pair can be evaluated over different [prediction intervals](docs/motion-models.md#prediction-intervals) from the same initial state. A change in either aircraft's state or instructions requires a new pair.

## Include vertical separation

When the aircraft will achieve and maintain vertical separation during the lookahead period, lateral separation need only be confirmed up to that time. `VerticalSeparation` specifies the current and selected flight levels and a minimum rate of climb or descent.

Two aircraft approach one another from approximately 60 km apart at FL100. A maintains FL100 while B climbs to FL120 at a minimum of 1,000 ft/min. The required vertical separation of 1,000 ft is reached within 60 s. Although the lookahead period is ten minutes, only the first minute requires a lateral check.

```python
from geometric_safety import NMI_TO_M, HeadingMotion, HeadingPair, VerticalSeparation

a = HeadingMotion.from_knots(heading0_deg=270, speed_min_kt=190, speed_max_kt=210)
b = HeadingMotion.from_knots(heading0_deg=90, speed_min_kt=190, speed_max_kt=210)
levels = VerticalSeparation(
    a_current_fl=100.0,
    a_selected_fl=100.0,
    b_current_fl=100.0,
    b_selected_fl=120.0,
    minimum_vertical_rate_fpm=1000.0,
    required_vertical_gap_fl=10.0,
)
pair = HeadingPair.from_latlon(
    a,
    b,
    a_lat=51.0,
    a_lon=-0.15,
    b_lat=51.0,
    b_lon=-1.0,
    separation_threshold_m=5.0 * NMI_TO_M,
    vertical=levels,
)
result = pair.check(horizon_s=600.0)
print(result.status, levels.resolution_time_s)
```

```text
certified_safe 60.0
```

The second value is the time in seconds from which vertical separation is assured. The [combined result](docs/api.md#results) also records the duration and outcome of the lateral check.

Both aircraft must progress towards their selected levels at or above the specified rate from the start, without overshoot, and maintain those levels on arrival. The speed limits must cover any changes in horizontal speed during the climb or descent. A minimum rate of zero allows either aircraft to remain at its current level.

Rounding can extend the period over which lateral separation is required. For example, if A maintains FL175 and B descends from FL175 to FL155 at a minimum of 1,000 ft/min, the default 10 FL grid gives 90 s. With rounding disabled (`vertical_rounding_fl=0`), the same 1,000 ft gap requires 60 s. Both calculations verify the [unrounded gap](docs/motion-models.md#vertical-filtering).

For lateral separation alone, omit `vertical`. A value of zero for `required_vertical_gap_fl` permits the aircraft to occupy the same level.

## Model and numerical details

The [motion model](docs/motion-models.md) gives the derivations and numerical limits. The [validation guide](paper/validation.md) explains the high-precision comparisons and timing measurements.

## Help and contributions

Questions and problem reports are welcome on [GitHub Issues](https://github.com/project-bluebird/geometric_safety/issues). The [contribution guide](CONTRIBUTING.md) covers development and testing. The [changelog](CHANGELOG.md) lists changes affecting existing applications. For research publications, [cite the software](CITATION.cff) and record the version or commit and the computational environment.

## Relevant-aircraft visualiser

The visualiser shows how a change in heading, speed bounds or vertical rate affects separation. The time slider links the aircraft positions, relative geometry and altitude bands. The curves show selected trajectories. The separation check covers the entire interval and all speeds within the specified bounds.

Select an example or open **Edit inputs**. The visualiser takes relative position error in NM and relative velocity error in knots. The Python interface uses metres and m/s respectively.

Start the visualiser from the repository root.

```bash
uv run --group apps uvicorn app:app --reload
```

Open <http://127.0.0.1:8000/>. The plot window controls the time range shown and leaves the lookahead period unchanged.

## Benchmarks and paper results

The following command measures the execution time of the lateral checks.

```bash
uv run -m scripts.benchmark_relevant_aircraft --random-cases 5000
```

`fixed_time_evals_py` counts hull evaluations in the Python implementation of the search. The compiled solver supplies the decisions, diagnostics and timings. Its evaluation count can differ near a floating-point decision boundary.

The [AIAA AVIATION 2027 study](paper/aviation_2027_abstract/README.md) includes 873 heading instructions. The [reproduction instructions](paper/aviation_2027_abstract/README.md#reproduction) explain how to compare the current library decisions with the archived results and repeat the high-precision reference calculation.

Further material includes [comparisons between library versions](paper/validation.md), [reproduction instructions for the other studies](paper/README.md) and an [interactive geometry walkthrough](relative_aircraft_projection_walkthrough.ipynb).
