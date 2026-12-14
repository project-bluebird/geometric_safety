# Changelog

## [0.5.0](https://github.com/project-bluebird/geometric_safety/releases/tag/v0.5.0)

### Checking aircraft pairs

- `HeadingMotion.from_knots` takes lower and upper speed limits in knots. `HeadingPair` checks the same pair of aircraft over different lookahead periods. The optional `VerticalSeparation` accounts for changes of level.
- `HeadingPair.relevance_mask` identifies prediction intervals over which separation is assured. Intervals marked `True` still require assessment. See the [overtaking example](README.md#filter-prediction-intervals).
- The initial check for a turn uses each aircraft's own speed limits and a tighter bound on how far speed changes can displace it.
- `KT_TO_MPS`, `NMI_TO_M` and `compute_relative_velocity_hull` are available from the package root.

### Changes for existing applications

- Both heading result types require an explicit status check, such as `result.status == "certified_safe"`. Using a result as a Boolean raises `TypeError`. The [functions taking nominal speeds](docs/existing-calls.md) still return tuples.
- The heading interface rejects Boolean inputs and numeric conversions that lose precision. It preserves the direction of turns near a 180° difference. The [input limits](docs/motion-models.md#prescribed-heading-motion) also apply to NumPy scalars and large integers.
- With flight-level rounding enabled, the nominal-speed functions now apply the grid tolerance (`1e-9` FL per band edge) at level-off. If the rounded gap meets the vertical minimum, the lateral check can end there. `VerticalSeparation` also requires the unrounded gap to meet the minimum.
- Vertical rounding raises `ValueError` if the absolute grid index exceeds `2**52`.
- Near a numerical limit, the lateral check may be unable to confirm separation. Missing distance or time diagnostics give no assurance of separation. See [numerical limits](docs/motion-models.md#numerical-limits).
- The package supports Python 3.13 and 3.14. Matplotlib is now a development dependency. The visualiser helpers in `geometric_safety.demo_utils` have moved to `scripts/` in the source checkout.

### Reproduction

- The [AVIATION 2027 study](paper/aviation_2027_abstract/README.md) includes archived queries and decisions, a high-precision comparison and timing commands. The study commands run in fresh Python and Numba caches.

## [0.4.1](https://github.com/project-bluebird/geometric_safety/releases/tag/v0.4.1)

See the [release notes](https://github.com/project-bluebird/geometric_safety/releases/tag/v0.4.1) for the preceding version.
