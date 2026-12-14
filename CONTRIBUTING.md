# Contributing to geometric_safety

Questions about the motion assumptions or how to interpret a decision are welcome in [GitHub Issues](https://github.com/project-bluebird/geometric_safety/issues). Include the library tag or commit and the Python version you used.

## Reporting an unexpected decision

Share a short, runnable example with synthetic positions and speeds. Give the units and coordinate frame, the requested separation and the time horizon. Include the result you received and what you expected. Please keep operational data and aircraft identifiers out of public reports.

If a check passed when you expected a loss of separation, a permitted trajectory and the time and distance at closest approach are particularly helpful. For an unexpected `unresolved` result, include `result.reason` and any available [diagnostics](docs/motion-models.md#diagnostics). An unresolved result alone does not imply a loss of separation.

## Proposing a change

Start from a branch or fork and open a pull request describing the behaviour the change affects. The [development instructions](README.md#development-and-tests) cover setup and checks. Run the tests relevant to your change and say which checks you ran.

For a numerical fix, include a regression that fails without it. A simple encounter with an analytical answer or an independently calculated trajectory makes the result easier to review. If the motion assumptions change, update the [model reference](docs/motion-models.md) alongside the code.
