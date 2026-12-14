# Contributing to geometric_safety

Questions about the motion model or the interpretation of a result are welcome on [GitHub Issues](https://github.com/project-bluebird/geometric_safety/issues). Include the library tag or commit and the Python version.

## Reporting an unexpected decision

Include a short, runnable example with synthetic positions and speeds. Specify the units, coordinate frame, required separation and lookahead period. Give the expected and actual results. Please omit operational data and aircraft identifiers from public reports.

If the library reports `certified_safe` for an encounter that can lose separation, include a trajectory within the specified bounds and the time and distance at closest approach. For an unexpected `unresolved` result, include `result.reason` and the available [diagnostics](docs/motion-models.md#diagnostics). These help distinguish a possible loss of separation from an inconclusive bound.

## Proposing a change

Open a pull request from a branch or fork. Describe the change in behaviour and report the results of the relevant tests.

For a numerical fix, include a regression that fails without it. A simple encounter with an analytical answer or an independently calculated trajectory makes the result easier to review. If the motion assumptions change, update the [model reference](docs/motion-models.md) alongside the code.

## Development and tests

Use Python 3.13 or 3.14 and [uv](https://docs.astral.sh/uv/). A focused library test can run directly from the repository root.

```bash
uv run pytest tests/test_relevance_mask.py
```

For the full development environment, install all dependency groups, including `apps` and `browser` for the visualiser and its tests.

```bash
uv sync --all-groups
uv run ruff format --check .
uv run ruff check
uv run ty check
uv run pyright
uv run pytest tests/ paper/tests/
```

CI runs the process-pool tests separately from the parallel suite because starting a pool from a threaded test worker can deadlock.

### Working with compiled functions

[Numba caches compiled functions](https://numba.readthedocs.io/en/stable/developer/caching.html) between runs. After editing an imported helper, a cached caller can still contain its previous implementation. Restart the interpreter and use a fresh cache after changing library code or switching revisions. For a one-off run from a POSIX shell, use a temporary directory unique to that revision.

```bash
cache=$(mktemp -d)
NUMBA_CACHE_DIR="$cache" uv run -m examples.relevance_mask
```

In PowerShell, set `$env:NUMBA_CACHE_DIR` to a new empty directory before starting Python. Keep the same cache for repeated measurements of unchanged code. The test suite, numerical audit workers and AVIATION study commands create their own temporary caches. The [validation guide](paper/validation.md) covers high-precision checks and measuring steady-state performance.

### Public interface and examples

Use the [public imports](docs/api.md) in application examples. Document parameters, return values, units and failure behaviour in NumPy-style docstrings. Explain mathematical assumptions in [the model reference](docs/motion-models.md) and keep the numerical reason for a non-obvious operation beside its implementation.

`tests/test_usage_examples.py` runs the [illustrated guide](docs/usage-guide.md). To regenerate its figures, run `uv run -m scripts.render_usage_figures`.

CI also runs the README and docstring examples against an installed wheel. To try that check in a separate environment, set `UV_PROJECT_ENVIRONMENT` to an unused directory and run the following commands.

```bash
uv sync --locked --no-dev --no-editable
uv run --locked --no-sync python -I tests/check_installed.py
```

### Visualiser

Use `npm ci --ignore-scripts` followed by `npm run check:frontend` for the TypeScript checks. With both optional Python groups installed, run the browser tests against a real local server and Chromium.

```bash
uv run playwright install chromium
uv run pytest tests/browser/check_visualiser.py
```
