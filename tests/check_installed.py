"""Run the published examples with an installed wheel and no development dependencies."""

from contextlib import redirect_stdout
import doctest
from io import StringIO
from pathlib import Path
import re
import runpy
import sys

import geometric_safety
from geometric_safety import heading, prediction

ROOT = Path(__file__).resolve().parents[1]


def check_markdown(path: Path) -> None:
    """Each standalone example must reproduce its adjacent output block."""
    document = path.read_text(encoding="utf-8")
    examples = list(re.finditer(r"^```python\n(.*?)^```$", document, re.MULTILINE | re.DOTALL))
    if not examples:
        raise AssertionError(f"No Python examples in {path}")
    for match in examples:
        location = f"{path}:{document.count('\n', 0, match.start()) + 1}"
        expected = re.match(r"\s*```text\n(.*?)^```$", document[match.end() :], re.MULTILINE | re.DOTALL)
        if expected is None:
            raise AssertionError(f"{location} needs an expected output block")
        with redirect_stdout(StringIO()) as output:
            exec(compile(match[1], location, "exec"), {"__name__": "__example__"})
        if output.getvalue() != expected[1]:
            raise AssertionError(f"{location}: expected {expected[1]!r}, got {output.getvalue()!r}")


def main() -> None:
    package = Path(geometric_safety.__file__).resolve().parent
    if package == ROOT / "geometric_safety" or not package.is_relative_to(Path(sys.prefix).resolve()):
        raise RuntimeError(f"Expected a wheel installed in this environment, found {package}")
    if not (package / "py.typed").is_file():
        raise AssertionError("The wheel is missing its typing marker")
    check_markdown(ROOT / "README.md")
    check_markdown(ROOT / "docs/existing-calls.md")
    for module in (heading, prediction):
        results = doctest.testmod(module)
        if not results.attempted or results.failed:
            raise AssertionError(f"{module.__name__}: {results}")
    with redirect_stdout(StringIO()) as output:
        runpy.run_path(str(ROOT / "examples/relevance_mask.py"), run_name="__main__")
    if output.getvalue() != "Skip the first 168 seconds.\n":
        raise AssertionError(f"Unexpected prediction output: {output.getvalue()!r}")
    print(f"Installed examples passed with {package}")


if __name__ == "__main__":
    main()
