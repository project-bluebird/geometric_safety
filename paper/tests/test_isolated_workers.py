"""Real package and process regressions for version isolation and cleanup."""

import ast
from collections.abc import Iterator
import copy
from dataclasses import asdict
import json
import math
import os
from pathlib import Path
import py_compile
import shutil
import signal
import subprocess
import sys
import sysconfig
import tarfile
from typing import TextIO
import venv

import pytest

from geometric_safety import relevant_aircraft as ra
from geometric_safety.util import KT_TO_MPS
from paper.benchmark_contracts import (
    TimingRequest,
    WorkerRole,
    finite_number,
    list_value,
    module_hashes,
    object_json,
    object_value,
    parse_response,
    parse_worker_header,
)
from paper.benchmark_library_versions import (
    Case,
    Worker,
    api_methods,
    close_workers,
    shutdown_process,
    start_worker,
)
from paper.isolated_worker import worker_command
from paper.validate_directional_production import benchmark
from paper.validate_performance_parity import ParityReport, compare_reports, read_parity_report, run_worker


def test_study_pool_ignores_timestamp_valid_bytecode(tmp_path: Path) -> None:
    source = tmp_path / "study_helper.py"
    source.write_text('VALUE = "stale"\n')
    py_compile.compile(str(source), doraise=True, invalidation_mode=py_compile.PycInvalidationMode.TIMESTAMP)
    stamp = source.stat()
    source.write_text('VALUE = "fresh"\n')
    os.utime(source, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))

    # Reproduce an isolated worker. With -B Python still reads existing bytecode.
    code = """
from pydoc import locate
import sys
sys.path[:0] = sys.argv[1:3]
from paper.isolated_worker import study_pool
sys.pycache_prefix = sys.argv[3]
with study_pool(1) as pool:
    print(pool.submit(locate, "study_helper.VALUE").result())
"""
    result = subprocess.run(
        [
            sys.executable,
            "-I",
            "-B",
            "-c",
            code,
            str(Path(__file__).parents[2]),
            str(tmp_path),
            str(tmp_path / "cache"),
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.stdout.strip() == "fresh"


def _snapshot(destination: Path, *, archived_paper: bool = False, without_heading: bool = False) -> Path:
    package = destination / "geometric_safety"
    package.mkdir(parents=True)
    for path in Path(ra.__file__).parent.glob("*.py"):
        shutil.copy2(path, package / path.name)
    if without_heading:
        # The legacy benchmark only requires the original lateral interfaces.
        (package / "__init__.py").write_text(
            "from .relevant_aircraft import (\n"
            "    catch_up_projection_interval, catch_up_projection_interval_with_turns,\n"
            ")\n"
        )
        (package / "heading.py").unlink()
    if archived_paper:
        paper = destination / "paper"
        paper.mkdir()
        (paper / "__init__.py").write_text('raise RuntimeError("Archived harness must not be imported")\n')
    return destination


def _case_file(path: Path) -> Path:
    # Identical motion keeps the separation fixed throughout the turn. The
    # near-threshold case distinguishes different numerical guard versions.
    cases = [
        Case(
            f"translation-{distance}",
            "regression",
            0.0,
            distance,
            0.0,
            90.0,
            300.0,
            3.0,
            0.0,
            90.0,
            300.0,
            3.0,
            0.0,
            60.0,
            9260.0,
        )
        for distance in (10000.0, 9260.1, 1000.0)
    ]
    path.write_text(json.dumps({"cases": [asdict(case) for case in cases]}))
    return path


def _directional_inputs(path: Path) -> Path:
    cases = [
        Case(
            "half-turn-collision",
            "broad",
            -3819.718634205488,
            0.0,
            0.0,
            math.nextafter(180.0, 0.0),
            100.0 / KT_TO_MPS,
            3.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            60.0,
            1000.0,
            "unsafe",
        ),
        Case(
            "separated",
            "targeted",
            0.0,
            10000.0,
            0.0,
            90.0,
            300.0,
            3.0,
            0.0,
            90.0,
            300.0,
            3.0,
            0.0,
            60.0,
            9260.0,
            "safe",
        ),
    ]
    rows = [
        {
            "suite": case.suite,
            "reference": {"classification": case.reference},
            "encounter": {
                "rel_east_m": case.x,
                "rel_north_m": case.y,
                "a_heading0_deg": case.ah,
                "a_target_heading_deg": case.at,
                "a_speed_kt": case.av,
                "a_turn_rate_deg_sec": case.ar,
                "b_heading0_deg": case.bh,
                "b_target_heading_deg": case.bt,
                "b_speed_kt": case.bv,
                "b_turn_rate_deg_sec": case.br,
                "speed_diff_kt": case.width,
                "projection_time_s": case.horizon,
                "separation_threshold_m": case.threshold,
            },
        }
        for case in cases
    ]
    path.write_text(json.dumps({"cases": rows}))
    return path


@pytest.mark.parametrize("role", ["old", "before", "current"])
@pytest.mark.parametrize("optimised", [False, True])
def test_benchmark_worker_rejects_empty_inputs(tmp_path: Path, role: WorkerRole, optimised: bool) -> None:
    cases = tmp_path / "cases.json"
    cases.write_text('{"cases": []}')
    result = subprocess.run(
        [
            sys.executable,
            *(["-O"] if optimised else []),
            "-m",
            "paper.benchmark_library_versions",
            "--worker",
            role,
            "--cases",
            str(cases),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode != 0
    assert "ValueError: Benchmark worker requires at least one case" in result.stderr
    assert not result.stdout


@pytest.mark.skipif(sys.platform != "linux", reason="Benchmark workers record Linux CPU affinity")
def test_benchmark_worker_times_single_and_repeated_calls(tmp_path: Path) -> None:
    source = _snapshot(tmp_path / "library")
    cases = _case_file(tmp_path / "cases.json")
    worker = start_worker("current", cases, tmp_path, source)
    try:
        assert worker.header["outcomes"]["core_python"] == [True, True, False]
        for repeats in (1, 3):
            for method in ("core_python", "core_compiled", "interface_prebuilt"):
                response = worker.request(method, [0, 2], repeats)
                for timings in (response["wall_us"], response["cpu_us"]):
                    assert len(timings) == 2
                    assert all(math.isfinite(timing) and timing > 0.0 for timing in timings)
    finally:
        worker.close()
    assert worker.process.returncode == 0


@pytest.mark.skipif(sys.platform != "linux", reason="Benchmark workers record Linux CPU affinity")
def test_directional_benchmark_uses_a_complete_package_and_current_harness(tmp_path: Path) -> None:
    source = _snapshot(tmp_path / "baseline", archived_paper=True, without_heading=True)
    inputs = _directional_inputs(tmp_path / "inputs.json")
    result = benchmark(inputs, source)
    header = result["baseline"]
    assert header is not None
    assert header["source_sha256"] == module_hashes(source / "geometric_safety")
    assert header["outcomes"]["old_compiled"] == header["outcomes"]["old_python"] == [False, True]
    assert [row["safe"][0] for row in result["cases"]] == [False, True]
    assert result["packed_modes"][-1] == "baseline package"
    assert all(len(row) == 4 and all(len(mode) == 5 for mode in row) for row in result["packed_raw_us"])
    assert all(math.isfinite(value) and value > 0.0 for value in result["packed_mean_us"])


@pytest.mark.skipif(sys.platform != "linux", reason="Benchmark workers record Linux CPU affinity")
def test_directional_benchmark_detects_a_real_helper_version_difference(tmp_path: Path) -> None:
    source = _snapshot(tmp_path / "baseline", archived_paper=True, without_heading=True)
    utility = source / "geometric_safety" / "util.py"
    tree = ast.parse(utility.read_text())
    heading_difference = next(
        node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "heading_diff"
    )
    # Restore the heading arithmetic from 9b7869d in an otherwise identical
    # package. The real solver then takes the other side of the half-turn tie.
    heading_difference.body = ast.parse(
        "diff = (h2 - h1 + 180.0) % 360.0 - 180.0\nif abs_diff:\n    return abs(diff)\nreturn diff\n"
    ).body
    utility.write_text(ast.unparse(tree) + "\n")
    expected = module_hashes(source / "geometric_safety")
    current = module_hashes(Path(ra.__file__).parent)
    assert expected["relevant_aircraft.py"] == current["relevant_aircraft.py"]
    assert expected["util.py"] != current["util.py"]
    inputs = _directional_inputs(tmp_path / "inputs.json")
    with pytest.raises(RuntimeError, match="Scalar directional benchmark differs from the baseline package"):
        benchmark(inputs, source)


def test_directional_benchmark_without_a_baseline(tmp_path: Path) -> None:
    result = benchmark(_directional_inputs(tmp_path / "inputs.json"))
    assert result["baseline"] is None
    assert len(result["packed_modes"]) == 3
    assert [row["safe"] for row in result["cases"]] == [[False] * 3, [True] * 3]


def test_directional_benchmark_rejects_a_single_module_baseline(tmp_path: Path) -> None:
    inputs = _directional_inputs(tmp_path / "inputs.json")
    with pytest.raises(ValueError, match="directory containing a complete geometric_safety package"):
        benchmark(inputs, Path(ra.__file__))


@pytest.mark.parametrize("archived_paper", [False, True])
def test_parity_uses_selected_packages_and_current_harness(tmp_path: Path, archived_paper: bool) -> None:
    source = _snapshot(tmp_path / "selected", archived_paper=archived_paper)
    cases = _case_file(tmp_path / "cases.json")
    report = run_worker(source, cases, tmp_path / "worker.json", tmp_path / "cache", saved_only=True)
    assert report["package_root"] == str((source / "geometric_safety").resolve())
    assert report["source_sha256"] == module_hashes(source / "geometric_safety")
    assert report["corpus"] == "saved_only"
    assert len(report["records"]) == 3
    assert [row["core"][0] for row in report["records"]] == [True, True, False]
    assert [row["interface"]["status"] for row in report["records"]] == [
        "certified_safe",
        "certified_safe",
        "unresolved",
    ]


def test_parity_detects_a_real_difference_between_selected_versions(tmp_path: Path) -> None:
    before = _snapshot(tmp_path / "before", archived_paper=True)
    after = _snapshot(tmp_path / "after")
    module = before / "geometric_safety" / "relevant_aircraft.py"
    source = module.read_text()
    guard = "TURN_CERT_FP_GUARD_M = 1e-6"
    assert source.count(guard) == 1
    module.write_text(source.replace(guard, "TURN_CERT_FP_GUARD_M = 1.0"))
    cases = _case_file(tmp_path / "cases.json")
    baseline = run_worker(before, cases, tmp_path / "before.json", tmp_path / "before_cache", saved_only=True)
    candidate = run_worker(after, cases, tmp_path / "after.json", tmp_path / "after_cache", saved_only=True)
    assert baseline["source_sha256"] != candidate["source_sha256"]
    assert not baseline["records"][1]["core"][0]
    assert candidate["records"][1]["core"][0]
    with pytest.raises(ValueError, match="Core decisions differ"):
        compare_reports(baseline, candidate)


def test_parity_never_falls_back_from_an_invalid_selected_package(tmp_path: Path) -> None:
    cases = _case_file(tmp_path / "cases.json")
    with pytest.raises(ValueError, match="no geometric_safety package"):
        run_worker(tmp_path / "missing", cases, tmp_path / "missing.json", tmp_path / "cache", saved_only=True)
    broken = _snapshot(tmp_path / "broken")
    (broken / "geometric_safety" / "__init__.py").write_text(
        'raise RuntimeError("Selected library cannot be imported")\n'
    )
    with pytest.raises(subprocess.CalledProcessError):
        run_worker(broken, cases, tmp_path / "broken.json", tmp_path / "cache", saved_only=True)
    assert not (tmp_path / "broken.json").exists()


@pytest.fixture(scope="module")
def prepared_worker(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Worker]:
    if sys.platform != "linux":
        pytest.skip("Library benchmark workers require Linux CPU affinity")
    root = tmp_path_factory.mktemp("benchmark_worker")
    source = _snapshot(root / "library", without_heading=True)
    cases = _case_file(root / "cases.json")
    worker = start_worker("old", cases, root, source)
    try:
        yield worker
    finally:
        worker.close()


def test_shutdown_reaps_a_real_benchmark_worker_during_an_outstanding_batch(prepared_worker: Worker) -> None:
    worker = prepared_worker
    assert worker.process.stdin is not None
    request = TimingRequest(op="time", method="old_python", indices=[0], repeats=2**60)
    worker.process.stdin.write(json.dumps(request) + "\n")
    worker.process.stdin.flush()
    worker.close(grace_seconds=0.05, termination_seconds=0.05)
    assert worker.process.poll() is not None
    assert worker.process.stdin.closed
    assert worker.process.stdout is not None
    assert worker.process.stdout.closed
    assert worker.log.closed


def _process(tmp_path: Path, name: str, code: str) -> tuple[subprocess.Popen[str], TextIO]:
    log = (tmp_path / f"{name}.log").open("w")
    process = subprocess.Popen(
        [sys.executable, "-u", "-c", code], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, text=True
    )
    try:
        assert process.stdout is not None
        assert process.stdout.readline().strip() == "ready"
        return process, log
    except BaseException:
        shutdown_process(process, log, grace_seconds=0.05, termination_seconds=0.05)
        raise


@pytest.mark.skipif(os.name != "posix", reason="The kill escalation control uses POSIX SIGTERM")
def test_shutdown_kills_and_reaps_a_process_that_ignores_termination(tmp_path: Path) -> None:
    process, log = _process(
        tmp_path,
        "ignore_term",
        (
            "import signal, sys, time\n"
            "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
            "print('ready', flush=True)\n"
            "sys.stdin.readline()\n"
            "time.sleep(600)\n"
        ),
    )
    try:
        shutdown_process(process, log, grace_seconds=0.05, termination_seconds=0.05)
        assert process.returncode == -signal.SIGKILL
        assert log.closed
        assert process.stdin is not None
        assert process.stdin.closed
        assert process.stdout is not None
        assert process.stdout.closed
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()


def test_cleanup_continues_after_a_real_stream_close_error(tmp_path: Path, prepared_worker: Worker) -> None:
    workers: list[Worker] = []
    for name in ("first", "second"):
        process, log = _process(tmp_path, name, "import sys\nprint('ready', flush=True)\nsys.stdin.readline()\n")
        workers.append(Worker(process, log, prepared_worker.header))
    # Closing the descriptor independently produces a real OSError on close.
    os.close(workers[0].log.fileno())
    try:
        with pytest.raises(ExceptionGroup, match="worker cleanup failed"):
            close_workers(workers)
        assert all(worker.process.poll() is not None and worker.log.closed for worker in workers)
        assert all(worker.process.stdout is not None and worker.process.stdout.closed for worker in workers)
    finally:
        for worker in workers:
            if worker.process.poll() is None:
                shutdown_process(worker.process, worker.log, grace_seconds=0.05, termination_seconds=0.05)


@pytest.mark.skipif(
    sys.platform != "linux", reason="The startup cleanup control uses Linux CPU affinity and /proc/self/fd"
)
def test_failed_startup_cleans_up_before_worker_ownership_transfers(tmp_path: Path) -> None:
    source = _snapshot(tmp_path / "library")
    pid_path = tmp_path / "pid.txt"
    initialiser = source / "geometric_safety" / "__init__.py"
    initialiser.write_text(
        initialiser.read_text()
        + (
            "\nimport os\n"
            "from pathlib import Path\n"
            f"Path({str(pid_path)!r}).write_text(str(os.getpid()))\n"
            "print('{}', flush=True)\n"
        )
    )
    cases = _case_file(tmp_path / "cases.json")
    with pytest.raises(KeyError, match="role"):
        start_worker("old", cases, tmp_path, source)
    pid = int(pid_path.read_text())
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)
    for descriptor in Path("/proc/self/fd").iterdir():
        try:
            target = descriptor.readlink()
        except FileNotFoundError:
            continue
        assert target != tmp_path / "old_worker.log"


def test_parity_does_not_fill_a_missing_submodule_from_editable_install(tmp_path: Path) -> None:
    source = _snapshot(tmp_path / "missing_heading", without_heading=True)
    cases = _case_file(tmp_path / "cases.json")
    output = tmp_path / "result.json"
    with pytest.raises(subprocess.CalledProcessError):
        run_worker(source, cases, output, tmp_path / "cache", saved_only=True)
    assert not output.exists()


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("eta_const_m", 1.0),
        ("eta_rate_mps", 1.0),
        ("turn_speed_schedule_uncertainty_kt", 1.0),
        ("turn_delay_max_s", 1.0),
        ("turn_rate_error_max", 0.1),
        ("use_interval_local_lipschitz", False),
        ("min_cert_interval_s", 0.1),
    ],
)
def test_directional_timing_rejects_models_not_representable_by_packed_cases(
    tmp_path: Path, field: str, value: float | bool
) -> None:
    inputs = _directional_inputs(tmp_path / "inputs.json")
    document = object_json(inputs.read_text())
    for row in list_value(document["cases"]):
        object_value(object_value(row)["encounter"])[field] = value
    inputs.write_text(json.dumps(document))
    with pytest.raises(ValueError, match=field):
        benchmark(inputs)


def test_directional_candidate_recompiles_after_a_helper_edit(tmp_path: Path) -> None:
    source = _snapshot(tmp_path / "candidate")
    inputs = _directional_inputs(tmp_path / "inputs.json")
    harness = Path(__file__).resolve().parents[2]
    code = """
import sys
import sysconfig
import tarfile
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import geometric_safety
sys.path.insert(0, sys.argv[2])
from paper.validate_directional_production import benchmark
benchmark(Path(sys.argv[3]))
"""
    environment = dict(os.environ, NUMBA_CACHE_DIR=str(tmp_path / "shared_cache"), PYTHONDONTWRITEBYTECODE="1")
    command = [sys.executable, "-I", "-c", code, str(source), str(harness), str(inputs)]
    control = subprocess.run(command, env=environment, capture_output=True, text=True, check=False)
    assert control.returncode == 0, control.stderr
    utility = source / "geometric_safety/util.py"
    tree = ast.parse(utility.read_text())
    heading_difference = next(
        node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "heading_diff"
    )
    heading_difference.body = ast.parse(
        "diff = (h2 - h1 + 180.0) % 360.0 - 180.0\nif abs_diff:\n    return abs(diff)\nreturn diff\n"
    ).body
    utility.write_text(ast.unparse(tree) + "\n")
    changed = subprocess.run(command, env=environment, capture_output=True, text=True, check=False)
    assert changed.returncode != 0, changed.stdout
    assert "accepted a reference-unsafe case" in changed.stderr


@pytest.mark.parametrize("changed_file", ["package", "inputs"])
def test_directional_benchmark_rejects_edits_during_package_import(tmp_path: Path, changed_file: str) -> None:
    source = _snapshot(tmp_path / "candidate")
    inputs = _directional_inputs(tmp_path / "inputs.json")
    target = source / "geometric_safety/util.py" if changed_file == "package" else inputs
    initialiser = source / "geometric_safety/__init__.py"
    # A real package edits a source/input file during worker import. This is
    # deterministic and exercises the interval before compilation and timing.
    with initialiser.open("a") as handle:
        handle.write(
            "\nimport sys\nfrom pathlib import Path\n"
            "if '--module' in sys.argv:\n"
            f"    changed = Path({str(target)!r})\n"
            "    changed.write_text(changed.read_text() + '\\n')\n"
        )
    code = """
import sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import geometric_safety
sys.path.insert(0, sys.argv[2])
from paper.validate_directional_production import benchmark
benchmark(Path(sys.argv[3]))
"""
    completed = subprocess.run(
        [sys.executable, "-I", "-c", code, str(source), str(Path(__file__).parents[2]), str(inputs)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode != 0, completed.stdout
    assert "changed during" in completed.stderr


@pytest.fixture
def archived_heading_package(tmp_path: Path) -> Path:
    # Complete package exported from 553df793c7cb68a391cfa5f988004151b27bf126.
    archive = Path(__file__).parents[1] / "fixtures" / "library-553df793.tar.gz"
    source = tmp_path / "archived"
    with tarfile.open(archive) as package:
        package.extractall(source, filter="data")
    assert not (source / "geometric_safety" / "_instrumentation.py").exists()
    assert (source / "geometric_safety" / "heading.py").is_file()
    return source


def test_clearance_grid_uses_the_selected_archived_package(tmp_path: Path, archived_heading_package: Path) -> None:
    output = tmp_path / "grid.json"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "paper.render_clearance_grid_figure",
            "--library-root",
            str(archived_heading_package),
            "--grid-density",
            "3",
            "--source-json",
            str(output),
            "--write-source-json",
            "--skip-render",
        ],
        check=True,
    )
    grid = object_json(output.read_text())
    assert grid["turn_preset_id"] == "single_turn_dodge"
    assert grid["grid_density"] == 3
    assert 0 < finite_number(object_value(grid["stats"])["safe_percentage"]) < 100


def test_parity_evaluates_an_archived_package_without_instrumentation(
    tmp_path: Path, archived_heading_package: Path
) -> None:
    source = archived_heading_package
    cases = _case_file(tmp_path / "cases.json")
    baseline = run_worker(source, cases, tmp_path / "baseline.json", tmp_path / "baseline_cache", saved_only=True)
    current = run_worker(
        Path(ra.__file__).parents[1], cases, tmp_path / "current.json", tmp_path / "current_cache", saved_only=True
    )
    assert baseline["package_root"] == str((source / "geometric_safety").resolve())
    assert baseline["source_sha256"] == module_hashes(source / "geometric_safety")
    assert [row["core"][0] for row in baseline["records"]] == [True, True, False]
    assert [row["interface"]["status"] for row in baseline["records"]] == [
        "certified_safe",
        "certified_safe",
        "unresolved",
    ]
    assert compare_reports(baseline, current)["cases"] == 3


@pytest.mark.skipif(sys.platform != "linux", reason="Benchmark workers record Linux CPU affinity")
def test_benchmark_runs_the_archived_knot_solver(tmp_path: Path, archived_heading_package: Path) -> None:
    worker = start_worker("before", _case_file(tmp_path / "cases.json"), tmp_path, archived_heading_package)
    try:
        assert worker.header["source_sha256"] == module_hashes(archived_heading_package / "geometric_safety")
        outcomes = worker.header["outcomes"]
        assert outcomes["before_interface_core_only"] == [True, True, False]
        assert outcomes["before_interface_prebuilt"] == outcomes["before_interface_core_only"]
    finally:
        worker.close()


@pytest.fixture
def installed_candidate(tmp_path: Path) -> tuple[Path, Path]:
    environment = tmp_path / "environment"
    venv.EnvBuilder(with_pip=False).create(environment)
    python = environment / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    result = subprocess.run(
        [str(python), "-I", "-c", "import sysconfig; print(sysconfig.get_path('purelib'))"],
        check=True,
        capture_output=True,
        text=True,
    )
    site_packages = Path(result.stdout.strip())
    # Install the complete library in this environment. Reuse the locked
    # dependencies without copying the parent environment's editable finder.
    _snapshot(site_packages)
    (site_packages / "dependencies.pth").write_text(sysconfig.get_path("purelib") + "\n")
    module = site_packages / "geometric_safety" / "relevant_aircraft.py"
    source = module.read_text()
    guard = "TURN_CERT_FP_GUARD_M = 1e-6"
    assert source.count(guard) == 1
    module.write_text(source.replace(guard, "TURN_CERT_FP_GUARD_M = 1.0"))
    normal_import = subprocess.run(
        [str(python), "-I", "-c", "import geometric_safety; print(geometric_safety.__file__)"],
        check=True,
        capture_output=True,
        text=True,
    )
    assert Path(normal_import.stdout.strip()) == site_packages / "geometric_safety" / "__init__.py"
    return python, site_packages


@pytest.mark.parametrize("explicit_source", [False, True])
def test_worker_selects_installed_candidate_unless_source_is_explicit(
    tmp_path: Path, installed_candidate: tuple[Path, Path], explicit_source: bool
) -> None:
    python, installed = installed_candidate
    checkout = Path(ra.__file__).parents[1]
    selected = checkout if explicit_source else installed
    output = tmp_path / "parity.json"
    command = worker_command(
        "paper.validate_performance_parity",
        ["--worker", "--saved-only", "--cases", str(_case_file(tmp_path / "cases.json")), "--output", str(output)],
        checkout if explicit_source else None,
    )
    command[0] = str(python)
    subprocess.run(command, check=True, capture_output=True, text=True)
    report = read_parity_report(output)
    assert module_hashes(installed / "geometric_safety") != module_hashes(checkout / "geometric_safety")
    assert report["package_root"] == str((selected / "geometric_safety").resolve())
    assert report["source_sha256"] == module_hashes(selected / "geometric_safety")
    assert [row["core"][0] for row in report["records"]] == [True, explicit_source, False]
    assert [row["interface"]["status"] for row in report["records"]] == [
        "certified_safe",
        "certified_safe" if explicit_source else "unresolved",
        "unresolved",
    ]


@pytest.mark.skipif(sys.platform != "linux", reason="Benchmark workers record Linux CPU affinity")
def test_benchmark_measures_installed_candidate_without_source(
    tmp_path: Path, installed_candidate: tuple[Path, Path]
) -> None:
    python, installed = installed_candidate
    command = worker_command(
        "paper.benchmark_library_versions",
        ["--worker", "current", "--cases", str(_case_file(tmp_path / "cases.json"))],
    )
    command[0] = str(python)
    request = TimingRequest(op="time", method="core_compiled", indices=[0, 1, 2], repeats=2)
    result = subprocess.run(
        command, input=json.dumps(request) + '\n{"op": "stop"}\n', check=True, capture_output=True, text=True
    )
    lines = result.stdout.splitlines()
    assert len(lines) == 2
    header = parse_worker_header(object_json(lines[0]))
    assert header["source_sha256"] == module_hashes(installed / "geometric_safety")
    assert header["source_sha256"] != module_hashes(Path(ra.__file__).parent)
    assert header["outcomes"]["core_python"] == header["outcomes"]["core_compiled"] == [True, False, False]
    assert header["outcomes"]["interface_prebuilt"] == [True, False, False]
    response = parse_response(lines[1], 3)
    assert all(math.isfinite(value) and value > 0.0 for value in response["wall_us"])


@pytest.mark.parametrize("missing", ["package", "submodule"])
def test_installed_candidate_does_not_fall_back_to_checkout(
    tmp_path: Path, installed_candidate: tuple[Path, Path], missing: str
) -> None:
    python, installed = installed_candidate
    package = installed / "geometric_safety"
    if missing == "package":
        shutil.rmtree(package)
    else:
        (package / "heading.py").unlink()
    output = tmp_path / "parity.json"
    command = worker_command(
        "paper.validate_performance_parity",
        ["--worker", "--saved-only", "--cases", str(_case_file(tmp_path / "cases.json")), "--output", str(output)],
    )
    command[0] = str(python)
    result = subprocess.run(command, check=False, capture_output=True, text=True)
    assert result.returncode != 0
    if missing == "package":
        assert "ModuleNotFoundError: No installed geometric_safety package" in result.stderr
    else:
        assert "ModuleNotFoundError: geometric_safety.heading is absent from the selected library" in result.stderr
    assert not output.exists()


def test_benchmark_retains_first_pass_with_two_speed_allowances() -> None:
    # The horizon ends at turn completion. Each allowance is rho * omega * T² / 6.
    # At closest approach two allowances fit, but a third would prevent acceptance.
    case = Case(
        "quarter-turns", "regression", 9270.0, 0.0, 0.0, 90.0, 300.0, 3.0, 0.0, 90.0, 300.0, 3.0, 0.25, 30.0, 9260.0
    )
    calls, inflation = api_methods(case)
    expected = 2 * (0.5 * 1852 / 3600) * math.radians(3) * 30**2 / 6
    assert inflation == pytest.approx(expected, abs=1e-12)
    assert calls["interface_core_only"]()
    assert calls["interface_prebuilt"]()
    assert calls["interface_construct"]()


def _profile_case_file(path: Path) -> Path:
    case = Case(
        "profile-recovery",
        "regression",
        -11112.0,
        -3704.0,
        90.0,
        0.0,
        250.0,
        1.5,
        90.0,
        120.0,
        200.0,
        1.5,
        25.0,
        180.0,
        9260.0,
    )
    path.write_text(json.dumps({"cases": [asdict(case)]}))
    return path


@pytest.mark.skipif(sys.platform != "linux", reason="Benchmark workers record Linux CPU affinity")
def test_benchmark_worker_accepts_real_profile_recovery(tmp_path: Path) -> None:
    source = _snapshot(tmp_path / "candidate")
    worker = start_worker("current", _profile_case_file(tmp_path / "cases.json"), tmp_path, source)
    try:
        outcomes = worker.header["outcomes"]
        assert outcomes["interface_core_only"] == [False]
        assert outcomes["interface_prebuilt"] == outcomes["interface_construct"] == [True]
        assert worker.header["source_sha256"] == module_hashes(source / "geometric_safety")
    finally:
        worker.close()


# Both controls change the same exit in a complete source copy. Fail if
# the first-pass return changes so the intended mutation is always applied.
_FIRST_PASS_RETURN = "    if safe or motions is None:\n        return result\n"


@pytest.mark.skipif(sys.platform != "linux", reason="Benchmark workers record Linux CPU affinity")
def test_benchmark_worker_rejects_a_lost_first_pass_acceptance(tmp_path: Path) -> None:
    source = _snapshot(tmp_path / "candidate")
    module = source / "geometric_safety/heading.py"
    text = module.read_text()
    assert text.count(_FIRST_PASS_RETURN) == 1
    rejection = _FIRST_PASS_RETURN.replace("return result", 'return replace(result, status="unresolved")')
    module.write_text(text.replace(_FIRST_PASS_RETURN, rejection))
    with pytest.raises(RuntimeError, match="failed during preparation"):
        start_worker("current", _case_file(tmp_path / "cases.json"), tmp_path, source)
    assert "interface lost an effective-core acceptance" in (tmp_path / "current_worker.log").read_text()


@pytest.fixture(scope="module")
def profile_reports(tmp_path_factory: pytest.TempPathFactory) -> tuple[ParityReport, ParityReport]:
    root = tmp_path_factory.mktemp("profile_parity")
    before = _snapshot(root / "before")
    module = before / "geometric_safety/heading.py"
    source = module.read_text()
    # Preserve the complete package and its actual first-pass calculation, but
    # expose the pre-refinement result contract and stop before refinement.
    assert source.count(_FIRST_PASS_RETURN) == 1
    source = source.replace(_FIRST_PASS_RETURN, "    return result\n")
    for field in (
        "    profile_min_distance_lower_bound_m: float | None = None\n",
        "    profile_bound_interval_s: tuple[float, float] | None = None\n",
    ):
        assert source.count(field) == 1
        source = source.replace(field, "")
    module.write_text(source)
    cases = _profile_case_file(root / "cases.json")
    baseline = run_worker(before, cases, root / "before.json", root / "before_cache", saved_only=True)
    candidate = run_worker(
        Path(ra.__file__).parents[1], cases, root / "after.json", root / "after_cache", saved_only=True
    )
    assert baseline["records"][0]["interface"]["status"] == "unresolved"
    assert candidate["records"][0]["interface"]["status"] == "certified_safe"
    assert baseline["records"][0]["interface"]["profile_min_distance_lower_bound_m"] is None
    assert candidate["records"][0]["interface"]["profile_min_distance_lower_bound_m"] is not None
    return baseline, candidate


def test_profile_recovery_requires_explicit_acceptance_preservation(
    profile_reports: tuple[ParityReport, ParityReport],
) -> None:
    baseline, candidate = profile_reports
    with pytest.raises(ValueError, match="Interface status differs"):
        compare_reports(baseline, candidate)
    comparison = compare_reports(baseline, candidate, allow_interface_recoveries=True)
    assert comparison["interface_recoveries"] == ["profile-recovery"]
    assert comparison["comparison"] == "acceptance_preservation"
    with pytest.raises(ValueError, match="Interface status differs"):
        compare_reports(candidate, baseline, allow_interface_recoveries=True)


def test_parity_compares_new_profile_diagnostics(profile_reports: tuple[ParityReport, ParityReport]) -> None:
    _, candidate = profile_reports
    changed = copy.deepcopy(candidate)
    interface = changed["records"][0]["interface"]
    bound = interface["profile_min_distance_lower_bound_m"]
    assert bound is not None
    interface["profile_min_distance_lower_bound_m"] = bound + 1.0
    with pytest.raises(ValueError, match="Profile distances differ"):
        compare_reports(candidate, changed)
    interface["profile_min_distance_lower_bound_m"] = bound
    interface["profile_bound_interval_s"] = (0.0, 0.0)
    assert compare_reports(candidate, changed)["profile_interval_changes"] == 1
    interface["profile_min_distance_lower_bound_m"] = None
    interface["profile_bound_interval_s"] = None
    with pytest.raises(ValueError, match="Profile distance availability"):
        compare_reports(candidate, changed)
