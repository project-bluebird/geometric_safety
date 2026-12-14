"""Measure complete public-API menus and the protocol's vertical example."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from fractions import Fraction
import json
import os
from pathlib import Path
import platform
import random
import sys
import time

import numpy as np

import geometric_safety
from geometric_safety import HeadingMotion, certify_heading_separation, certify_heading_separation_with_vertical
from paper.benchmark_contracts import (
    Json,
    digest,
    finite_number,
    integer,
    list_value,
    module_hashes,
    object_json,
    object_value,
    parse_list,
    string,
)
from paper.isolated_worker import run_isolated
from paper.run_heading_study import StudyCase, heading_motion, load_protocol
from paper.summarise_heading_study import menus, read_outcomes


@dataclass(frozen=True)
class PreparedPair:
    case: StudyCase
    a: HeadingMotion
    b: HeadingMotion


@dataclass(frozen=True)
class PreparedMenu:
    name: str
    pairs: tuple[PreparedPair, ...]
    expected_headings: tuple[float, ...]


def prepare(directory: Path, protocol: dict[str, Json]) -> list[PreparedMenu]:
    cases, _ = load_protocol(directory / "protocol.json")
    # JSON represents the coordinate tuple as a list.
    saved_inputs = list_value(json.loads((directory / "inputs.json").read_text()))
    if saved_inputs != [object_json(json.dumps(asdict(case))) for case in cases]:
        raise ValueError("Saved inputs differ from the protocol")
    rows = menus(directory, read_outcomes(directory))
    summary = object_json((directory / "summary.json").read_text())
    if summary["menus"] != [asdict(row) for row in rows]:
        raise ValueError("Summary menus differ from the completed study")
    groups = {
        string(group["id"]): set(parse_list(group["pairs"], string))
        for group in parse_list(protocol["multi_traffic_scenes"], object_value)
    }
    prepared: list[PreparedMenu] = []
    for row in rows:
        scene, horizon, width = row.scene, row.horizon_s, row.half_width_kt
        selected = sorted(
            (
                case
                for case in cases
                if case.scene in groups[scene] and case.query.horizon_s == horizon and case.width_kt == width
            ),
            key=lambda case: (case.target_deg, case.scene),
        )
        if len(selected) != integer(protocol["pair_checks_per_complete_menu"]):
            raise ValueError("Unexpected complete-menu workload")
        pairs = tuple(
            PreparedPair(case, heading_motion(case.query.a), heading_motion(case.query.b)) for case in selected
        )
        prepared.append(PreparedMenu(f"{scene}_t{horizon:g}_w{width:g}", pairs, tuple(row.variable_headings)))
    if len(prepared) != integer(protocol["complete_menu_count"]):
        raise ValueError("Unexpected menu count")
    return prepared


def evaluate_menu(menu: PreparedMenu) -> tuple[float, ...]:
    accepted: dict[float, bool] = {}
    for pair in menu.pairs:
        query = pair.case.query
        status = certify_heading_separation(
            query.relative_position_m,
            pair.a,
            pair.b,
            separation_threshold_m=query.threshold_m,
            horizon_s=query.horizon_s,
        ).status
        heading = pair.case.target_deg
        accepted[heading] = accepted.get(heading, True) and status == "certified_safe"
    return tuple(heading for heading, permitted in accepted.items() if permitted)


def vertical_example(protocol: dict[str, Json]) -> list[dict[str, float | str | None]]:
    case = object_value(protocol["vertical_example"])
    own = parse_list(case["ownship_position_nm"], finite_number)
    traffic = parse_list(case["traffic_position_nm"], finite_number)
    position = ((own[0] - traffic[0]) * 1852, (own[1] - traffic[1]) * 1852)
    speed, width = finite_number(case["nominal_speed_kt"]), finite_number(case["speed_half_width_kt"])
    motions = [
        HeadingMotion(
            heading0_deg=finite_number(case[key]),
            target_heading_deg=finite_number(case[key]),
            turn_rate_deg_s=0.0,
            speed_min_mps=(speed - width) * (1852 / 3600),
            speed_max_mps=(speed + width) * (1852 / 3600),
        )
        for key in ("ownship_heading_deg", "traffic_heading_deg")
    ]
    rows: list[dict[str, float | str | None]] = []
    for rate in parse_list(case["minimum_vertical_rates_fpm"], finite_number):
        result = certify_heading_separation_with_vertical(
            position,
            motions[0],
            motions[1],
            a_current_fl=finite_number(case["ownship_current_fl"]),
            a_selected_fl=finite_number(case["ownship_selected_fl"]),
            b_current_fl=finite_number(case["traffic_current_fl"]),
            b_selected_fl=finite_number(case["traffic_selected_fl"]),
            minimum_vertical_rate_fpm=rate,
            separation_threshold_m=1852 * finite_number(case["separation_threshold_nm"]),
            horizon_s=finite_number(case["horizon_s"]),
            required_vertical_gap_fl=finite_number(case["required_vertical_gap_fl"]),
            vertical_rounding_fl=integer(case["vertical_rounding_step_fl"]),
        )
        rows.append(
            {
                "minimum_rate_fpm": rate,
                "status": result.status,
                "vertical_resolution_s": result.vertical_resolution_time_s,
                "lateral_horizon_s": result.lateral_horizon_s,
                "base_min_distance_m": None
                if result.lateral_result is None
                else result.lateral_result.base_min_distance_m,
            }
        )
    control = object_value(case["analytical_control"])
    row = next(row for row in rows if row["minimum_rate_fpm"] == finite_number(control["rate_fpm"]))
    expected_distance = float(Fraction(string(control["minimum_lateral_distance_at_resolution_nm"]))) * 1852
    if row["status"] != "certified_safe" or row["lateral_horizon_s"] != finite_number(
        control["vertical_resolution_time_s"]
    ):
        raise AssertionError("The vertical analytical control failed")
    distance = row["base_min_distance_m"]
    if not isinstance(distance, float) or abs(distance - expected_distance) > 1e-6:
        raise AssertionError("The vertical example differs from its analytical distance")
    return rows


@dataclass(frozen=True)
class TimingRow:
    menu: str
    median_ms: float
    p95_ms: float
    samples_ms: list[float]


def measure(directory: Path, cold: bool) -> None:
    package = Path(geometric_safety.__file__).resolve().parent
    files = ("manifest.json", "protocol.json", "inputs.json", "complete.json", "results.jsonl", "summary.json")
    before = {name: digest(directory / name) for name in files}
    manifest = object_json((directory / "manifest.json").read_text())
    expected_package = object_value(manifest["package_sha256"])
    if module_hashes(package) != expected_package:
        raise ValueError("Timing package differs from the evaluated study package")
    for name in ("protocol", "inputs"):
        if before[f"{name}.json"] != string(manifest[f"{name}_sha256"]):
            raise ValueError(f"{name}.json differs from the study manifest")

    def check_unchanged() -> None:
        if module_hashes(package) != expected_package or any(
            digest(directory / name) != expected for name, expected in before.items()
        ):
            raise RuntimeError("Package or saved study files changed during timing")

    protocol = object_json((directory / "protocol.json").read_text())
    prepared = prepare(directory, protocol)
    if cold:
        cache = os.environ.get("NUMBA_CACHE_DIR")
        if cache is None or any(Path(cache).rglob("*.nb[ci]")):
            raise ValueError("Cold timing requires a fresh Numba cache; invoke with --cold")
        start = time.perf_counter_ns()
        result = evaluate_menu(prepared[0])
        elapsed = (time.perf_counter_ns() - start) / 1e6
        if result != prepared[0].expected_headings:
            raise AssertionError("Cold-menu result differs from the fixed study")
        check_unchanged()
        (directory / "cold-timing.json").write_text(
            json.dumps(
                {
                    "first_complete_menu_ms": elapsed,
                    "menu": prepared[0].name,
                    "scope": "First API menu with an empty Numba cache; excludes imports and input preparation",
                    "machine": platform.node(),
                    "cpu_affinity": sorted(os.sched_getaffinity(0)),
                    "package_sha256": expected_package,
                },
                indent=2,
            )
            + "\n"
        )
        return
    settings = object_value(protocol["timing"])
    for menu in prepared:
        if evaluate_menu(menu) != menu.expected_headings:
            raise AssertionError("Warmed menu differs from the fixed study")
    timings: dict[str, list[float]] = {menu.name: [] for menu in prepared}
    rng = random.Random(integer(settings["order_seed"]))
    load_before = os.getloadavg()
    for _ in range(integer(settings["rounds"])):
        order = list(prepared)
        rng.shuffle(order)
        for menu in order:
            for _ in range(integer(settings["individually_timed_repetitions_per_round"])):
                start = time.perf_counter_ns()
                result = evaluate_menu(menu)
                elapsed = (time.perf_counter_ns() - start) / 1e6
                if result != menu.expected_headings:
                    raise AssertionError("Timed menu differs from the fixed study")
                timings[menu.name].append(elapsed)
    rows = [
        TimingRow(name, float(np.median(values)), float(np.quantile(values, 0.95)), values)
        for name, values in timings.items()
    ]
    load_after = os.getloadavg()
    vertical = vertical_example(protocol)
    check_unchanged()
    (directory / "timings.json").write_text(
        json.dumps(
            {
                "menus": [asdict(row) for row in rows],
                "cpu_affinity": sorted(os.sched_getaffinity(0)),
                "load_before": load_before,
                "load_after": load_after,
                "machine": platform.node(),
                "package_sha256": expected_package,
            },
            indent=2,
        )
        + "\n"
    )
    (directory / "vertical-example.json").write_text(json.dumps(vertical, indent=2) + "\n")
    print(
        json.dumps(
            {
                "minimum_menu_median_ms": min(row.median_ms for row in rows),
                "maximum_menu_median_ms": max(row.median_ms for row in rows),
                "maximum_menu_p95_ms": max(row.p95_ms for row in rows),
            },
            indent=2,
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--cold", action="store_true")
    args = parser.parse_args()
    measure(args.directory, args.cold)


if __name__ == "__main__":
    run_isolated("paper.measure_heading_study", sys.argv[1:], Path(__file__).resolve().parents[1])
