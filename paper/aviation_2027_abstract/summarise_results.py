"""Verify the paper's distinct-query counts against the evaluated library."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys
from typing import TypedDict

from geometric_safety import certify_heading_separation
from paper.aviation_2027_abstract.compare_models import (
    DATA,
    REPOSITORY,
    Comparison,
    Geometry,
    Wider,
    checked,
    geometry,
    heading,
    query_from,
    study_hashes,
)
from paper.aviation_2027_abstract.study_data import CaseInput, LibraryDecision, ReferenceRow
from paper.benchmark_contracts import digest
from paper.isolated_worker import run_isolated


class Baseline(TypedDict):
    reference: ReferenceRow
    library: LibraryDecision


type Decision = tuple[CaseInput, str, str]


def _decisions(directory: Path) -> list[Decision]:
    """Read decisions in a stable order, ignoring timings and solver diagnostics."""
    original: list[Comparison] = [
        json.loads(s) for s in (directory / "model-comparison.jsonl").read_text().splitlines()
    ]
    doubled: list[Wider] = [json.loads(s) for s in (directory / "doubled-wider.jsonl").read_text().splitlines()]
    base: list[Baseline] = [json.loads(s) for s in (DATA / "wider-results.jsonl").read_text().splitlines()]
    if (len(original), len(base), len(doubled)) != (621, 56, 196):
        raise ValueError("Expected 621 initial queries, 56 base wider turns and 196 doubled wider turns")
    for row in original:
        if not row["corners"] == row["constant"]["status"] == row["variable_reference"]:
            raise ValueError(f"Speed model classifications differ for {row['case']}")
    cases: list[Decision] = [(r["case"], r["variable_reference"], r["library"]["status"]) for r in original]
    cases.extend((r["case"], r["reference"]["status"], r["library"]["status"]) for r in doubled)
    cases.extend((r["reference"]["case"], r["reference"]["status"], r["library"]["status"]) for r in base)
    identities = {(geometry(c), c["scale"], c["turn_deg"]) for c, _, _ in cases}
    if len(identities) != len(cases):
        raise ValueError("Duplicate geometry, uncertainty scale and turn in study results")
    return sorted(cases, key=lambda row: (geometry(row[0]), row[0]["scale"], row[0]["turn_deg"]))


def summarise(*, run_dir: Path | None = None, verify_reference: bool = False) -> dict[str, object]:
    """Replay the saved queries and optionally check a new comparison and the varying-speed reference."""
    before = study_hashes(run_dir)
    if run_dir is not None:
        manifest = run_dir / "comparison-manifest.json"
        if not manifest.is_file() or json.loads(manifest.read_text()) != before:
            raise ValueError("A completed comparison with matching inputs, sources and outputs is required")
    cases = _decisions(DATA if run_dir is None else run_dir)
    counts: Counter[str] = Counter()
    accepted: defaultdict[tuple[Geometry, int], list[int]] = defaultdict(list)
    for case, reference, saved_status in cases:
        query = query_from(case["query"])
        result = certify_heading_separation(
            query.relative_position_m,
            heading(query.a),
            heading(query.b),
            separation_threshold_m=query.threshold_m,
            horizon_s=query.horizon_s,
        )
        if result.status != saved_status:
            raise ValueError(f"Library returned {result.status}, expected {saved_status} for {case}")
        if (result.status == "certified_safe") != (reference == "separated"):
            raise ValueError(f"Library and reference disagree for {case}")
        if verify_reference and checked(query, "V")["status"] != reference:
            raise ValueError(f"Varying-speed reference differs from the saved classification for {case}")
        counts[reference] += 1
        if result.status == "certified_safe":
            accepted[geometry(case), case["scale"]].append(case["turn_deg"])
    if run_dir is not None:
        for saved, generated in zip(_decisions(DATA), cases, strict=True):
            if saved != generated:
                raise ValueError(f"Comparison differs from the saved study for {saved[0]}")
    if counts != {"separated": 396, "conflict": 476, "unresolved": 1}:
        raise ValueError(f"Unexpected reference counts {counts}")
    geometries = sorted({geometry(c) for c, _, _ in cases})
    if len(geometries) != 23:
        raise ValueError(f"Expected 23 distinct geometries, found {len(geometries)}")
    increases: dict[str, dict[str, int]] = {}
    for scale, expected in (
        (1, {"0": 4, "5": 18, "10": 1}),
        (2, {"0": 1, "5": 6, "10": 12, "15": 3, "none_up_to_90": 1}),
    ):
        changes: Counter[str] = Counter()
        for g in geometries:
            nominal = min(map(abs, accepted[g, 0]))
            turns = accepted[g, scale]
            changes[str(min(map(abs, turns)) - nominal) if turns else "none_up_to_90"] += 1
        if changes != expected:
            raise ValueError(f"Unexpected minimum turn changes at scale {scale}: {changes}")
        increases[str(scale)] = dict(changes)
    # On the common assessed range, widening the bounds cannot add a retained turn.
    for g in geometries:
        common = [{t for t in accepted[g, s] if abs(t) <= 20} for s in (0, 1, 2)]
        if not common[2] <= common[1] <= common[0]:
            raise ValueError(f"Wider speed bounds added a retained turn for {g}")
    if study_hashes(run_dir) != before:
        raise RuntimeError("Study sources, inputs or outputs changed during verification")
    return {
        "distinct_geometries": len(geometries),
        "queries": len(cases),
        "reference_classifications": dict(counts),
        "constant_corner_comparison_queries": sum(abs(c["turn_deg"]) <= 20 for c, _, _ in cases),
        "minimum_turn_increases_deg": increases,
        "live_library_decisions_match_saved": True,
    }


def main() -> None:
    """Print the checked counts without modifying the saved study."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, help="Check compare_models outputs and save the summary alongside them")
    parser.add_argument(
        "--verify-reference", action="store_true", help="Recompute all 873 varying-speed classifications"
    )
    args = parser.parse_args()
    run_dir: Path | None = args.run_dir
    if run_dir is not None and (run_dir / "results-summary.json").exists():
        parser.error(f"A summary already exists in {run_dir}")
    summary = summarise(run_dir=run_dir, verify_reference=args.verify_reference)
    summary["varying_speed_reference_recomputed"] = args.verify_reference
    summary["script_sha256"] = digest(Path(__file__))
    if run_dir is not None:
        with (run_dir / "results-summary.json").open("x") as output:
            output.write(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    run_isolated("paper.aviation_2027_abstract.summarise_results", sys.argv[1:], REPOSITORY)
