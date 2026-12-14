"""Check the saved AVIATION 2027 abstract study against the current package."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from paper.aviation_2027_abstract.compare_models import DATA, Comparison, study_hashes
from paper.aviation_2027_abstract.summarise_results import summarise


def test_current_package_reproduces_saved_abstract_decisions_and_counts() -> None:
    saved = json.loads((DATA / "results-summary.json").read_text())
    del saved["script_sha256"]

    # summarise() compares all 873 saved decisions with fresh calls before counting.
    assert summarise() == saved


def test_optimised_replay_rejects_a_changed_decision(tmp_path: Path) -> None:
    # A previously compiled caller may embed an older version of an imported helper.
    inherited_cache = tmp_path / "numba"
    original = (DATA / "model-comparison.jsonl").read_text().splitlines()
    first = json.loads(original[0])
    status = first["library"]["status"]
    first["library"]["status"] = "unresolved" if status == "certified_safe" else "certified_safe"
    original[0] = json.dumps(first)
    (tmp_path / "model-comparison.jsonl").write_text("\n".join(original) + "\n")
    shutil.copy(DATA / "doubled-wider.jsonl", tmp_path)
    (tmp_path / "comparison-manifest.json").write_text(json.dumps(study_hashes(tmp_path)))
    replay = subprocess.run(
        [sys.executable, "-O", "-m", "paper.aviation_2027_abstract.summarise_results", "--run-dir", str(tmp_path)],
        env={**os.environ, "NUMBA_CACHE_DIR": str(inherited_cache)},
        capture_output=True,
        text=True,
        check=False,
    )
    assert replay.returncode != 0
    assert f"Library returned {status}, expected {first['library']['status']}" in replay.stderr
    assert not (tmp_path / "results-summary.json").exists()
    assert not list(inherited_cache.rglob("*.nbc"))


def test_replay_requires_a_completed_comparison_with_unchanged_outputs(tmp_path: Path) -> None:
    for filename in ("model-comparison.jsonl", "doubled-wider.jsonl"):
        shutil.copy(DATA / filename, tmp_path)
    with pytest.raises(ValueError, match="completed comparison"):
        summarise(run_dir=tmp_path)
    (tmp_path / "comparison-manifest.json").write_text(json.dumps(study_hashes(tmp_path)))
    (tmp_path / "doubled-wider.jsonl").write_text("")
    with pytest.raises(ValueError, match="matching inputs, sources and outputs"):
        summarise(run_dir=tmp_path)


def test_matching_totals_cannot_hide_swapped_reference_labels(tmp_path: Path) -> None:
    rows: list[Comparison] = [json.loads(line) for line in (DATA / "model-comparison.jsonl").read_text().splitlines()]
    # Both queries were withheld. Exchanging their classifications preserves
    # every library decision and all aggregate counts.
    boundary = next(row for row in rows if row["variable_reference"] == "unresolved")
    loss = next(row for row in rows if row["variable_reference"] == "conflict")
    boundary["variable_reference"] = boundary["constant"]["status"] = boundary["corners"] = "conflict"
    loss["variable_reference"] = loss["constant"]["status"] = loss["corners"] = "unresolved"
    (tmp_path / "model-comparison.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    shutil.copy(DATA / "doubled-wider.jsonl", tmp_path)
    (tmp_path / "comparison-manifest.json").write_text(json.dumps(study_hashes(tmp_path)))
    with pytest.raises(ValueError, match="Comparison differs from the saved study"):
        summarise(run_dir=tmp_path)


def test_new_comparison_requires_a_fresh_directory(tmp_path: Path) -> None:
    comparison = tmp_path / "model-comparison.jsonl"
    comparison.write_text("existing study\n")
    process = subprocess.run(
        [sys.executable, "-m", "paper.aviation_2027_abstract.compare_models", "--run-dir", str(tmp_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert process.returncode != 0
    assert "FileExistsError" in process.stderr
    assert comparison.read_text() == "existing study\n"
