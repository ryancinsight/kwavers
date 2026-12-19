"""The example inventory names every upstream example and matches the matrix."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_PACKAGE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_PACKAGE_ROOT))

from kwave_examples.cases import RUNNERS  # noqa: E402
from kwave_examples.inventory import (  # noqa: E402
    BY_ID,
    CATALOG,
    EXCLUDED_HELPERS,
    FROZEN_KWAVE_PYTHON,
    FROZEN_MATLAB,
)
from kwave_examples.matrix import render_matrix  # noqa: E402

_MATRIX = _PACKAGE_ROOT.parents[1] / "docs" / "validation" / "kwave_example_matrix.md"


def test_matlab_inventory_is_the_official_75() -> None:
    assert len(FROZEN_MATLAB) == 75
    assert {record.matlab_file for record in CATALOG if record.matlab_file} == set(FROZEN_MATLAB)


def test_kwave_python_inventory_is_the_examples_tree() -> None:
    assert len(FROZEN_KWAVE_PYTHON) == 51
    listed = [path for record in CATALOG for path in record.kwave_python]
    assert listed == list(FROZEN_KWAVE_PYTHON)
    assert set(EXCLUDED_HELPERS).isdisjoint(FROZEN_KWAVE_PYTHON)


def test_ids_are_unique_and_addressable() -> None:
    assert len(BY_ID) == len(CATALOG)
    for record in CATALOG:
        assert BY_ID[record.example_id] is record


def test_runners_are_real_and_classified_only_when_measured() -> None:
    for record in CATALOG:
        if record.runner is not None:
            assert record.runner in RUNNERS
        if record.status in {"pass", "fail"}:
            assert record.runner in RUNNERS
    for runner_id in RUNNERS:
        assert runner_id in BY_ID
        assert BY_ID[runner_id].runner == runner_id


def test_gaps_name_a_missing_feature_and_do_not_pretend_to_run() -> None:
    gaps = [record for record in CATALOG if record.status == "gap"]
    assert gaps, "the inventory is expected to record real feature gaps"
    for record in gaps:
        assert record.runner is None
        assert record.tier == "none"
        assert len(record.note) > 40


def test_matrix_file_matches_the_catalog() -> None:
    assert _MATRIX.is_file(), f"missing {_MATRIX}; render kwave_examples.matrix"
    assert _MATRIX.read_text(encoding="utf-8") == render_matrix()


@pytest.mark.parametrize(
    "example_id",
    [
        "sd_directivity_modelling_2D",
        "tvsp_acoustic_field_propagator",
        "ivp_setting_initial_gradient",
        "cpp_io_in_parts",
    ],
)
def test_named_gaps_stay_gaps(example_id: str) -> None:
    assert BY_ID[example_id].status == "gap"


def test_python_wheel_smoke_tracks_all_linked_rust_crates() -> None:
    """Every workspace crate linked by kwavers-python triggers live parity CI."""
    import re

    repo_root = _PACKAGE_ROOT.parents[1]
    cargo_toml = (_PACKAGE_ROOT / "Cargo.toml").read_text(encoding="utf-8")
    linked = set(re.findall(r'^([a-z0-9_-]+)\s*=\s*\{[^}]*path\s*=\s*"\.\./(kwavers-[^"]+)"', cargo_toml, re.MULTILINE))
    expected_paths = {f"crates/{crate}/**" for _, crate in linked} | {"crates/kwavers-python/**"}
    assert len(expected_paths) >= 18

    workflow_text = (repo_root / ".github" / "workflows" / "python-wheel-smoke.yml").read_text(
        encoding="utf-8"
    )
    sections = workflow_text.split("  pull_request:")
    assert len(sections) == 2
    push_block = sections[0]
    pr_block = sections[1].split("  schedule:")[0]
    push_paths = set(re.findall(r"^\s*-\s*(\S+)\s*$", push_block, re.MULTILINE))
    pr_paths = set(re.findall(r"^\s*-\s*(\S+)\s*$", pr_block, re.MULTILINE))
    assert expected_paths <= push_paths, f"missing from push.paths: {sorted(expected_paths - push_paths)}"
    assert expected_paths <= pr_paths, f"missing from pull_request.paths: {sorted(expected_paths - pr_paths)}"
