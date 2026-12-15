"""Tests for sweep29: sweep28's gpt-oss-120b rungs with host compute counted as an error (task P17.74).

What they fix for projects/lassi-demo/sweep29/gpt-oss-120b/, the owner's answer to OQ-140, option (a), in the
working session of 2026-12-15:

- sweep29 holds one model directory, and it holds the six files sweep28's gpt-oss-120b directory holds, by name.
- Each sweep29 recipe, less its project name, is sweep28's recipe of the same name with exactly one change:
  loop.host_compute_as_error is true. sweep28 never sets it.
- No recipe binds a final executor.
- The target language's executor stays ttsim with count_cores true.
- The headers name ttsim as a simulator, say nothing runs on a card, cite OQ-140 and the owner's window of
  2026-12-15, and every line fits 120 characters.

Nothing is built or run here. No value is a measurement.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import pytest

from lassi.core import runner  # noqa: F401  (registers the components the loader checks)
from lassi.core.recipe import final_executor_binding, load_recipe

REPO = Path(__file__).resolve().parents[2]
DEMO = REPO / "projects" / "lassi-demo"
SWEEP = DEMO / "sweep29"
SLUG = "gpt-oss-120b"
SOURCE = DEMO / "sweep28" / SLUG
LANGUAGES = {"host": "tt", "kh": "ttkh"}
NAMES = sorted(
    f"{rung}-{half}.yaml" for rung in ("p2sk1", "p2sk1all", "p2sk1allex") for half in LANGUAGES
)
PHRASES = ("ttsim, a simulator", "nothing runs on a card", "OQ-140", "the owner's window of 2026-12-15")


def without_project(data: dict[str, Any]) -> dict[str, Any]:
    """Return `data` less its project name, which follows the file's own name."""
    return {key: value for key, value in data.items() if key != "project"}


def with_host_compute_as_error(data: dict[str, Any]) -> dict[str, Any]:
    """Return a deep copy of `data` less its project, with exactly sweep29's one change applied."""
    want = copy.deepcopy(without_project(data))
    want.setdefault("loop", {})["host_compute_as_error"] = True
    return want


def half_of(name: str) -> str:
    """Return the half ("host" or "kh") a recipe file name ends with."""
    return name.removesuffix(".yaml").rsplit("-", 1)[1]


def test_sweep29_holds_sweep28s_six_files() -> None:
    assert sorted(path.name for path in SWEEP.iterdir()) == [SLUG]
    assert sorted(path.name for path in SOURCE.iterdir()) == NAMES
    assert sorted(path.name for path in (SWEEP / SLUG).iterdir()) == NAMES


@pytest.mark.parametrize("name", NAMES)
def test_a_recipe_is_sweep28s_with_host_compute_as_error(name: str) -> None:
    theirs = load_recipe(SOURCE / name).data
    assert "host_compute_as_error" not in theirs.get("loop", {}), name
    ours = load_recipe(SWEEP / SLUG / name).data
    assert ours["loop"]["host_compute_as_error"] is True
    assert without_project(ours) == with_host_compute_as_error(theirs)


@pytest.mark.parametrize("name", NAMES)
def test_no_recipe_binds_a_final_executor(name: str) -> None:
    assert final_executor_binding(load_recipe(SWEEP / SLUG / name).bindings) is None


@pytest.mark.parametrize("name", NAMES)
def test_the_target_executor_stays_ttsim_counting_cores(name: str) -> None:
    executor = load_recipe(SWEEP / SLUG / name).data["executor"][LANGUAGES[half_of(name)]]
    assert executor["kind"] == "ttsim" and executor["count_cores"] is True


def test_headers_name_ttsim_oq140_and_the_window_and_lines_fit() -> None:
    paths = sorted(SWEEP.rglob("*.yaml"))
    assert len(paths) == 6
    for path in paths:
        text = path.read_text(encoding="ascii")
        assert all(len(line) <= 120 for line in text.splitlines()), path
        prose = " ".join(line.removeprefix("#").strip() for line in text.splitlines() if line.startswith("#"))
        for phrase in PHRASES:
            assert phrase in prose, f"{path.name}: {phrase}"
