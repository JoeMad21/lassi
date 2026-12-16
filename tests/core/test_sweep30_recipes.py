"""Tests for sweep30: four of sweep29's gpt-oss-120b rungs with coord gaps counted as errors (task P17.74).

What they fix for projects/lassi-demo/sweep30/gpt-oss-120b/, for the owner's window of 2026-12-16 (OQ-146):

- sweep30 holds one model directory, gpt-oss-120b, and it holds exactly the four rungs p2sk1all and p2sk1allex,
  each for the host and kh halves.
- Each recipe extends sweep29's recipe of the same rung and, less its project name, resolves to sweep29's recipe
  with exactly three changes: loop.coord_gap_as_error true, bench.items, and trials.n 2.
- bench.items is tt-par's five development items in order, each one in the dev split of the recipe's suite
  manifest, and the resolved split is dev (Agent Rule 5: no eval item).
- The resolved loop keeps sweep29's opt-ins and adds coord_gap_as_error; faithful stays false.
- No recipe binds a final executor, and every TT language's executor is ttsim (no tt_silicon).
- The headers name the window, OQ-146, and ttsim as a simulator on which nothing runs on a card, and every line
  fits 120 characters.

Nothing is built or run here. No value is a measurement.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import pytest
import yaml

from lassi.bench import load_suite
from lassi.core import runner  # noqa: F401  (registers the components the loader checks)
from lassi.core.recipe import final_executor_binding, load_recipe, run_executor_bindings

REPO = Path(__file__).resolve().parents[2]
DEMO = REPO / "projects" / "lassi-demo"
SWEEP = DEMO / "sweep30"
SLUG = "gpt-oss-120b"
SOURCE = DEMO / "sweep29" / SLUG
SUITES = {"host": "tt-par-v0", "kh": "tt-par-v0-kh"}
NAMES = sorted(f"{rung}-{half}.yaml" for rung in ("p2sk1all", "p2sk1allex") for half in SUITES)
DEV_ITEMS = [
    "vecadd_multi_core",
    "vecadd_sharding",
    "pad_multi_core",
    "matmul_multicore_reuse",
    "matmul_multicore_reuse_mcast",
]
OPT_INS = (
    "host_compute_as_error",
    "clean_reference_gap_as_error",
    "correct_on_sim_gap",
    "run_error_findings",
    "provided_kernel_jit_note",
    "missing_file_followup",
    "fatal_lines_first",
    "spread_correction",
)
PHRASES = ("2026-12-16 04:00 to 10:00 EST", "OQ-146", "ttsim, a simulator", "nothing runs on a card")


def without_project(data: dict[str, Any]) -> dict[str, Any]:
    """Return `data` less its project name, which follows the file's own name."""
    return {key: value for key, value in data.items() if key != "project"}


def with_sweep30_changes(data: dict[str, Any]) -> dict[str, Any]:
    """Return a deep copy of `data` less its project, with exactly sweep30's three changes applied."""
    want = copy.deepcopy(without_project(data))
    want.setdefault("loop", {})["coord_gap_as_error"] = True
    want.setdefault("bench", {})["items"] = list(DEV_ITEMS)
    want.setdefault("trials", {})["n"] = 2
    return want


def half_of(name: str) -> str:
    """Return the half ("host" or "kh") a recipe file name ends with."""
    return name.removesuffix(".yaml").rsplit("-", 1)[1]


def test_sweep30_holds_the_four_rungs_of_one_model() -> None:
    assert sorted(path.name for path in SWEEP.iterdir()) == [SLUG]
    assert NAMES == ["p2sk1all-host.yaml", "p2sk1all-kh.yaml", "p2sk1allex-host.yaml", "p2sk1allex-kh.yaml"]
    assert sorted(path.name for path in (SWEEP / SLUG).iterdir()) == NAMES


@pytest.mark.parametrize("name", NAMES)
def test_a_recipe_extends_sweep29s_rung_of_the_same_name(name: str) -> None:
    raw = yaml.safe_load((SWEEP / SLUG / name).read_text(encoding="ascii"))
    assert raw["extends"] == f"../../sweep29/{SLUG}/{name}"
    assert sorted(raw) == ["bench", "extends", "loop", "trials"]
    assert raw["loop"] == {"coord_gap_as_error": True}
    assert raw["bench"] == {"items": DEV_ITEMS}
    assert raw["trials"] == {"n": 2}


@pytest.mark.parametrize("name", NAMES)
def test_a_recipe_is_sweep29s_with_only_the_three_changes(name: str) -> None:
    theirs = load_recipe(SOURCE / name).data
    assert "coord_gap_as_error" not in theirs.get("loop", {}), name
    ours = load_recipe(SWEEP / SLUG / name).data
    assert without_project(ours) == with_sweep30_changes(theirs)


@pytest.mark.parametrize("name", NAMES)
def test_every_item_is_a_development_item_of_the_recipes_suite(name: str) -> None:
    data = load_recipe(SWEEP / SLUG / name).data
    assert data["bench"]["suite"] == SUITES[half_of(name)]
    assert data["bench"]["split"] == "dev"
    assert data["bench"]["items"] == DEV_ITEMS
    suite = load_suite(REPO / "assets" / "bench" / f"{data['bench']['suite']}.yaml")
    for item in data["bench"]["items"]:
        assert suite.items[item].split == "dev", (name, item)


@pytest.mark.parametrize("name", NAMES)
def test_the_loop_keeps_sweep29s_opt_ins_and_adds_coord_gap_as_error(name: str) -> None:
    data = load_recipe(SWEEP / SLUG / name).data
    for key in OPT_INS:
        assert data["loop"][key] is True, (name, key)
    assert data["loop"]["coord_gap_as_error"] is True
    assert data["faithful"] is False


@pytest.mark.parametrize("name", NAMES)
def test_no_final_executor_and_every_tt_language_runs_on_ttsim(name: str) -> None:
    recipe = load_recipe(SWEEP / SLUG / name)
    assert final_executor_binding(recipe.bindings) is None
    assert "final_executor" not in recipe.data
    tt_languages = [language for language in recipe.data["executor"] if language.startswith("tt")]
    assert tt_languages, name
    for language in tt_languages:
        assert recipe.data["executor"][language]["kind"] == "ttsim", (name, language)
    names = [binding.name for binding in run_executor_bindings(recipe.bindings)]
    assert "tt_silicon" not in names, name


def test_headers_name_the_window_oq146_and_ttsim_and_lines_fit() -> None:
    paths = sorted(SWEEP.rglob("*.yaml"))
    assert len(paths) == 4
    for path in paths:
        text = path.read_text(encoding="ascii")
        assert all(len(line) <= 120 for line in text.splitlines()), path
        prose = " ".join(line.removeprefix("#").strip() for line in text.splitlines() if line.startswith("#"))
        for phrase in PHRASES:
            assert phrase in prose, f"{path.name}: {phrase}"
