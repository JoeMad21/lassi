"""Tests for sweep28: sweep27's p2sk1 rungs on gpt-oss-120b, with and without worked examples (task P17.74).

What they fix for projects/lassi-demo/sweep28/gpt-oss-120b/, one directory so the model is one run.sh call:

- It holds six rungs: p2sk1, p2sk1all, and p2sk1allex, each for the host and kh halves.
- Each p2sk1 and p2sk1all rung is sweep27's gemma4-31b rung of the same name with exactly the model change:
  the model id, the whole sampling block (reasoning effort medium), the three tt-par development items
  vecadd_multi_core, matmul_multicore_reuse, and pad_multi_core (suite and split unchanged), and count_cores
  true on the target language's ttsim executor.
- Each p2sk1allex rung is sweep28's p2sk1all rung of its half plus one examples section: the worked-example
  pack for its half, carried by the generate and correct prompts.
- host_compute_as_error stays unset in sweep28 (sweep29 sets it, OQ-140 (a)), and no recipe binds a final executor.
- The worked-example packs carry no tt-par item, development or held-out (Agent Rule 5).
- The headers name ttsim as a simulator, name the owner's window of 2026-12-15, and every line fits 120
  characters.

Nothing is built or run here. No value is a measurement.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import pytest
import yaml

from lassi.core import runner  # noqa: F401  (registers the components the loader checks)
from lassi.core.recipe import final_executor_binding, load_recipe

REPO = Path(__file__).resolve().parents[2]
DEMO = REPO / "projects" / "lassi-demo"
SWEEP = DEMO / "sweep28"
SLUG = "gpt-oss-120b"
SOURCE = DEMO / "sweep27" / "gemma4-31b"
HALVES = {"host": ("tt", "tt-examples-v0"), "kh": ("ttkh", "tt-kh-examples-v0")}
RUNGS = ("p2sk1", "p2sk1all", "p2sk1allex")
MODEL_ID = "furiosa-ai/gpt-oss-120b"
SAMPLING = {"temperature": 0.2, "top_p": 0.9, "max_tokens": 32768, "reasoning_effort": "medium"}
ITEMS = ["vecadd_multi_core", "matmul_multicore_reuse", "pad_multi_core"]
PROMPTS = ["generate", "correct"]
DEV_NAMES = (
    "vecadd_multi_core",
    "vecadd_sharding",
    "pad_multi_core",
    "matmul_multicore_reuse",
    "matmul_multicore_reuse_mcast",
)


def without_project(data: dict[str, Any]) -> dict[str, Any]:
    """Return `data` less its project name, which follows the file's own name."""
    return {key: value for key, value in data.items() if key != "project"}


def with_model_change(data: dict[str, Any], language: str) -> dict[str, Any]:
    """Return a deep copy of `data` less its project, with exactly sweep28's model change applied."""
    want = copy.deepcopy(without_project(data))
    want["model"]["id"] = MODEL_ID
    want["llm"]["sampling"] = dict(SAMPLING)
    want["bench"]["items"] = list(ITEMS)
    want["executor"][language]["count_cores"] = True
    return want


def par_item_names() -> list[str]:
    """Return every tt-par-v0 item name, development and held-out."""
    suite = yaml.safe_load((REPO / "assets" / "bench" / "tt-par-v0.yaml").read_text(encoding="utf-8"))
    return sorted(suite["items"])


def test_the_model_has_the_six_rungs() -> None:
    assert sorted(path.name for path in SWEEP.iterdir()) == [SLUG]
    want = sorted(f"{rung}-{half}.yaml" for rung in RUNGS for half in HALVES)
    assert sorted(path.name for path in (SWEEP / SLUG).iterdir()) == want


@pytest.mark.parametrize("rung", ("p2sk1", "p2sk1all"))
@pytest.mark.parametrize("half", sorted(HALVES))
def test_a_rung_is_sweep27s_with_only_the_model_change(rung: str, half: str) -> None:
    language = HALVES[half][0]
    ours = load_recipe(SWEEP / SLUG / f"{rung}-{half}.yaml").data
    theirs = load_recipe(SOURCE / f"{rung}-{half}.yaml").data
    assert without_project(ours) == with_model_change(theirs, language)
    assert ours["model"]["id"] == MODEL_ID and ours["llm"]["sampling"] == SAMPLING
    assert ours["bench"]["items"] == ITEMS
    assert ours["bench"]["suite"] == theirs["bench"]["suite"] and ours["bench"]["split"] == theirs["bench"]["split"]
    assert ours["executor"][language]["kind"] == "ttsim" and ours["executor"][language]["count_cores"] is True


@pytest.mark.parametrize("half", sorted(HALVES))
def test_an_examples_rung_is_the_all_rung_plus_its_pack(half: str) -> None:
    pack = HALVES[half][1]
    ours = load_recipe(SWEEP / SLUG / f"p2sk1allex-{half}.yaml").data
    base = copy.deepcopy(load_recipe(SWEEP / SLUG / f"p2sk1all-{half}.yaml").data)
    assert "examples" not in base
    assert "examples" not in load_recipe(SOURCE / f"p2sk1all-{half}.yaml").data
    base["examples"] = {"pack": pack, "max_chars": 32000, "prompts": PROMPTS}
    assert without_project(ours) == without_project(base)


def test_no_recipe_sets_host_compute_as_error_or_binds_a_final_executor() -> None:
    paths = sorted((SWEEP / SLUG).glob("*.yaml"))
    assert len(paths) == 6
    for path in paths:
        recipe = load_recipe(path)
        assert "host_compute_as_error" not in recipe.data.get("loop", {}), f"{path.name}: sweep29 sets it"
        assert final_executor_binding(recipe.bindings) is None, path.name


@pytest.mark.parametrize("pack", sorted(pack for _, pack in HALVES.values()))
def test_a_worked_example_pack_carries_no_tt_par_item(pack: str) -> None:
    spec = yaml.safe_load((REPO / "assets" / "examples" / pack / "spec.yaml").read_text(encoding="utf-8"))
    directories = [example["directory"] for example in spec["examples"]]
    names = par_item_names()
    assert len(names) == 10 and set(DEV_NAMES) <= set(names)
    for directory in directories:
        assert directory not in DEV_NAMES, directory
        assert not any(name in directory for name in names), directory


def test_headers_name_ttsim_and_the_window_and_lines_fit() -> None:
    paths = sorted(SWEEP.rglob("*.yaml"))
    assert len(paths) == 6
    for path in paths:
        text = path.read_text(encoding="ascii")
        assert all(len(line) <= 120 for line in text.splitlines()), path
        prose = " ".join(line.removeprefix("#").strip() for line in text.splitlines() if line.startswith("#"))
        assert "ttsim, a simulator" in prose and "nothing runs on a card" in prose, path
        assert "the owner's window of 2026-12-15" in prose.lower(), path
