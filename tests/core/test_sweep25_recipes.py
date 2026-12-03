"""Tests for sweep25: sweep23's rungs with the declaration lookup on for compile corrections (task P17.74).

Bible: Project Recipes (the opt-in lookup section, task P17.26; the
final_executor section, task P17.55), Execution Backends (ttsim,
tt_silicon), Agent Rules 2, 4, 5, and 9. The owner's window of 2026-12-02
22:30 to 2026-12-03 04:30 EST (OQ-138): work on the low rate at which the
correction loops converge, with card runs on card 0 on the terms of
2026-11-30.

What they fix for projects/lassi-demo/sweep25/<slug>/, one directory per row
of plans/runs/suite/models-sweep23.tsv:

- Each directory holds sweep23's ten recipes, and each recipe is its
  sweep23 recipe plus two keys: context, naming the one context pack that
  serves the rung's target language (tt-metalium-5280a9cf-full for tt, the
  host half, every host header and none cut by its limit, where the default
  tt pack cuts 39; tt-metalium-5280a9cf-kh for ttkh, host and kernels), and lookup,
  on for compile corrections only, with nearest 3. Nothing else changes, so
  sweep23 is the control of the same models, rungs, items, sampling, cap,
  and final test.
- The lookup never lists generate, so no lookup.core block reaches a
  generation prompt, and the stages list neither summarize_context nor
  verbatim_context, so no pack text reaches a prompt but the declarations a
  compile error's identifiers name.
- Each pack's tracked manifest names only tt-metal headers, METALIUM_GUIDE.md,
  and this repository's own assets as sources, none a programming example
  (the tt-par references are tt-metal's programming examples).
- The headers name ttsim as a simulator, card 0, the window, and OQ-138, and
  every line fits 120 characters.

Nothing is built or run here, and no card is read. No value is a
measurement.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

from lassi.core import runner
from lassi.core.recipe import final_executor_binding, load_recipe
from lassi.core.registry import DEFAULT_REGISTRY

REPO = Path(__file__).resolve().parents[2]
DEMO = REPO / "projects" / "lassi-demo"
SWEEP = DEMO / "sweep25"
CONTROL = DEMO / "sweep23"
TABLE = REPO / "plans" / "runs" / "suite" / "models-sweep23.tsv"
CONTEXT = REPO / "assets" / "context"
PACKS = {"tt": "tt-metalium-5280a9cf-full", "ttkh": "tt-metalium-5280a9cf-kh"}
LOOKUP = {"max_chars": 16000, "prompts": ["correct"], "nearest": 3}
NAMES = sorted(path.name for path in (CONTROL / "gemma4-31b").glob("*.yaml"))


def slugs() -> list[str]:
    """Return the model slugs of the sweep's table, in its order."""
    lines = [line for line in TABLE.read_text(encoding="ascii").splitlines() if line and not line.startswith("#")]
    return [line.split("\t")[0] for line in lines]


def without(data: dict[str, Any], *keys: str) -> dict[str, Any]:
    """Return `data` less the named top-level keys."""
    return {key: value for key, value in data.items() if key not in keys}


def test_each_model_of_the_table_has_sweep23s_ten_recipes_and_nothing_else() -> None:
    assert len(NAMES) == 10
    assert sorted(path.name for path in SWEEP.iterdir()) == sorted(slugs())
    for slug in slugs():
        assert sorted(path.name for path in (SWEEP / slug).iterdir()) == NAMES, slug


@pytest.mark.parametrize("slug", slugs())
@pytest.mark.parametrize("name", NAMES)
def test_a_recipe_is_its_sweep23_recipe_plus_the_pack_and_the_lookup(slug: str, name: str) -> None:
    recipe = load_recipe(SWEEP / slug / name)
    control = load_recipe(CONTROL / slug / name)
    targets = [direction["target"] for direction in recipe.data["directions"]]
    assert len(targets) == 1, "one direction per rung, as sweep23"
    assert recipe.data["context"] == [PACKS[targets[0]]]
    assert recipe.data["lookup"] == LOOKUP
    assert "context" not in control.data and "lookup" not in control.data
    assert without(recipe.data, "context", "lookup", "project") == without(control.data, "project")


@pytest.mark.parametrize("slug", slugs())
def test_no_pack_text_but_looked_up_declarations_reaches_a_prompt(slug: str) -> None:
    for name in NAMES:
        recipe = load_recipe(SWEEP / slug / name)
        assert "generate" not in recipe.data["lookup"]["prompts"], name
        assert "core" not in recipe.data["lookup"], name
        assert not {"summarize_context", "verbatim_context"} & set(recipe.data["stages"]), name
        assert "retrieval" not in recipe.data and "examples" not in recipe.data, name


@pytest.mark.parametrize("slug", slugs())
def test_the_final_test_stays_sweep23s_card_0(slug: str) -> None:
    for name in NAMES:
        recipe = load_recipe(SWEEP / slug / name)
        runner._check_final_executor(recipe, DEFAULT_REGISTRY)
        binding = final_executor_binding(recipe.bindings)
        assert binding is not None and binding.name == "tt_silicon", name
        assert recipe.data["final_executor"]["visible_card"] == 0, name


@pytest.mark.parametrize("language", sorted(PACKS))
def test_each_pack_serves_its_language_and_no_source_is_a_programming_example(language: str) -> None:
    manifest = yaml.safe_load((CONTEXT / PACKS[language] / "MANIFEST.yaml").read_text(encoding="utf-8"))
    assert manifest["language"] == language
    assert manifest["cut_by_limit"] == [], "every header of the pack is in it, so a lookup misses none"
    paths = [source["path"] for entry in manifest["entries"] for source in entry["sources"]]
    assert paths
    for path in paths:
        assert "programming_examples" not in path, path
        assert path.startswith(("tt_metal/api/", "tt_metal/hw/inc/", "assets/")) or path == "METALIUM_GUIDE.md", path


def test_headers_name_ttsim_card_0_and_the_window_and_lines_fit() -> None:
    for path in sorted(SWEEP.rglob("*.yaml")):
        text = path.read_text(encoding="ascii")
        assert all(len(line) <= 120 for line in text.splitlines()), path
        assert "ttsim, a simulator" in text and "card 0" in text, path
        assert "2026-12-02 22:30 to 2026-12-03 04:30 EST (OQ-138)" in text, path
