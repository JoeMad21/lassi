"""Tests for sweep24: sweep23's p2sk1 rung with the three feedback opt-ins on, over every development item.

Bible: Project Recipes (the loop opt-ins; the opt-in final_executor
section, task P17.55), Execution Backends (ttsim, tt_silicon), Agent Rules
2, 4, 5, and 9. The opt-ins (lassi.core.recipe LOOP_OPT_INS) followed
sweep22's failures (results/sweep22-20261117-193743): loop.run_error_findings,
loop.provided_kernel_jit_note, and loop.clean_reference_gap_as_error.

What they fix for projects/lassi-demo/sweep24/<slug>/, one directory per
model of sweep23:

- Each directory holds sweep23's two recipes of the rung that carries the v1
  skeleton with the core-grid template set, p2sk1-host and p2sk1-kh, and
  nothing else.
- Each recipe is its sweep23 recipe with the three opt-ins true and
  bench.items the suite's five development items; nothing else changes, so
  the final test on the cards (tt_silicon, card 0) and every other setting
  stay sweep23's, and every attempt still builds and runs on ttsim first.
- No held-out item is named in any file, and every item listed is in the
  suite's development split (Agent Rule 5).
- Each recipe's template set (tt-host-v2 or tt-kh-v1) holds each template
  the three opt-ins' words come from (lassi.core.stages FEEDBACK_TEMPLATES),
  rendering with its fields, so the runner does not refuse the recipe.

Nothing is built or run here, and no card is read. No value is a
measurement.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from lassi.bench import load_suite
from lassi.core import runner
from lassi.core.recipe import final_executor_binding, load_recipe, run_executor_bindings
from lassi.core.registry import DEFAULT_REGISTRY
from lassi.core.stages import FEEDBACK_TEMPLATES
from lassi.prompts import render

REPO = Path(__file__).resolve().parents[2]
DEMO = REPO / "projects" / "lassi-demo"
SWEEP = DEMO / "sweep24"
SLUGS = sorted(path.name for path in (DEMO / "sweep23").iterdir() if path.is_dir())
NAMES = ["p2sk1-host.yaml", "p2sk1-kh.yaml"]
DEV_ITEMS = ["vecadd_multi_core", "vecadd_sharding", "pad_multi_core", "matmul_multicore_reuse",
             "matmul_multicore_reuse_mcast"]
HELD_OUT = ("row_sum", "col_max", "transpose_2d", "row_softmax", "col_scale")
KEYS = {"run_error_findings": True, "provided_kernel_jit_note": True, "clean_reference_gap_as_error": True}


def without(data: dict[str, Any], *keys: str) -> dict[str, Any]:
    """Return `data` less the named top-level keys."""
    return {key: value for key, value in data.items() if key not in keys}


def test_each_sweep23_model_has_the_p2sk1_pair_and_nothing_else() -> None:
    assert SLUGS == ["exaone4-32b", "exaone45-33b", "gemma4-31b", "llama33-70b"]
    assert sorted(path.name for path in SWEEP.iterdir()) == SLUGS
    for slug in SLUGS:
        assert sorted(path.name for path in (SWEEP / slug).iterdir()) == NAMES, slug


@pytest.mark.parametrize("slug", SLUGS)
@pytest.mark.parametrize("name", NAMES)
def test_a_recipe_is_its_sweep23_recipe_with_the_opt_ins_and_every_development_item(slug: str, name: str) -> None:
    recipe = load_recipe(SWEEP / slug / name)
    base = load_recipe(DEMO / "sweep23" / slug / name)
    assert recipe.data["loop"] == {**base.data["loop"], **KEYS}
    assert recipe.data["bench"] == {**base.data["bench"], "items": DEV_ITEMS}
    assert without(recipe.data, "loop", "bench", "project") == without(base.data, "loop", "bench", "project")
    assert recipe.data["final_executor"] == base.data["final_executor"], "the cards stay the final test"
    ours = [(binding.where, binding.name) for binding in run_executor_bindings(recipe.bindings)]
    theirs = [(binding.where, binding.name) for binding in run_executor_bindings(base.bindings)]
    assert ours == theirs, "the trial's own executors stay sweep23's (ttsim for every TT program)"


@pytest.mark.parametrize("name", NAMES)
def test_every_item_is_a_development_item_of_the_recipes_suite(name: str) -> None:
    for slug in SLUGS:
        data = load_recipe(SWEEP / slug / name).data
        suite = load_suite(REPO / "assets" / "bench" / f"{data['bench']['suite']}.yaml")
        assert data["bench"]["split"] == "dev"
        for item in data["bench"]["items"]:
            assert suite.items[item].split == "dev", (slug, name, item)


@pytest.mark.parametrize("slug", SLUGS)
def test_every_recipe_passes_the_runners_final_executor_check_and_names_silicon(slug: str) -> None:
    for name in NAMES:
        recipe = load_recipe(SWEEP / slug / name)
        runner._check_final_executor(recipe, DEFAULT_REGISTRY)
        binding = final_executor_binding(recipe.bindings)
        assert binding is not None and binding.name == "tt_silicon", name


@pytest.mark.parametrize("name", NAMES)
def test_each_recipes_template_set_holds_the_opt_ins_templates(name: str) -> None:
    for slug in SLUGS:
        data = load_recipe(SWEEP / slug / name).data
        for key in KEYS:
            for template, fields in FEEDBACK_TEMPLATES[key].items():
                text = render(data["prompts"], template, {field: f"<{field}>" for field in fields})
                assert all(f"<{field}>" in text for field in fields), (slug, name, template)


def test_no_file_names_a_held_out_item_and_headers_name_ttsim_and_card_0() -> None:
    for path in sorted(SWEEP.rglob("*.yaml")):
        text = path.read_text(encoding="ascii")
        assert all(len(line) <= 120 for line in text.splitlines()), path
        assert "ttsim, a simulator" in text and "card 0" in text, path
        assert not [item for item in HELD_OUT if item in text], path
