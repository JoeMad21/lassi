"""Tests for sweep23: sweep22's rungs with the Wormhole cards as the correction loop's final test (task P17.74).

Bible: Project Recipes (the opt-in final_executor section, task P17.55),
Execution Backends (ttsim, tt_silicon), Result Record (DeviceTiming),
Agent Rules 2, 5, and 9. The owner's window of 2026-11-30 (OQ-132, OQ-133):
the correction loops run with the compiler, the simulator, and the cards.

What they fix for projects/lassi-demo/sweep23/<slug>/, one directory per row
of plans/runs/suite/models-sweep23.tsv:

- Each directory holds sweep22's ten recipes (five rungs in two variants).
- A 30B model's recipe is its sweep22 recipe plus the final_executor section
  (tt_silicon on card 0 with tt-metal's device profiler, as sweep10-si's
  with visible_card 0) and sandbox.mem_gb 32; nothing else changes, so every
  attempt still builds and runs on ttsim first.
- Llama-3.3-70B's recipe is sweep22's gemma4-31b recipe of the same rung
  with Llama's model id and sweep18's sampling for it, plus the same two
  changes.
- The table's rows are the rows of models-30b.tsv and models.tsv.

Nothing is built or run here, and no card is read. No value is a
measurement.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from lassi.core import runner
from lassi.core.recipe import final_executor_binding, load_recipe, run_executor_bindings
from lassi.core.registry import DEFAULT_REGISTRY

REPO = Path(__file__).resolve().parents[2]
DEMO = REPO / "projects" / "lassi-demo"
SWEEP = DEMO / "sweep23"
SUITE = REPO / "plans" / "runs" / "suite"
TABLE = SUITE / "models-sweep23.tsv"
SMALL = ("gemma4-31b", "exaone4-32b", "exaone45-33b")
LLAMA = "llama33-70b"
LLAMA_ID = "furiosa-ai/Llama-3.3-70B-Instruct-FP8-dynamic"
FINAL = {"kind": "tt_silicon", "hugepages": "private-per-run", "reset_filter": True, "device_profiler": "kernel",
         "visible_card": 0}
NAMES = sorted(path.name for path in (DEMO / "sweep22" / "gemma4-31b").glob("*.yaml"))


def rows(path: Path) -> dict[str, str]:
    """Return a model table's rows by slug, each the whole tab-separated line."""
    lines = [line for line in path.read_text(encoding="ascii").splitlines() if line and not line.startswith("#")]
    return {line.split("\t")[0]: line for line in lines}


def without(data: dict[str, Any], *keys: str) -> dict[str, Any]:
    """Return `data` less the named top-level keys."""
    return {key: value for key, value in data.items() if key not in keys}


def test_the_table_is_the_three_30b_rows_then_llama() -> None:
    table = rows(TABLE)
    assert list(table) == [*SMALL, LLAMA], "Llama last: its download runs while the earlier models are served"
    small, large = rows(SUITE / "models-30b.tsv"), rows(SUITE / "models.tsv")
    for slug in SMALL:
        assert table[slug] == small[slug], slug
    assert table[LLAMA] == large[LLAMA]
    assert table[LLAMA].split("\t")[1] == LLAMA_ID


def test_each_model_has_sweep22s_ten_recipes_and_nothing_else() -> None:
    assert len(NAMES) == 10
    assert sorted(path.name for path in SWEEP.iterdir()) == sorted([*SMALL, LLAMA])
    for slug in [*SMALL, LLAMA]:
        assert sorted(path.name for path in (SWEEP / slug).iterdir()) == NAMES, slug


@pytest.mark.parametrize("slug", SMALL)
@pytest.mark.parametrize("name", NAMES)
def test_a_30b_recipe_is_its_sweep22_recipe_with_silicon_as_the_final_test(slug: str, name: str) -> None:
    recipe = load_recipe(SWEEP / slug / name)
    base = load_recipe(DEMO / "sweep22" / slug / name)
    assert recipe.data["final_executor"] == FINAL
    assert recipe.data["sandbox"] == {**base.data["sandbox"], "mem_gb": 32}
    assert without(recipe.data, "final_executor", "sandbox", "project") == without(base.data, "sandbox", "project")
    ours = [(binding.where, binding.name) for binding in run_executor_bindings(recipe.bindings)]
    theirs = [(binding.where, binding.name) for binding in run_executor_bindings(base.bindings)]
    assert ours == theirs, "the trial's own executors stay sweep22's (ttsim for every TT program)"


@pytest.mark.parametrize("name", NAMES)
def test_a_llama_recipe_is_the_rung_with_llamas_model_and_sweep18s_sampling(name: str) -> None:
    recipe = load_recipe(SWEEP / LLAMA / name)
    rung = load_recipe(DEMO / "sweep22" / "gemma4-31b" / name)
    sweep18 = load_recipe(DEMO / "sweep18" / LLAMA / "ttir-l0.yaml")
    assert recipe.data["model"]["id"] == LLAMA_ID
    assert recipe.data["llm"]["sampling"] == sweep18.data["llm"]["sampling"]
    assert recipe.data["final_executor"] == FINAL
    assert recipe.data["sandbox"] == {**rung.data["sandbox"], "mem_gb": 32}
    assert {**recipe.data["model"], "id": rung.data["model"]["id"]} == rung.data["model"]
    assert {**recipe.data["llm"], "sampling": rung.data["llm"]["sampling"]} == rung.data["llm"]
    assert without(recipe.data, "final_executor", "sandbox", "project", "model", "llm") == without(
        rung.data, "sandbox", "project", "model", "llm")


@pytest.mark.parametrize("slug", [*SMALL, LLAMA])
def test_every_recipe_passes_the_runners_final_executor_check_and_names_silicon(slug: str) -> None:
    for name in NAMES:
        recipe = load_recipe(SWEEP / slug / name)
        runner._check_final_executor(recipe, DEFAULT_REGISTRY)
        binding = final_executor_binding(recipe.bindings)
        assert binding is not None and binding.name == "tt_silicon", name
        capabilities = DEFAULT_REGISTRY.get("Executor", binding.name).capabilities
        assert {"runs_code", "sandboxed", "silicon"} <= capabilities
        assert "simulator" not in capabilities, "a silicon run never names a simulator (Agent Rule 2)"


def test_headers_name_ttsim_and_card_0_and_lines_fit() -> None:
    for path in sorted(SWEEP.rglob("*.yaml")) + [TABLE]:
        text = path.read_text(encoding="ascii")
        assert all(len(line) <= 120 for line in text.splitlines()), path
        if path.suffix == ".yaml":
            assert "ttsim, a simulator" in text and "card 0" in text, path
