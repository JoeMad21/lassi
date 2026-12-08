"""Tests for sweep26: sweep25's and sweep24's rungs on ttsim alone, with no final test (task P17.74; OQ-142).

The Wormhole cards are no longer in alpha01 (lspci lists no Tenstorrent
device on 2026-12-07; host up since 2026-12-03), so the card test that sweep25 and sweep24
inherit from sweep23 cannot run, and a recipe cannot unset an inherited key.
What they fix for projects/lassi-demo/sweep26/<slug>/, gemma4-31b and
llama33-70b, one directory per model so each model is one run.sh call:

- It holds sweep25's ten rungs under their names and sweep24's two under
  p2sk1fb-host and p2sk1fb-kh, each extending sweep22's recipe of the same
  rung (gemma4-31b's for Llama, as sweep23 does).
- Each resolves to its sweep25 or sweep24 recipe without final_executor,
  key for key, so the model, sampling, lookup, feedback keys, items, and
  sandbox are the originals'; no recipe binds a final executor.
- The headers name ttsim as a simulator, the window, and OQ-142, and every
  line fits 120 characters.

Nothing is built or run here. No value is a measurement.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from lassi.core import runner  # noqa: F401  (registers the components the loader checks)
from lassi.core.recipe import final_executor_binding, load_recipe

REPO = Path(__file__).resolve().parents[2]
DEMO = REPO / "projects" / "lassi-demo"
SWEEP = DEMO / "sweep26"
SLUGS = ("gemma4-31b", "llama33-70b")
DROP = ("final_executor", "project")


def sources() -> dict[str, Path]:
    """Return each sweep26 file name with the sweep25 or sweep24 recipe (gemma4-31b's) it copies."""
    names = {path.name: path for path in sorted((DEMO / "sweep25" / "gemma4-31b").glob("*.yaml"))}
    for half in ("host", "kh"):
        names[f"p2sk1fb-{half}.yaml"] = DEMO / "sweep24" / "gemma4-31b" / f"p2sk1-{half}.yaml"
    return names


def without(data: dict[str, Any]) -> dict[str, Any]:
    """Return `data` less DROP."""
    return {key: value for key, value in data.items() if key not in DROP}


def test_each_model_has_sweep25s_ten_rungs_and_sweep24s_two() -> None:
    assert len(sources()) == 12
    assert sorted(path.name for path in SWEEP.iterdir()) == sorted(SLUGS)
    for slug in SLUGS:
        assert sorted(path.name for path in (SWEEP / slug).iterdir()) == sorted(sources()), slug


@pytest.mark.parametrize("slug", SLUGS)
def test_a_recipe_is_its_source_without_the_final_test(slug: str) -> None:
    for name, gemma in sources().items():
        source = load_recipe(gemma.parent.parent / slug / gemma.name)
        recipe = load_recipe(SWEEP / slug / name)
        assert "final_executor" in source.data, "the source binds the card test this sweep leaves out"
        assert "final_executor" not in recipe.data
        assert final_executor_binding(recipe.bindings) is None
        assert without(recipe.data) == without(source.data), name


def test_each_recipe_extends_sweep22() -> None:
    for path in sorted(SWEEP.rglob("*.yaml")):
        lines = [line for line in path.read_text(encoding="ascii").splitlines() if line.startswith("extends:")]
        assert lines and lines[0].startswith("extends: ../../sweep22/"), path


def test_headers_name_ttsim_the_window_and_oq_142_and_lines_fit() -> None:
    for path in sorted(SWEEP.rglob("*.yaml")):
        text = path.read_text(encoding="ascii")
        assert all(len(line) <= 120 for line in text.splitlines()), path
        assert "ttsim, a simulator" in text and "nothing runs on a card" in text, path
        assert "2026-12-07 21:00 to 2026-12-08 00:00 EST (OQ-142)" in " ".join(text.split()), path
