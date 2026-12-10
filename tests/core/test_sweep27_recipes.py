"""Tests for sweep27: sweep26's rungs and two rungs with every convergence opt-in on (task P17.74).

What they fix for projects/lassi-demo/sweep27/<slug>/, gemma4-31b and
llama33-70b, one directory per model so a model is one run.sh call:

- It holds sweep26's twelve rungs under their names, each resolving to
  sweep26's recipe of the same rung, and p2sk1all-host and p2sk1all-kh.
- Each p2sk1all rung is sweep26's p2sk1fb rung of its half with exactly
  these changes: the context pack for its target language and the
  declaration lookup for compile corrections (as sweep25), the loop keys
  missing_file_followup, fatal_lines_first, and spread_correction true,
  and count_cores true on the target language's ttsim executor, the core
  count the spread correction reads. host_compute_as_error stays unset
  until the owner answers OQ-140, and no recipe binds a final executor.
- The headers name ttsim as a simulator, set no window, and every line
  fits 120 characters.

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
SWEEP = DEMO / "sweep27"
SLUGS = ("gemma4-31b", "llama33-70b")
HALVES = {"host": ("tt", "tt-metalium-5280a9cf-full"), "kh": ("ttkh", "tt-metalium-5280a9cf-kh")}
LOOKUP = {"max_chars": 16000, "prompts": ["correct"], "nearest": 3}
KEYS = ("missing_file_followup", "fatal_lines_first", "spread_correction")


def copied() -> list[str]:
    """Return sweep26's recipe file names (gemma4-31b's directory)."""
    return sorted(path.name for path in (DEMO / "sweep26" / "gemma4-31b").glob("*.yaml"))


def without_project(data: dict[str, Any]) -> dict[str, Any]:
    """Return `data` less its project name, which follows the file's own name."""
    return {key: value for key, value in data.items() if key != "project"}


def test_each_model_has_sweep26s_rungs_and_the_two_all_rungs() -> None:
    assert len(copied()) == 12
    assert sorted(path.name for path in SWEEP.iterdir()) == sorted(SLUGS)
    want = sorted([*copied(), "p2sk1all-host.yaml", "p2sk1all-kh.yaml"])
    for slug in SLUGS:
        assert sorted(path.name for path in (SWEEP / slug).iterdir()) == want, slug


@pytest.mark.parametrize("slug", SLUGS)
def test_a_copied_rung_resolves_to_sweep26s(slug: str) -> None:
    for name in copied():
        ours = load_recipe(SWEEP / slug / name)
        theirs = load_recipe(DEMO / "sweep26" / slug / name)
        assert without_project(ours.data) == without_project(theirs.data), name


@pytest.mark.parametrize("slug", SLUGS)
@pytest.mark.parametrize("half", sorted(HALVES))
def test_an_all_rung_is_the_feedback_rung_with_every_other_opt_in(slug: str, half: str) -> None:
    language, pack = HALVES[half]
    ours = load_recipe(SWEEP / slug / f"p2sk1all-{half}.yaml").data
    base = copy.deepcopy(load_recipe(DEMO / "sweep26" / slug / f"p2sk1fb-{half}.yaml").data)
    assert "context" not in base and "lookup" not in base
    base["context"] = [pack]
    base["lookup"] = LOOKUP
    base["loop"].update(dict.fromkeys(KEYS, True))
    base["executor"][language]["count_cores"] = True
    assert without_project(ours) == without_project(base)
    assert ours["executor"][language]["kind"] == "ttsim"
    assert "host_compute_as_error" not in ours["loop"], "it waits on the owner's answer to OQ-140"


@pytest.mark.parametrize("slug", SLUGS)
def test_no_recipe_binds_a_final_executor(slug: str) -> None:
    for path in sorted((SWEEP / slug).glob("*.yaml")):
        assert final_executor_binding(load_recipe(path).bindings) is None, path.name


def test_headers_name_ttsim_set_no_window_and_lines_fit() -> None:
    for path in sorted(SWEEP.rglob("*.yaml")):
        text = path.read_text(encoding="ascii")
        assert all(len(line) <= 120 for line in text.splitlines()), path
        prose = " ".join(line.removeprefix("#").strip() for line in text.splitlines() if line.startswith("#"))
        assert "ttsim, a simulator" in prose and "nothing runs on a card" in prose, path
        assert "no window is set for sweep27" in prose.lower(), path
