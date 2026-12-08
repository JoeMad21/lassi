"""Tests for task P17.73's loop.spread_correction: one correction for a pass on one core of many.

Bible: Project Recipes, Result Record (Trial.requests), Agent Rules 2, 4, and 9.
plans/p17-portable.md, task P17.73, "Accept, as built" (refined 2026-12-07):
a pass on one core of the grid, while the outputs span more tiles than the
grid has cores, leaves the device's parallelism unused, so it gets one
correction asking for the work split over the grid.

The contract these tests fix:

1. lassi.core.recipe LOOP_OPT_INS gains the bool spread_correction. Absent it
   adds nothing to the resolved recipe, so committed recipes keep their recipe
   hashes; set, true or false, it enters the hash; a null, an int, or a string
   is refused at load naming loop.spread_correction; set true it is refused at
   load under faithful: true.
2. The runner refuses it set true, before any directory exists, with a
   fragment prompt set, with a template set whose spread.txt is missing or does
   not render with its fields cores and tiles, and when the target language's
   executor section does not set count_cores true, each naming the key.
   lassi.core.stages names the key SPREAD_CORRECTION, the template
   SPREAD_PROMPT ("spread", fields SPREAD_FIELDS, ("cores", "tiles"), an entry
   of FEEDBACK_TEMPLATES), the request stage SPREAD ("spread"), and the note
   and end reason code SPREAD_KEPT ("spread-kept"), one of lassi.core.record
   END_REASONS.
3. Under the key, an attempt that passed (its clean run's outputs all passed
   the oracle under loop.correct_on_mismatch, and its final test passed when
   the recipe has one) is checked once before the loop ends: when its run
   carries a core-count note (CORES_CODE) reading one of M worker cores, M at
   least 2, its outputs span more than M tiles (each output's elements over
   1024, rounded up, summed), no earlier request of the trial was a spread
   request, and the correction count is below the cap, the loop sends one
   correction recorded under stage spread: correct.txt with the attempt's
   files and, as its error text, spread.txt with cores M and tiles T. The new
   attempt is built, run, and corrected as any other, under the one count and
   cap. A later pass ends the loop as any pass does.
4. When the trial then ends without a pass after a spread request, the
   attempt that passed before it stands: it gains a run-stage note coded
   spread-kept, standing_attempt returns it, the trial's Final takes its stage
   and alignment, and the end reason becomes spread-kept, naming that attempt
   and the end the later chain met; every later attempt and request stays.
5. spread.txt lies in tt-host-v2 and tt-kh-v1 with the fields cores and tiles,
   in words that name no item or kernel.

Readings the tests make:

- "Naming that attempt and the end the later chain met": the spread-kept
  message holds "attempt <index>" and the code of the end the later chain
  met (correction-cap, context-exceeded), the form other end messages use.
- A spread request that the backend refuses as past its context is a spread
  request after which the trial ended without a pass, so the trial ends at
  spread-kept with the earlier pass standing.
- The spread text is checked as held in the correction prompt, without its
  trailing line feeds, beside correct.txt's own words and not the mismatch
  template's, as tests/core/test_host_compute_error.py checks its template.

The suite, replies, arrays, core counts, and the 4-core grid are SYNTHETIC:
the fake toolchain compiles nothing, and the fake executors start no process
and open no device; the core-count note only copies the form of the ttsim
executor's note (lassi.executors.ttsim cores_note). No value here is a
measurement, and the grid is not ttsim's (P17.70 counts that one).
"""

from __future__ import annotations

import re
import struct
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest
from test_correct_on_mismatch import (
    BROKEN,
    CPP,
    INPUTS,
    ITEM,
    MODEL_ID,
    PROMPTS,
    STAGES,
    SUITE,
    TOOLCHAINS,
    TT,
    Behavior,
    FakeToolchain,
    agreeing,
    candidate,
    doubled,
    f32_values,
    recipe_data,
    write_recipe,
    write_suite,
    wrong,
)
from test_correct_on_sim_gap import FRAGMENT_SET, FRAGMENTS
from test_final_test import FINAL_KIND, FINAL_SECTION, FinalScript, final_executor
from test_host_compute_error import opening, suite_names
from test_template_context import RECIPE_HASHES, REPO, make_assets, template_set, write_tree

from lassi.core import stages as stages_module
from lassi.core.capabilities import CORES_CODE
from lassi.core.files import render_file_blocks
from lassi.core.interfaces import Completion, ContextExceeded, Limits, Message, RunResult, Sampling
from lassi.core.recipe import LOOP_OPT_INS, Recipe, RecipeError, load_recipe
from lassi.core.record import (
    END_REASONS,
    Attempt,
    Diagnostic,
    Trial,
    gap_noted,
    make_trial_id,
    result_attempt,
    standing_attempt,
)
from lassi.core.registry import DEFAULT_REGISTRY, Registry
from lassi.core.runner import RunError, RunOptions, run_recipe
from lassi.core.store import TextStore, read_trial, trial_dir
from lassi.harness.lassi_io import write_array
from lassi.prompts import render
from lassi.scoring.df_v0 import DfV0Profile

NAME = "spread_correction"
KEY = f"loop.{NAME}"
TEMPLATE = "spread"
FIELDS = ("cores", "tiles")
SPREAD = "spread"
KEPT = "spread-kept"
GENERATE, COMPILE_LOOP, RUN_LOOP = "generate", "compile_loop", "run_loop"
TEMPLATE_SETS = ("tt-host-v2", "tt-kh-v1")
PROMPTS_ROOT = REPO / "assets" / "prompts"
RECIPE_NAME = "spread"

# The SYNTHETIC executor that stands in for ttsim under count_cores, and its section with the count on.
CORES_KIND = "cores-fake"
COUNTING = {"kind": CORES_KIND, "count_cores": True}
# The elements of one tile (lassi.harness.lassi_io), and the SYNTHETIC grid's worker cores, M.
TILE = 1024
WORKERS = 4
GAP = "UnimplementedFunctionality"  # a SYNTHETIC gap class, in ttsim's naming
# The item's output elements: OVER spans WORKERS + 1 tiles, one more than the grid's cores only when rounded up;
# AT spans exactly WORKERS tiles, no more than the grid has cores.
OVER = WORKERS * TILE + 1
OVER_TILES = WORKERS + 1
AT = WORKERS * TILE
# The Watcher dump number the SYNTHETIC core-count notes name.
DUMP = 3

# The template set the loop runs use: tt-host-v0's templates plus a SYNTHETIC spread.txt, whose words are not the
# repository's template.
SPREAD_SET = "tt-host-v0-spread"
SYNTHETIC_TEMPLATE = (
    "SYNTHETIC spread note: one of $cores worker cores ran the program while its outputs span $tiles tiles.\n"
)
# The loop sections of the runs: the key alone (a clean run is not judged), and with the oracle's judgment.
ON = {NAME: True}
ON_JUDGED = {NAME: True, "correct_on_mismatch": True}


@pytest.fixture(autouse=True)
def clean_environment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Unset the gate variables a test could inherit, and point TMPDIR at a test directory."""
    for name in ("LASSI_RUNS_ROOT", "LASSI_SCRATCH", "LASSI_TOOLCHAINS"):
        monkeypatch.delenv(name, raising=False)
    (tmp_path / "compile-tmp").mkdir()
    monkeypatch.setenv("TMPDIR", str(tmp_path / "compile-tmp"))


@pytest.fixture
def assets(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Return a temporary assets root first on the prompt roots, with a copy of tt-host-v0 (make_assets)."""
    return make_assets(tmp_path / "prompt-roots", monkeypatch)


@pytest.fixture
def spread_set(assets: Path) -> str:
    """Return SPREAD_SET, written under the assets root with the SYNTHETIC spread.txt."""
    return template_set(assets, SPREAD_SET, texts={TEMPLATE: SYNTHETIC_TEMPLATE})


# ---------------------------------------------------------------------------
# The SYNTHETIC core counts, executor, backend, recipes, and runs


@dataclass(frozen=True)
class Step:
    """One attempt run on the trial's executor: its outputs, and the (busy, workers) its core note reads, or None."""

    behavior: Behavior
    cores: tuple[int, int] | None
    gap: str | None = None


def gap_step() -> Step:
    """Return a run that stops at a SYNTHETIC simulator gap, with no core note."""
    return Step(doubled, None, GAP)


def one_core(behavior: Behavior = doubled) -> Step:
    """Return a run on one of the grid's WORKERS cores."""
    return Step(behavior, (1, WORKERS))


def all_cores(behavior: Behavior = doubled) -> Step:
    """Return a run on every one of the grid's WORKERS cores."""
    return Step(behavior, (WORKERS, WORKERS))


@dataclass
class SpreadScript:
    """What the fakes answer and run: the replies in order (an exception is raised), each attempt run, the requests."""

    replies: list[str | BaseException]
    steps: list[Step]
    references: dict[str, Behavior] = field(default_factory=lambda: {TT: doubled, CPP: agreeing})
    requests: list[list[Message]] = field(default_factory=list)


def core_note(busy: int, workers: int) -> Diagnostic:
    """Return a SYNTHETIC core count in the ttsim executor's form: a run-stage note coded CORES_CODE."""
    message = f"cores used: {busy} of {workers} worker cores ran a kernel (Watcher dump #{DUMP}); a count, not a time"
    return Diagnostic(stage="run", severity="note", code=CORES_CODE, message=message)


def cores_executor(script: SpreadScript) -> type:
    """Return an Executor class that writes the scripted outputs and, under count_cores, the scripted core count."""

    class CoresExecutor:
        """A SYNTHETIC stand-in for ttsim under count_cores: a clean run gets the step's core note; it runs nothing."""

        name = CORES_KIND
        capabilities = frozenset({"runs_code", "sandboxed"})
        config_keys = frozenset({"count_cores"})

        def __init__(self, count_cores: bool = False) -> None:
            """Keep the count_cores setting, which the recipe's executor section gives."""
            self.count_cores = count_cores

        def run(self, artifact: Path, inputs: Sequence[str], limits: Limits) -> RunResult:
            """Read @inputs/src0.lassiio, write the outputs of the reference or the next step, and report exit 0."""
            workdir = Path(artifact).parent
            kind = workdir.parent.name
            values = f32_values(workdir / inputs[0])
            gap = None
            if kind.startswith("baseline-"):
                behavior, cores = script.references[kind.removeprefix("baseline-")], None
            else:
                assert script.steps, "the executor was asked for more attempt runs than the script holds"
                step = script.steps.pop(0)
                behavior, cores, gap = step.behavior, step.cores, step.gap
            if gap is not None:
                finding = Diagnostic(stage="run", severity="error", code=gap, message=f"{gap}: fake: SYNTHETIC")
                return RunResult(exit_code=1, hang=False, stdout="", stderr="SYNTHETIC gap\n", output_files={},
                                 wall_s=1.0, sim_gap=gap, diagnostics=[finding])
            files = {}
            for file, written in behavior(values).items():
                assert not isinstance(written, bytes), "every SYNTHETIC output here is a lassi_io file"
                name, result = written
                write_array(workdir / file, name, "f32", (len(result),), struct.pack(f"<{len(result)}f", *result))
                files[file] = workdir / file
            notes = [core_note(*cores)] if cores is not None and self.count_cores else []
            return RunResult(exit_code=0, hang=False, stdout="SYNTHETIC\n", stderr="", output_files=files,
                             wall_s=1.0, diagnostics=notes)

    return CoresExecutor


def scripted_backend(script: SpreadScript) -> type:
    """Return an LLMBackend class that answers from the script in order and records every request."""

    class ScriptedBackend:
        """Answers each request with the next scripted reply, or raises it; a request past the script fails."""

        name = "scripted"
        capabilities = frozenset({"chat"})

        def __init__(self, model_id: str) -> None:
            """Keep the model id."""
            self.model_id = model_id

        def complete(self, messages: Sequence[Message], sampling: Sampling) -> Completion:
            """Record the request and return the next scripted reply (raising it when it is an exception)."""
            script.requests.append(list(messages))
            assert script.replies, "the backend was asked for more replies than the script holds"
            reply = script.replies.pop(0)
            if isinstance(reply, BaseException):
                raise reply
            return Completion(text=reply, prompt_tokens=0, completion_tokens=0)

    return ScriptedBackend


def spread_registry(script: SpreadScript, final: FinalScript | None = None) -> Registry:
    """Return a test Registry: the scripted backend, the cores fake, fake toolchains, the real stages and Oracles."""
    registry = Registry()
    registry.register("LLMBackend", "scripted", scripted_backend(script))
    registry.register("Executor", CORES_KIND, cores_executor(script))
    for name in TOOLCHAINS.values():
        registry.register("Toolchain", name, FakeToolchain)
    for name in ("binary_io", "stdout_mask"):
        registry.register("Oracle", name, DEFAULT_REGISTRY.get("Oracle", name).factory)
    for name in STAGES:
        registry.register("Stage", name, DEFAULT_REGISTRY.get("Stage", name).factory)
    if final is not None:
        registry.register("Executor", FINAL_KIND, final_executor(final))
    return registry


def held_out(elements: int) -> list[dict[str, Any]]:
    """Return test_correct_on_mismatch's held-out input spec with `elements` elements, so the output has as many."""
    return [{**INPUTS[0], "shape": [elements]}]


def spread_recipe(loop: Mapping[str, Any] | None, **changes: Any) -> dict[str, Any]:
    """Return the one-trial cpp -> tt recipe with the counting executor section and `loop`; `changes` replace keys."""
    return recipe_data(None if loop is None else dict(loop), **{"executor": dict(COUNTING), **changes})


def run_spread(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    script: SpreadScript,
    loop: Mapping[str, Any] | None,
    *,
    elements: int = OVER,
    final: FinalScript | None = None,
    **changes: Any,
) -> Trial:
    """Run spread_recipe on SPREAD_SET (a final_executor section when `final` is given); return its one trial."""
    bench = write_suite(tmp_path, monkeypatch, held_out(elements))
    data = spread_recipe(loop, **{"prompts": SPREAD_SET, **changes})
    if final is not None:
        data["final_executor"] = dict(FINAL_SECTION)
    options = RunOptions(runs_root=tmp_path / "runs-root", run_id="test-run", bench_root=bench,
                         registry=spread_registry(script, final))
    run_dir = run_recipe(write_recipe(tmp_path, data, RECIPE_NAME), options)
    trial_id = make_trial_id(RECIPE_NAME, MODEL_ID, SUITE, f"{CPP}-{TT}", ITEM, 1)
    return read_trial(trial_dir(run_dir, trial_id), TextStore(run_dir))


def refused_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, data: Mapping[str, Any]) -> str:
    """Run `data`, expect a RunError before any directory exists, and return its message."""
    bench = write_suite(tmp_path, monkeypatch, held_out(OVER))
    options = RunOptions(runs_root=tmp_path / "runs-root", run_id="test-run", bench_root=bench,
                         registry=spread_registry(SpreadScript(replies=[], steps=[])))
    with pytest.raises(RunError) as caught:
        run_recipe(write_recipe(tmp_path, data, RECIPE_NAME), options)
    assert not (tmp_path / "runs-root").exists(), "a refused run creates no directory"
    return str(caught.value)


def load(tmp_path: Path, data: Mapping[str, Any], name: str = RECIPE_NAME) -> Recipe:
    """Load `data` written as <tmp_path>/<name>.yaml with the test registry."""
    registry = spread_registry(SpreadScript(replies=[], steps=[]))
    return load_recipe(write_recipe(tmp_path, data, name), registry=registry)


def request_stages(trial: Trial) -> list[str]:
    """Return the stage of every request of `trial`, in order."""
    return [request.stage for request in trial.requests or []]


def rungs(trial: Trial) -> list[str]:
    """Return the stage each attempt of `trial` reached, in order."""
    return [attempt.stage_reached for attempt in trial.attempts]


def kept_notes(attempt: Attempt) -> list[Diagnostic]:
    """Return the diagnostics of `attempt` coded spread-kept."""
    return [item for item in attempt.diagnostics if item.code == KEPT]


def prompt_of(script: SpreadScript, index: int) -> str:
    """Return the text of request `index`, which under a template set is one user message."""
    return script.requests[index][-1].content


def spread_text(prompts: str = SPREAD_SET, cores: int = WORKERS, tiles: int = OVER_TILES) -> str:
    """Return template set `prompts`' spread.txt filled with `cores` and `tiles`, without its trailing line feeds."""
    return render(prompts, TEMPLATE, {"cores": str(cores), "tiles": str(tiles)}).rstrip("\n")


def standing_index(trial: Trial) -> int | None:
    """Return the index of the attempt standing_attempt names, or None when it names none."""
    standing = standing_attempt(trial)
    return None if standing is None else standing.index


def stage_name(name: str) -> Any:
    """Return lassi.core.stages' `name`; fail the test clearly while the stages lack it."""
    value = getattr(stages_module, name, None)
    if value is None:
        pytest.fail(f"lassi.core.stages has no {name}; loop.{NAME} adds it")
    return value


# ---------------------------------------------------------------------------
# The recipe key (contract point 1)


def test_the_key_is_a_loop_opt_in() -> None:
    assert NAME in LOOP_OPT_INS, f"{NAME} is not a LOOP_OPT_INS key"


def test_absent_the_key_adds_nothing(tmp_path: Path) -> None:
    recipe = load(tmp_path, spread_recipe(None))
    assert NAME not in recipe.data["loop"] and NAME not in recipe.canonical_yaml


@pytest.mark.parametrize("path", sorted(RECIPE_HASHES))
def test_a_committed_recipe_without_the_key_keeps_its_recipe_hash(path: str) -> None:
    recipe = load_recipe(REPO / path)
    assert NAME not in recipe.data["loop"]
    assert recipe.recipe_hash == RECIPE_HASHES[path]


def test_set_the_key_enters_the_hash(tmp_path: Path) -> None:
    hashes = set()
    for label, loop in (("plain", None), ("on", {NAME: True}), ("off", {NAME: False})):
        (tmp_path / label).mkdir()
        hashes.add(load(tmp_path / label, spread_recipe(loop)).recipe_hash)
    assert len(hashes) == 3, "a key that is set, true or false, enters the hash"


@pytest.mark.parametrize("value", [None, 1, "true"], ids=repr)
def test_a_value_that_is_not_a_bool_is_refused_naming_the_key(tmp_path: Path, value: Any) -> None:
    with pytest.raises(RecipeError) as caught:
        load(tmp_path, spread_recipe({NAME: value}))
    message = str(caught.value)
    assert KEY in message and f"unknown key {KEY}" not in message, message


def test_true_is_refused_under_faithful_and_false_loads(tmp_path: Path) -> None:
    with pytest.raises(RecipeError) as caught:
        load(tmp_path, spread_recipe({NAME: True}, faithful=True))
    message = str(caught.value)
    assert KEY in message and "faithful: true" in message and f"unknown key {KEY}" not in message, message
    assert load(tmp_path, spread_recipe({NAME: False}, faithful=True), "control").data["loop"][NAME] is False


# ---------------------------------------------------------------------------
# The names in lassi.core.stages and the runner's refusals (contract point 2)


def test_the_stages_name_the_key_its_template_its_request_stage_and_its_end() -> None:
    assert stage_name("SPREAD_CORRECTION") == NAME
    assert stage_name("SPREAD_PROMPT") == TEMPLATE
    assert stage_name("SPREAD_FIELDS") == FIELDS
    assert stage_name("SPREAD") == SPREAD
    assert stage_name("SPREAD_KEPT") == KEPT
    assert stage_name("FEEDBACK_TEMPLATES").get(NAME) == {TEMPLATE: FIELDS}
    assert KEPT in END_REASONS, "spread-kept is an end reason a trial record holds"


def test_the_runner_refuses_the_key_with_a_fragment_prompt_set(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, assets: Path
) -> None:
    write_tree(assets / "prompts" / FRAGMENT_SET, FRAGMENTS)
    data = spread_recipe(ON, prompts=FRAGMENT_SET, stages=[GENERATE, COMPILE_LOOP])
    data.pop("oracle")
    message = refused_run(tmp_path, monkeypatch, data)
    assert KEY in message and "fragment" in message, message


@pytest.mark.parametrize(
    "texts", [None, {TEMPLATE: "SYNTHETIC: $cores, $tiles, and $unfilled_field\n"}], ids=["lacking", "another-field"]
)
def test_the_runner_refuses_the_key_with_a_template_set_whose_spread_txt_does_not_render(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, assets: Path, texts: Mapping[str, str] | None
) -> None:
    name = template_set(assets, "tt-host-v0-no-spread", drop=[] if texts else [TEMPLATE], texts=texts)
    message = refused_run(tmp_path, monkeypatch, spread_recipe(ON_JUDGED, prompts=name))
    assert KEY in message and f"{TEMPLATE}.txt" in message, message


@pytest.mark.parametrize(
    "executor",
    [{"kind": CORES_KIND}, {"kind": CORES_KIND, "count_cores": False}, {CPP: dict(COUNTING), TT: CORES_KIND}],
    ids=["unset", "false", "source-only"],
)
def test_the_runner_refuses_the_key_when_the_target_executor_section_does_not_count_cores(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, spread_set: str, executor: Mapping[str, Any]
) -> None:
    message = refused_run(tmp_path, monkeypatch, spread_recipe(ON_JUDGED, prompts=spread_set, executor=executor))
    assert KEY in message and "count_cores" in message, message


def test_the_key_false_needs_neither_the_template_nor_a_core_count(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    script = SpreadScript(replies=[candidate(0)], steps=[one_core()])
    loop = {NAME: False, "correct_on_mismatch": True}
    trial = run_spread(tmp_path, monkeypatch, script, loop, prompts=PROMPTS, executor={"kind": CORES_KIND})
    assert request_stages(trial) == [GENERATE] and trial.final.end_reason is None


# ---------------------------------------------------------------------------
# The spread request (contract point 3)


def test_on_a_pass_on_one_core_over_more_tiles_than_cores_gets_one_spread_request(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, spread_set: str
) -> None:
    script = SpreadScript(replies=[candidate(0), candidate(1)], steps=[one_core(), all_cores()])
    trial = run_spread(tmp_path, monkeypatch, script, ON_JUDGED)
    assert request_stages(trial) == [GENERATE, SPREAD], "one spread request, counted in Trial.requests"
    first, second = trial.attempts
    assert rungs(trial) == ["S5", "S5"] and first.alignment.mean == 1.0 and second.alignment.mean == 1.0
    assert (trial.requests or [])[1].attempt_index == 1
    correction = script.requests[1]
    assert [message.role for message in correction] == ["user"], "a template set sends one user message"
    prompt = correction[0].content
    assert spread_text() in prompt, f"spread.txt with cores {WORKERS} and tiles {OVER_TILES} is the error text"
    assert render_file_blocks(first.files) in prompt, "the correction carries the attempt's files"
    assert opening("correct") in prompt and opening("correct_mismatch") not in prompt, "correct.txt carries it"
    assert "exited with status" not in prompt, "the template's text is the error text, not the clean run's status"
    assert trial.final.end_reason is None and trial.final.corrections == 1
    assert standing_index(trial) == 1 and (trial.final.stage_reached, trial.final.alignment) == ("S5", 1.0)
    assert kept_notes(first) == [] and kept_notes(second) == []
    assert script.replies == [] and script.steps == []


def test_on_the_spread_request_carries_the_repository_template_of_tt_host_v2(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, assets: Path
) -> None:
    script = SpreadScript(replies=[candidate(0), candidate(1)], steps=[one_core(), all_cores()])
    trial = run_spread(tmp_path, monkeypatch, script, ON_JUDGED, prompts="tt-host-v2")
    assert request_stages(trial) == [GENERATE, SPREAD]
    assert spread_text("tt-host-v2") in prompt_of(script, 1)


def test_on_the_per_language_form_counting_on_the_target_alone_is_enough(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, spread_set: str
) -> None:
    script = SpreadScript(replies=[candidate(0), candidate(1)], steps=[one_core(), all_cores()])
    executor = {CPP: CORES_KIND, TT: dict(COUNTING)}
    trial = run_spread(tmp_path, monkeypatch, script, ON_JUDGED, executor=executor)
    assert request_stages(trial) == [GENERATE, SPREAD] and trial.final.end_reason is None


def test_on_the_spread_attempt_is_built_run_and_corrected_as_any_other(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, spread_set: str
) -> None:
    script = SpreadScript(replies=[candidate(0), BROKEN, candidate(2)], steps=[one_core(), all_cores()])
    trial = run_spread(tmp_path, monkeypatch, script, ON_JUDGED)
    assert request_stages(trial) == [GENERATE, SPREAD, COMPILE_LOOP]
    assert rungs(trial) == ["S5", "S1", "S5"]
    assert trial.final.end_reason is None and trial.final.corrections == 2
    assert standing_index(trial) == 2 and all(kept_notes(attempt) == [] for attempt in trial.attempts)


def test_on_a_later_pass_on_one_core_gets_no_second_spread_request(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, spread_set: str
) -> None:
    script = SpreadScript(replies=[candidate(0), candidate(1)], steps=[one_core(), one_core()])
    trial = run_spread(tmp_path, monkeypatch, script, ON_JUDGED)
    assert request_stages(trial) == [GENERATE, SPREAD], "the later pass ends the loop as any pass does"
    assert trial.final.end_reason is None and standing_index(trial) == 1
    assert all(kept_notes(attempt) == [] for attempt in trial.attempts)


def test_on_no_spread_request_once_an_earlier_request_of_the_trial_was_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, spread_set: str
) -> None:
    # The spread attempt misses the tolerance (a mismatch correction), and the attempt after it passes on one core
    # again: the request that made it was no spread request, but an earlier one of the trial was.
    replies: list[str | BaseException] = [candidate(0), candidate(1), candidate(2)]
    script = SpreadScript(replies=replies, steps=[one_core(), all_cores(wrong), one_core()])
    trial = run_spread(tmp_path, monkeypatch, script, ON_JUDGED)
    assert request_stages(trial) == [GENERATE, SPREAD, RUN_LOOP]
    assert rungs(trial) == ["S5", "S5", "S5"] and trial.attempts[1].alignment.mean == 0.0
    assert trial.final.end_reason is None and standing_index(trial) == 2 and trial.final.alignment == 1.0


def test_on_with_a_final_executor_the_spread_comes_only_after_the_final_test_passed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, spread_set: str
) -> None:
    # Attempt 0 passes on one core but fails its final test (a run_loop correction, no spread); attempt 1 passes on
    # one core and on the final executor (the spread request); attempt 2 passes on every core and on the final one.
    replies: list[str | BaseException] = [candidate(0), candidate(1), candidate(2)]
    script = SpreadScript(replies=replies, steps=[one_core(), one_core(), all_cores()])
    final = FinalScript(runs=[wrong, doubled, doubled])
    trial = run_spread(tmp_path, monkeypatch, script, ON_JUDGED, final=final)
    assert request_stages(trial) == [GENERATE, RUN_LOOP, SPREAD]
    tests = [attempt.final_test for attempt in trial.attempts]
    assert [test is not None and test.passed for test in tests] == [False, True, True]
    assert spread_text() in prompt_of(script, 2)
    assert final.runs == [] and len(final.workdirs) == 3
    assert trial.final.end_reason is None and standing_index(trial) == 2


def test_on_a_core_count_from_the_final_executor_never_asks_a_spread(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, spread_set: str
) -> None:
    # The trial's executor reads no core count; the final executor's device timing reads one core (Agent Rule 9:
    # the count comes from the simulator's way, never from the cards).
    script = SpreadScript(replies=[candidate(0)], steps=[Step(doubled, None)])
    final = FinalScript(runs=[doubled])
    trial = run_spread(tmp_path, monkeypatch, script, ON_JUDGED, final=final)
    test = trial.attempts[0].final_test
    assert test is not None and test.passed and test.run.device_timing is not None
    assert [program.cores for program in test.run.device_timing.programs] == [1], "precondition: one core there"
    assert request_stages(trial) == [GENERATE] and trial.final.end_reason is None


def assert_untouched(trial: Trial, script: SpreadScript) -> None:
    """Assert one passing attempt whose loop ended with no spread request and no spread-kept note."""
    (attempt,) = trial.attempts
    assert attempt.stage_reached == "S5" and attempt.alignment.mean == 1.0
    assert request_stages(trial) == [GENERATE] and len(script.requests) == 1
    assert trial.final.end_reason is None and trial.final.corrections == 0
    assert kept_notes(attempt) == []


# Each case with no spread request: the core count the run's note reads (None: no note), and the output elements.
NO_SPREAD: dict[str, tuple[tuple[int, int] | None, int]] = {
    "two-cores-busy": ((2, WORKERS), OVER),
    "one-worker-grid": ((1, 1), OVER),
    "tiles-at-the-grid": ((1, WORKERS), AT),
    "no-core-note": (None, OVER),
}


@pytest.mark.parametrize("case", sorted(NO_SPREAD))
def test_on_no_spread_request_unless_one_of_several_cores_ran_more_tiles_than_cores(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, spread_set: str, case: str
) -> None:
    cores, elements = NO_SPREAD[case]
    script = SpreadScript(replies=[candidate(0)], steps=[Step(doubled, cores)])
    trial = run_spread(tmp_path, monkeypatch, script, ON_JUDGED, elements=elements)
    assert_untouched(trial, script)


def test_on_a_pass_that_was_not_judged_gets_no_spread_request(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, spread_set: str
) -> None:
    script = SpreadScript(replies=[candidate(0)], steps=[one_core()])
    trial = run_spread(tmp_path, monkeypatch, script, ON)
    assert_untouched(trial, script)


@pytest.mark.parametrize("broken_first", [False, True], ids=["cap-zero", "cap-reached-by-a-compile-correction"])
def test_on_no_spread_request_once_the_correction_count_reaches_the_cap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, spread_set: str, broken_first: bool
) -> None:
    replies: list[str | BaseException] = [BROKEN, candidate(1)] if broken_first else [candidate(0)]
    cap = 1 if broken_first else 0
    script = SpreadScript(replies=replies, steps=[one_core()])
    trial = run_spread(tmp_path, monkeypatch, script, {**ON_JUDGED, "max_corrections": cap})
    expected = [GENERATE, COMPILE_LOOP] if broken_first else [GENERATE]
    assert request_stages(trial) == expected and len(script.requests) == len(expected)
    assert rungs(trial)[-1] == "S5" and trial.final.end_reason is None
    assert all(kept_notes(attempt) == [] for attempt in trial.attempts)


@pytest.mark.parametrize("loop", [{}, {NAME: False}], ids=["absent", "false"])
def test_without_the_key_a_pass_on_one_core_ends_the_loop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, spread_set: str, loop: Mapping[str, Any]
) -> None:
    script = SpreadScript(replies=[candidate(0)], steps=[one_core()])
    trial = run_spread(tmp_path, monkeypatch, script, {**loop, "correct_on_mismatch": True})
    assert_untouched(trial, script)


# ---------------------------------------------------------------------------
# The earlier pass kept (contract point 4)


def assert_kept(trial: Trial, later_end: str) -> None:
    """Assert attempt 0, a pass on one core, kept as the trial's result after a spread chain that met `later_end`."""
    first = trial.attempts[0]
    assert first.stage_reached == "S5" and first.alignment.mean == 1.0, "attempt 0 passed the oracle"
    notes = kept_notes(first)
    assert [(item.stage, item.severity) for item in notes] == [("run", "note")], first.diagnostics
    assert all(kept_notes(attempt) == [] for attempt in trial.attempts[1:]), "only the kept attempt is noted"
    assert standing_index(trial) == 0, "standing_attempt returns the attempt that passed before the spread request"
    assert (trial.final.stage_reached, trial.final.alignment) == ("S5", 1.0), "the Final takes its stage and alignment"
    reason = trial.final.end_reason
    assert reason is not None and reason.code == KEPT, reason
    assert "attempt 0" in reason.message and later_end in reason.message, reason.message
    assert result_attempt(trial) is first, "the result is read from the kept attempt, not the last one"


def test_df_v0_reads_r_final_from_the_kept_attempt_with_every_correction_penalized(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, spread_set: str
) -> None:
    script = SpreadScript(replies=[candidate(0), BROKEN], steps=[one_core()])
    trial = run_spread(tmp_path, monkeypatch, script, {**ON_JUDGED, "max_corrections": 1})
    profile = DfV0Profile()
    scores = profile.score_attempts(trial)
    score = profile.score(trial)
    penalty = profile.weights.correction_penalty * trial.final.corrections
    assert scores[0].scalar is not None and scores[0].scalar != scores[-1].scalar, "the two attempts differ"
    assert score.components["multi_turn"] == pytest.approx(scores[0].scalar - penalty)


def test_on_a_spread_attempt_that_stops_at_a_gap_keeps_the_earlier_pass_and_marks_the_gap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, spread_set: str
) -> None:
    script = SpreadScript(replies=[candidate(0), candidate(1)], steps=[one_core(), gap_step()])
    trial = run_spread(tmp_path, monkeypatch, script, ON_JUDGED)
    assert request_stages(trial) == [GENERATE, SPREAD]
    assert_kept(trial, "sim-gap")
    assert gap_noted(trial.attempts[-1]), "the gap attempt keeps the mark df-v0 reads once the end is spread-kept"
    scores = DfV0Profile().score_attempts(trial)
    assert scores[-1].scalar is None, "a run the simulator could not finish gets no R"


def test_without_a_kept_attempt_the_result_is_the_last_attempt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, spread_set: str
) -> None:
    script = SpreadScript(replies=[candidate(0), candidate(1)], steps=[one_core(), all_cores()])
    trial = run_spread(tmp_path, monkeypatch, script, ON_JUDGED)
    assert result_attempt(trial) is trial.attempts[-1] and trial.final.end_reason is None


def test_on_a_spread_attempt_that_does_not_build_at_the_cap_keeps_the_earlier_pass(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, spread_set: str
) -> None:
    script = SpreadScript(replies=[candidate(0), BROKEN], steps=[one_core()])
    trial = run_spread(tmp_path, monkeypatch, script, {**ON_JUDGED, "max_corrections": 1})
    assert request_stages(trial) == [GENERATE, SPREAD] and rungs(trial) == ["S5", "S1"], "the later records stay"
    assert_kept(trial, "correction-cap")
    assert trial.final.corrections == 1 and script.replies == []


def test_on_a_spread_attempt_that_mismatches_at_the_cap_keeps_the_earlier_pass(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, spread_set: str
) -> None:
    script = SpreadScript(replies=[candidate(0), candidate(1)], steps=[one_core(), all_cores(wrong)])
    trial = run_spread(tmp_path, monkeypatch, script, {**ON_JUDGED, "max_corrections": 1})
    assert request_stages(trial) == [GENERATE, SPREAD] and rungs(trial) == ["S5", "S5"]
    later = trial.attempts[1]
    assert later.alignment.mean == 0.0 and "oracle-mismatch" in [item.code for item in later.diagnostics]
    assert_kept(trial, "correction-cap")


def test_on_a_spread_chain_left_at_the_cap_keeps_every_later_attempt_and_request(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, spread_set: str
) -> None:
    # The spread attempt does not build (a compile correction), and the next misses the tolerance at the cap of 2.
    replies: list[str | BaseException] = [candidate(0), BROKEN, candidate(2)]
    script = SpreadScript(replies=replies, steps=[one_core(), all_cores(wrong)])
    trial = run_spread(tmp_path, monkeypatch, script, {**ON_JUDGED, "max_corrections": 2})
    assert request_stages(trial) == [GENERATE, SPREAD, COMPILE_LOOP] and rungs(trial) == ["S5", "S1", "S5"]
    assert_kept(trial, "correction-cap")
    assert trial.final.corrections == 2 and len(script.requests) == 3


def test_on_a_spread_request_past_the_context_keeps_the_earlier_pass(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, spread_set: str
) -> None:
    refusal = ContextExceeded(prompt_tokens=9000, max_tokens=4096, context=8192)
    script = SpreadScript(replies=[candidate(0), refusal], steps=[one_core()])
    trial = run_spread(tmp_path, monkeypatch, script, ON_JUDGED)
    assert len(script.requests) == 2 and len(trial.attempts) == 1, "the refused request adds no attempt"
    assert spread_text() in prompt_of(script, 1), "precondition: the refused request was the spread request"
    assert_kept(trial, "context-exceeded")


# ---------------------------------------------------------------------------
# The templates (contract point 5)


_PLACEHOLDER = re.compile(r"\$(?:\{(\w+)\}|(\w+))")


def template_bytes(prompts: str) -> str:
    """Return template set `prompts`' spread.txt as ASCII text; fail the test clearly while it is missing."""
    path = PROMPTS_ROOT / prompts / f"{TEMPLATE}.txt"
    if not path.is_file():
        pytest.fail(f"{path.relative_to(REPO).as_posix()} is missing; loop.{NAME} adds it")
    raw = path.read_bytes()
    assert raw.isascii() and b"\r" not in raw, f"{path} is not plain ASCII with LF line ends"
    return raw.decode("ascii")


@pytest.mark.parametrize("prompts", TEMPLATE_SETS)
def test_each_set_holds_spread_txt_rendering_with_cores_and_tiles(prompts: str) -> None:
    text = template_bytes(prompts)
    fields = {braced or bare for braced, bare in _PLACEHOLDER.findall(text)}
    assert fields == set(FIELDS), f"{prompts}/{TEMPLATE}.txt has the fields {sorted(fields)}"
    rendered = render(prompts, TEMPLATE, {"cores": "4242", "tiles": "9191"})
    assert "4242" in rendered and "9191" in rendered


@pytest.mark.parametrize("prompts", TEMPLATE_SETS)
def test_each_template_says_one_core_passed_and_asks_for_the_work_split_over_the_grid(prompts: str) -> None:
    flat = " ".join(template_bytes(prompts).split()).lower()
    for words in ("passed", "core", "tile", "split", "grid", "output"):
        assert words in flat, f"{words!r} missing from {prompts}/{TEMPLATE}.txt:\n{flat}"


@pytest.mark.parametrize("prompts", TEMPLATE_SETS)
def test_each_template_names_no_item_or_kernel(prompts: str) -> None:
    text = template_bytes(prompts)
    named = [name for name in suite_names() if re.search(rf"\b{re.escape(name)}\b", text)]
    assert named == [], f"{prompts}/{TEMPLATE}.txt names {named}"
