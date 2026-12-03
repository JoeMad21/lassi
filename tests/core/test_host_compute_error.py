"""Tests for task P17.79's loop.host_compute_as_error: a host-only program corrected, not passed.

Bible: Project Recipes (Notes, the Loop opt-ins bullet), Result Record
(Attempt.guards), Harness Contract (the CPU -> TT guard), Evaluation Protocol
(Reporting Rules), Design Principles 3 and 4, Agent Rules 1, 4, and 5.
plans/p17-portable.md, task P17.79 (OQ-138; plans/runs/2026-11-30-improvement-plan.md,
step 1): in sweep23 one translation matched on the simulator at its first
attempt while its main() computed every output on the host CPU; the
host-compute guard (task P4.12) read it, but a guard reading changes no stage
and asks no correction, so the loop took it as a pass and sent it to the
final test.

The contract these tests fix:

1. lassi.core.recipe LOOP_OPT_INS gains the bool host_compute_as_error.
   Absent it adds nothing to the resolved recipe, so committed recipes keep
   their recipe hashes; set, true or false, it enters the hash; a null, an
   int, or a string is refused at load naming loop.host_compute_as_error;
   set true it is refused at load under faithful: true.
2. The runner refuses it set true, before any directory exists, with a
   fragment prompt set, with a template set that lacks host_compute.txt or
   whose host_compute.txt does not render with no field, and when the target
   language's toolchain declares no host_compute_guard, each naming the key.
   lassi.core.stages names the key HOST_COMPUTE_AS_ERROR, the template
   HOST_COMPUTE_PROMPT ("host_compute", no field, an entry of
   FEEDBACK_TEMPLATES), and the error code HOST_COMPUTE_ERROR
   ("host-compute").
3. Under the key, a clean run whose oracle judgment passed (or that was not
   judged) while the attempt's guards.host_compute reads true gains one
   run-stage error coded host-compute naming the key, keeps its stage (S5)
   and alignment, runs no final test, and is corrected as a failed run
   (correct.txt, never the mismatch template) with the template set's
   host_compute.txt as its error text, under the one correction count and
   cap; left at the cap the trial ends at correction-cap with a message
   naming a host-only program. A run the oracle judged failing is corrected
   as a mismatch, as before. A clean run whose guard reads false or null is
   untouched, and without the key nothing changes.
4. host_compute.txt lies in tt-host-v0, tt-host-v1, tt-host-v2, tt-kh-v0, and
   tt-kh-v1, plain ASCII, rendering with no field, in words that name no
   item, kernel, or fix: the outputs passed, but the program computes them on
   the host CPU; the device must compute them in kernels the host program
   launches.

The suite, replies, arrays, and guard readings are SYNTHETIC: the fake
toolchain compiles nothing, and its guard reads a marker line in the reply,
never a program's code; the scripted executors start no process and open no
device (tests/core/test_correct_on_mismatch.py and test_final_test.py). No
value here is a measurement.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest
import yaml
from test_correct_on_mismatch import (
    BROKEN,
    CPP,
    INPUTS,
    ITEM,
    MODEL_ID,
    PROMPTS,
    SUITE,
    TOOLCHAINS,
    TT,
    FakeToolchain,
    Script,
    doubled,
    make_registry,
    recipe_data,
    write_recipe,
    write_suite,
    wrong,
)
from test_correct_on_sim_gap import FRAGMENT_SET, FRAGMENTS
from test_final_test import FINAL_KIND, FINAL_SECTION, FinalScript, final_executor
from test_template_context import RECIPE_HASHES, REPO, make_assets, template_set, write_tree

from lassi.core import stages as stages_module
from lassi.core.capabilities import HOST_COMPUTE_GUARD, HostComputeReading
from lassi.core.files import render_file_blocks
from lassi.core.recipe import LOOP_OPT_INS, RecipeError, load_recipe
from lassi.core.record import Attempt, Diagnostic, Trial, make_trial_id
from lassi.core.registry import Registry
from lassi.core.runner import RunError, RunOptions, run_recipe
from lassi.core.store import TextStore, read_trial, trial_dir
from lassi.prompts import render

NAME = "host_compute_as_error"
KEY = f"loop.{NAME}"
TEMPLATE = "host_compute"
ERROR_CODE = "host-compute"
TEMPLATE_SETS = ("tt-host-v0", "tt-host-v1", "tt-host-v2", "tt-kh-v0", "tt-kh-v1")
PROMPTS_ROOT = REPO / "assets" / "prompts"
# The fake target toolchain that declares the guard; TOOLCHAINS[TT] ("fake-tt") declares none.
GUARDED = "fake-tt-guarded"
RECIPE_NAME = "host-compute"
# Marker lines the fake guard reads in a reply's file: HOST_ONLY reads true, UNCHECKED null, neither false.
HOST_ONLY = "// SYNTHETIC host-only: main() writes every output from the host CPU and launches no kernel"
UNCHECKED = "// SYNTHETIC unchecked: the fake guard cannot read this program"
# A SYNTHETIC host_compute.txt for sets built here; its words are not the repository's template.
SYNTHETIC_TEMPLATE = "SYNTHETIC host-compute note: the outputs came from the host, not from the device.\n"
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


# ---------------------------------------------------------------------------
# The SYNTHETIC guard, recipes, and runs


class GuardedToolchain(FakeToolchain):
    """test_correct_on_mismatch's fake toolchain with a SYNTHETIC host-compute guard that reads marker lines only."""

    name = GUARDED
    capabilities = frozenset({"diagnostics", HOST_COMPUTE_GUARD})

    def host_compute_guard(self, files: Mapping[str, str], harness: Mapping[str, str]) -> HostComputeReading:
        """Return null for an UNCHECKED file, true for a HOST_ONLY one, and false otherwise."""
        text = "".join(files.values())
        if UNCHECKED in text:
            return HostComputeReading(host_compute=None)
        return HostComputeReading(host_compute=HOST_ONLY in text)


def reply(number: int, marker: str | None = None) -> str:
    """Return a SYNTHETIC reply: the target's one file, numbered so each attempt differs, holding `marker` first."""
    head = f"// SYNTHETIC candidate {number}\n" + (f"{marker}\n" if marker else "")
    return render_file_blocks({f"{ITEM}.cpp": f"{head}int main() {{ return 0; }}\n"})


def guard_registry(script: Script, final: FinalScript | None = None) -> Registry:
    """Return test_correct_on_mismatch's registry with GuardedToolchain, and the final fake when `final` is given."""
    registry = make_registry(script)
    registry.register("Toolchain", GUARDED, GuardedToolchain)
    if final is not None:
        registry.register("Executor", FINAL_KIND, final_executor(final))
    return registry


def guarded_recipe(loop: Mapping[str, Any] | None, **changes: Any) -> dict[str, Any]:
    """Return the one-trial cpp -> tt recipe on tt-host-v0 with the guarded target toolchain and `loop`."""
    toolchain = {CPP: TOOLCHAINS[CPP], TT: GUARDED}
    return recipe_data(None if loop is None else dict(loop), **{"toolchain": toolchain, **changes})


def run_guarded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, script: Script, loop: Mapping[str, Any] | None,
    final: FinalScript | None = None, **changes: Any,
) -> Trial:
    """Run the guarded recipe (with a final_executor section when `final` is given); return its one trial."""
    bench = write_suite(tmp_path, monkeypatch, INPUTS)
    data = guarded_recipe(loop, **changes)
    if final is not None:
        data["final_executor"] = dict(FINAL_SECTION)
    options = RunOptions(runs_root=tmp_path / "runs-root", run_id="test-run", bench_root=bench,
                         registry=guard_registry(script, final))
    run_dir = run_recipe(write_recipe(tmp_path, data, RECIPE_NAME), options)
    trial_id = make_trial_id(RECIPE_NAME, MODEL_ID, SUITE, f"{CPP}-{TT}", ITEM, 1)
    return read_trial(trial_dir(run_dir, trial_id), TextStore(run_dir))


def refused_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, data: Mapping[str, Any]) -> str:
    """Run `data`, expect a RunError before any directory exists, and return its message."""
    bench = write_suite(tmp_path, monkeypatch, INPUTS)
    options = RunOptions(runs_root=tmp_path / "runs-root", run_id="test-run", bench_root=bench,
                         registry=guard_registry(Script(replies=[], attempts=[])))
    with pytest.raises(RunError) as caught:
        run_recipe(write_recipe(tmp_path, data, RECIPE_NAME), options)
    assert not (tmp_path / "runs-root").exists(), "a refused run creates no directory"
    return str(caught.value)


def load(tmp_path: Path, data: Mapping[str, Any], name: str = RECIPE_NAME) -> Any:
    """Load `data` written as <tmp_path>/<name>.yaml with the test registry."""
    return load_recipe(write_recipe(tmp_path, data, name), registry=guard_registry(Script(replies=[], attempts=[])))


def host_compute_errors(attempt: Attempt) -> list[Diagnostic]:
    """Return the attempt's diagnostics coded host-compute."""
    return [item for item in attempt.diagnostics if item.code == ERROR_CODE]


def request_stages(trial: Trial) -> list[str]:
    """Return the stage of every request of `trial`, in order."""
    return [request.stage for request in trial.requests or []]


def prompt_of(script: Script, index: int) -> str:
    """Return the text of request `index`, which under a template set is one user message."""
    return script.requests[index][-1].content


def host_compute_text(prompts: str = PROMPTS) -> str:
    """Return template set `prompts`' host_compute.txt rendered with no field, without its trailing line feeds."""
    return render(prompts, TEMPLATE, {}).rstrip("\n")


def opening(prompt_name: str) -> str:
    """Return the words of tt-host-v0's `prompt_name` template from its first $target_language to that line's end."""
    text = (PROMPTS_ROOT / PROMPTS / f"{prompt_name}.txt").read_text(encoding="ascii")
    return text.split("$target_language", 1)[1].split("\n", 1)[0]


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
    recipe = load(tmp_path, guarded_recipe(None))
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
        hashes.add(load(tmp_path / label, guarded_recipe(loop)).recipe_hash)
    assert len(hashes) == 3, "a key that is set, true or false, enters the hash"


@pytest.mark.parametrize("value", [None, 1, "true"], ids=repr)
def test_a_value_that_is_not_a_bool_is_refused_naming_the_key(tmp_path: Path, value: Any) -> None:
    with pytest.raises(RecipeError) as caught:
        load(tmp_path, guarded_recipe({NAME: value}))
    message = str(caught.value)
    assert KEY in message and "unknown key" not in message, message


def test_true_is_refused_under_faithful_and_false_loads(tmp_path: Path) -> None:
    with pytest.raises(RecipeError) as caught:
        load(tmp_path, guarded_recipe({NAME: True}, faithful=True))
    message = str(caught.value)
    assert KEY in message and "faithful: true" in message and "unknown key" not in message, message
    assert load(tmp_path, guarded_recipe({NAME: False}, faithful=True)).data["loop"][NAME] is False


# ---------------------------------------------------------------------------
# The names in lassi.core.stages and the runner's refusals (contract point 2)


def test_the_stages_name_the_key_its_template_and_its_error_code() -> None:
    assert stage_name("HOST_COMPUTE_AS_ERROR") == NAME
    assert stage_name("HOST_COMPUTE_PROMPT") == TEMPLATE
    assert stage_name("HOST_COMPUTE_ERROR") == ERROR_CODE
    assert stage_name("FEEDBACK_TEMPLATES").get(NAME) == {TEMPLATE: ()}, "the template renders with no field"


def test_the_runner_refuses_the_key_with_a_fragment_prompt_set(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, assets: Path
) -> None:
    write_tree(assets / "prompts" / FRAGMENT_SET, FRAGMENTS)
    data = guarded_recipe(ON, prompts=FRAGMENT_SET, stages=["generate", "compile_loop"])
    data.pop("oracle")
    message = refused_run(tmp_path, monkeypatch, data)
    assert KEY in message and "fragment" in message, message


@pytest.mark.parametrize(
    "texts", [None, {TEMPLATE: "SYNTHETIC: $unfilled_field\n"}], ids=["lacking", "with-a-field"]
)
def test_the_runner_refuses_the_key_with_a_template_set_whose_host_compute_txt_does_not_render(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, assets: Path, texts: Mapping[str, str] | None
) -> None:
    name = template_set(assets, "tt-host-v0-host-compute", drop=[] if texts else [TEMPLATE], texts=texts)
    message = refused_run(tmp_path, monkeypatch, guarded_recipe(ON_JUDGED, prompts=name))
    assert KEY in message and f"{TEMPLATE}.txt" in message, message


def test_the_runner_refuses_the_key_when_the_target_toolchain_declares_no_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, assets: Path
) -> None:
    name = template_set(assets, "tt-host-v0-host-compute", texts={TEMPLATE: SYNTHETIC_TEMPLATE})
    data = recipe_data(dict(ON_JUDGED), prompts=name)
    assert data["toolchain"][TT] == TOOLCHAINS[TT], "the plain fake toolchain, which declares no guard"
    message = refused_run(tmp_path, monkeypatch, data)
    assert KEY in message and HOST_COMPUTE_GUARD in message, message


# ---------------------------------------------------------------------------
# The loop (contract point 3)


def assert_host_only_corrected(trial: Trial, script: Script) -> None:
    """Assert a host-only clean attempt 0 corrected with host_compute.txt, and a clean attempt 1 that passed."""
    stages = [attempt.stage_reached for attempt in trial.attempts]
    assert len(stages) == 2, f"the host-only attempt is corrected once, then the next passes: {stages}"
    first, second = trial.attempts
    assert (first.stage_reached, second.stage_reached) == ("S5", "S5"), "the host-only attempt keeps its stage"
    assert (first.guards.host_compute, second.guards.host_compute) == (True, False)
    errors = host_compute_errors(first)
    assert len(errors) == 1, f"one host-compute error on the host-only attempt: {first.diagnostics}"
    assert (errors[0].stage, errors[0].severity) == ("run", "error") and KEY in errors[0].message, errors
    assert host_compute_errors(second) == []
    assert first.alignment.mean == 1.0 and second.alignment.mean == 1.0, "the alignment stays the oracle's"
    assert request_stages(trial) == ["generate", "run_loop"], "corrected by run_loop"
    assert trial.final.end_reason is None and trial.final.corrections == 1
    prompt = prompt_of(script, 1)
    assert host_compute_text() in prompt, prompt
    assert opening("correct") in prompt and opening("correct_mismatch") not in prompt, "corrected as a failed run"
    assert "exited with status" not in prompt, "the template's text is the error text, not the clean run's status"
    assert script.replies == [] and script.attempts == []


def test_on_a_host_only_run_that_passed_the_oracle_is_corrected_with_the_template(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    script = Script(replies=[reply(0, HOST_ONLY), reply(1)], attempts=[doubled, doubled])
    trial = run_guarded(tmp_path, monkeypatch, script, ON_JUDGED)
    assert_host_only_corrected(trial, script)


def test_on_a_host_only_run_that_was_not_judged_is_corrected_with_the_template(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    script = Script(replies=[reply(0, HOST_ONLY), reply(1)], attempts=[doubled, doubled])
    trial = run_guarded(tmp_path, monkeypatch, script, ON)
    assert_host_only_corrected(trial, script)


def test_on_a_host_only_run_gets_no_final_test_and_the_corrected_one_does(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    script = Script(replies=[reply(0, HOST_ONLY), reply(1)], attempts=[doubled, doubled])
    final = FinalScript(runs=[doubled])
    trial = run_guarded(tmp_path, monkeypatch, script, ON_JUDGED, final=final)
    assert_host_only_corrected(trial, script)
    first, second = trial.attempts
    assert first.final_test is None, "a host-only program never reaches the final test"
    assert second.final_test is not None and second.final_test.passed
    assert len(final.workdirs) == 1 and final.runs == []


def test_on_the_correction_carries_the_recipes_own_template_text(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, assets: Path
) -> None:
    name = template_set(assets, "tt-host-v0-host-compute", texts={TEMPLATE: SYNTHETIC_TEMPLATE})
    script = Script(replies=[reply(0, HOST_ONLY), reply(1)], attempts=[doubled, doubled])
    trial = run_guarded(tmp_path, monkeypatch, script, ON_JUDGED, prompts=name)
    assert request_stages(trial) == ["generate", "run_loop"]
    assert SYNTHETIC_TEMPLATE.rstrip("\n") in prompt_of(script, 1), "the words come from the recipe's template set"


def test_on_a_host_only_run_that_failed_the_oracle_is_corrected_as_a_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    script = Script(replies=[reply(0, HOST_ONLY), reply(1)], attempts=[wrong, doubled])
    trial = run_guarded(tmp_path, monkeypatch, script, ON_JUDGED)
    first = trial.attempts[0]
    assert first.guards.host_compute is True and host_compute_errors(first) == [], "only a pass or no judgment"
    assert "oracle-mismatch" in [item.code for item in first.diagnostics]
    prompt = prompt_of(script, 1)
    assert opening("correct_mismatch") in prompt and host_compute_text() not in prompt


def test_on_a_host_only_run_left_at_the_cap_ends_at_correction_cap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    script = Script(replies=[reply(0, HOST_ONLY), reply(1, HOST_ONLY)], attempts=[doubled, doubled])
    trial = run_guarded(tmp_path, monkeypatch, script, {**ON_JUDGED, "max_corrections": 1})
    assert [attempt.stage_reached for attempt in trial.attempts] == ["S5", "S5"]
    assert [len(host_compute_errors(attempt)) for attempt in trial.attempts] == [1, 1]
    reason = trial.final.end_reason
    assert reason is not None and reason.code == "correction-cap" and "host-only" in reason.message, reason
    assert len(script.requests) == 2 and trial.final.corrections == 1


def test_on_the_host_compute_correction_shares_the_one_count_and_cap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Attempt 0 does not build (a compile correction), attempt 1 runs host-only (a host-compute correction), and
    # attempt 2 runs host-only with the cap of 2 reached, so the trial ends there with three requests and no fourth.
    script = Script(replies=[BROKEN, reply(1, HOST_ONLY), reply(2, HOST_ONLY)], attempts=[doubled, doubled])
    trial = run_guarded(tmp_path, monkeypatch, script, {**ON_JUDGED, "max_corrections": 2})
    assert [attempt.stage_reached for attempt in trial.attempts] == ["S1", "S5", "S5"]
    assert request_stages(trial) == ["generate", "compile_loop", "run_loop"]
    assert len(script.requests) == 3 and script.attempts == []
    reason = trial.final.end_reason
    assert reason is not None and reason.code == "correction-cap" and "host-only" in reason.message, reason


@pytest.mark.parametrize(("marker", "reading"), [(None, False), (UNCHECKED, None)], ids=["false", "null"])
def test_on_a_clean_run_whose_guard_reads_false_or_null_is_untouched(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, marker: str | None, reading: bool | None
) -> None:
    script = Script(replies=[reply(0, marker)], attempts=[doubled])
    final = FinalScript(runs=[doubled])
    trial = run_guarded(tmp_path, monkeypatch, script, ON_JUDGED, final=final)
    (attempt,) = trial.attempts
    assert attempt.stage_reached == "S5" and attempt.guards.host_compute is reading
    assert host_compute_errors(attempt) == [] and attempt.alignment.mean == 1.0
    assert attempt.final_test is not None and attempt.final_test.passed, "the pass reaches its final test"
    assert request_stages(trial) == ["generate"] and script.replies == []
    assert trial.final.end_reason is None and trial.final.corrections == 0


@pytest.mark.parametrize("loop", [{}, {NAME: False}], ids=["absent", "false"])
def test_without_the_key_a_host_only_pass_stands_and_reaches_the_final_test(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, loop: Mapping[str, Any]
) -> None:
    script = Script(replies=[reply(0, HOST_ONLY)], attempts=[doubled])
    final = FinalScript(runs=[doubled])
    trial = run_guarded(tmp_path, monkeypatch, script, {**loop, "correct_on_mismatch": True}, final=final)
    (attempt,) = trial.attempts
    assert attempt.stage_reached == "S5" and attempt.guards.host_compute is True, "the guard reads it"
    assert host_compute_errors(attempt) == [], "a guard reading changes nothing without the key"
    assert attempt.final_test is not None and attempt.final_test.passed
    assert request_stages(trial) == ["generate"] and trial.final.end_reason is None


# ---------------------------------------------------------------------------
# The templates (contract point 4)


def suite_names() -> list[str]:
    """Return every item id of tt-par-v0 and tt-pairs-v0, and the file stem of each tt-par-v0 tt support kernel."""
    names: set[str] = set()
    for suite in ("tt-par-v0", "tt-pairs-v0"):
        data = yaml.safe_load((REPO / "assets" / "bench" / f"{suite}.yaml").read_text(encoding="utf-8"))
        names.update(data["items"])
        if suite != "tt-par-v0":
            continue
        for item in data["items"].values():
            support = item["languages"].get("tt", {}).get("support") or {}
            names.update(Path(path).stem for path in support if "/kernels/" in f"/{path}")
    return sorted(names)


# An API name a fix would call: a CamelCase identifier (CreateKernel) or a snake_case one (split_work_to_cores).
_API_NAME = re.compile(r"\b[A-Z][a-z0-9]+(?:[A-Z][a-z0-9]*)+\b|\b[a-z0-9]+(?:_[a-z0-9]+)+\b")


def template_bytes(prompts: str) -> str:
    """Return template set `prompts`' host_compute.txt as ASCII text; fail the test clearly while it is missing."""
    path = PROMPTS_ROOT / prompts / f"{TEMPLATE}.txt"
    if not path.is_file():
        pytest.fail(f"{path.relative_to(REPO).as_posix()} is missing; loop.{NAME} adds it")
    raw = path.read_bytes()
    assert raw.isascii(), f"{path} is not plain ASCII"
    return raw.decode("ascii")


@pytest.mark.parametrize("prompts", TEMPLATE_SETS)
def test_each_set_holds_host_compute_txt_rendering_with_no_field(prompts: str) -> None:
    text = template_bytes(prompts)
    assert "$" not in text, "the template has no field"
    assert render(prompts, TEMPLATE, {}) == text and text.strip()


@pytest.mark.parametrize("prompts", TEMPLATE_SETS)
def test_each_template_says_the_outputs_passed_but_came_from_the_host_cpu(prompts: str) -> None:
    flat = " ".join(template_bytes(prompts).split()).lower()
    for words in ("passed", "host cpu", "device", "kernel", "host program"):
        assert words in flat, f"{words!r} missing from {prompts}/{TEMPLATE}.txt:\n{flat}"


@pytest.mark.parametrize("prompts", TEMPLATE_SETS)
def test_each_template_names_no_item_kernel_or_api_call(prompts: str) -> None:
    text = template_bytes(prompts)
    named = [name for name in suite_names() if re.search(rf"\b{re.escape(name)}\b", text)]
    assert named == [], f"{prompts}/{TEMPLATE}.txt names {named}"
    calls = [found for found in _API_NAME.findall(text) if found != "lassi_io"]
    assert calls == [], f"{prompts}/{TEMPLATE}.txt names {calls}, a fix"
