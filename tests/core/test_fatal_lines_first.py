"""Tests for task P17.81's loop.fatal_lines_first: tt-metal's fatal message first in a failed run's correction.

Bible: Project Recipes (Notes, the Loop opt-ins bullet), Result Record
(Simulator runs), Harness Contract, Design Principles 3 and 4, Agent Rules 1
and 4. plans/p17-portable.md, task P17.81 (plans/runs/2026-11-30-improvement-plan.md,
step 4): a host program that misuses the tt-metal API at run time stops in
tt-metal's own check, and its stderr holds "terminate called after throwing
an instance of ...", a what() line naming TT_FATAL or TT_THROW with the file
and line of the check, an info: label with the message, then a backtrace of
many frame lines (tests/executors/fixtures/ttsim/jit-error/stderr.txt keeps part
of that form, its upstream-derived lines removed). The correction carries the
whole stderr after how the run ended, so
the message sits among the simulator's log lines and the frames.

The contract these tests fix:

1. lassi.core.recipe LOOP_OPT_INS gains the bool fatal_lines_first. Absent
   it adds nothing to the resolved recipe, so committed recipes keep their
   recipe hashes; set, true or false, it enters the hash; a null, an int, or
   a string is refused at load naming loop.fatal_lines_first; set true it is
   refused at load under faithful: true.
2. The runner refuses it set true, before any directory exists, with a
   fragment prompt set and with a template set whose fatal_head.txt is
   missing or does not render with no field. lassi.core.stages names the key
   FATAL_LINES_FIRST, its template FATAL_HEAD_PROMPT ("fatal_head", no field,
   an entry of FEEDBACK_TEMPLATES).
3. lassi.core.stages fatal_lines(stderr): for each line holding what(): or
   the word TT_FATAL or TT_THROW, that line and the lines after it up to, not
   including, a line that reads backtrace: (stripped) or a frame line
   (stripped, starting with "--- "), or at most 20 lines, the info: label
   lines left out; each line stripped and in printable ASCII (any other
   character becomes "?"), each kept once in first-seen order, at most 4000
   bytes in all (a line that would pass that is left out with all after it).
   A stderr with no such line gives none. These tests read "at most 20 lines"
   as the block's own lines, the line that opens it included, and choose
   line lengths for which counting line feeds in the 4000 bytes or not gives
   the same cut.
4. run_error_text gains the keyword `fatal` (the rendered head; None is
   off). With a template set it puts, after the sentence on how the run
   ended and before any simulator findings (loop.run_error_findings) and the
   stderr, the head and the fatal lines, one per line; a run whose stderr
   holds none reads as without it, and a fragment set's report is unchanged.
   Under the key, both run_loop's correction of a failed run and a final
   test's failure text take it; without the key nothing changes.
5. fatal_head.txt lies in tt-host-v0, tt-host-v1, tt-host-v2, tt-kh-v0, and
   tt-kh-v1: one line of plain ASCII with no field, in words that name no
   item: tt-metal's own error message, as the program's run reported it.

Every stderr, message, path, frame, reply, and array here is SYNTHETIC,
written in the form of the fixture above and holding no upstream text; the
fake toolchains compile nothing and the scripted executors start no process
and open no device (tests/core/test_sim_readings.py, test_correct_on_mismatch.py,
and test_final_test.py). Wall times are PLACEHOLDER values. No value here is a
measurement.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest
import test_correct_on_mismatch as mismatch
import test_sim_readings as sim
import yaml
from test_correct_on_sim_gap import FRAGMENT_SET
from test_correct_on_sim_gap import FRAGMENTS as SET_FRAGMENTS
from test_final_test import FinalScript, run_final
from test_template_context import RECIPE_HASHES, REPO, make_assets, template_set, write_tree

from lassi import prompts as prompts_module
from lassi.core import stages as stages_module
from lassi.core.interfaces import RunResult
from lassi.core.recipe import LOOP_OPT_INS, RecipeError, load_recipe
from lassi.core.record import Diagnostic, Trial
from lassi.core.stages import run_error_text
from lassi.prompts import render

NAME = "fatal_lines_first"
KEY = f"loop.{NAME}"
TEMPLATE = "fatal_head"
TEMPLATE_SETS = ("tt-host-v0", "tt-host-v1", "tt-host-v2", "tt-kh-v0", "tt-kh-v1")
PROMPTS_ROOT = REPO / "assets" / "prompts"
# The sets the runs build: tt-host-v0 with a SYNTHETIC fatal_head.txt (the final test's runs and the refusals), and
# p0-smoke with one (run_loop's runs on the fake simulator), since p0-smoke holds none.
FATAL_SET = "tt-host-v0-fatal"
SMOKE_FATAL_SET = "p0-smoke-fatal"
# A SYNTHETIC fatal_head.txt for sets built here; its words are not the repository's template.
SYNTHETIC_TEMPLATE = "SYNTHETIC fatal head: the library's own error message, as the run reported it.\n"
HEAD = SYNTHETIC_TEMPLATE.rstrip("\n")
# A SYNTHETIC findings head and finding for run_error_text with loop.run_error_findings's `findings` too.
FINDINGS_HEAD = "SYNTHETIC findings head (class: function: message):"
FINDING = "UndefinedBehavior: synthetic_function: SYNTHETIC finding message"
PLACEHOLDER_FINAL_WALL_S = 2.0
# The exit status of a host program that std::terminate aborted (SIGABRT in the shell's form), as in the fixture.
ABORT_STATUS = 134

# SYNTHETIC stderr lines in the form of tests/executors/fixtures/ttsim/jit-error/stderr.txt; no upstream text.
LOG_LINE = "SYNTHETIC simulator log line before the check"
TERMINATE = "terminate called after throwing an instance of 'std::runtime_error'"
WHAT_FATAL = "  what():  TT_FATAL @ /SYNTHETIC/tt_metal/impl/host_api.cpp:123: SYNTHETIC page_size % 32 == 0"
WHAT_THROW = "  what():  TT_THROW @ /SYNTHETIC/tt_metal/impl/program.cpp:88: SYNTHETIC tt::exception"
BARE_FATAL = "TT_FATAL @ /SYNTHETIC/tt_metal/impl/buffer.cpp:31: SYNTHETIC size > 0"
LOGGED_THROW = "SYNTHETIC 00:00:00 | critical | TT_THROW @ /SYNTHETIC/tt_metal/impl/device.cpp:45: SYNTHETIC exception"
MESSAGE = "SYNTHETIC message: the circular buffer page size is not a multiple of 32"
FRAMES = (" --- SYNTHETIC frame 1", " --- SYNTHETIC frame 2", " --- SYNTHETIC frame 3")


def stderr_of(*lines: str) -> str:
    """Return a SYNTHETIC stderr of `lines`, each ended by a line feed."""
    return "".join(f"{line}\n" for line in lines)


# A failed run's stderr: a log line, std::terminate's line, the what() line, the info: label, the message, and the
# backtrace; and the lines fatal_lines gives for it.
FATAL_STDERR = stderr_of(LOG_LINE, TERMINATE, WHAT_FATAL, "info:", MESSAGE, "backtrace:", *FRAMES)
FATAL_LINES = [WHAT_FATAL.strip(), MESSAGE]


@pytest.fixture(autouse=True)
def clean_environment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Unset the gate and compile variables a test could inherit, and point TMPDIR at a test directory."""
    for name in ("LASSI_RUNS_ROOT", "LASSI_SCRATCH", "LASSI_TOOLCHAINS", "NVCC_PREPEND_FLAGS", "NVCC_APPEND_FLAGS"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.delenv("CPATH", raising=False)
    (tmp_path / "compile-tmp").mkdir()
    monkeypatch.setenv("TMPDIR", str(tmp_path / "compile-tmp"))


@pytest.fixture
def assets(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Return a temporary assets root first on the prompt roots, with a copy of tt-host-v0 (make_assets)."""
    return make_assets(tmp_path / "prompt-roots", monkeypatch)


# ---------------------------------------------------------------------------
# Names this task adds, looked up so a missing one fails its test with a clear message


def stage_name(name: str) -> Any:
    """Return lassi.core.stages' `name`; fail the test clearly while the stages lack it."""
    value = getattr(stages_module, name, None)
    if value is None:
        pytest.fail(f"lassi.core.stages has no {name}; loop.{NAME} adds it")
    return value


def fatal_lines(stderr: str) -> list[str]:
    """Return lassi.core.stages.fatal_lines(stderr); fail the test clearly while it does not exist."""
    return list(stage_name("fatal_lines")(stderr))


def error_text(
    run: RunResult, *, simulator: bool = True, findings: str | None = None, fatal: str | None = None,
    fragments: Mapping[str, str] | None = None,
) -> str:
    """Return run_error_text of `run` under sim.LIMITS; `fatal` is passed only when set, so None is the call today's."""
    extra: dict[str, Any] = {} if fatal is None else {"fatal": fatal}
    try:
        return run_error_text(run, sim.LIMITS, dict(fragments or {}), simulator=simulator, findings=findings, **extra)
    except TypeError as error:
        pytest.fail(f"run_error_text takes no fatal keyword ({error}); loop.{NAME} adds it")


def fatal_run(stderr: str = FATAL_STDERR, **changes: Any) -> RunResult:
    """Return a SYNTHETIC failed simulator run of an attempt: aborted, no UB, with `stderr`."""
    run = RunResult(exit_code=ABORT_STATUS, hang=False, stdout=sim.ATTEMPT_STDOUT, stderr=stderr,
                    wall_s=sim.PLACEHOLDER_ATTEMPT_WALL_S, sim_ub=False)
    return dataclasses.replace(run, **changes)


def with_finding(run: RunResult) -> RunResult:
    """Return `run` with one SYNTHETIC simulator finding, in the form the ttsim executor writes, and sim_ub true."""
    found = Diagnostic(stage="run", severity="error", code=FINDING.split(":")[0], message=FINDING)
    return dataclasses.replace(run, sim_ub=True, diagnostics=[found])


def status_of(run: RunResult, *, simulator: bool = True) -> str:
    """Return the sentence on how `run` ended: its error text under a template set with no stderr."""
    return error_text(dataclasses.replace(run, stderr=""), simulator=simulator)


# ---------------------------------------------------------------------------
# The recipe key (contract point 1)


def test_the_key_is_a_loop_opt_in() -> None:
    assert NAME in LOOP_OPT_INS, f"{NAME} is not a LOOP_OPT_INS key"


def test_absent_the_key_adds_nothing(tmp_path: Path) -> None:
    recipe = mismatch.load(tmp_path, mismatch.recipe_data(None))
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
        hashes.add(mismatch.load(tmp_path / label, mismatch.recipe_data(loop)).recipe_hash)
    assert len(hashes) == 3, "a key that is set, true or false, enters the hash"


@pytest.mark.parametrize("value", [None, 1, "true"], ids=repr)
def test_a_value_that_is_not_a_bool_is_refused_naming_the_key(tmp_path: Path, value: Any) -> None:
    with pytest.raises(RecipeError) as caught:
        mismatch.load(tmp_path, mismatch.recipe_data({NAME: value}))
    message = str(caught.value)
    assert KEY in message and "unknown key" not in message, message


def test_true_is_refused_under_faithful_and_false_loads(tmp_path: Path) -> None:
    with pytest.raises(RecipeError) as caught:
        mismatch.load(tmp_path, mismatch.recipe_data({NAME: True}, faithful=True))
    message = str(caught.value)
    assert KEY in message and "faithful: true" in message and "unknown key" not in message, message
    assert mismatch.load(tmp_path, mismatch.recipe_data({NAME: False}, faithful=True)).data["loop"][NAME] is False


# ---------------------------------------------------------------------------
# The names in lassi.core.stages and the runner's refusals (contract point 2)


def test_the_stages_name_the_key_and_its_template() -> None:
    assert stage_name("FATAL_LINES_FIRST") == NAME
    assert stage_name("FATAL_HEAD_PROMPT") == TEMPLATE
    assert stage_name("FEEDBACK_TEMPLATES").get(NAME) == {TEMPLATE: ()}, "the template renders with no field"


def test_the_runner_refuses_the_key_with_a_fragment_prompt_set(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, assets: Path
) -> None:
    write_tree(assets / "prompts" / FRAGMENT_SET, SET_FRAGMENTS)
    data = mismatch.recipe_data({NAME: True}, prompts=FRAGMENT_SET, stages=["generate", "compile_loop"])
    data.pop("oracle")
    message = mismatch.refused(tmp_path, monkeypatch, data)
    assert KEY in message and "fragment" in message, message


@pytest.mark.parametrize(
    "texts", [None, {TEMPLATE: "SYNTHETIC: $unfilled_field\n"}], ids=["lacking", "with-a-field"]
)
def test_the_runner_refuses_the_key_with_a_template_set_whose_fatal_head_txt_does_not_render(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, assets: Path, texts: Mapping[str, str] | None
) -> None:
    name = template_set(assets, FATAL_SET, drop=[] if texts else [TEMPLATE], texts=texts)
    message = mismatch.refused(tmp_path, monkeypatch, mismatch.recipe_data({NAME: True}, prompts=name))
    assert KEY in message and f"{TEMPLATE}.txt" in message, message


# ---------------------------------------------------------------------------
# fatal_lines (contract point 3)


def test_the_what_line_and_the_message_are_kept_and_the_info_label_left_out() -> None:
    assert fatal_lines(FATAL_STDERR) == FATAL_LINES


def test_a_block_stops_at_a_frame_line_without_a_backtrace_label() -> None:
    stderr = stderr_of(TERMINATE, WHAT_THROW, "info:", "SYNTHETIC message one", "SYNTHETIC message two", FRAMES[0],
                       "SYNTHETIC log line after the frames")
    assert fatal_lines(stderr) == [WHAT_THROW.strip(), "SYNTHETIC message one", "SYNTHETIC message two"]


@pytest.mark.parametrize(
    ("stderr", "expected"),
    [
        (stderr_of(LOG_LINE, BARE_FATAL, "info:", "SYNTHETIC bare message", "backtrace:", *FRAMES),
         [BARE_FATAL, "SYNTHETIC bare message"]),
        (stderr_of(LOG_LINE, LOGGED_THROW, "info:", "SYNTHETIC logged message", "backtrace:", *FRAMES),
         [LOGGED_THROW, "SYNTHETIC logged message"]),
        (stderr_of("terminate called after throwing an instance of 'std::out_of_range'",
                   "  what():  SYNTHETIC range check: index 9 is not below size 4"),
         ["what():  SYNTHETIC range check: index 9 is not below size 4"]),
    ],
    ids=["bare-TT_FATAL", "TT_THROW-in-a-log-line", "what-of-another-exception"],
)
def test_a_tt_fatal_or_tt_throw_line_without_what_and_a_what_line_of_any_exception_open_a_block(
    stderr: str, expected: list[str]
) -> None:
    assert fatal_lines(stderr) == expected


def test_a_block_keeps_at_most_20_lines_and_the_cap_is_per_block() -> None:
    message = [f"SYNTHETIC message line {index:02d}" for index in range(30)]
    stderr = stderr_of(BARE_FATAL, *message, "backtrace:", FRAMES[0], WHAT_THROW, "info:", "SYNTHETIC second message",
                       "backtrace:", *FRAMES)
    assert fatal_lines(stderr) == [BARE_FATAL, *message[:19], WHAT_THROW.strip(), "SYNTHETIC second message"]


def test_each_line_is_kept_once_in_first_seen_order() -> None:
    stderr = stderr_of(
        TERMINATE, WHAT_FATAL, "info:", MESSAGE, "backtrace:", *FRAMES,
        BARE_FATAL, "info:", MESSAGE, "SYNTHETIC third message", "backtrace:", FRAMES[0],
        TERMINATE, WHAT_FATAL, "info:", MESSAGE, "backtrace:", *FRAMES,
    )
    assert fatal_lines(stderr) == [WHAT_FATAL.strip(), MESSAGE, BARE_FATAL, "SYNTHETIC third message"]


def test_each_line_is_stripped_and_in_printable_ascii() -> None:
    # A line with a character past ASCII (an e with an acute accent) and a tab inside it, and trailing spaces.
    wide = "SYNTHETIC caf" + chr(0xE9) + chr(9) + "message   "
    stderr = stderr_of(WHAT_THROW, "info:", wide, "   SYNTHETIC indented message", "backtrace:")
    lines = fatal_lines(stderr)
    assert lines == [WHAT_THROW.strip(), "SYNTHETIC caf??message", "SYNTHETIC indented message"]
    assert all(line.isascii() and line.isprintable() for line in lines)


def long_line(index: int) -> str:
    """Return a SYNTHETIC message line of exactly 900 characters."""
    head = f"SYNTHETIC long message {index}: "
    return head + "x" * (900 - len(head))


def test_the_lines_hold_at_most_4000_bytes_and_a_line_past_that_is_left_out_with_all_after_it() -> None:
    # The opening line and four long lines take about 3700 bytes with or without line feeds; the fifth would pass
    # 4000, so it is left out, with the short line that would fit after it and the second block.
    longs = [long_line(index) for index in range(5)]
    stderr = stderr_of(BARE_FATAL, *longs, "SYNTHETIC short line that would fit", "backtrace:", *FRAMES,
                       WHAT_THROW, "info:", "SYNTHETIC second message", "backtrace:")
    kept = fatal_lines(stderr)
    assert kept == [BARE_FATAL, *longs[:4]], [len(line) for line in kept]
    assert len("\n".join(kept).encode("ascii")) <= 4000


@pytest.mark.parametrize(
    "stderr",
    ["", sim.NEUTRAL_STDERR, stderr_of(LOG_LINE, "info:", "SYNTHETIC message with no check", "backtrace:", *FRAMES)],
    ids=["empty", "log-only", "no-opening-line"],
)
def test_a_stderr_with_no_fatal_line_gives_none(stderr: str) -> None:
    assert fatal_lines(stderr) == []


# ---------------------------------------------------------------------------
# run_error_text with `fatal` (contract point 4)


@pytest.mark.parametrize("simulator", [True, False], ids=["simulator", "no-simulator"])
def test_the_head_and_the_lines_follow_the_status_sentence_and_come_before_the_stderr(simulator: bool) -> None:
    run = fatal_run()
    text = error_text(run, simulator=simulator, fatal=HEAD)
    prefix = "\n".join([status_of(run, simulator=simulator), HEAD, *FATAL_LINES]) + "\n"
    assert text.startswith(prefix), text
    assert text.endswith(FATAL_STDERR) and len(text) >= len(prefix) + len(FATAL_STDERR), "the stderr follows, whole"


def test_the_head_and_the_lines_come_before_the_simulator_findings() -> None:
    run = with_finding(fatal_run())
    text = error_text(run, findings=FINDINGS_HEAD, fatal=HEAD)
    prefix = "\n".join([status_of(run), HEAD, *FATAL_LINES, FINDINGS_HEAD, FINDING]) + "\n"
    assert text.startswith(prefix), text
    assert text.endswith(FATAL_STDERR) and len(text) >= len(prefix) + len(FATAL_STDERR), "the stderr follows, whole"


@pytest.mark.parametrize("findings", [None, FINDINGS_HEAD], ids=["alone", "with-findings"])
@pytest.mark.parametrize("stderr", ["", sim.NEUTRAL_STDERR], ids=["no-stderr", "no-fatal-line"])
def test_a_run_whose_stderr_holds_no_fatal_line_reads_as_without_the_head(stderr: str, findings: str | None) -> None:
    run = with_finding(fatal_run(stderr))
    assert error_text(run, findings=findings, fatal=HEAD) == error_text(run, findings=findings)


def test_a_fragment_sets_report_is_unchanged() -> None:
    run = fatal_run()
    report = error_text(run, fragments=sim.FRAGMENTS)
    assert error_text(run, fragments=sim.FRAGMENTS, fatal=HEAD) == report and HEAD not in report


# ---------------------------------------------------------------------------
# run_loop's correction of a failed run (contract point 4)


def smoke_fatal_set(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    """Write SMOKE_FATAL_SET, p0-smoke's templates and a SYNTHETIC fatal_head.txt, first on the prompt roots."""
    root = tmp_path / "prompts"
    target = root / SMOKE_FATAL_SET
    target.mkdir(parents=True)
    for source in sorted((PROMPTS_ROOT / "p0-smoke").glob("*.txt")):
        (target / source.name).write_bytes(source.read_bytes())
    (target / f"{TEMPLATE}.txt").write_bytes(SYNTHETIC_TEMPLATE.encode("ascii"))
    monkeypatch.setattr(prompts_module, "default_roots", lambda: (root, PROMPTS_ROOT))
    return SMOKE_FATAL_SET


def fatal_script() -> sim.Script:
    """Return a script whose first attempt run fails with FATAL_STDERR and whose second runs clean."""
    return sim.Script(replies=[sim.REPLY, sim.FIXED_REPLY], references={sim.TARGET: sim.clean_sim_reference()},
                      attempt_runs=[fatal_run(), sim.clean_sim_run()])


def request_stages(trial: Trial) -> list[str]:
    """Return the stage of every request of `trial`, in order."""
    return [request.stage for request in trial.requests or []]


def test_on_a_failed_runs_correction_carries_the_head_and_the_message_before_the_stderr(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data = sim.recipe_data(loop={NAME: True}, prompts=smoke_fatal_set(tmp_path, monkeypatch))
    outcome = sim.run_one(tmp_path, monkeypatch, fatal_script(), data)
    assert sim.stages_of(outcome.trial) == ["S4", "S5"]
    assert request_stages(outcome.trial) == ["generate", "run_loop"]
    prompt = outcome.prompt(1)
    assert error_text(fatal_run(), fatal=HEAD) in prompt, prompt
    assert prompt.index(HEAD) < prompt.index(MESSAGE) < prompt.index(LOG_LINE), "the head and message come first"
    assert prompt.count(MESSAGE) == 2, "once among the fatal lines, once in the whole stderr"


@pytest.mark.parametrize("loop", [{}, {NAME: False}], ids=["absent", "false"])
def test_without_the_key_a_failed_runs_correction_is_as_before(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, loop: Mapping[str, Any]
) -> None:
    data = sim.recipe_data(**({"loop": dict(loop)} if loop else {}))
    outcome = sim.run_one(tmp_path, monkeypatch, fatal_script(), data)
    assert sim.stages_of(outcome.trial) == ["S4", "S5"]
    prompt = outcome.prompt(1)
    assert error_text(fatal_run()) in prompt, prompt
    assert prompt.count(MESSAGE) == 1 and prompt.index(LOG_LINE) < prompt.index(MESSAGE), "the stderr alone"


# ---------------------------------------------------------------------------
# A final test's failure text (contract point 4; tests/core/test_final_test.py)


def final_fatal_run() -> RunResult:
    """Return a SYNTHETIC failed run on the final executor, aborted with FATAL_STDERR."""
    return RunResult(exit_code=ABORT_STATUS, hang=False, stdout="", stderr=FATAL_STDERR,
                     wall_s=PLACEHOLDER_FINAL_WALL_S)


def final_scripts() -> tuple[mismatch.Script, FinalScript]:
    """Return two passing attempts on the trial's executor, a failed final test on the first, and a passing one."""
    script = mismatch.Script(replies=[mismatch.candidate(0), mismatch.candidate(1)],
                             attempts=[mismatch.doubled, mismatch.doubled])
    return script, FinalScript(runs=[final_fatal_run(), mismatch.doubled])


def test_on_a_final_tests_failure_text_carries_the_head_and_the_message_before_the_stderr(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, assets: Path
) -> None:
    name = template_set(assets, FATAL_SET, texts={TEMPLATE: SYNTHETIC_TEMPLATE})
    script, final = final_scripts()
    _, trial = run_final(tmp_path, monkeypatch, script, final, {**mismatch.ON, NAME: True}, prompts=name)
    first, second = trial.attempts
    assert first.final_test is not None and first.final_test.stage_reached == "S4" and not first.final_test.passed
    assert second.final_test is not None and second.final_test.passed
    assert request_stages(trial) == ["generate", "run_loop"]
    prompt = script.requests[1][-1].content
    assert error_text(final_fatal_run(), simulator=False, fatal=HEAD) in prompt, prompt
    assert prompt.index(HEAD) < prompt.index(MESSAGE) < prompt.index(LOG_LINE), "the head and message come first"
    assert prompt.count(MESSAGE) == 2, "once among the fatal lines, once in the whole stderr"


def test_without_the_key_a_final_tests_failure_text_is_as_before(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    script, final = final_scripts()
    _, trial = run_final(tmp_path, monkeypatch, script, final, mismatch.ON)
    assert request_stages(trial) == ["generate", "run_loop"]
    prompt = script.requests[1][-1].content
    assert error_text(final_fatal_run(), simulator=False) in prompt, prompt
    assert prompt.count(MESSAGE) == 1 and prompt.index(LOG_LINE) < prompt.index(MESSAGE), "the stderr alone"


# ---------------------------------------------------------------------------
# The templates (contract point 5)


def item_names() -> list[str]:
    """Return every item id of tt-par-v0 and tt-pairs-v0."""
    names: set[str] = set()
    for suite in ("tt-par-v0", "tt-pairs-v0"):
        data = yaml.safe_load((REPO / "assets" / "bench" / f"{suite}.yaml").read_text(encoding="utf-8"))
        names.update(data["items"])
    return sorted(names)


def template_bytes(prompts: str) -> str:
    """Return template set `prompts`' fatal_head.txt as ASCII text; fail the test clearly while it is missing."""
    path = PROMPTS_ROOT / prompts / f"{TEMPLATE}.txt"
    if not path.is_file():
        pytest.fail(f"{path.relative_to(REPO).as_posix()} is missing; loop.{NAME} adds it")
    raw = path.read_bytes()
    assert raw.isascii(), f"{path} is not plain ASCII"
    return raw.decode("ascii")


@pytest.mark.parametrize("prompts", TEMPLATE_SETS)
def test_each_set_holds_a_one_line_fatal_head_txt_rendering_with_no_field(prompts: str) -> None:
    text = template_bytes(prompts)
    assert "$" not in text, "the template has no field"
    assert len(text.splitlines()) == 1 and text.strip(), f"{prompts}/{TEMPLATE}.txt is not one line: {text!r}"
    assert render(prompts, TEMPLATE, {}) == text


@pytest.mark.parametrize("prompts", TEMPLATE_SETS)
def test_each_template_says_tt_metals_own_error_message_follows(prompts: str) -> None:
    flat = " ".join(template_bytes(prompts).split()).lower()
    for words in ("tt-metal", "error", "message"):
        assert words in flat, f"{words!r} missing from {prompts}/{TEMPLATE}.txt: {flat}"


@pytest.mark.parametrize("prompts", TEMPLATE_SETS)
def test_each_template_names_no_item(prompts: str) -> None:
    text = template_bytes(prompts)
    named = [name for name in item_names() if name in text]
    assert named == [], f"{prompts}/{TEMPLATE}.txt names {named}"
