"""Tests for task P17.80's loop.missing_file_followup: a follow-up for the files a reply left out.

Bible: Project Recipes (Notes, the Loop opt-ins bullet), Harness Contract (the
missing-file build error), Result Record (Request.stage), Component
Interfaces, Design Principles 3 and 4, Agent Rules 1, 4, and 5.
plans/p17-portable.md, task P17.80 (plans/runs/2026-11-30-improvement-plan.md,
step 2): in the tt-par trials of sweep22 and sweep23 many attempts were lost to
a reply that left an expected file out, each answered by a full correction
prompt that shows the model its partial files and asks for every file again.

The contract these tests fix:

1. lassi.core.recipe LOOP_OPT_INS gains the bool missing_file_followup.
   Absent it adds nothing to the resolved recipe, so committed recipes keep
   their recipe hashes; set, true or false, it enters the hash; a null, an
   int, or a string is refused at load naming loop.missing_file_followup;
   set true it is refused at load under faithful: true.
2. The runner refuses it set true, before any directory exists, with a
   fragment prompt set and with a template set whose missing_file.txt is
   missing or does not render with its one field, files. lassi.core.stages
   names the key MISSING_FILE_FOLLOWUP, the template MISSING_FILE_PROMPT
   ("missing_file", fields MISSING_FILE_FIELDS, ("files",), an entry of
   FEEDBACK_TEMPLATES), the request stage FOLLOWUP ("followup"), and the
   warning code FOLLOWUP_IGNORED_FILE ("followup-ignored-file").
3. Under the key, when compile_loop would correct an attempt whose only
   error-severity diagnostics are missing-file errors (S1, with at least one
   file), the request that made it was not itself a follow-up, and no restart
   is due, it sends a follow-up in place of the correction: three messages,
   the attempt's own prompt (user, read back from the text store), its reply
   (assistant), and missing_file.txt filled with the missing paths in the
   order of their diagnostics (user), recorded under stage followup. The
   reply is read as generate reads one (extract.unfenced_file_lines
   honored); a file at a missing path is taken, and any other file is dropped
   with one parse-stage followup-ignored-file warning naming it. The new
   attempt holds the previous files plus the taken ones, a missing-file error
   per path still missing, the reply's other parse errors, its diff from the
   previous files, and S1 when it holds a file and every error is
   missing-file, else S0; compile_loop then builds or corrects it as any
   attempt. A follow-up counts toward the one correction cap, and a request
   past the model's context ends the trial at context-exceeded with no
   attempt appended. Any other error is corrected as before, the attempt a
   follow-up made is never followed up again, and without the key nothing
   changes.
4. missing_file.txt lies in tt-host-v0, tt-host-v1, tt-host-v2, tt-kh-v0, and
   tt-kh-v1, with the field files, in words that name no item: the reply left
   those files out; return each of them, complete, in the FILE block form, and
   nothing else.

One reading the tests make of point 3: "comma-separated" is the separator
", ", the one the target_files field of every prompt uses.

The runs use tests/core/test_template_context.py's fakes on a SYNTHETIC
one-item suite written here whose target has three files, so that a reply can
leave two of them out. The suite, sources, replies, arrays, and template
texts are SYNTHETIC: the fake toolchain compiles nothing and the scripted
executor starts no process. No value here is a measurement.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest
import yaml
from test_template_context import (
    CPP,
    ERROR,
    FAKE_COMMIT,
    INPUTS,
    ITEM,
    OUTPUT,
    PROMPTS,
    RECIPE_HASHES,
    REFERENCE_TEXT,
    REPO,
    SEED,
    SOURCE_TEXT,
    SUITE,
    TOLERANCE,
    TT,
    Script,
    crashed,
    doubled,
    load,
    make_assets,
    recipe_data,
    refused,
    run,
    template_set,
    write_tree,
)

from lassi.bench import Direction
from lassi.core import fragments
from lassi.core import runner as runner_module
from lassi.core import stages as stages_module
from lassi.core.files import render_file_blocks
from lassi.core.interfaces import ContextExceeded, Message
from lassi.core.recipe import LOOP_OPT_INS, RecipeError, load_recipe
from lassi.core.record import Attempt, Diagnostic, Request, Trial, unified_diff
from lassi.core.stages import diagnostic_line
from lassi.core.store import TextStore
from lassi.prompts import render

NAME = "missing_file_followup"
KEY = f"loop.{NAME}"
TEMPLATE = "missing_file"
FIELDS = ("files",)
FOLLOWUP = "followup"
IGNORED = "followup-ignored-file"
MISSING_FILE = "missing-file"
GENERATE, COMPILE_LOOP, RUN_LOOP, RESTART = "generate", "compile_loop", "run_loop", "restart"
TEMPLATE_SETS = ("tt-host-v0", "tt-host-v1", "tt-host-v2", "tt-kh-v0", "tt-kh-v1")
PROMPTS_ROOT = REPO / "assets" / "prompts"
ON = {NAME: True}

# The SYNTHETIC target's three files, in manifest order. Missing files are listed in this order, which is not sorted
# order, so a follow-up that sorted them would read "reader.cpp, writer.cpp" and fail.
MAIN, WRITER, READER = f"{ITEM}.cpp", "writer.cpp", "reader.cpp"
TARGET_FILES = (MAIN, WRITER, READER)
# A file no target lists.
NOTES = "notes.h"
# The template set the loop runs use: tt-host-v0's templates plus a SYNTHETIC missing_file.txt, whose words are not
# the repository's template.
FOLLOWUP_SET = "tt-host-v0-followup"
SYNTHETIC_TEMPLATE = "SYNTHETIC follow-up: your last reply left out $files; return each of them in full.\n"

# A SYNTHETIC fragment set holding every key generate and compile_loop read for cpp -> tt.
FRAGMENT_SET = "syn-followup-fragments"
FRAGMENTS = {
    fragments.fragment_key(key, Direction(CPP, TT)): f"<{key}>"
    for key in (*fragments.GENERATE_KEYS, *fragments.CORRECT_KEYS)
}


# ---------------------------------------------------------------------------
# The SYNTHETIC suite, replies, and fixtures


def write_suite(base: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Write the one-item manifest, whose tt version has TARGET_FILES, and its sources; return the bench root."""
    languages = {
        CPP: {"dir": "src/cpp", "files": [MAIN]},
        TT: {"dir": "src/tt", "files": list(TARGET_FILES)},
    }
    item = {"split": "eval", "seed": SEED, "inputs": [dict(spec) for spec in INPUTS], "outputs": [OUTPUT],
            "tolerance": TOLERANCE, "languages": languages}
    data = {"suite": SUITE, "repo": "https://example.invalid/missing-file-followup", "commit": FAKE_COMMIT,
            "items": {ITEM: item}}
    manifests = base / "manifests"
    manifests.mkdir(parents=True)
    (manifests / f"{SUITE}.yaml").write_bytes(yaml.safe_dump(data, sort_keys=False).encode("ascii"))
    monkeypatch.setattr(runner_module, "BENCH_DIR", manifests)
    root = base / "bench"
    texts = {f"src/cpp/{MAIN}": SOURCE_TEXT, f"src/tt/{MAIN}": REFERENCE_TEXT}
    texts.update({f"src/tt/{path}": f"// SYNTHETIC reference part {path}\n" for path in (WRITER, READER)})
    for path, text in texts.items():
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        (root / path).write_bytes(text.encode("ascii"))
    return root


def body(path: str, number: int) -> str:
    """Return the SYNTHETIC text of file `path` in reply `number`, so each reply's files differ."""
    return f"// SYNTHETIC {path} of reply {number}\n"


def files_of(number: int, *paths: str) -> dict[str, str]:
    """Return reply `number`'s files at `paths`."""
    return {path: body(path, number) for path in paths}


def reply(number: int, *paths: str) -> str:
    """Return a SYNTHETIC reply: one FILE block for each of `paths`."""
    return render_file_blocks(files_of(number, *paths))


# A complete reply whose main file the fake toolchain refuses to build (a compile error, not a missing file).
BROKEN = render_file_blocks({**files_of(0, *TARGET_FILES), MAIN: body(MAIN, 0) + f"{ERROR}SYNTHETIC build error\n"})
# A reply with the main file and a block whose path the parser refuses, so the attempt is S0 beside its missing files.
BAD_PATH = reply(0, MAIN) + f"\n```cpp\n// FILE: /abs/{WRITER}\n{body(WRITER, 0)}```\n"
# A reply with no file block at all: only missing-file errors, but no file, so the attempt is S0.
NO_FILE = "SYNTHETIC prose with no file block.\n"


@pytest.fixture(autouse=True)
def clean_environment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Unset the gate variables a test could inherit, and point TMPDIR at a test directory."""
    for name in ("LASSI_RUNS_ROOT", "LASSI_SCRATCH", "LASSI_TOOLCHAINS"):
        monkeypatch.delenv(name, raising=False)
    (tmp_path / "scratch" / "tmp").mkdir(parents=True)
    monkeypatch.setenv("TMPDIR", str(tmp_path / "scratch" / "tmp"))


@pytest.fixture
def base(tmp_path: Path) -> Path:
    """Return the directory every run of a test writes under."""
    return tmp_path / "scratch"


@pytest.fixture
def assets(base: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Return the temporary assets root with a copy of tt-host-v0 (test_template_context.make_assets)."""
    return make_assets(base, monkeypatch)


@pytest.fixture
def bench(base: Path, monkeypatch: pytest.MonkeyPatch, assets: Path) -> Path:
    """Return the bench root of the SYNTHETIC three-file suite, with the assets root in place."""
    return write_suite(base, monkeypatch)


@pytest.fixture
def followup_set(assets: Path) -> str:
    """Return FOLLOWUP_SET, written under the assets root with the SYNTHETIC missing_file.txt."""
    return template_set(assets, FOLLOWUP_SET, texts={TEMPLATE: SYNTHETIC_TEMPLATE})


def followup_recipe(loop: Mapping[str, Any], **changes: Any) -> dict[str, Any]:
    """Return test_template_context's cpp -> tt recipe on FOLLOWUP_SET with `loop` as its whole loop section."""
    return recipe_data(**{"loop": dict(loop), "prompts": FOLLOWUP_SET, **changes})


def run_followup(
    base: Path, bench: Path, script: Script, loop: Mapping[str, Any], name: str, **changes: Any
) -> tuple[Path, Trial]:
    """Run followup_recipe(`loop`, **`changes`) as <base>/<name>.yaml; return the run directory and its trial."""
    return run(base, bench, script, followup_recipe(loop, **changes), name)


def followup_text(missing: Sequence[str], prompts: str = FOLLOWUP_SET) -> str:
    """Return template set `prompts`' missing_file.txt filled with `missing`, comma-separated."""
    return render(prompts, TEMPLATE, {"files": ", ".join(missing)})


def stages_of(trial: Trial) -> list[str]:
    """Return the stage of every request of `trial`, in order."""
    return [request.stage for request in trial.requests or []]


def rungs(trial: Trial) -> list[str]:
    """Return the stage each attempt of `trial` reached, in order."""
    return [attempt.stage_reached for attempt in trial.attempts]


def codes(attempt: Attempt) -> list[str]:
    """Return the code of every diagnostic of `attempt`, in order."""
    return [item.code for item in attempt.diagnostics]


def missing_paths(attempt: Attempt) -> list[str | None]:
    """Return the file of each missing-file diagnostic of `attempt`, in order."""
    return [item.file for item in attempt.diagnostics if item.code == MISSING_FILE]


def ignored(attempt: Attempt) -> list[Diagnostic]:
    """Return the followup-ignored-file diagnostics of `attempt`."""
    return [item for item in attempt.diagnostics if item.code == IGNORED]


def sent(request: Sequence[Message]) -> list[tuple[str, str]]:
    """Return the role and text of each message the backend got in one request."""
    return [(message.role, message.content) for message in request]


def stored(run_dir: Path, request: Request) -> list[tuple[str, str]]:
    """Return the role and stored text of each message a recorded request holds."""
    store = TextStore(run_dir)
    return [(message.role, store.get(message.ref)) for message in request.messages]


def prompt_text(run_dir: Path, attempt: Attempt) -> str:
    """Return the prompt `attempt` keeps, from the run's text store."""
    assert attempt.prompt_ref is not None, f"attempt {attempt.index} kept no prompt"
    return TextStore(run_dir).get(attempt.prompt_ref)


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


def test_absent_the_key_adds_nothing(base: Path) -> None:
    recipe = load(base, recipe_data(loop={}))
    assert recipe.data["loop"] == {"max_corrections": 10}
    assert NAME not in recipe.canonical_yaml


@pytest.mark.parametrize("path", sorted(RECIPE_HASHES))
def test_a_committed_recipe_without_the_key_keeps_its_recipe_hash(path: str) -> None:
    recipe = load_recipe(REPO / path)
    assert NAME not in recipe.data["loop"]
    assert recipe.recipe_hash == RECIPE_HASHES[path]


def test_set_the_key_enters_the_hash(base: Path) -> None:
    hashes = set()
    for label, loop in (("plain", {}), ("on", {NAME: True}), ("off", {NAME: False})):
        (base / label).mkdir(parents=True)
        recipe = load(base / label, recipe_data(loop=loop))
        assert recipe.data["loop"] == {"max_corrections": 10, **loop}
        hashes.add(recipe.recipe_hash)
    assert len(hashes) == 3, "a key that is set, true or false, enters the hash"


@pytest.mark.parametrize("value", [None, 1, "true"], ids=repr)
def test_a_value_that_is_not_a_bool_is_refused_naming_the_key(base: Path, value: Any) -> None:
    with pytest.raises(RecipeError) as caught:
        load(base, recipe_data(loop={NAME: value}))
    message = str(caught.value)
    assert KEY in message and f"unknown key {KEY}" not in message, message


def test_true_is_refused_under_faithful_and_false_loads(base: Path) -> None:
    with pytest.raises(RecipeError) as caught:
        load(base, recipe_data(loop={NAME: True}, faithful=True))
    message = str(caught.value)
    assert KEY in message and "faithful: true" in message and f"unknown key {KEY}" not in message, message
    assert load(base, recipe_data(loop={NAME: False}, faithful=True), "control").data["loop"][NAME] is False


# ---------------------------------------------------------------------------
# The names in lassi.core.stages and the runner's refusals (contract point 2)


def test_the_stages_name_the_key_its_template_its_request_stage_and_its_warning() -> None:
    assert stage_name("MISSING_FILE_FOLLOWUP") == NAME
    assert stage_name("MISSING_FILE_PROMPT") == TEMPLATE
    assert stage_name("MISSING_FILE_FIELDS") == FIELDS
    assert stage_name("FOLLOWUP") == FOLLOWUP
    assert stage_name("FOLLOWUP_IGNORED_FILE") == IGNORED
    assert stage_name("FEEDBACK_TEMPLATES").get(NAME) == {TEMPLATE: FIELDS}


def test_the_runner_refuses_the_key_with_a_fragment_prompt_set(base: Path, bench: Path, assets: Path) -> None:
    write_tree(assets / "prompts" / FRAGMENT_SET, FRAGMENTS)
    data = followup_recipe(ON, prompts=FRAGMENT_SET, stages=[GENERATE, COMPILE_LOOP])
    data.pop("oracle")
    message = refused(base, bench, data)
    assert KEY in message and "fragment" in message, message


@pytest.mark.parametrize(
    "texts", [None, {TEMPLATE: "SYNTHETIC: $files and $unfilled_field\n"}], ids=["lacking", "with-another-field"]
)
def test_the_runner_refuses_the_key_with_a_template_set_whose_missing_file_txt_does_not_render(
    base: Path, bench: Path, assets: Path, texts: Mapping[str, str] | None
) -> None:
    name = template_set(assets, "tt-host-v0-no-followup", drop=[] if texts else [TEMPLATE], texts=texts)
    message = refused(base, bench, followup_recipe(ON, prompts=name))
    assert KEY in message and f"{TEMPLATE}.txt" in message, message


# ---------------------------------------------------------------------------
# The follow-up (contract point 3)


def test_on_a_reply_missing_files_gets_a_followup_of_three_messages(
    base: Path, bench: Path, followup_set: str
) -> None:
    partial = reply(0, MAIN)
    script = Script(replies=[partial, reply(1, WRITER, READER)], attempts=[doubled])
    run_dir, trial = run_followup(base, bench, script, ON, "taken")
    assert stages_of(trial) == [GENERATE, FOLLOWUP]
    first, second = trial.attempts
    assert first.stage_reached == "S1" and missing_paths(first) == [WRITER, READER]
    asked = followup_text([WRITER, READER])
    first_prompt = prompt_text(run_dir, first)
    assert sent(script.requests[0]) == [("user", first_prompt)], "precondition: generate sends one user message"
    expected = [("user", first_prompt), ("assistant", partial), ("user", asked)]
    assert sent(script.requests[1]) == expected, "the attempt's prompt, its reply, then the filled template"
    request = (trial.requests or [])[1]
    assert request.attempt_index == 1 and stored(run_dir, request) == expected
    assert first.response_text == partial
    assert second.index == 1 and prompt_text(run_dir, second) == asked, "its prompt_ref is the follow-up message"
    assert second.files == {**files_of(0, MAIN), **files_of(1, WRITER, READER)}
    assert second.diff_from_previous == unified_diff(first.files, second.files)
    assert second.stage_reached == "S5" and missing_paths(second) == [] and ignored(second) == []
    assert trial.final.end_reason is None and trial.final.corrections == 1 and trial.final.alignment == 1.0
    assert script.replies == [] and script.attempts == []


def test_on_the_followup_carries_the_repository_template(base: Path, bench: Path) -> None:
    script = Script(replies=[reply(0, MAIN), reply(1, WRITER, READER)], attempts=[doubled])
    _, trial = run_followup(base, bench, script, ON, "repository", prompts=PROMPTS)
    assert stages_of(trial) == [GENERATE, FOLLOWUP]
    assert script.requests[1][-1].content == followup_text([WRITER, READER], PROMPTS)


def test_on_a_followup_reply_file_at_a_present_or_unlisted_path_is_dropped_with_a_warning(
    base: Path, bench: Path, followup_set: str
) -> None:
    script = Script(replies=[reply(0, MAIN), reply(1, MAIN, WRITER, READER, NOTES)], attempts=[doubled])
    _, trial = run_followup(base, bench, script, ON, "dropped")
    assert stages_of(trial) == [GENERATE, FOLLOWUP]
    second = trial.attempts[1]
    assert second.files == {**files_of(0, MAIN), **files_of(1, WRITER, READER)}, "only the missing paths are taken"
    warnings = ignored(second)
    assert [(item.stage, item.severity) for item in warnings] == [("parse", "warning")] * 2, warnings
    for path in (MAIN, NOTES):
        naming = [item for item in warnings if item.file == path or path in item.message]
        assert len(naming) == 1, f"one followup-ignored-file warning names {path}: {warnings}"
    assert second.stage_reached == "S5", "a warning changes no rung"


def test_on_a_followup_reply_is_read_with_unfenced_file_lines_when_the_recipe_allows_them(
    base: Path, bench: Path, followup_set: str
) -> None:
    unfenced = "".join(f"// FILE: {path}\n{body(path, 1)}" for path in (WRITER, READER))
    script = Script(replies=[reply(0, MAIN), unfenced], attempts=[doubled])
    _, trial = run_followup(base, bench, script, ON, "unfenced", extract={"unfenced_file_lines": True})
    assert stages_of(trial) == [GENERATE, FOLLOWUP]
    assert trial.attempts[1].files == {**files_of(0, MAIN), **files_of(1, WRITER, READER)}
    assert trial.attempts[1].stage_reached == "S5"


def test_on_a_followup_still_missing_a_file_gets_the_ordinary_correction(
    base: Path, bench: Path, followup_set: str
) -> None:
    script = Script(replies=[reply(0, MAIN), reply(1, READER), reply(2, *TARGET_FILES)], attempts=[doubled])
    _, trial = run_followup(base, bench, script, ON, "still-missing")
    assert stages_of(trial) == [GENERATE, FOLLOWUP, COMPILE_LOOP], "never a second follow-up in a row"
    assert rungs(trial) == ["S1", "S1", "S5"]
    second = trial.attempts[1]
    assert second.files == {**files_of(0, MAIN), **files_of(1, READER)}
    assert missing_paths(second) == [WRITER]
    assert [item.code for item in second.diagnostics if item.severity == "error"] == [MISSING_FILE]
    correction = script.requests[2]
    assert [message.role for message in correction] == ["user"], "the ordinary correction is one user message"
    (missing,) = [item for item in second.diagnostics if item.code == MISSING_FILE]
    assert diagnostic_line(missing) in correction[0].content
    assert trial.final.end_reason is None and trial.final.corrections == 2


def test_on_a_followup_reply_with_another_parse_error_is_s0_and_gets_the_ordinary_correction(
    base: Path, bench: Path, followup_set: str
) -> None:
    unclosed = reply(1, READER) + f"\n```cpp\n// FILE: {WRITER}\n{body(WRITER, 1)}"
    script = Script(replies=[reply(0, MAIN), unclosed, reply(2, *TARGET_FILES)], attempts=[doubled])
    _, trial = run_followup(base, bench, script, ON, "unclosed")
    assert stages_of(trial) == [GENERATE, FOLLOWUP, COMPILE_LOOP]
    second = trial.attempts[1]
    assert second.stage_reached == "S0" and "unclosed-block" in codes(second), second.diagnostics
    assert second.files == {**files_of(0, MAIN), **files_of(1, READER)}
    assert trial.attempts[2].stage_reached == "S5"


def test_on_an_ordinary_correction_missing_files_again_is_followed_up(
    base: Path, bench: Path, followup_set: str
) -> None:
    # Attempt 1, a follow-up's, still misses writer.cpp, so compile_loop corrects it; that correction's reply misses
    # both again, and since a correction made attempt 2, attempt 2 gets a follow-up of its own prompt and reply.
    again = reply(2, MAIN)
    replies = [reply(0, MAIN), reply(1, READER), again, reply(3, WRITER, READER)]
    script = Script(replies=replies, attempts=[doubled])
    run_dir, trial = run_followup(base, bench, script, ON, "again")
    assert stages_of(trial) == [GENERATE, FOLLOWUP, COMPILE_LOOP, FOLLOWUP]
    assert rungs(trial) == ["S1", "S1", "S1", "S5"]
    third = trial.attempts[2]
    expected = [("user", prompt_text(run_dir, third)), ("assistant", again), ("user", followup_text([WRITER, READER]))]
    assert sent(script.requests[3]) == expected
    assert sent(script.requests[2])[0][1] == expected[0][1], "the attempt's own prompt: compile_loop's correction"
    assert trial.attempts[3].files == {**files_of(2, MAIN), **files_of(3, WRITER, READER)}


@pytest.mark.parametrize("first", [BROKEN, BAD_PATH, NO_FILE], ids=["compile-error", "bad-path", "no-file"])
def test_on_an_attempt_with_any_other_error_gets_the_ordinary_correction(
    base: Path, bench: Path, followup_set: str, first: str
) -> None:
    script = Script(replies=[first, reply(1, *TARGET_FILES)], attempts=[doubled])
    _, trial = run_followup(base, bench, script, ON, "other-error")
    assert stages_of(trial) == [GENERATE, COMPILE_LOOP]
    assert [message.role for message in script.requests[1]] == ["user"]
    assert trial.attempts[1].stage_reached == "S5" and trial.final.end_reason is None


def test_on_a_restart_due_replaces_the_followup(base: Path, bench: Path, followup_set: str) -> None:
    # Attempt 0 does not build; its correction's reply misses files, and with restart_after 1 that one failed
    # correction makes a restart due, which comes in place of the follow-up.
    script = Script(replies=[BROKEN, reply(1, MAIN), reply(2, *TARGET_FILES)], attempts=[doubled])
    _, trial = run_followup(base, bench, script, {**ON, "restart_after": 1}, "restart")
    assert stages_of(trial) == [GENERATE, COMPILE_LOOP, RESTART]
    assert rungs(trial) == ["S1", "S1", "S5"]


def test_on_a_run_corrections_reply_missing_files_is_followed_up(
    base: Path, bench: Path, followup_set: str
) -> None:
    partial = reply(1, MAIN)
    script = Script(replies=[reply(0, *TARGET_FILES), partial, reply(2, WRITER, READER)], attempts=[crashed, doubled])
    run_dir, trial = run_followup(base, bench, script, ON, "after-run")
    assert stages_of(trial) == [GENERATE, RUN_LOOP, FOLLOWUP]
    assert rungs(trial) == ["S4", "S1", "S5"]
    expected = [("user", prompt_text(run_dir, trial.attempts[1])), ("assistant", partial),
                ("user", followup_text([WRITER, READER]))]
    assert sent(script.requests[2]) == expected
    assert trial.attempts[2].files == {**files_of(1, MAIN), **files_of(2, WRITER, READER)}


def test_on_the_followup_counts_toward_the_cap(base: Path, bench: Path, followup_set: str) -> None:
    script = Script(replies=[reply(0, MAIN), reply(1, READER)], attempts=[])
    _, trial = run_followup(base, bench, script, {**ON, "max_corrections": 1}, "cap-one")
    assert stages_of(trial) == [GENERATE, FOLLOWUP]
    assert rungs(trial) == ["S1", "S1"]
    reason = trial.final.end_reason
    assert reason is not None and reason.code == "correction-cap", reason
    assert trial.final.corrections == 1 and len(script.requests) == 2


def test_on_at_a_cap_of_zero_no_followup_is_sent(base: Path, bench: Path, followup_set: str) -> None:
    script = Script(replies=[reply(0, MAIN)], attempts=[])
    _, trial = run_followup(base, bench, script, {**ON, "max_corrections": 0}, "cap-zero")
    assert stages_of(trial) == [GENERATE] and len(script.requests) == 1
    reason = trial.final.end_reason
    assert reason is not None and reason.code == "correction-cap", reason


def test_on_a_followup_past_the_context_ends_the_trial_with_no_attempt(
    base: Path, bench: Path, followup_set: str
) -> None:
    refusal = ContextExceeded(prompt_tokens=9000, max_tokens=4096, context=8192)
    script = Script(replies=[reply(0, MAIN), refusal], attempts=[])
    _, trial = run_followup(base, bench, script, ON, "context")
    assert len(script.requests) == 2
    assert [message.role for message in script.requests[1]] == ["user", "assistant", "user"], "it was the follow-up"
    reason = trial.final.end_reason
    assert reason is not None and reason.code == "context-exceeded", reason
    assert len(trial.attempts) == 1 and stages_of(trial) == [GENERATE]


@pytest.mark.parametrize("loop", [{}, {NAME: False}], ids=["absent", "false"])
def test_without_the_key_a_missing_file_gets_the_ordinary_correction(
    base: Path, bench: Path, followup_set: str, loop: Mapping[str, Any]
) -> None:
    script = Script(replies=[reply(0, MAIN), reply(1, *TARGET_FILES)], attempts=[doubled])
    _, trial = run_followup(base, bench, script, loop, "off")
    assert stages_of(trial) == [GENERATE, COMPILE_LOOP]
    first, second = trial.attempts
    correction = script.requests[1]
    assert [message.role for message in correction] == ["user"]
    for missing in [item for item in first.diagnostics if item.code == MISSING_FILE]:
        assert diagnostic_line(missing) in correction[0].content
    assert SYNTHETIC_TEMPLATE.split("$", 1)[0] not in correction[0].content, "the template is unread"
    assert second.files == files_of(1, *TARGET_FILES) and second.stage_reached == "S5"


# ---------------------------------------------------------------------------
# The templates (contract point 4)


def template_bytes(prompts: str) -> str:
    """Return template set `prompts`' missing_file.txt as ASCII text; fail the test clearly while it is missing."""
    path = PROMPTS_ROOT / prompts / f"{TEMPLATE}.txt"
    if not path.is_file():
        pytest.fail(f"{path.relative_to(REPO).as_posix()} is missing; loop.{NAME} adds it")
    raw = path.read_bytes()
    assert raw.isascii(), f"{path} is not plain ASCII"
    return raw.decode("ascii")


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


_PLACEHOLDER = re.compile(r"\$(?:\{(\w+)\}|(\w+))")


@pytest.mark.parametrize("prompts", TEMPLATE_SETS)
def test_each_set_holds_missing_file_txt_rendering_with_files_alone(prompts: str) -> None:
    text = template_bytes(prompts)
    fields = {braced or bare for braced, bare in _PLACEHOLDER.findall(text)}
    assert fields == set(FIELDS), f"{prompts}/{TEMPLATE}.txt has the fields {sorted(fields)}"
    rendered = render(prompts, TEMPLATE, {"files": "SYNTHETIC_A.cpp, SYNTHETIC_B.cpp"})
    assert "SYNTHETIC_A.cpp, SYNTHETIC_B.cpp" in rendered


@pytest.mark.parametrize("prompts", TEMPLATE_SETS)
def test_each_template_asks_for_the_left_out_files_complete_and_nothing_else(prompts: str) -> None:
    flat = " ".join(template_bytes(prompts).split()).lower()
    assert re.search(r"\bleft\b.*?\bout\b", flat), f"{prompts}/{TEMPLATE}.txt does not say the files were left out"
    for words in ("complete", "nothing else"):
        assert words in flat, f"{words!r} missing from {prompts}/{TEMPLATE}.txt:\n{flat}"
    assert "// file:" in flat or "file block" in flat, f"{prompts}/{TEMPLATE}.txt does not ask for the FILE form"


@pytest.mark.parametrize("prompts", TEMPLATE_SETS)
def test_each_template_names_no_item(prompts: str) -> None:
    text = template_bytes(prompts)
    named = [name for name in suite_names() if re.search(rf"\b{re.escape(name)}\b", text)]
    assert named == [], f"{prompts}/{TEMPLATE}.txt names {named}"
