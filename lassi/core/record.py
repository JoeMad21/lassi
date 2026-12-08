"""The Result Record: one Trial per run of one bench item, one Attempt per generation.

The same record drives the correction prompt, the metrics, the RL reward, and
the corpus harvest (bible Result Record, Design Principle 2). Every class here
is a frozen, keyword-only dataclass whose field names and order are those of
the bible's Result Record block. Values are checked when a record is built and
a bad value raises ValueError naming the field and the value: every field must
match its type hint (a bool is never a number, an int in a float field is
stored as a float, and a float must be finite), then each class checks its own
rules.

This module also holds the trial naming rule (bible Readability Standards,
Naming), the unified diff between two attempts' files, and strict JSON
conversion for every record class.
"""

from __future__ import annotations

import dataclasses
import difflib
import functools
import json
import math
import re
import types
import typing
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, NamedTuple, NoReturn

from lassi.core.interfaces import Sampling
from lassi.harness.contract import CONTRACT_REASONS

STAGES = ("S0", "S1", "S2", "S3", "S4", "S5")
DIAGNOSTIC_STAGES = ("parse", "verify", "lower", "compile", "jit", "run")
SEVERITIES = ("error", "warning", "note")
TOOLCHAIN_PIN_NAMES = (
    "llvm",
    "polygeist",
    "tt_mlir",
    "tt_metal",
    "ttsim",
    "furiosa_sdk",
    "cuda",
    "nvhpc",
    "rocm",
    "gcc",
    "hipcc",
)
# The device kinds a device section may name and a DeviceRecord records (task P17.2; lassi.core.devices); tenstorrent
# is a Wormhole card named by its /dev/tenstorrent number (task P17.38).
DEVICE_KINDS = ("cpu", "cuda", "rocm", "tenstorrent")
# The run flags RunInfo records, named as the RunResult flags they copy, in field order.
RUN_FLAG_NAMES = ("stdout_truncated", "stderr_truncated", "workdir_incomplete")
# The fixed codes of Final.end_reason: why a trial ended early. baseline-compile and baseline-run end a trial
# before any model call (a reference program did not build, or its run exited nonzero or hung); correction-cap
# means an error remained when loop.max_corrections stopped the correction loop; upstream-crash means that, with
# fixes.execution_gate off, a compiling attempt came past upstream's execution gate when no earlier attempt had run,
# where upstream's notebook raises (it reads run output that was never set). baseline-disagree ends a trial before
# any model call too: the pair's two references disagree past the tolerance the suite manifest declares for the item.
# sim-gap (task P4.6) means a run stopped at a simulator gap (RunResult.sim_gap), a program the simulator cannot run:
# a reference run's gap ends the trial before any model call, and an attempt run's gap ends it right after that
# attempt, unless the same run reported a kernel JIT error, which is corrected first (lassi.core.stages run_stage), or
# the recipe sets loop.correct_on_sim_gap, under which the gap is fed back and only a gap left at the correction cap
# ends the trial, still at sim-gap (OQ-098).
# context-exceeded (task P17.4) means the backend refused a model request whose prompt tokens plus max_tokens pass
# the model's context (lassi.core.interfaces ContextExceeded); nothing was truncated, and every earlier attempt stays.
# Every code is spelled with hyphens; RunResult.sim_gap is a field, not a code.
# SIM_GAP_NOTE (task P17.35; OQ-098) is the code of the run-stage note run_loop puts, under loop.correct_on_sim_gap, on
# each attempt whose run stopped at a simulator gap (lassi.core.stages gap_note; gap_noted reads it). It is spelled as
# the end code sim-gap, but it is a Diagnostic code, not an end reason.
SIM_GAP_NOTE = "sim-gap"
# DEVICE_TIMING_NOTE (task P17.42) is the code of the run-stage note an executor gives a run whose device time it was
# asked for but could not read whole (lassi.executors.tt_profiler): RunInfo.device_timing is then None, never partial.
DEVICE_TIMING_NOTE = "device-timing"
# SPREAD_KEPT (task P17.73) is both an end reason and the code of the run-stage note run_loop puts, under
# loop.spread_correction, on the attempt that passed before a spread correction whose chain ended without a pass:
# that attempt stands (standing_attempt, spread_kept).
SPREAD_KEPT = "spread-kept"
END_REASONS = (
    "baseline-compile",
    "baseline-run",
    "baseline-disagree",
    "correction-cap",
    "upstream-crash",
    "sim-gap",
    "context-exceeded",
    SPREAD_KEPT,
)
# The three guard outcomes of Guards, by field name: what a score reads (lassi.scoring.df_v0 guard_state).
GUARD_OUTCOMES = ("host_compute", "harness_tamper", "oracle_access")
# The codes of Guards.host_compute_not_checked (task P17.14; OQ-028): why host_compute is null. not-built means the
# attempt was never built; no-program means its build gave no program; no-guard means the target language's
# toolchain declares no host_compute_guard (or none is bound), set on every attempt of that target, built or not;
# guard-not-checked means the guard ran and gave null, and its guard-not-checked note on the attempt says why.
NOT_BUILT = "not-built"
NO_PROGRAM = "no-program"
NO_GUARD = "no-guard"
GUARD_NOT_CHECKED = "guard-not-checked"
HOST_COMPUTE_NOT_CHECKED = (NOT_BUILT, NO_PROGRAM, NO_GUARD, GUARD_NOT_CHECKED)
# Why an adversary that keeps a log stopped proposing in a trial (task P16.4; AgentLog.stop): steps and tokens mean
# its budget of model calls or of tokens ran out, context-exceeded that its backend refused a request past the
# model's context (lassi.core.interfaces ContextExceeded), and no-proposal that its model proposed nothing more.
AGENT_STOPS = ("steps", "tokens", "context-exceeded", "no-proposal")

_SHA256 = re.compile(r"[0-9a-f]{64}")
_GIT_OBJECT_ID = re.compile(r"[0-9a-f]{40}|[0-9a-f]{64}")
_SEGMENT = re.compile(r"[A-Za-z0-9][A-Za-z0-9._+-]*")
_DRIVE = re.compile(r"[A-Za-z]:")
_CONTROL = re.compile(r"[\x00-\x1f\x7f]")
_RUN = re.compile(r"run([0-9]{2,})")
_NO_FINAL_NEWLINE = "\\ No newline at end of file\n"


# ---------------------------------------------------------------------------
# Validation helpers


def _fail(owner: str, name: str, value: object, rule: str) -> NoReturn:
    """Raise the ValueError for one bad field value."""
    raise ValueError(f"{owner}.{name} {rule}, got {value!r}")


def _check_choice(owner: str, name: str, value: object, choices: tuple[str, ...]) -> None:
    """Require value to be one of choices."""
    if value not in choices:
        _fail(owner, name, value, f"must be one of {', '.join(choices)}")


def _check_sha256(owner: str, name: str, value: object) -> None:
    """Require value to be 64 lowercase hex characters."""
    if not isinstance(value, str) or not _SHA256.fullmatch(value):
        _fail(owner, name, value, "must be 64 lowercase hex characters")


def _check_non_negative(owner: str, name: str, value: float) -> None:
    """Require a number (an int, or a float such as a wall time) to be zero or more."""
    if value < 0:
        _fail(owner, name, value, "must be >= 0")


def _check_non_empty(owner: str, name: str, value: object) -> None:
    """Require value to be a non-empty string."""
    if not isinstance(value, str) or not value:
        _fail(owner, name, value, "must be a non-empty string")


def _check_utc(owner: str, name: str, value: str) -> None:
    """Require value to be an ISO 8601 time with a UTC offset of zero, such as 2026-09-23T12:34:56+00:00."""
    try:
        moment = datetime.fromisoformat(value)
    except ValueError:
        _fail(owner, name, value, "must be an ISO 8601 time in UTC")
    if moment.utcoffset() != timedelta(0):
        _fail(owner, name, value, "must be an ISO 8601 time in UTC")


def _check_unit(owner: str, name: str, value: float | None) -> None:
    """Require a float value, when set, to lie in [0, 1]."""
    if value is not None and not 0.0 <= value <= 1.0:
        _fail(owner, name, value, "must be in [0, 1]")


def _check_relative_path(owner: str, name: str, path: str) -> None:
    """Require a relative POSIX path with no drive, backslash, control character, or empty or '..' segment."""
    if "\\" in path or _DRIVE.match(path) or _CONTROL.search(path):
        _fail(owner, name, path, "must be a POSIX path with no drive, backslash, or control character")
    segments = path.split("/")
    if "" in segments or ".." in segments:
        _fail(owner, name, path, "must be a relative path with no empty or '..' segment")


# ---------------------------------------------------------------------------
# Field types


def _convert(hint: Any, value: Any, where: str, build: Callable[[type, Any, str], Any]) -> Any:
    """Return `value` as the type `hint` names, or raise ValueError naming `where` and the value.

    `X | None`, `list[X]`, and `dict[str, X]` are handled here, and a record
    class is handed to `build`. Lists and dicts come back as new containers.
    """
    origin = typing.get_origin(hint)
    if origin in (typing.Union, types.UnionType):
        if value is None:
            return None
        (inner,) = [arg for arg in typing.get_args(hint) if arg is not type(None)]
        return _convert(inner, value, where, build)
    if hint is Any:
        return _json_data(value, where)
    if dataclasses.is_dataclass(hint):
        return build(hint, value, where)
    if origin is list:
        if not isinstance(value, list):
            raise ValueError(f"{where}: expected a list, got {value!r}")
        (item_hint,) = typing.get_args(hint)
        return [_convert(item_hint, item, f"{where}[{i}]", build) for i, item in enumerate(value)]
    if origin is dict:
        if not isinstance(value, dict) or not all(isinstance(key, str) for key in value):
            raise ValueError(f"{where}: expected a dict with string keys, got {value!r}")
        _, item_hint = typing.get_args(hint)
        return {key: _convert(item_hint, item, f"{where}[{key!r}]", build) for key, item in value.items()}
    return _scalar(hint, value, where)


def _scalar(hint: Any, value: Any, where: str) -> Any:
    """Check one str, int, float, or bool value; a bool is never a number, and a float must be finite."""
    number = isinstance(value, (int, float)) and not isinstance(value, bool)
    if hint is float and number:
        return _finite_float(value, where)
    if hint is int and number and isinstance(value, int):
        return value
    if hint in (str, bool) and isinstance(value, hint):
        return value
    raise ValueError(f"{where}: expected {getattr(hint, '__name__', hint)}, got {value!r}")


def _json_data(value: Any, where: str) -> Any:
    """Return a copy of plain JSON data: a str-keyed dict, a list, a str, an int, a finite float, a bool, or None.

    A field typed Any holds such data (AdversaryRecord.config, a recipe
    section as resolved); anything else, a NaN or an infinity included,
    raises ValueError naming `where`.
    """
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return _finite_float(value, where)
    if isinstance(value, list):
        return [_json_data(item, f"{where}[{index}]") for index, item in enumerate(value)]
    if isinstance(value, dict) and all(isinstance(key, str) for key in value):
        return {key: _json_data(item, f"{where}[{key!r}]") for key, item in value.items()}
    raise ValueError(f"{where}: expected JSON data (a mapping with string keys, a list, or a scalar), got {value!r}")


def _finite_float(value: int | float, where: str) -> float:
    """Return a number as a float; NaN, infinity, and ints too large for a float raise ValueError."""
    try:
        result = float(value)
    except OverflowError:
        result = math.inf
    if not math.isfinite(result):
        raise ValueError(f"{where}: expected a finite number, got {value!r}")
    return result


def _instance_of(cls: type, value: Any, where: str) -> Any:
    """Return `value` when it is an instance of the record class `cls`; raise ValueError otherwise."""
    if not isinstance(value, cls):
        raise ValueError(f"{where}: expected {cls.__name__}, got {value!r}")
    return value


@functools.lru_cache(maxsize=None)
def _field_hints(cls: type) -> dict[str, Any]:
    """Return the resolved type hint of every field of a record class."""
    return typing.get_type_hints(cls)


def _checked_fields(obj: Any, where: str) -> dict[str, Any]:
    """Return the fields of a dataclass instance, each checked against its type hint, keyed by name."""
    hints = _field_hints(type(obj))
    return {
        spec.name: _convert(hints[spec.name], getattr(obj, spec.name), f"{where}.{spec.name}", _instance_of)
        for spec in dataclasses.fields(obj)
    }


def _check_fields(obj: Any) -> None:
    """Check every field of a record against its type hint and store the checked values.

    An int in a float field is stored as a float, and lists and dicts are
    stored as copies, so a record shares no container with its caller.
    """
    for name, value in _checked_fields(obj, type(obj).__name__).items():
        object.__setattr__(obj, name, value)


# ---------------------------------------------------------------------------
# Record classes


@dataclass(frozen=True, kw_only=True)
class TextRef:
    """A text kept once in the text store: its sha256 and its path under the store root."""

    sha256: str
    path: str

    def __post_init__(self) -> None:
        """Check the hash and that the path is a relative POSIX path inside the store."""
        _check_fields(self)
        _check_sha256("TextRef", "sha256", self.sha256)
        _check_relative_path("TextRef", "path", self.path)


@dataclass(frozen=True, kw_only=True)
class Diagnostic:
    """One parsed toolchain, verifier, or runtime message."""

    stage: str
    severity: str
    code: str | None = None
    file: str | None = None
    line: int | None = None
    column: int | None = None
    message: str

    def __post_init__(self) -> None:
        """Check the field types, then the stage and severity against the bible's lists."""
        _check_fields(self)
        _check_choice("Diagnostic", "stage", self.stage, DIAGNOSTIC_STAGES)
        _check_choice("Diagnostic", "severity", self.severity, SEVERITIES)


@dataclass(frozen=True, kw_only=True)
class DeviceProgram:
    """One program execution as tt-metal's device profiler reported it (task P17.42; cpp_device_perf_report.csv).

    `device_id` is the chip (DEVICE ID), `op_name` the program's name as
    tt-metal gives it ("" for an unnamed one), `call_count` its GLOBAL CALL
    COUNT, `cores` its CORE COUNT, `kernel_cycles` the cycles from the first
    kernel start to the last kernel end over every core and RISC (DEVICE
    KERNEL END CYCLE minus DEVICE KERNEL START CYCLE), `kernel_ns` tt-metal's
    DEVICE KERNEL DURATION [ns] (those cycles at the AICLK it read), and
    `fw_ns` its DEVICE FW DURATION [ns], None when the report left it empty.
    """

    device_id: int
    op_name: str
    call_count: int
    cores: int
    kernel_cycles: int
    kernel_ns: int
    fw_ns: int | None = None

    def __post_init__(self) -> None:
        """Check the field types, that every count is at least 0, and cores and kernel_cycles at least 1."""
        _check_fields(self)
        for name in ("device_id", "call_count", "kernel_ns"):
            _check_non_negative("DeviceProgram", name, getattr(self, name))
        if self.fw_ns is not None:
            _check_non_negative("DeviceProgram", "fw_ns", self.fw_ns)
        for name in ("cores", "kernel_cycles"):
            if getattr(self, name) < 1:
                _fail("DeviceProgram", name, getattr(self, name), "must be >= 1")


@dataclass(frozen=True, kw_only=True)
class DeviceTiming:
    """The device time of one silicon run, from tt-metal's device profiler (task P17.42; plans/spikes/tt-perf.md, (A)).

    `source` names the reader ("tt-metal device profiler"), `build` the
    tt-metal install the run used (the pin's PREFIX_NAME, such as
    tt-metal@5280a9cf-tracy), `arch` and `aiclk_mhz` the first line of
    profile_log_device.csv (ARCH and CHIP_FREQ[MHz], the AICLK in MHz that
    tt-metal read when the device opened), `programs` one DeviceProgram per
    row of cpp_device_perf_report.csv in file order, at least one, and
    `self_reported` whether the program that ran may be model-written: its
    own process writes the files, so a model's program could forge them
    (the spike, Finding 11). The executor sets it True, and the baseline
    clears it for an item's tracked reference. A reading is whole or absent:
    RunInfo.device_timing None means not measured (every ttsim run, every
    silicon run with device_profiler off, and any shortfall, which a
    DEVICE_TIMING_NOTE note names).
    """

    source: str
    build: str
    arch: str
    aiclk_mhz: int
    programs: list[DeviceProgram]
    self_reported: bool

    def __post_init__(self) -> None:
        """Check the field types, the non-empty names, an AICLK of at least 1 MHz, and at least one program."""
        _check_fields(self)
        for name in ("source", "build", "arch"):
            _check_non_empty("DeviceTiming", name, getattr(self, name))
        if self.aiclk_mhz < 1:
            _fail("DeviceTiming", "aiclk_mhz", self.aiclk_mhz, "must be >= 1 (a simulated chip reports 0)")
        if not self.programs:
            _fail("DeviceTiming", "programs", self.programs, "must hold at least one program")


@dataclass(frozen=True, kw_only=True)
class RunInfo:
    """How one run of the built artifact ended; None means not run or not measured.

    `stdout_truncated`, `stderr_truncated`, and `workdir_incomplete` copy the
    RunResult flags of the same names: the executor kept only part of the
    stream, or returned only part of what the run wrote in its workdir. A
    stage that records a run records each flag as a bool, so a run whose
    output was kept whole reads False; None means not recorded, as for a run
    that did not happen or a trial.json written before the flags existed.

    `sim_ub` copies RunResult.sim_ub (task P4.6): True when the simulator
    reported undefined behavior, False when the executor checked and found
    none, and None when not recorded (an executor that reports no finding,
    a run that did not happen, or an older trial.json).

    `outputs` maps each output file the run wrote (its relative POSIX path,
    as RunResult.output_files names it) to the sha256 of its bytes in the
    binary store (lassi.core.store.BlobStore). A stage records it only when
    the recipe's Oracle compares output files (capability
    aligns_output_files); {} means the run wrote no file, and None means not
    recorded, as under any other oracle or in a trial.json written before
    the field existed.

    `device_timing` (task P17.42) is the device time the executor read for
    a silicon run (DeviceTiming); None means not measured, as for every
    ttsim run and in a trial.json written before the field existed. No rate
    is stored here: lassi.analysis.tt_rates derives them, labelled.
    """

    exit_code: int | None = None
    hang: bool | None = None
    sim_ub: bool | None = None
    wall_s: float | None = None
    stdout_ref: TextRef | None = None
    outputs_ref: TextRef | None = None
    stdout_truncated: bool | None = None
    stderr_truncated: bool | None = None
    workdir_incomplete: bool | None = None
    outputs: dict[str, str] | None = None
    device_timing: DeviceTiming | None = None

    def __post_init__(self) -> None:
        """Check the field types, and each output's relative path and sha256; the wall time must be finite."""
        _check_fields(self)
        for path, digest in (self.outputs or {}).items():
            _check_relative_path("RunInfo", "outputs", path)
            _check_sha256("RunInfo", "outputs", digest)


@dataclass(frozen=True, kw_only=True)
class OutputStats:
    """One output array compared with the reference's array of the same name (bible Oracles, binary_io row).

    `name` is the array's name in its lassi_io header (or, for a file that
    could not be read, the file's relative path). pcc, max_abs, and max_ulp
    are the statistics lassi.oracles.binary_io computes; each is None when
    it was not computed (a missing or extra output, a dtype or shape
    mismatch, an unreadable file) or does not apply (max_ulp of an integer
    output). `passed` says whether the output met its threshold, and `note`
    says why it did not, or is None. Every field is required, so a missing
    statistic is never read as not computed.
    """

    name: str
    pcc: float | None
    max_abs: float | None
    max_ulp: int | None
    passed: bool
    note: str | None

    def __post_init__(self) -> None:
        """Check the field types, the name, pcc in [-1, 1], and max_abs and max_ulp at least 0."""
        _check_fields(self)
        _check_non_empty("OutputStats", "name", self.name)
        if self.pcc is not None and not -1.0 <= self.pcc <= 1.0:
            _fail("OutputStats", "pcc", self.pcc, "must be in [-1, 1]")
        if self.max_abs is not None and self.max_abs < 0:
            _fail("OutputStats", "max_abs", self.max_abs, "must be >= 0")
        if self.max_ulp is not None:
            _check_non_negative("OutputStats", "max_ulp", self.max_ulp)
        if self.note is not None:
            _check_non_empty("OutputStats", "note", self.note)


@dataclass(frozen=True, kw_only=True)
class Alignment:
    """Oracle alignment per input and its mean, each in [0, 1], and the oracle's statistics per output.

    `outputs` holds one OutputStats per output from an oracle that compares
    output files (binary_io), and None from any other oracle (stdout_mask)
    or in a trial.json written before the field existed.
    """

    per_input: list[float] = field(default_factory=list)
    mean: float | None = None
    outputs: list[OutputStats] | None = None

    def __post_init__(self) -> None:
        """Check the field types and that every value lies in [0, 1]."""
        _check_fields(self)
        for value in self.per_input:
            _check_unit("Alignment", "per_input", value)
        _check_unit("Alignment", "mean", self.mean)


@dataclass(frozen=True, kw_only=True)
class Profile:
    """Profiler measurements; None means not measured."""

    runtime_s: float | None = None
    avg_power_w: float | None = None
    energy_j: float | None = None

    def __post_init__(self) -> None:
        """Check the field types; every measurement must be finite."""
        _check_fields(self)


@dataclass(frozen=True, kw_only=True)
class Guards:
    """Guard outcomes: host compute, harness tampering, oracle access; None means not checked.

    host_compute_not_checked (task P17.14) is why host_compute is None: one of HOST_COMPUTE_NOT_CHECKED, or None
    when host_compute is set or when the record does not say (an attempt recorded before task P17.14).
    """

    host_compute: bool | None = None
    harness_tamper: bool | None = None
    oracle_access: bool | None = None
    host_compute_not_checked: str | None = None

    def __post_init__(self) -> None:
        """Check that every outcome is a bool or None, and that a reason is a code beside a null host_compute."""
        _check_fields(self)
        reason = self.host_compute_not_checked
        if reason is None:
            return
        _check_choice("Guards", "host_compute_not_checked", reason, HOST_COMPUTE_NOT_CHECKED)
        if self.host_compute is not None:
            _fail("Guards", "host_compute_not_checked", reason, "must be null when host_compute is set")


@dataclass(frozen=True, kw_only=True)
class ScoreBreakdown:
    """Named score components (None when not measured) and the scalar derived from them."""

    components: dict[str, float | None] = field(default_factory=dict)
    scalar: float | None = None

    def __post_init__(self) -> None:
        """Check the field types; every component and the scalar must be finite."""
        _check_fields(self)


@dataclass(frozen=True, kw_only=True)
class RequestMessage:
    """One message of a model request: its chat role and its text in the text store, by reference."""

    role: str
    ref: TextRef

    def __post_init__(self) -> None:
        """Check the field types and that the role is a non-empty string."""
        _check_fields(self)
        _check_non_empty("RequestMessage", "role", self.role)


@dataclass(frozen=True, kw_only=True)
class Request:
    """One model call of a trial, in Trial.requests at position `index`.

    `stage` is the registered name of the stage that sent it (a correction
    names the loop stage that asked for it), or "restart" for a fresh
    generation that loop.restart_after asks in place of a correction
    (lassi.core.stages RESTART; task P17.25), whichever loop asked for it;
    its attempt's prompt_ref is attempt 0's. It is "followup" for a
    follow-up that loop.missing_file_followup asks for an attempt's missing
    files (lassi.core.stages FOLLOWUP; task P17.80): its messages are that
    attempt's prompt, its reply (role assistant), and the follow-up.
    `attempt_index` is the attempt
    the reply became, and None for a request whose reply fills Trial.context.
    `messages` holds every message sent, in order, system messages included,
    each by text-store reference; `reply_ref` is the reply as kept, each lone
    surrogate replaced by U+FFFD. `diagnostics` holds what was noted about a
    reply that no attempt carries, such as a context reply's `invalid-text`
    warning, or the note of a request whose prompt carried documentation
    passages (`retrieved`, task P17.22) or a context pack's declarations
    (`looked-up`, task P17.26). Every field but `diagnostics` is required, so
    a missing value is never read as a context request or an empty call.
    """

    index: int
    stage: str
    attempt_index: int | None
    messages: list[RequestMessage]
    reply_ref: TextRef
    diagnostics: list[Diagnostic] = field(default_factory=list)

    def __post_init__(self) -> None:
        """Check the field types, the indexes, the stage name, and that at least one message was sent."""
        _check_fields(self)
        _check_non_negative("Request", "index", self.index)
        _check_non_empty("Request", "stage", self.stage)
        if self.attempt_index is not None:
            _check_non_negative("Request", "attempt_index", self.attempt_index)
        if not self.messages:
            _fail("Request", "messages", self.messages, "must hold at least one message")


@dataclass(frozen=True, kw_only=True)
class FinalTest:
    """An attempt's final test on the recipe's final executor (task P17.55; lassi.core.stages, run_loop).

    run_loop gives one to an attempt whose run passed the oracle on the
    trial's executor (ttsim, a simulator, for a TT target): the attempt's
    files are built once more, in their own directory, and run once on the
    final executor (the Wormhole cards through tt_silicon) on the same
    held-out inputs. `executor` is that executor's registered name and
    `device` its device() line, the one that names the run's device (Agent
    Rule 2), None when it names none. `stage_reached` is the stage that run
    reaches (S5 clean, S4 a failed run, S1 a kernel JIT error, or S1 when the
    rebuild gave no program), `diagnostics` what the rebuild and the run
    noted (a run-error, an oracle mismatch, a device-timing note), `run`
    the run with its output files and device timing (RunInfo.device_timing,
    the silicon run's device time when the executor's profiler is on), and
    `alignment` the oracle's statistics of its outputs against the target
    reference's, empty when the run was not clean. `passed` is True exactly
    when the run was clean and every output met its threshold: a pass
    passes the trial, and a failure is fed back as a correction within the
    one correction cap.
    """

    executor: str
    device: str | None
    stage_reached: str
    diagnostics: list[Diagnostic] = field(default_factory=list)
    run: RunInfo = field(default_factory=RunInfo)
    alignment: Alignment = field(default_factory=Alignment)
    passed: bool

    def __post_init__(self) -> None:
        """Check the field types, the executor name, a known device, and the stage reached."""
        _check_fields(self)
        _check_non_empty("FinalTest", "executor", self.executor)
        if self.device is not None:
            _check_non_empty("FinalTest", "device", self.device)
        _check_choice("FinalTest", "stage_reached", self.stage_reached, STAGES)


@dataclass(frozen=True, kw_only=True)
class Attempt:
    """One generation: index 0 is the initial one, then one per correction.

    `final_test` (task P17.55) is the attempt's final test on the recipe's
    final executor (FinalTest); None means none ran, as for every attempt
    of a recipe without a final_executor section and in a trial.json
    written before the field existed.
    """

    index: int
    prompt_ref: TextRef | None = None
    response_text: str = ""
    files: dict[str, str] = field(default_factory=dict)
    diff_from_previous: str = ""
    stage_reached: str
    diagnostics: list[Diagnostic] = field(default_factory=list)
    run: RunInfo = field(default_factory=RunInfo)
    alignment: Alignment = field(default_factory=Alignment)
    profile: Profile = field(default_factory=Profile)
    guards: Guards = field(default_factory=Guards)
    score: ScoreBreakdown = field(default_factory=ScoreBreakdown)
    final_test: FinalTest | None = None

    def __post_init__(self) -> None:
        """Check the field types, the index, and the stage reached."""
        _check_fields(self)
        _check_non_negative("Attempt", "index", self.index)
        _check_choice("Attempt", "stage_reached", self.stage_reached, STAGES)


@dataclass(frozen=True, kw_only=True)
class ToolchainPins:
    """The pin of every toolchain a run used; None means the toolchain was not used."""

    llvm: str | None = None
    polygeist: str | None = None
    tt_mlir: str | None = None
    tt_metal: str | None = None
    ttsim: str | None = None
    furiosa_sdk: str | None = None
    cuda: str | None = None
    nvhpc: str | None = None
    rocm: str | None = None
    gcc: str | None = None
    hipcc: str | None = None

    def __post_init__(self) -> None:
        """Check that every pin is a string or None."""
        _check_fields(self)


@dataclass(frozen=True, kw_only=True)
class DeviceRecord:
    """One device a recipe's device section named, as the run probed it (task P17.2; lassi.core.devices).

    `key` is the section's recipe path (such as model.device), `kind` one of
    DEVICE_KINDS, and `indices` the indices as written ([] exactly for cpu,
    otherwise distinct integers of at least 0; for tenstorrent the cards'
    /dev/tenstorrent numbers, task P17.38). name, count, memory_bytes,
    driver, and runtime are what the host probe read and the framework build
    gave; framework and framework_version name the framework the component
    runs on. None means not read, never a guess. A known count is at least 1,
    a known memory_bytes at least 0, a known string is non-empty, and
    framework and framework_version are both set or both None. Every field is
    required.
    """

    key: str
    kind: str
    indices: list[int]
    name: str | None
    count: int | None
    memory_bytes: int | None
    driver: str | None
    runtime: str | None
    framework: str | None
    framework_version: str | None

    def __post_init__(self) -> None:
        """Check the field types, the key, the kind, the indices, the known values, and the framework pair."""
        _check_fields(self)
        _check_non_empty("DeviceRecord", "key", self.key)
        _check_choice("DeviceRecord", "kind", self.kind, DEVICE_KINDS)
        if (self.kind == "cpu") != (not self.indices):
            _fail("DeviceRecord", "indices", self.indices, "must be [] for cpu and non-empty for any other kind")
        if len(set(self.indices)) != len(self.indices) or any(index < 0 for index in self.indices):
            _fail("DeviceRecord", "indices", self.indices, "must be distinct integers of at least 0")
        if self.count is not None and self.count < 1:
            _fail("DeviceRecord", "count", self.count, "must be >= 1 when known")
        if self.memory_bytes is not None:
            _check_non_negative("DeviceRecord", "memory_bytes", self.memory_bytes)
        for name in ("name", "driver", "runtime", "framework", "framework_version"):
            if getattr(self, name) is not None:
                _check_non_empty("DeviceRecord", name, getattr(self, name))
        if (self.framework is None) != (self.framework_version is None):
            _fail("DeviceRecord", "framework", self.framework, "and framework_version must be both set or both None")


def _check_inputs_field(owner: str, inputs: dict[str, str]) -> None:
    """Require a non-empty mapping of input name -> sha256 of its lassi_io file in the binary store."""
    if not inputs:
        _fail(owner, "inputs", inputs, "must name at least one input")
    for name, digest in inputs.items():
        _check_non_empty(owner, "inputs", name)
        _check_sha256(owner, "inputs", digest)


@dataclass(frozen=True, kw_only=True)
class Divergence:
    """One confirmed divergence the adversary stage found (task P16.5; bible Adversarial Setups, item 1).

    `proposal` is the proposal's index among the trial's proposals (refused
    ones included), `inputs` maps each input's name to the sha256 of its
    lassi_io file in the binary store, and `stats` holds binary_io's
    OutputStats of the candidate's run against the target reference's, at
    least one of them failed: the oracle confirmed it (Agent Rule 14).
    `candidate_failure` says how the candidate's run failed (a simulator
    gap, a kernel JIT error, a hang, undefined behavior, an exit status
    other than 0, or an incomplete workdir), or is None when it ran clean,
    so a divergence from a run that crashed, stopped at a gap, or was cut is
    never read as one whose outputs merely differ.
    """

    proposal: int
    inputs: dict[str, str]
    stats: list[OutputStats]
    candidate_failure: str | None

    def __post_init__(self) -> None:
        """Check the field types, the index, each input's digest, that an output failed, and the failure text."""
        _check_fields(self)
        _check_non_negative("Divergence", "proposal", self.proposal)
        _check_inputs_field("Divergence", self.inputs)
        if all(entry.passed for entry in self.stats):
            _fail("Divergence", "stats", self.stats, "must hold an output that failed")
        if self.candidate_failure is not None:
            _check_non_empty("Divergence", "candidate_failure", self.candidate_failure)


@dataclass(frozen=True, kw_only=True)
class ContractFinding:
    """An in-contract input set on which the target reference failed, never a divergence (task P16.5).

    `proposal` and `inputs` are as in Divergence; `message` says how the
    target reference's run failed (its exit status, a hang, or output files
    the oracle cannot compare against).
    """

    proposal: int
    inputs: dict[str, str]
    message: str

    def __post_init__(self) -> None:
        """Check the field types, the index, each input's digest, and that the message is not empty."""
        _check_fields(self)
        _check_non_negative("ContractFinding", "proposal", self.proposal)
        _check_inputs_field("ContractFinding", self.inputs)
        _check_non_empty("ContractFinding", "message", self.message)


@dataclass(frozen=True, kw_only=True)
class AgentLog:
    """What an adversary that keeps a log reports of its own model calls in one trial (task P16.4).

    `steps` counts its model calls, a refused one (ContextExceeded)
    included; `prompt_tokens` and `completion_tokens` sum its backend's
    counts, which a scripted backend approximates (never a measurement);
    `malformed_replies` counts the replies it could not read as proposals,
    each a refused reply that gave the stage no proposal, at most `steps`;
    `dropped_proposals` counts proposals past the budget left that it never
    gave the stage; `stop` is why it stopped proposing (AGENT_STOPS), or
    None when it never stopped itself, the stage's input budget running out
    first. Every field is required.
    """

    steps: int
    prompt_tokens: int
    completion_tokens: int
    malformed_replies: int
    dropped_proposals: int
    stop: str | None

    def __post_init__(self) -> None:
        """Check the field types, that every count is zero or more, malformed_replies against steps, and stop."""
        _check_fields(self)
        for name in ("steps", "prompt_tokens", "completion_tokens", "malformed_replies", "dropped_proposals"):
            _check_non_negative("AgentLog", name, getattr(self, name))
        if self.malformed_replies > self.steps:
            _fail("AgentLog", "malformed_replies", self.malformed_replies, f"must be at most the {self.steps} step(s)")
        if self.stop is not None:
            _check_choice("AgentLog", "stop", self.stop, AGENT_STOPS)


@dataclass(frozen=True, kw_only=True)
class AdversaryRecord:
    """What the adversary stage did with one trial it took (task P16.5; bible Result Record).

    `agent` is the adversary's registry name (adversary.kind) and `config`
    the adversary section's keys other than kind, as resolved. `proposals`
    counts the input sets it proposed, refused ones included; `refusals`
    maps each check_inputs reason (CONTRACT_REASONS) to the count of
    proposals refused for it, each at least 1; `runs` counts the program
    runs the stage made; `wall_s` is the stage's own wall time in the
    trial, in seconds (its builds, the adversary's replies, the checks, and
    the runs), which Final.wall_s, the trial's pipeline time, includes.
    `divergences` and `contract_findings` keep proposal order, and no
    proposal is in both. `agent_log` (task P16.4) is the adversary's own
    log (AgentLog) when it declares reports_log, else None, so a record
    written before it loads unchanged. Every other field is required.
    """

    agent: str
    config: dict[str, Any]
    proposals: int
    refusals: dict[str, int]
    runs: int
    wall_s: float
    divergences: list[Divergence]
    contract_findings: list[ContractFinding]
    agent_log: AgentLog | None = None

    def __post_init__(self) -> None:
        """Check the field types, the counts, the wall time, the refusal reasons, and the proposal indexes."""
        _check_fields(self)
        _check_non_empty("AdversaryRecord", "agent", self.agent)
        _check_non_negative("AdversaryRecord", "proposals", self.proposals)
        _check_non_negative("AdversaryRecord", "runs", self.runs)
        _check_non_negative("AdversaryRecord", "wall_s", self.wall_s)
        for reason, count in self.refusals.items():
            _check_choice("AdversaryRecord", "refusals", reason, CONTRACT_REASONS)
            if count < 1:
                _fail("AdversaryRecord", "refusals", self.refusals, "must count each reason at least once")
        if sum(self.refusals.values()) > self.proposals:
            _fail("AdversaryRecord", "refusals", self.refusals, f"must count at most the {self.proposals} proposal(s)")
        indexes: set[int] = set()
        for name in ("divergences", "contract_findings"):
            found = [entry.proposal for entry in getattr(self, name)]
            if found != sorted(set(found)) or any(index >= self.proposals for index in found):
                _fail("AdversaryRecord", name, found, f"must name distinct proposals below {self.proposals}, in order")
            if indexes & set(found):
                _fail("AdversaryRecord", name, found, "must not name a proposal the divergences name")
            indexes.update(found)


@dataclass(frozen=True, kw_only=True)
class Provenance:
    """A trial's copy of its run manifest, so a trial read outside its run tree still says where it came from.

    The run's provenance.json stays authoritative (bible Result Record,
    Storage); the runner fills this copy from that manifest, key by key:
    commit from "commit", dirty from "dirty", device from "device", or, with
    executors per language, from "devices" at the trial's target language,
    sdk from "driver", and date from "started_utc". The types are what the
    manifest holds: commit and dirty are None when git is unavailable, device
    is None when the executor names no device, sdk is the manifest's driver
    (the distinct drivers of its device records, task P17.2) and None when
    none names one, and date (the run's start, ISO 8601 UTC with seconds) is
    always set. A known commit is a full git object id (40 or 64
    lowercase hex characters), a known device or sdk is a non-empty string,
    and date must parse as an ISO 8601 time in UTC. The five manifest fields
    are required, so a missing value is never read as unknown.

    device_records (task P17.2) copies the manifest's "device_records": one
    DeviceRecord per device section the recipe names, in binding order, and
    [] when it names none. It is the one field with a default: None means not
    recorded, so a trial.json written before the field loads with None.
    """

    commit: str | None
    dirty: bool | None
    device: str | None
    sdk: str | None
    date: str
    device_records: list[DeviceRecord] | None = None

    def __post_init__(self) -> None:
        """Check the field types the run manifest gives, a known commit, device, and sdk, and the date."""
        _check_fields(self)
        if self.commit is not None and not _GIT_OBJECT_ID.fullmatch(self.commit):
            _fail("Provenance", "commit", self.commit, "must be 40 or 64 lowercase hex characters when known")
        for name in ("device", "sdk"):
            if getattr(self, name) is not None:
                _check_non_empty("Provenance", name, getattr(self, name))
        _check_utc("Provenance", "date", self.date)


@dataclass(frozen=True, kw_only=True)
class BenchItem:
    """The benchmark item a trial works on."""

    suite: str
    item: str
    split: str
    direction: str

    def __post_init__(self) -> None:
        """Check that every field is a non-empty string."""
        _check_fields(self)
        for name in ("suite", "item", "split", "direction"):
            _check_non_empty("BenchItem", name, getattr(self, name))


@dataclass(frozen=True, kw_only=True)
class ModelInfo:
    """The model arm: serving backend, model id, and sampling parameters."""

    backend: str
    id: str
    sampling: Sampling

    def __post_init__(self) -> None:
        """Check the field types, including the sampling values, which interfaces.Sampling leaves unchecked."""
        _check_fields(self)
        object.__setattr__(self, "sampling", Sampling(**_checked_fields(self.sampling, "ModelInfo.sampling")))


@dataclass(frozen=True, kw_only=True)
class Context:
    """Context given to the model: the knowledge summary and the source description."""

    knowledge_summary: str = ""
    source_description: str = ""

    def __post_init__(self) -> None:
        """Check that both texts are strings."""
        _check_fields(self)


@dataclass(frozen=True, kw_only=True)
class EndReason:
    """Why a trial ended early: one of END_REASONS and a message that says what happened."""

    code: str
    message: str

    def __post_init__(self) -> None:
        """Check the field types, that the code is one of END_REASONS, and that the message is not empty."""
        _check_fields(self)
        _check_choice("EndReason", "code", self.code, END_REASONS)
        _check_non_empty("EndReason", "message", self.message)


@dataclass(frozen=True, kw_only=True)
class Final:
    """The outcome of the whole trial; None means not reached or not measured.

    `alignment` is the alignment mean of the attempt whose output stands
    (standing_attempt), None when no attempt ran or that one was not
    aligned. `end_reason` is None when the trial ended normally, and
    otherwise says why it ended early (EndReason).
    """

    stage_reached: str | None = None
    alignment: float | None = None
    score: float | None = None
    corrections: int = 0
    wall_s: float | None = None
    end_reason: EndReason | None = None

    def __post_init__(self) -> None:
        """Check the field types, the stage, the correction count, and that the alignment lies in [0, 1]."""
        _check_fields(self)
        if self.stage_reached is not None:
            _check_choice("Final", "stage_reached", self.stage_reached, STAGES)
        _check_non_negative("Final", "corrections", self.corrections)
        _check_unit("Final", "alignment", self.alignment)


@dataclass(frozen=True, kw_only=True)
class Trial:
    """One run of one bench item by one arm; stages return new Trials and never mutate one.

    `provenance` is required: a Trial without it raises TypeError naming the
    field, and a trial.json without it fails from_dict with a ValueError.
    `reference_run` is the target reference's run from the baseline stage
    (exit status, hang flag, wall time, stdout by reference, and the run
    flags); it stays all None when the reference was not run, as under a
    compile-only executor. `reference_agreement` is the source reference's
    agreement with the target reference, one OutputStats per output, judged
    against the tolerance the suite manifest declares for the item; the
    baseline measures it with fixes.baseline_both on when the recipe's
    Oracle compares output files, and None means not measured.
    `baseline_diagnostics` holds what the baseline noted that no attempt
    carries: a reference-workdir-incomplete warning when the baseline would
    have measured the agreement (an Oracle that compares output files,
    fixes.baseline_both on, both references ran, and the item declares a
    tolerance) but a reference run's workdir came back incomplete; [] when
    it noted nothing, as in a trial.json written before the field existed.
    `requests`
    holds every model call in the order sent (Request); None means not
    recorded, as in a trial.json written before requests were, and the
    runner starts every trial with an empty list, so a trial that asked no
    model records [].
    `adversary` (task P16.5) is the adversary stage's record
    (AdversaryRecord); None means the stage did not take the trial, or the
    record predates the field, so a trial.json written before it loads with
    it None.
    """

    trial_id: str
    recipe_hash: str
    toolchain_pins: ToolchainPins = field(default_factory=ToolchainPins)
    provenance: Provenance
    bench_item: BenchItem
    model: ModelInfo
    reference_run: RunInfo = field(default_factory=RunInfo)
    reference_agreement: list[OutputStats] | None = None
    baseline_diagnostics: list[Diagnostic] = field(default_factory=list)
    context: Context = field(default_factory=Context)
    requests: list[Request] | None = None
    attempts: list[Attempt] = field(default_factory=list)
    final: Final = field(default_factory=Final)
    adversary: AdversaryRecord | None = None

    def __post_init__(self) -> None:
        """Check the field types, the id, the recipe hash, the id against the bench item, and the list orders.

        Each attempt's and each request's index must be its position, and a
        request's attempt_index must name an attempt of the trial.
        """
        _check_fields(self)
        parsed = parse_trial_id(self.trial_id)
        _check_sha256("Trial", "recipe_hash", self.recipe_hash)
        segments = {"suite": parsed.bench, "direction": parsed.direction, "item": parsed.item}
        for name, segment in segments.items():
            value = getattr(self.bench_item, name)
            if value != segment:
                _fail("Trial", f"bench_item.{name}", value, f"must equal {segment!r} from trial_id {self.trial_id!r}")
        for position, attempt in enumerate(self.attempts):
            if attempt.index != position:
                _fail("Trial", f"attempts[{position}].index", attempt.index, f"must be {position}")
        for position, request in enumerate(self.requests or []):
            if request.index != position:
                _fail("Trial", f"requests[{position}].index", request.index, f"must be {position}")
            if request.attempt_index is not None and request.attempt_index >= len(self.attempts):
                where = f"requests[{position}].attempt_index"
                _fail("Trial", where, request.attempt_index, f"must name one of the {len(self.attempts)} attempt(s)")

    def with_attempt(self, attempt: Attempt) -> Trial:
        """Return a new Trial with `attempt` appended; its index must equal the current attempt count."""
        expected = len(self.attempts)
        if attempt.index != expected:
            raise ValueError(f"Trial.with_attempt: attempt.index must be {expected}, got {attempt.index!r}")
        return dataclasses.replace(self, attempts=[*self.attempts, attempt])

    def with_request(self, request: Request) -> Trial:
        """Return a new Trial with `request` appended; its index must equal the current request count.

        A trial whose requests were not recorded (None) starts its list with
        this request.
        """
        requests = self.requests or []
        if request.index != len(requests):
            raise ValueError(f"Trial.with_request: request.index must be {len(requests)}, got {request.index!r}")
        return dataclasses.replace(self, requests=[*requests, request])


# ---------------------------------------------------------------------------
# Readings


def standing_attempt(trial: Trial) -> Attempt | None:
    """Return the attempt whose output stands as the trial's output, or None when no attempt ran.

    It is the last attempt that ran: the last one whose Attempt.run holds
    stdout (run.stdout_ref is set), whether or not later attempts exist that
    did not run, so stale output past the execution gate stands (bible
    Oracles). Final.alignment is its alignment mean. An attempt that carries
    the spread-kept note (spread_kept; task P17.73) stands in its place: it
    passed before a spread correction whose chain ended without a pass.
    """
    kept = [attempt for attempt in trial.attempts if spread_kept(attempt)]
    if kept:
        return kept[-1]
    ran = [attempt for attempt in trial.attempts if attempt.run.stdout_ref is not None]
    return ran[-1] if ran else None


def result_attempt(trial: Trial) -> Attempt | None:
    """Return the attempt a trial's result is read from: the spread-kept attempt when one stands, else the last one.

    Task P17.73: when a spread correction's chain ended without a pass, the
    attempt that passed before it carries the spread-kept note (spread_kept)
    and the trial's stage, the lassi profile's compiled and similarity
    reads, and df-v0's R_final come from it; otherwise from the last
    attempt, as before. None for a trial with no attempt.
    """
    kept = [attempt for attempt in trial.attempts if spread_kept(attempt)]
    if kept:
        return kept[-1]
    return trial.attempts[-1] if trial.attempts else None


def spread_kept(attempt: Attempt) -> bool:
    """Return True when `attempt` carries a run-stage note coded SPREAD_KEPT (task P17.73; loop.spread_correction)."""
    return any(
        item.stage == "run" and item.severity == "note" and item.code == SPREAD_KEPT for item in attempt.diagnostics
    )


def gap_noted(attempt: Attempt) -> bool:
    """Return True when `attempt` carries a run-stage note coded SIM_GAP_NOTE: its run stopped at a simulator gap.

    run_loop adds that note under loop.correct_on_sim_gap (OQ-098;
    lassi.core.stages gap_note), and under loop.spread_correction to the
    gap attempt of a spread chain (task P17.73); with both off or absent
    no attempt carries it. It is the record's mark of a gap attempt that the trial's
    end reason does not name, as the score profiles read it (lassi.scoring
    df_v0 and lassi_profile).
    """
    return any(
        item.stage == "run" and item.severity == "note" and item.code == SIM_GAP_NOTE for item in attempt.diagnostics
    )


# ---------------------------------------------------------------------------
# Naming


class TrialId(NamedTuple):
    """The parts of a trial_id `<project>/<arm>/<bench>/<direction>/<item>/run<NN>`."""

    project: str
    arm: str
    bench: str
    direction: str
    item: str
    run: int


def parse_trial_id(trial_id: str) -> TrialId:
    """Split a trial_id into its parts; raise ValueError naming the id when it breaks the naming rule."""
    if not isinstance(trial_id, str):
        raise ValueError(f"invalid trial_id {trial_id!r}: must be a string")
    parts = trial_id.split("/")
    if len(parts) != 6:
        raise ValueError(f"invalid trial_id {trial_id!r}: expected 6 '/'-separated segments, got {len(parts)}")
    for part in parts[:5]:
        if not _SEGMENT.fullmatch(part):
            raise ValueError(f"invalid trial_id {trial_id!r}: segment {part!r} must match {_SEGMENT.pattern}")
    run = _RUN.fullmatch(parts[5])
    if run is None:
        raise ValueError(f"invalid trial_id {trial_id!r}: last segment {parts[5]!r} must be 'run' and 2+ digits")
    return TrialId(*parts[:5], run=int(run.group(1)))


def make_trial_id(project: str, arm: str, bench: str, direction: str, item: str, run: int) -> str:
    """Return the trial_id for these parts, with the run written as run<NN>; raise ValueError if invalid."""
    segments = [project, arm, bench, direction, item]
    if not all(isinstance(segment, str) for segment in segments):
        raise ValueError(f"make_trial_id: segments must be strings, got {segments!r}")
    if not isinstance(run, int) or isinstance(run, bool):
        raise ValueError(f"make_trial_id: run must be an int, got {run!r}")
    trial_id = "/".join([*segments, f"run{run:02d}"])
    parse_trial_id(trial_id)
    return trial_id


def arm_segment(model_id: str) -> str:
    """Return the trial_id arm segment for a model id: each '/' becomes '--', as the Hugging Face cache spells it.

    A served model id such as "furiosa-ai/Llama-3.1-8B-Instruct" holds '/', which
    a trial_id segment may not; the record keeps the model id itself unchanged.
    """
    return model_id.replace("/", "--")


# ---------------------------------------------------------------------------
# Unified diff


def _split_lines(text: str) -> list[str]:
    """Split text after each LF only, keeping the LF; a last line without LF is kept as is."""
    lines = [line + "\n" for line in text.split("\n")]
    lines[-1] = lines[-1][:-1]
    if not lines[-1]:
        lines.pop()
    return lines


def _file_diff(path: str, previous: str | None, current: str | None) -> list[str]:
    """Return the unified diff lines for one path; None stands for an absent file."""
    before = _split_lines(previous) if previous is not None else []
    after = _split_lines(current) if current is not None else []
    from_file = f"a/{path}" if previous is not None else "/dev/null"
    to_file = f"b/{path}" if current is not None else "/dev/null"
    if not before and not after:
        # An empty file was added or removed: difflib writes nothing, so write the headers alone.
        return [f"--- {from_file}\n", f"+++ {to_file}\n"]
    lines = []
    for line in difflib.unified_diff(before, after, fromfile=from_file, tofile=to_file, n=3):
        lines.append(line if line.endswith("\n") else line + "\n" + _NO_FINAL_NEWLINE)
    return lines


def unified_diff(previous: Mapping[str, str], current: Mapping[str, str]) -> str:
    """Return the unified diff from `previous` to `current` files, path by path in sorted order.

    Headers are `--- a/<path>` and `+++ b/<path>`, with `/dev/null` for an added
    or removed file, and three lines of context; an added or removed empty file
    shows as its two header lines alone. A line without a final newline is
    followed by `\\ No newline at end of file`, as git does. Returns "" when
    nothing changed.
    """
    lines: list[str] = []
    for path in sorted(set(previous) | set(current)):
        before, after = previous.get(path), current.get(path)
        if before != after:
            lines += _file_diff(path, before, after)
    return "".join(lines)


# ---------------------------------------------------------------------------
# JSON


def to_dict(obj: Any) -> dict[str, Any]:
    """Return a record as plain dicts, lists, and scalars, with keys in field order."""
    if not dataclasses.is_dataclass(obj) or isinstance(obj, type):
        raise TypeError(f"to_dict needs a record instance, got {obj!r}")
    return dataclasses.asdict(obj)


def json_text(data: Any) -> str:
    """Return data as record JSON text: two-space indent, ASCII only, no NaN, and a final LF."""
    return json.dumps(data, indent=2, ensure_ascii=True, allow_nan=False) + "\n"


def to_json(obj: Any) -> str:
    """Return a record as JSON text; see json_text for the format."""
    return json_text(to_dict(obj))


def from_json(cls: type, text: str) -> Any:
    """Rebuild a record of class `cls` from JSON text written by to_json."""
    return from_dict(cls, json.loads(text))


def from_dict(cls: type, data: Mapping[str, Any]) -> Any:
    """Rebuild a record of class `cls` from plain data, strictly.

    Unknown keys and missing required keys raise ValueError naming the key and
    the class. Nested records, `X | None`, `list[X]`, and `dict[str, X]` are
    rebuilt from the type hints. A JSON int is accepted for a float and turned
    into a float; a bool is never accepted as a number, and NaN, infinity, and
    ints too large for a float are rejected.
    """
    return _record_from(cls, data, cls.__name__)


def _record_from(cls: type, data: Any, where: str) -> Any:
    """Build one record of class `cls` from a mapping found at `where`."""
    if not isinstance(data, Mapping):
        raise ValueError(f"{where}: expected an object for {cls.__name__}, got {data!r}")
    fields = {f.name: f for f in dataclasses.fields(cls)}
    unknown = [key for key in data if key not in fields]
    if unknown:
        raise ValueError(f"{where}: unknown key {unknown[0]!r} for {cls.__name__}")
    for name, spec in fields.items():
        required = spec.default is dataclasses.MISSING and spec.default_factory is dataclasses.MISSING
        if required and name not in data:
            raise ValueError(f"{where}: missing required key {name!r} for {cls.__name__}")
    hints = _field_hints(cls)
    values = {name: _convert(hints[name], value, f"{where}.{name}", _record_from) for name, value in data.items()}
    try:
        return cls(**values)
    except ValueError as error:
        raise ValueError(f"{where}: {error}") from error
