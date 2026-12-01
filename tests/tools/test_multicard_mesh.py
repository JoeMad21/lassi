"""Tests for OQ-134's multi-card kit: the mesh version of tt-par-v0 vecadd_multi_core and plans/runs/multicard/mesh.py.

Bible: Execution Backends (tt_silicon), Harness Contract (the CPU -> TT
guard), Oracles (binary_io), Agent Rules 1, 5, 6, and 9. plans/OWNER-QUEUE.md,
OQ-134 (tt-par programs on more than one card).

The contract these tests fix:

1. assets/bench/tt-par-v0/vecadd_multi_core/tt/vecadd_multi_core_mesh.cpp
   sits beside the item's TT reference, a development item (never a
   held-out one; Agent Rule 5). No suite manifest names it, and tt-par-v0's
   TT reference stays the single-device program. It is plain ASCII with LF
   line ends, opens with its provenance line, names exactly the item's
   support kernels, keeps every circular buffer Float16_b with no
   fp32_dest_acc_en or unpack_to_dest_mode, reads host_compute False with
   no diagnostic under the CPU -> TT guard, and opens a 1 x N mesh with
   MeshDevice::create (never create_unit_mesh). The tt-metal names it uses
   that no tracked TT reference or skeleton uses are exactly MESH_ONLY: the
   list a session checks against the pinned source before it builds.
2. mesh.py plans exactly two steps, the item's C++ program on the host CPU
   and the mesh program on the cards, so a run is one placement on the
   cards and runs no qualification (nothing model-written runs).
3. check_devices refuses a device count below 1, above two chips per
   visible card (an n300 card holds two), or one the item's tiles do not
   divide; the command line requires --visible-cards and --devices, and
   --minutes unless --dry-run, and refuses a count check_devices refuses.
4. MeshWorld wraps the kit's world: the reference step's files are the mesh
   program alone (the item's support files unchanged), its arguments end
   with the device count, and it runs on the card executor once, under the
   limits given; every other call is the kit's.
5. outcome keeps run_steps's exit codes and gives MESH_FAILED when the
   mesh program's record did not pass.

Every program file set, output, timing, and wall time in the fakes is
SYNTHETIC: nothing compiles, no process starts, and no device opens. No
value here is a measurement.
"""

from __future__ import annotations

import hashlib
import importlib.util
import inspect
import json
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from types import ModuleType
from typing import Any

import pytest

from lassi import bench
from lassi.core.interfaces import Limits, RunResult
from lassi.core.record import DeviceProgram, DeviceTiming
from lassi.toolchains._cxx_scan import IDENT, LITERAL, lex
from lassi.toolchains.ttmetal_build import TtMetalHost

REPO = Path(__file__).resolve().parents[2]
SCRIPT = REPO / "plans" / "runs" / "multicard" / "mesh.py"
BENCH = REPO / "assets" / "bench"
ITEM_DIR = BENCH / "tt-par-v0" / "vecadd_multi_core"
MESH = ITEM_DIR / "tt" / "vecadd_multi_core_mesh.cpp"
SINGLE = ITEM_DIR / "tt" / "vecadd_multi_core.cpp"
HARNESS = REPO / "assets" / "harness" / "c" / "lassi_io.h"
ITEM = ("tt-par-v0", "vecadd_multi_core", "tt")
FIRST_LINE = ("// Written for LASSI-DF tt-par-v0 (OQ-134); runs the unmodified upstream vecadd_multi_core kernels "
              "from tt-metal 5280a9cf on a mesh.")
# The tt-metal names (qualified, or a member call) the mesh program uses that no tracked TT program uses.
MESH_ONLY = frozenset({
    "MeshDevice::create", "distributed::MeshDeviceConfig", "distributed::MeshShape", "distributed::MeshCoordinate",
    "distributed::WriteShard", "distributed::ReadShard", "get_devices", "IDevice",
})
TT_SOURCES = ("assets/bench", "assets/skeletons")
LIMITS = Limits(wall_s=123.0, memory_mb=4096, cpus=4)
DONE, DEADLINE, STOPPED = 0, 2, 3
MESH_FAILED = 5
# SYNTHETIC files and outputs of the fake world.
CPP_FILES = {"vecadd_multi_core.cpp": "SYNTHETIC C++ program"}
SINGLE_FILES = {"vecadd_multi_core.cpp": "SYNTHETIC single-device TT program"}
SUPPORT = {"lassi_io.h": "SYNTHETIC harness", "vecadd_multi_core/kernels/add_multi_core.cpp": "SYNTHETIC kernel"}
EXPECTED = b"SYNTHETIC expected output"


def load_script() -> ModuleType:
    """Load plans/runs/multicard/mesh.py as a module; fail clearly while it does not exist."""
    assert SCRIPT.is_file(), "plans/runs/multicard/mesh.py is missing (OQ-134)"
    spec = importlib.util.spec_from_file_location("multicard_mesh_under_test", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def mesh() -> ModuleType:
    """Return the script loaded as a module."""
    return load_script()


@pytest.fixture(scope="module")
def kit(mesh: ModuleType) -> ModuleType:
    """Return the Tracy kit (plans/runs/tracy/profile.py) as the script loads it."""
    return mesh.load_kit()


# ---------------------------------------------------------------------------
# The mesh program (contract point 1)


def code_tokens(path: Path) -> list[Any]:
    """Return the lexer's tokens of a C++ file's code (comments aside)."""
    return lex(path.read_bytes().decode("utf-8"), path.name).tokens


def api_names(path: Path) -> set[str]:
    """Return a program's qualified names (A::B, B an identifier) and the names it calls as members (.x( or ->x()."""
    tokens = code_tokens(path)
    found = {f"{tokens[i - 1].text}::{tokens[i + 1].text}" for i in range(1, len(tokens) - 1)
             if tokens[i].text == "::" and tokens[i - 1].kind == IDENT and tokens[i + 1].kind == IDENT}
    found |= {tokens[i + 1].text for i in range(len(tokens) - 2)
              if tokens[i].text in (".", "->") and tokens[i + 1].kind == IDENT and tokens[i + 2].text == "("}
    found |= {token.text for token in tokens if token.kind == IDENT and token.text == "IDevice"}
    return found


def tracked_tt_programs() -> list[Path]:
    """Return every tracked TT host program and skeleton under assets/ but the mesh program itself."""
    paths = [path for root in TT_SOURCES for path in sorted((REPO / root).rglob("*.cpp"))]
    return [path for path in paths if path != MESH and "kernels" not in path.parts and "/cpp/" not in path.as_posix()]


def test_the_mesh_program_sits_beside_the_reference_as_plain_ascii_with_its_provenance_line() -> None:
    assert MESH.is_file() and MESH.parent == SINGLE.parent, "beside the single-device TT reference"
    text = MESH.read_bytes().decode("utf-8")
    assert text.isascii() and "\r" not in text, "plain ASCII with LF line ends"
    assert text.split("\n", 1)[0] == FIRST_LINE


def test_no_manifest_names_the_mesh_program_and_the_items_reference_is_unchanged() -> None:
    """The mesh program is reference-only: no suite lists it, and tt-par-v0's TT reference is still the one program."""
    for manifest in sorted(BENCH.glob("*.yaml")):
        assert MESH.name not in manifest.read_text(encoding="utf-8"), f"{manifest.name} names {MESH.name}"
    item = bench.load_suite(BENCH / "tt-par-v0.yaml").items["vecadd_multi_core"]
    assert item.split == "dev", "a development item, never a held-out one (Agent Rule 5)"
    assert item.languages["tt"].files == ("vecadd_multi_core.cpp",)


def test_the_mesh_program_names_exactly_the_items_support_kernels() -> None:
    support = bench.load_suite(BENCH / "tt-par-v0.yaml").items["vecadd_multi_core"].languages["tt"].support
    kernels = {name for name in support if name != "lassi_io.h"}
    literals = {token.text[1:-1] for token in code_tokens(MESH) if token.kind == LITERAL and token.text.startswith('"')}
    named = {value for value in literals if value.endswith(".cpp") or "kernels" in PurePosixPath(value).parts[:-1]}
    assert named == kernels


def test_the_mesh_program_passes_the_cpu_to_tt_guard() -> None:
    harness = {"lassi_io.h": HARNESS.read_bytes().decode("utf-8")}
    reading = TtMetalHost.host_compute_guard({MESH.name: MESH.read_bytes().decode("utf-8")}, harness)
    assert reading.host_compute is False, f"host_compute {reading.host_compute}; {reading.diagnostics}"
    assert list(reading.diagnostics) == []


def test_the_mesh_program_keeps_float16_b_and_no_unpack_to_dest() -> None:
    tokens = code_tokens(MESH)
    names = {token.text for token in tokens if token.kind == IDENT}
    for name in ("fp32_dest_acc_en", "unpack_to_dest_mode", "UnpackToDestFp32"):
        assert name not in names, f"names {name} (ttsim issue #18's path; P4.9)"
    formats = {tokens[i + 2].text for i in range(len(tokens) - 2)
               if tokens[i].text == "DataFormat" and tokens[i + 1].text == "::"}
    assert formats == {"Float16_b"}


def test_the_mesh_program_opens_a_mesh_and_never_a_unit_mesh() -> None:
    names = api_names(MESH)
    assert {"MeshDevice::create", "distributed::MeshDeviceConfig", "distributed::MeshShape"} <= names
    assert {"distributed::MeshWorkload", "distributed::EnqueueMeshWorkload", "distributed::Finish"} <= names
    assert "MeshDevice::create_unit_mesh" not in names


def test_the_tt_metal_names_only_the_mesh_program_uses_are_the_listed_ones() -> None:
    """A name no tracked TT program uses is one a session checks against the pinned source before the build."""
    elsewhere = set().union(*(api_names(path) for path in tracked_tt_programs()))
    used = api_names(MESH)
    assert MESH_ONLY <= used, sorted(MESH_ONLY - used)
    assert MESH_ONLY.isdisjoint(elsewhere), sorted(MESH_ONLY & elsewhere)
    qualified = {name for name in used - elsewhere if name.startswith(("distributed::", "MeshDevice::"))}
    assert qualified <= MESH_ONLY, f"a new tt-metal name to list: {sorted(qualified - MESH_ONLY)}"


# ---------------------------------------------------------------------------
# The plan, the checks, and the command line (contract points 2 and 3)


def test_the_constants_are_the_contracts(mesh: ModuleType) -> None:
    assert tuple(mesh.ITEM) == ITEM
    assert Path(mesh.MESH_PROGRAM) == MESH
    assert mesh.CHIPS_PER_CARD == 2 and mesh.MESH_FAILED == MESH_FAILED and mesh.TASK == "P17.77"


def test_the_plan_is_the_items_cpp_program_then_the_mesh_program_alone(mesh: ModuleType, kit: ModuleType) -> None:
    steps = mesh.plan(kit)
    assert steps == [kit.Step("cpp", *ITEM), kit.Step("reference", *ITEM)]
    assert sum(step.kind != "cpp" for step in steps) == 1, "one placement on the cards"
    assert all((step.suite, step.item, step.target) != tuple(kit.QUALIFY) for step in steps)


def test_the_item_has_640_tiles(mesh: ModuleType) -> None:
    item = bench.load_suite(BENCH / "tt-par-v0.yaml").item("vecadd_multi_core", purpose="eval")
    assert mesh.item_tiles(item) == 640


@pytest.mark.parametrize(("devices", "cards"), [(1, [0]), (2, [0]), (4, [0, 1]), (2, [3, 5]), (8, [0, 1, 2, 3])],
                         ids=["one", "one-card", "two-cards", "two-of-two", "four-cards"])
def test_check_devices_takes_a_count_the_cards_hold_and_the_tiles_divide(mesh: ModuleType, devices: int,
                                                                         cards: list[int]) -> None:
    mesh.check_devices(devices, cards, 640)


@pytest.mark.parametrize(("devices", "cards", "tiles"),
                         [(0, [0], 640), (-2, [0], 640), (3, [0], 640), (5, [0, 1], 640), (3, [0, 1], 640),
                          (7, [0, 1, 2, 3], 640), (2, [0], 641)],
                         ids=["zero", "negative", "three-on-one-card", "five-on-two-cards", "three-not-dividing",
                              "seven-not-dividing", "odd-tiles"])
def test_check_devices_refuses_a_count_the_cards_or_the_tiles_cannot_take(mesh: ModuleType, devices: int,
                                                                          cards: list[int], tiles: int) -> None:
    with pytest.raises(ValueError) as caught:
        mesh.check_devices(devices, cards, tiles)
    assert "devices" in str(caught.value), str(caught.value)


def test_the_command_line_takes_the_cards_the_devices_and_a_wall_limit(mesh: ModuleType) -> None:
    args = mesh._arguments(["--visible-cards", "0,1", "--devices", "4", "--minutes", "20", "--wall-s", "240"])
    assert (args.visible_cards, args.devices, args.minutes, args.wall_s) == ([0, 1], 4, 20.0, 240.0)
    assert mesh._arguments(["--visible-cards", "0", "--devices", "2", "--minutes", "15"]).wall_s == 300.0
    assert mesh._arguments(["--visible-cards", "0", "--devices", "2", "--dry-run"]).minutes is None


@pytest.mark.parametrize("argv", [
    ["--devices", "2", "--minutes", "15"],
    ["--visible-cards", "0", "--minutes", "15"],
    ["--visible-cards", "0", "--devices", "2"],
    ["--visible-cards", "0", "--devices", "4", "--minutes", "15"],
    ["--visible-cards", "0,0", "--devices", "2", "--minutes", "15"],
    ["--visible-cards", "0", "--devices", "3", "--minutes", "15"],
    ["--visible-cards", "0", "--devices", "2", "--minutes", "15", "--wall-s", "0"],
], ids=["no-cards", "no-devices", "no-minutes", "four-on-one-card", "repeated-card", "three", "zero-wall"])
def test_the_command_line_refuses_what_check_devices_or_the_kit_refuses(mesh: ModuleType, argv: list[str]) -> None:
    with pytest.raises(SystemExit):
        mesh._arguments(argv)


# ---------------------------------------------------------------------------
# MeshWorld and the outcome (contract points 4 and 5)


@dataclass(frozen=True)
class Stat:
    """A SYNTHETIC oracle statistic, with the attributes run_steps reads."""

    name: str
    passed: bool
    max_abs: float | None = 0.0
    pcc: float | None = 1.0
    note: str = "SYNTHETIC"


@dataclass
class FakeInner:
    """A SYNTHETIC kit world: scripted programs, builds, runs, and compares, each call recorded."""

    root: Path
    passed: bool = True
    markers: list[str] = field(default_factory=list)
    calls: list[tuple[str, Any]] = field(default_factory=list)
    build_error: Exception | None = None

    def program(self, step: Any, *, allow_mismatch: bool = False) -> tuple[str, dict[str, str], dict[str, str]]:
        """Return the item's SYNTHETIC C++ or single-device TT files and support files."""
        self.calls.append(("program", step.kind))
        files = CPP_FILES if step.kind == "cpp" else SINGLE_FILES
        return ("cpp" if step.kind == "cpp" else "tt"), dict(files), dict(SUPPORT)

    def trial(self, step: Any) -> Mapping[str, Any]:
        """No candidate runs here."""
        raise AssertionError("the mesh run reads no saved trial")

    def build(self, language: str, files: Mapping[str, str], harness: Mapping[str, str], workdir: Path) -> Path:
        """Record the build and return a SYNTHETIC artifact."""
        self.calls.append(("build", (language, dict(files), dict(harness))))
        if self.build_error is not None and language == "tt":
            raise self.build_error
        workdir.mkdir(parents=True, exist_ok=True)
        artifact = workdir / "main"
        artifact.write_text("SYNTHETIC artifact\n", encoding="ascii")
        return artifact

    def inputs(self, step: Any, artifact: Path) -> list[str]:
        """Return the item's SYNTHETIC arguments."""
        return ["@inputs/a.lassiio", "@inputs/b.lassiio", "c.lassiio"]

    def run_cpu(self, artifact: Path, inputs: Sequence[str]) -> RunResult:
        """Run the SYNTHETIC C++ program: one output file."""
        self.calls.append(("run_cpu", list(inputs)))
        if self.build_error is not None:
            raise AssertionError("a build-only run runs nothing")
        return outcome_run(self.root / "cpu", None)

    def run_card(self, artifact: Path, inputs: Sequence[str]) -> RunResult:
        """The kit's own card run, which MeshWorld must never use."""
        raise AssertionError("MeshWorld runs the card executor itself, under its own limits")

    def compare(self, step: Any, expected: Mapping[str, Any], actual: Mapping[str, Any]) -> list[Stat]:
        """Return one SYNTHETIC statistic, passed as scripted."""
        self.calls.append(("compare", step.kind))
        return [Stat("c", self.passed)]

    def quarantined(self) -> list[str]:
        """Return the scripted markers."""
        return list(self.markers)

    def keep_profile(self, artifact: Path, dest: Path) -> list[str]:
        """Return a SYNTHETIC profiler file name."""
        return ["SYNTHETIC-profile.csv"]


def outcome_run(directory: Path, timing: DeviceTiming | None) -> RunResult:
    """Return a SYNTHETIC clean RunResult with one output file under `directory`."""
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "c.lassiio").write_bytes(EXPECTED)
    return RunResult(exit_code=0, hang=False, stdout="", stderr="", output_files={"c.lassiio": directory / "c.lassiio"},
                     wall_s=1.0, device_timing=timing)


@dataclass
class FakeCard:
    """A SYNTHETIC tt_silicon executor: each run recorded, a clean run with a two-device timing returned."""

    root: Path
    runs: list[tuple[Path, list[str], Limits]] = field(default_factory=list)

    def run(self, artifact: Path, inputs: Sequence[str], limits: Limits) -> RunResult:
        """Record the run and return a SYNTHETIC clean result."""
        self.runs.append((artifact, list(inputs), limits))
        programs = [DeviceProgram(device_id=chip, op_name="SYNTHETIC", call_count=1, cores=56, kernel_cycles=10,
                                  kernel_ns=10, fw_ns=None) for chip in (0, 1)]
        timing = DeviceTiming(source="SYNTHETIC", build="SYNTHETIC", arch="SYNTHETIC", aiclk_mhz=1000,
                              programs=programs, self_reported=True)
        return outcome_run(self.root / "card", timing)

    def device(self) -> str:
        """Return a SYNTHETIC device line."""
        return "SYNTHETIC cards"


def world(mesh: ModuleType, tmp_path: Path, **inner: Any) -> tuple[Any, FakeInner, FakeCard]:
    """Return a MeshWorld over a FakeInner and a FakeCard, two devices, LIMITS, and the real mesh program."""
    fake, card = FakeInner(tmp_path / "inner", **inner), FakeCard(tmp_path)
    files = {MESH.name: MESH.read_bytes().decode("utf-8")}
    return mesh.MeshWorld(fake, card, files, 2, LIMITS), fake, card


def test_mesh_world_gives_the_mesh_program_with_the_items_support_files(mesh: ModuleType, kit: ModuleType,
                                                                       tmp_path: Path) -> None:
    found, _, _ = world(mesh, tmp_path)
    assert found.program(kit.Step("cpp", *ITEM)) == ("cpp", CPP_FILES, SUPPORT), "the C++ program is the kit's"
    language, files, harness = found.program(kit.Step("reference", *ITEM))
    assert (language, harness) == ("tt", SUPPORT), "the item's kernels and lassi_io.h, unchanged"
    assert files == {MESH.name: MESH.read_bytes().decode("utf-8")}, "the mesh program alone"


def test_mesh_world_appends_the_device_count_to_the_mesh_programs_arguments(mesh: ModuleType, kit: ModuleType,
                                                                          tmp_path: Path) -> None:
    found, fake, _ = world(mesh, tmp_path)
    artifact = tmp_path / "main"
    plain = fake.inputs(kit.Step("cpp", *ITEM), artifact)
    assert found.inputs(kit.Step("cpp", *ITEM), artifact) == plain
    assert found.inputs(kit.Step("reference", *ITEM), artifact) == [*plain, "2"]


def test_a_mesh_run_is_one_placement_judged_against_the_cpp_program(mesh: ModuleType, kit: ModuleType,
                                                                    tmp_path: Path) -> None:
    found, fake, card = world(mesh, tmp_path)
    report = tmp_path / "report"
    code = kit.run_steps(mesh.plan(kit), found, report, tmp_path / "work", deadline=1.0e9, pause_s=0.0, budget_s=1.0,
                         clock=lambda: 0.0, sleep=lambda seconds: None)
    assert code == DONE and mesh.outcome(code, report) == DONE
    ((_, inputs, limits),) = card.runs
    assert inputs[-1] == "2" and limits == LIMITS, "one card run, with the device count, under the given limits"
    built = [given for kind, given in fake.calls if kind == "build"]
    assert [files for _, files, _ in built] == [CPP_FILES, {MESH.name: MESH.read_bytes().decode("utf-8")}]
    records = [json.loads(line) for line in (report / "records.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [(record["kind"], record["passed"]) for record in records] == [("cpp", True), ("reference", True)]
    timing = records[1]["device_timing"]
    assert timing["self_reported"] is False and {program["device_id"] for program in timing["programs"]} == {0, 1}


def test_a_mesh_run_that_fails_its_compare_is_mesh_failed(mesh: ModuleType, kit: ModuleType, tmp_path: Path) -> None:
    found, _, _ = world(mesh, tmp_path, passed=False)
    report = tmp_path / "report"
    code = kit.run_steps(mesh.plan(kit), found, report, tmp_path / "work", deadline=1.0e9, pause_s=0.0, budget_s=1.0,
                         clock=lambda: 0.0, sleep=lambda seconds: None)
    assert code == DONE and mesh.outcome(code, report) == MESH_FAILED


def test_a_quarantine_after_the_mesh_run_keeps_the_kits_stop(mesh: ModuleType, kit: ModuleType,
                                                             tmp_path: Path) -> None:
    found, _, _ = world(mesh, tmp_path, markers=["SYNTHETIC tt-silicon.quarantine"])
    report = tmp_path / "report"
    code = kit.run_steps(mesh.plan(kit), found, report, tmp_path / "work", deadline=1.0e9, pause_s=0.0, budget_s=1.0,
                         clock=lambda: 0.0, sleep=lambda seconds: None)
    assert code == STOPPED and mesh.outcome(code, report) == STOPPED


def test_outcome_without_a_mesh_record_is_mesh_failed(mesh: ModuleType, tmp_path: Path) -> None:
    (tmp_path / "records.jsonl").write_text(json.dumps({"kind": "cpp", "passed": True}) + "\n", encoding="ascii")
    assert mesh.outcome(DONE, tmp_path) == MESH_FAILED
    assert mesh.outcome(DEADLINE, tmp_path) == DEADLINE


def test_provenance_names_the_mesh_program_the_cards_and_the_devices(mesh: ModuleType, tmp_path: Path) -> None:
    args = mesh._arguments(["--visible-cards", "0,1", "--devices", "4", "--minutes", "20", "--wall-s", "240"])
    record = mesh.provenance(FakeCard(tmp_path), FakeCard(tmp_path), args)
    assert record["task"] == "P17.77" and record["item"] == list(ITEM)
    assert record["mesh_program"] == MESH.relative_to(REPO).as_posix()
    assert record["mesh_program_sha256"] == hashlib.sha256(MESH.read_bytes()).hexdigest()
    assert (record["visible_cards"], record["devices"], record["wall_s"]) == ([0, 1], 4, 240.0)
    assert {"commit", "dirty", "pins", "device", "cpu_device", "host", "date", "minutes"} <= set(record)


def test_the_card_run_builds_the_card_executor_with_the_visible_cards(mesh: ModuleType) -> None:
    """The card run opens devices, so only its text is read: the kit's card_executor with --visible-cards."""
    source = inspect.getsource(mesh._card_run)
    assert "card_executor(TtSiliconExecutor, args.visible_cards)" in source and "MeshWorld(" in source
    assert "_build_only(" in inspect.getsource(mesh.main) and "TtSiliconExecutor" not in inspect.getsource(
        mesh._build_only), "a build-only run constructs no card executor"


def test_build_only_needs_no_minutes(mesh: ModuleType) -> None:
    args = mesh._arguments(["--visible-cards", "0", "--devices", "2", "--build-only"])
    assert args.build_only is True and args.minutes is None


@pytest.mark.parametrize("fails", [False, True], ids=["built", "tt-build-fails"])
def test_build_only_builds_both_programs_and_runs_nothing(mesh: ModuleType, kit: ModuleType, tmp_path: Path,
                                                          fails: bool) -> None:
    error = kit.BuildError("SYNTHETIC compiler tail") if fails else None
    found, fake, card = world(mesh, tmp_path, build_error=error)
    assert mesh.build_programs(kit, found, tmp_path / "work") == (1 if fails else 0)
    built = [given for kind, given in fake.calls if kind == "build"]
    assert [files for _, files, _ in built] == [CPP_FILES, {MESH.name: MESH.read_bytes().decode("utf-8")}]
    assert not [kind for kind, _ in fake.calls if kind in ("run_cpu", "compare")] and card.runs == []
