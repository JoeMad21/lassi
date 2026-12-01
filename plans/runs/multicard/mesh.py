"""One card run of the mesh version of tt-par-v0 vecadd_multi_core (OQ-134; plans/runs/multicard/README.md).

The program is assets/bench/tt-par-v0/vecadd_multi_core/tt/vecadd_multi_core_mesh.cpp (MESH_PROGRAM), a tracked
reference written here, not model-written: it opens a 1 x N mesh (MeshDevice::create), shards the vectors over the N
devices, runs the single-device reference's per-device program on every device through one MeshWorkload, and writes
the single-device reference's output format. No suite manifest lists it, so this kit builds it from tt-par-v0's
vecadd_multi_core item: the item's C++ program, held-out inputs, tolerance, and support files (the upstream kernels
tools/fetch_bench.py fetched, and lassi_io.h), with the mesh program in place of the item's TT reference.

A run is two steps through the Tracy kit's run_steps (plans/runs/tracy/profile.py), and only the second touches the
cards: the item's C++ program once on the host CPU in the sandbox, then the mesh program once on the cards through
the sandboxed tt_silicon executor with device_profiler kernel and visible_cards (--visible-cards), its device count
N (--devices) as its fourth argument, under --wall-s seconds. That is one placement (Agent Rule 9). No qualification
runs first, since nothing model-written runs here. The mesh program is judged by binary_io against the C++ program
under the item's tolerance, as the single-device reference is. From a clean checkout on alpha01:

    uv run python plans/runs/multicard/mesh.py --visible-cards 0 --devices 2 --minutes 20 --wall-s 300
    uv run python plans/runs/multicard/mesh.py --visible-cards 0 --devices 2 --build-only
    uv run python plans/runs/multicard/mesh.py --visible-cards 0 --devices 2 --dry-run

--build-only builds the C++ program and the mesh program with the pinned toolchains under
$LASSI_RUNS_ROOT/multicard/<stamp>-build/work and runs nothing: no executor is built, so no device is read or
opened. --dry-run checks the settings and prints the plan only.

Exit codes: 0 the mesh program ran and passed (or both programs built, with --build-only); 1 a build failed with
--build-only; 2 a deadline (a step not started for lack of time, step 2 included after step 1 ran) or a refused
command line (argparse's "error:" line); 3 a stop (the
executor refused the cards, a card run raised, or a quarantine marker exists after the run); 5 (MESH_FAILED) the mesh
program ran but did not pass, or did not run (a build failure in a card run included). The report goes under
$LASSI_RUNS_ROOT/multicard/<stamp>/report: provenance.json, records.jsonl, summary.tsv, and the profiler files.
"""

from __future__ import annotations

import argparse
import datetime
import functools
import hashlib
import importlib.util
import json
import math
import os
import platform
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import ModuleType
from typing import Any

REPO = Path(__file__).resolve().parents[3]
KIT = REPO / "plans" / "runs" / "tracy" / "profile.py"
SUITE = REPO / "assets" / "bench" / "tt-par-v0.yaml"
# The development item the mesh program computes (never a held-out item; Agent Rule 5), and its target.
ITEM = ("tt-par-v0", "vecadd_multi_core", "tt")
MESH_PROGRAM = REPO / "assets" / "bench" / "tt-par-v0" / "vecadd_multi_core" / "tt" / "vecadd_multi_core_mesh.cpp"
# An n300 card holds two chips: one PCIe-attached, one reached over ethernet.
CHIPS_PER_CARD = 2
TILE_ELEMENTS = 32 * 32
MESH_FAILED = 5
TASK = "P17.77"  # the plan task; the owner-queue item is OQ-134
PURPOSE = "eval"  # an evaluation run (lassi.core.stages PURPOSE; Agent Rule 5)
# The card run's memory and CPUs, as the Tracy kit's card runs have them (plans/runs/tracy/profile.py _limits).
MEMORY_MB, CPUS = 32768, 16


@functools.lru_cache(maxsize=None)
def load_kit() -> ModuleType:
    """Return the Tracy kit, plans/runs/tracy/profile.py, loaded once as a module (it lies in no package)."""
    spec = importlib.util.spec_from_file_location("tracy_profile_kit", KIT)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load the Tracy kit from {KIT}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def plan(kit: ModuleType) -> list[Any]:
    """Return the run's two steps: the item's C++ program on the host CPU, then the mesh program on the cards."""
    return [kit.Step("cpp", *ITEM), kit.Step("reference", *ITEM)]


def item_tiles(item: Any) -> int:
    """Return how many 32 x 32 tiles each of the item's inputs holds, from its first input's shape."""
    return math.prod(item.inputs[0]["shape"]) // TILE_ELEMENTS


def check_devices(devices: int, cards: Sequence[int], tiles: int) -> None:
    """Raise ValueError naming devices unless the visible cards hold that many chips and the tiles divide over them.

    The mesh program refuses a count the tiles do not divide before it opens any device; this check refuses it, and
    a mesh larger than the visible cards' chips, before any placement.
    """
    chips = CHIPS_PER_CARD * len(cards)
    if devices < 1 or devices > chips:
        raise ValueError(f"devices must be from 1 to {chips}, the chips of the {len(cards)} visible card(s) "
                         f"({CHIPS_PER_CARD} per n300 card); got {devices}")
    if tiles % devices:
        raise ValueError(f"devices must divide the item's {tiles} tiles, so each device runs the same program; "
                         f"got {devices}")


class MeshWorld:
    """The Tracy kit's world, with the item's TT reference replaced by the mesh program on a 1 x N mesh.

    `inner` is the kit's CardWorld (or a test's fake): every call but the
    three below is its. `card` is the tt_silicon executor, `files` the mesh
    program as {file name: text}, `devices` the mesh's N, and `limits` the
    card run's limits.
    """

    def __init__(self, inner: Any, card: Any, files: Mapping[str, str], devices: int, limits: Any) -> None:
        """Keep the kit's world, the card executor, the mesh program, the device count, and the card run's limits."""
        self.inner, self.card, self.files = inner, card, dict(files)
        self.devices, self.limits = devices, limits

    def program(self, step: Any, *, allow_mismatch: bool = False) -> tuple[str, dict[str, str], dict[str, str]]:
        """Return the kit's program for the step, the mesh program's files in place of the TT reference's."""
        language, files, harness = self.inner.program(step, allow_mismatch=allow_mismatch)
        return language, (dict(self.files) if step.kind == "reference" else files), harness

    def inputs(self, step: Any, artifact: Path) -> list[str]:
        """Stage the item's inputs; the mesh program's arguments end with the device count."""
        arguments = self.inner.inputs(step, artifact)
        return [*arguments, str(self.devices)] if step.kind == "reference" else arguments

    def run_card(self, artifact: Path, inputs: Sequence[str]) -> Any:
        """Run the mesh program once on the cards through the tt_silicon executor, under this run's limits."""
        return self.card.run(artifact, inputs, self.limits)

    def trial(self, step: Any) -> Mapping[str, Any]:
        """Return the kit's saved trial (no candidate runs here)."""
        return self.inner.trial(step)

    def build(self, language: str, files: Mapping[str, str], harness: Mapping[str, str], workdir: Path) -> Path:
        """Build as the kit builds."""
        return self.inner.build(language, files, harness, workdir)

    def run_cpu(self, artifact: Path, inputs: Sequence[str]) -> Any:
        """Run the C++ program on the host CPU as the kit does."""
        return self.inner.run_cpu(artifact, inputs)

    def compare(self, step: Any, expected: Mapping[str, Any], actual: Mapping[str, Any]) -> list[Any]:
        """Compare with binary_io under the item's tolerance, as the kit does."""
        return self.inner.compare(step, expected, actual)

    def quarantined(self) -> list[str]:
        """Return the quarantine markers, as the kit reads them."""
        return self.inner.quarantined()

    def keep_profile(self, artifact: Path, dest: Path) -> list[str]:
        """Copy the card run's profiler files, as the kit does."""
        return self.inner.keep_profile(artifact, dest)


def outcome(code: int, report: Path) -> int:
    """Return run_steps's code, or MESH_FAILED when it is 0 and the mesh program's record did not pass."""
    if code != 0:
        return code
    path = Path(report) / "records.jsonl"
    records = [json.loads(line) for line in path.read_text(encoding="ascii").splitlines()] if path.is_file() else []
    mesh = [record for record in records if record.get("kind") == "reference"]
    return 0 if mesh and mesh[-1].get("passed") is True else MESH_FAILED


def provenance(card: Any, cpu: Any, args: argparse.Namespace) -> dict[str, Any]:
    """Return the run's provenance: commit and clean state, pins, both devices, host, date, and the mesh's settings."""
    from lassi.toolchains import pins

    return {
        "task": TASK, "commit": _git("rev-parse", "HEAD"), "dirty": bool(_git("status", "--porcelain")),
        "pins": {name: pins.read_pin(name) for name in ("tt-metal", "gcc")},
        "device": card.device(), "cpu_device": cpu.device(), "host": platform.node(),
        "date": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "item": list(ITEM), "mesh_program": MESH_PROGRAM.relative_to(REPO).as_posix(),
        "mesh_program_sha256": hashlib.sha256(MESH_PROGRAM.read_bytes()).hexdigest(),
        "visible_cards": list(args.visible_cards), "devices": args.devices, "wall_s": args.wall_s,
        "minutes": args.minutes, "budget_s": args.budget,
    }


def _git(*args: str) -> str:
    """Return a git command's output in the repository."""
    return subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True, check=False).stdout.strip()


def _item() -> Any:
    """Return tt-par-v0's vecadd_multi_core item, read for evaluation."""
    from lassi import bench

    return bench.load_suite(SUITE).item(ITEM[1], purpose=PURPOSE)


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    """Parse the command line; refuse a device count check_devices refuses."""
    kit = load_kit()
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument("--visible-cards", type=kit.parse_cards, required=True,
                        help="card numbers joined by commas, such as 0 or 0,1 (the executor's visible_cards)")
    parser.add_argument("--devices", type=int, required=True, help="N, the mesh's device count (1 x N)")
    parser.add_argument("--minutes", type=float, help="start no step once fewer than --budget seconds are left")
    parser.add_argument("--wall-s", type=float, default=300.0, help="the card run's wall limit (default 300)")
    parser.add_argument("--budget", type=float, default=420.0,
                        help="seconds a step needs to start (default 420: a build and a 300 s run)")
    parser.add_argument("--dry-run", action="store_true", help="check the settings and print the plan; run nothing")
    parser.add_argument("--build-only", action="store_true",
                        help="build both programs with the pinned toolchains; run nothing and open no device")
    args = parser.parse_args(argv)
    if not (args.dry_run or args.build_only) and (args.minutes is None or args.minutes <= 0):
        parser.error("--minutes is required (a positive number) unless --dry-run or --build-only")
    if args.wall_s <= 0:
        parser.error("--wall-s must be a positive number of seconds")
    try:
        check_devices(args.devices, args.visible_cards, item_tiles(_item()))
    except ValueError as error:
        parser.error(str(error))
    return args


def build_programs(kit: ModuleType, world: Any, work: Path) -> int:
    """Build the item's C++ program and the mesh program in `work` with the pinned toolchains; run nothing.

    Return 0 when both built, 1 when either did not (the compiler's tail is printed).
    """
    status = 0
    for number, step in enumerate(plan(kit), 1):
        language, files, harness = world.program(step)
        try:
            artifact = world.build(language, files, harness, work / f"{number:03d}-{step.kind}-{step.item}")
        except kit.BuildError as error:
            print(f"multicard: the {step.kind} build ({language}) failed:\n{error}", flush=True)
            status = 1
            continue
        print(f"multicard: built the {step.kind} program ({language}): {artifact}", flush=True)
    return status


def _mesh_files() -> dict[str, str]:
    """Return the mesh program as {file name: text}."""
    return {MESH_PROGRAM.name: MESH_PROGRAM.read_text(encoding="ascii")}


def _build_only(kit: ModuleType, args: argparse.Namespace, base: Path) -> int:
    """Build both programs under `base`/work with no executor: nothing runs and no device is read or opened."""
    runs_root, scratch = Path(os.environ["LASSI_RUNS_ROOT"]), Path(os.environ["LASSI_SCRATCH"])
    inner = kit.CardWorld(runs_root / "runs", scratch, Path(os.environ["LASSI_TOOLCHAINS"]), None, None)
    (base / "work").mkdir(parents=True)
    inner.build_root = base / "work"
    code = build_programs(kit, MeshWorld(inner, None, _mesh_files(), args.devices, None), base / "work")
    print(f"multicard: build-only exit {code}; builds under {base / 'work'}", flush=True)
    return code


def _card_run(kit: ModuleType, args: argparse.Namespace, base: Path) -> int:
    """Run the item's C++ program on the host CPU and the mesh program once on the cards; return outcome's code."""
    from lassi.core.interfaces import Limits
    from lassi.executors.native import NativeExecutor
    from lassi.executors.tt_silicon import TtSiliconExecutor

    runs_root, scratch = Path(os.environ["LASSI_RUNS_ROOT"]), Path(os.environ["LASSI_SCRATCH"])
    cpu = NativeExecutor()
    try:
        card = kit.card_executor(TtSiliconExecutor, args.visible_cards)
    except Exception as error:  # noqa: BLE001 - DeviceUnavailable or a refused setting: nothing runs
        print(f"multicard: the tt_silicon executor refused the cards: {type(error).__name__}: {error}", flush=True)
        return kit.STOPPED
    inner = kit.CardWorld(runs_root / "runs", scratch, Path(os.environ["LASSI_TOOLCHAINS"]), cpu, card)
    limits = Limits(wall_s=args.wall_s, memory_mb=MEMORY_MB, cpus=CPUS)
    world = MeshWorld(inner, card, _mesh_files(), args.devices, limits)
    (base / "report").mkdir(parents=True)
    (base / "work").mkdir()
    inner.build_root = base / "work"
    record = provenance(card, cpu, args)
    (base / "report" / "provenance.json").write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    print(f"multicard: report {base / 'report'}; device {record['device']}", flush=True)
    deadline = time.monotonic() + args.minutes * 60
    code = kit.run_steps(plan(kit), world, base / "report", base / "work", deadline=deadline, pause_s=0.0,
                         budget_s=args.budget, clock=time.monotonic, sleep=time.sleep)
    final = outcome(code, base / "report")
    print(f"multicard: exit {final}; report {base / 'report'}", flush=True)
    return final


def main(argv: Sequence[str] | None = None) -> int:
    """Print the plan (--dry-run), build both programs (--build-only), or run the mesh program once on the cards."""
    kit = load_kit()
    args = _arguments(argv)
    import resource

    resource.setrlimit(resource.RLIMIT_CORE, (1, 1))  # the 1-byte core limit every run holds (AGENTS.md)
    print(f"multicard: {ITEM[0]}/{ITEM[1]} on a 1 x {args.devices} mesh, cards {args.visible_cards}, "
          f"{MESH_PROGRAM.relative_to(REPO).as_posix()}", flush=True)
    if args.dry_run:
        for number, step in enumerate(plan(kit), 1):
            where = "the cards" if step.kind == "reference" else "the host CPU"
            print(f"{number:3d} {step.kind:9s} {step.suite}/{step.item} -> {step.target} on {where}", flush=True)
        return 0
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    base = Path(os.environ["LASSI_RUNS_ROOT"]) / "multicard" / stamp
    if args.build_only:
        return _build_only(kit, args, base.with_name(f"{stamp}-build"))
    return _card_run(kit, args, base)


if __name__ == "__main__":
    sys.exit(main())
