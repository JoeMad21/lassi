"""Tests for task P17.75: plans/runs/tracy/list_ttpar.py, the lister of the tt-par trial files on the build host.

Bible: Execution Backends (tt_silicon), Result Record, Agent Rules 1, 2,
and 17. plans/p17-portable.md, task P17.75; plans/OWNER-QUEUE.md, OQ-133
(the device profiles of every card run, failed ones included).

The contract these tests fix:

1. The script is stdlib-only, plain ASCII, and parses as Python 3.10: it
   runs on the build host under python3, read-only.
2. candidate_rows(entries), each entry (relative trial path, trial dict)
   with the path <sweepdir>/<arm>/<model>/<bench>/<direction>/<item>/runNN/
   trial.json, keeps an entry only when its bench is tt-par-v0 or
   tt-par-v0-kh, its direction cpp-tt or cpp-ttkh, its final attempt reached
   S5, and its host-compute guard is not True, whatever the final attempt's
   alignment. It drops a repeat of the same (bench, item, target, files
   digest), keeping the first in sorted path order. It returns the
   candidates.tsv rows in profile.py's COLUMNS order (order, suite, item,
   source cpp, target tt or ttkh, model, sweep, files_sha1 as
   profile.files_digest of the final files, trial as the relative path),
   ordered by item, then model, then sweep, with order numbered from 1, and
   a dict counting the drops by reason ("not tt-par", "not S5", "host
   compute", "repeat"). It changes no entry. Every row reads back with
   profile.read_candidates and passes profile.candidate_files(trial,
   files_sha1, allow_mismatch=True).
3. main(argv) takes the runs root and one or more sweep-directory prefixes,
   reads every <root>/<prefix>*/*/*/*/*/*/run*/trial.json, writes nothing,
   and prints a comment header with the drop counts, the COLUMNS header, and
   the rows.

Every path, trial, file set, model name, and sweep name here is SYNTHETIC.
No value here is a measurement, and nothing here is a simulator or silicon
result.
"""

from __future__ import annotations

import ast
import copy
import hashlib
import importlib.util
import json
import re
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

REPO = Path(__file__).resolve().parents[2]
TRACY = REPO / "plans" / "runs" / "tracy"
SCRIPT = TRACY / "list_ttpar.py"
PROFILE = TRACY / "profile.py"

COLUMNS = ("order", "suite", "item", "source", "target", "model", "sweep", "files_sha1", "trial")
HEADER = "\t".join(COLUMNS)
REASONS = ("not tt-par", "not S5", "host compute", "repeat")
TT_PAR, TT_PAR_KH = "tt-par-v0", "tt-par-v0-kh"

# SYNTHETIC sweep, arm, and model directory names; each pair has equal lengths, so a sort by text and a sort by
# path parts agree on them.
SWEEP_A, SWEEP_B, SWEEP_D = "sweep23-SYNTHETIC-a", "sweep23-SYNTHETIC-b", "sweep24-SYNTHETIC-d"
ARM, ARM_B = "SYNTHETIC-arm-a", "SYNTHETIC-arm-b"
MODEL_A, MODEL_B = "SYNTHETIC-model-a", "SYNTHETIC-model-b"
# tt-par-v0 item names, used here as SYNTHETIC directory names only.
COL_MAX, PAD, ROW_SUM, TRANSPOSE, VECADD = ("col_max", "pad_multi_core", "row_sum", "transpose_2d",
                                            "vecadd_multi_core")
MISSING = object()


def load(path: Path, name: str) -> ModuleType:
    """Load the script at `path` as module `name`; fail clearly while it does not exist."""
    assert path.is_file(), f"{path.relative_to(REPO).as_posix()} is missing"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def lister() -> ModuleType:
    """Return plans/runs/tracy/list_ttpar.py loaded as a module."""
    return load(SCRIPT, "tracy_list_ttpar_under_test")


@pytest.fixture(scope="module")
def tracy() -> ModuleType:
    """Return plans/runs/tracy/profile.py loaded as a module, the reader every listed row must pass."""
    return load(PROFILE, "tracy_profile_for_list_ttpar")


def digest(files: Mapping[str, str]) -> str:
    """Return the contract's files digest: the first 10 hex digits of sha1 of the sorted-key JSON."""
    return hashlib.sha1(json.dumps(dict(files), sort_keys=True).encode()).hexdigest()[:10]


def files_for(tag: str) -> dict[str, str]:
    """Return a SYNTHETIC final file set that differs for each tag."""
    return {"host.cpp": f"SYNTHETIC host program {tag}", "kernels/compute.cpp": f"SYNTHETIC kernel {tag}"}


def attempt(files: Mapping[str, str], *, stage: str = "S5", alignment: Any = 0.0,
            guards: Any = MISSING) -> dict[str, Any]:
    """Return a SYNTHETIC attempt as trial.json holds one, with only the fields the lister reads."""
    record: dict[str, Any] = {"stage_reached": stage, "alignment": alignment, "files": dict(files)}
    if guards is not MISSING:
        record["guards"] = guards
    return record


def trial(files: Mapping[str, str], **final: Any) -> dict[str, Any]:
    """Return a SYNTHETIC trial: an earlier attempt that stopped at S2, then the final attempt."""
    return {"attempts": [attempt({"host.cpp": "SYNTHETIC first try"}, stage="S2", alignment=None),
                         attempt(files, **final)]}


def trial_path(*, item: str = VECADD, sweep: str = SWEEP_A, arm: str = ARM, model: str = MODEL_A,
               bench: str = TT_PAR, direction: str = "cpp-tt", run: str = "run01") -> str:
    """Return a SYNTHETIC trial path relative to the runs root, in the sweeps' layout."""
    return f"{sweep}/{arm}/{model}/{bench}/{direction}/{item}/{run}/trial.json"


def expected_row(order: int, path: str, files: Mapping[str, str]) -> str:
    """Return the candidates.tsv row the contract gives for the kept entry at `path` with final `files`."""
    sweep, _arm, model, bench, direction, item = path.split("/")[-8:-2]
    target = direction.split("-", 1)[1]
    return "\t".join((str(order), bench, item, "cpp", target, model, sweep, digest(files), path))


def cells(rows: Sequence[str]) -> list[tuple[str, ...]]:
    """Return each row's cells after the order column, sorted, for a comparison that ignores the row order."""
    return sorted(tuple(row.split("\t")[1:]) for row in rows)


def counts(drops: Mapping[str, int]) -> dict[str, int]:
    """Return the nonzero drop counts; fail on a reason outside REASONS."""
    assert set(drops) <= set(REASONS), sorted(drops)
    return {reason: count for reason, count in drops.items() if count}


# ---------------------------------------------------------------------------
# The script (contract point 1)


def test_the_script_is_stdlib_only_ascii_and_python_3_10(lister: ModuleType) -> None:
    tree = ast.parse(SCRIPT.read_text(encoding="ascii"), feature_version=(3, 10))
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names |= {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom):
            names.add((node.module or "").split(".")[0])
    assert sorted(name for name in names if name not in sys.stdlib_module_names) == []


# ---------------------------------------------------------------------------
# candidate_rows: what is kept (contract point 2)

KEPT_FINALS = {
    "alignment-zero": {"alignment": 0.0},
    "alignment-half": {"alignment": 0.5},
    "alignment-null": {"alignment": None},
    "alignment-exact": {"alignment": 1.0},
    "alignment-mean": {"alignment": {"mean": 0.5, "per_input": [1.0, 0.0]}},
    "alignment-mean-null": {"alignment": {"mean": None, "per_input": []}},
    "guards-null": {"guards": None},
    "host-compute-false": {"guards": {"host_compute": False}},
    "host-compute-null": {"guards": {"host_compute": None, "host_compute_not_checked": "SYNTHETIC"}},
}


@pytest.mark.parametrize("final", list(KEPT_FINALS.values()), ids=list(KEPT_FINALS))
def test_candidate_rows_keeps_a_tt_par_translation_that_reached_s5_whatever_its_alignment(
    lister: ModuleType, final: dict[str, Any]
) -> None:
    files, path = files_for("kept"), trial_path()
    rows, drops = lister.candidate_rows([(path, trial(files, **final))])
    assert rows == [expected_row(1, path, files)]
    assert counts(drops) == {}


@pytest.mark.parametrize(("bench", "direction"), [(TT_PAR, "cpp-tt"), (TT_PAR, "cpp-ttkh"), (TT_PAR_KH, "cpp-ttkh"),
                                                  (TT_PAR_KH, "cpp-tt")],
                         ids=["par-tt", "par-ttkh", "kh-ttkh", "kh-tt"])
def test_candidate_rows_keeps_both_tt_par_suites_and_both_targets(lister: ModuleType, bench: str,
                                                                  direction: str) -> None:
    files, path = files_for("kept"), trial_path(bench=bench, direction=direction)
    rows, drops = lister.candidate_rows([(path, trial(files))])
    assert rows == [expected_row(1, path, files)]
    assert rows[0].split("\t")[4] == direction.split("-", 1)[1]
    assert counts(drops) == {}


def test_candidate_rows_of_no_entries_is_empty(lister: ModuleType) -> None:
    rows, drops = lister.candidate_rows([])
    assert rows == []
    assert counts(drops) == {}


# ---------------------------------------------------------------------------
# candidate_rows: what is dropped, and the counts (contract point 2)


def mixed_entries() -> list[tuple[str, dict[str, Any]]]:
    """Return SYNTHETIC entries, in no sorted order: four kept, and each rule dropping a different number.

    Dropped: 4 not tt-par, 3 not S5, 1 host compute, 2 repeat (of the first kept vecadd entry).
    """
    vecadd, late = files_for("vecadd"), files_for("late")
    return [
        (trial_path(sweep=SWEEP_B), trial(vecadd)),                                            # repeat
        (trial_path(), trial(vecadd, alignment=0.5)),                                          # kept
        (trial_path(bench="tt-pairs-v0"), trial(files_for("pairs"))),                         # not tt-par
        (trial_path(bench="bale-v0-tt", direction="cpp-ttkh"), trial(files_for("bale"))),     # not tt-par
        (trial_path(direction="cpp-ttkernel"), trial(files_for("ttkernel"))),                 # not tt-par
        (trial_path(bench="tt-pairs-v0-kh", direction="cpp-ttkh"), trial(files_for("kh"))),   # not tt-par
        (trial_path(item=ROW_SUM), trial(files_for("s4"), stage="S4")),                       # not S5
        (trial_path(item=ROW_SUM, model=MODEL_B), {"attempts": []}),                          # not S5
        (trial_path(item=COL_MAX, model=MODEL_B),
         {"attempts": [attempt(late, alignment=1.0), attempt(late, stage="S2")]}),            # not S5
        (trial_path(item=TRANSPOSE, model=MODEL_B), trial(files_for("host"), guards={"host_compute": True})),
        (trial_path(item=TRANSPOSE, bench=TT_PAR_KH, direction="cpp-ttkh"),
         trial(files_for("transpose"), alignment=None)),                                     # kept
        (trial_path(model=MODEL_B), trial(vecadd, alignment=1.0)),                             # repeat
        (trial_path(item=COL_MAX), trial(files_for("colmax"), alignment={"mean": 0.0, "per_input": [0.0]},
                                         guards={"host_compute": False})),                     # kept
        (trial_path(item=ROW_SUM, sweep=SWEEP_B), trial(files_for("rowsum"), alignment=1.0)),  # kept
    ]


MIXED_DROPS = {"not tt-par": 4, "not S5": 3, "host compute": 1, "repeat": 2}


def mixed_kept() -> list[tuple[str, dict[str, str]]]:
    """Return the kept entries of mixed_entries as (path, final files), in the contract's order."""
    return [
        (trial_path(item=COL_MAX), files_for("colmax")),
        (trial_path(item=ROW_SUM, sweep=SWEEP_B), files_for("rowsum")),
        (trial_path(item=TRANSPOSE, bench=TT_PAR_KH, direction="cpp-ttkh"), files_for("transpose")),
        (trial_path(), files_for("vecadd")),
    ]


def test_candidate_rows_drops_and_counts_each_rule(lister: ModuleType) -> None:
    entries = mixed_entries()
    snapshot = copy.deepcopy(entries)
    rows, drops = lister.candidate_rows(entries)
    assert isinstance(rows, list) and isinstance(drops, dict)
    assert rows == [expected_row(order, path, files) for order, (path, files) in enumerate(mixed_kept(), 1)]
    assert counts(drops) == MIXED_DROPS
    assert entries == snapshot, "candidate_rows changed an entry"


@pytest.mark.parametrize("trial_value", [
    {"attempts": [attempt(files_for("x"), stage="S4", alignment=1.0)]},
    {"attempts": []},
    {"attempts": [attempt(files_for("x")), attempt(files_for("x"), stage="S3")]},
], ids=["final-s4", "no-attempts", "earlier-s5-only"])
def test_candidate_rows_drops_a_trial_whose_final_attempt_did_not_reach_s5(lister: ModuleType,
                                                                          trial_value: dict[str, Any]) -> None:
    rows, drops = lister.candidate_rows([(trial_path(), trial_value)])
    assert rows == []
    assert counts(drops) == {"not S5": 1}


@pytest.mark.parametrize(("bench", "direction"), [("tt-pairs-v0", "cpp-tt"), ("tt-pairs-v0-kh", "cpp-ttkh"),
                                                  ("bale-v0-tt", "cpp-tt"), (TT_PAR, "cpp-ttkernel"),
                                                  (TT_PAR_KH, "cpp-omp")],
                         ids=["pairs", "pairs-kh", "bale", "par-ttkernel", "kh-omp"])
def test_candidate_rows_drops_a_trial_that_is_not_a_tt_par_translation(lister: ModuleType, bench: str,
                                                                       direction: str) -> None:
    rows, drops = lister.candidate_rows([(trial_path(bench=bench, direction=direction), trial(files_for("x")))])
    assert rows == []
    assert counts(drops) == {"not tt-par": 1}


def test_candidate_rows_drops_a_trial_that_computes_on_the_host(lister: ModuleType) -> None:
    entry = (trial_path(), trial(files_for("x"), alignment=1.0, guards={"host_compute": True}))
    rows, drops = lister.candidate_rows([entry])
    assert rows == []
    assert counts(drops) == {"host compute": 1}


# ---------------------------------------------------------------------------
# candidate_rows: repeats (contract point 2)

REPEATS = {
    "other-sweep": {"sweep": SWEEP_B},
    "other-model": {"model": MODEL_B},
    "other-arm": {"arm": ARM_B},
    "other-run": {"run": "run02"},
}


@pytest.mark.parametrize("given", ["sorted", "reversed"])
@pytest.mark.parametrize("other", list(REPEATS.values()), ids=list(REPEATS))
def test_candidate_rows_keeps_the_first_of_a_repeat_in_sorted_path_order(lister: ModuleType, other: dict[str, str],
                                                                         given: str) -> None:
    files = files_for("same")
    paths = sorted([trial_path(), trial_path(**other)])
    # The two attempts' SYNTHETIC alignments differ: the repeat's key holds no alignment.
    entries = [(path, trial(files, alignment=0.5 * index)) for index, path in enumerate(paths)]
    if given == "reversed":
        entries.reverse()
    rows, drops = lister.candidate_rows(entries)
    assert rows == [expected_row(1, paths[0], files)]
    assert counts(drops) == {"repeat": 1}


NOT_REPEATS = {
    "other-bench": {"bench": TT_PAR_KH},
    "other-item": {"item": ROW_SUM},
    "other-target": {"direction": "cpp-ttkh"},
}


@pytest.mark.parametrize("other", list(NOT_REPEATS.values()), ids=list(NOT_REPEATS))
def test_candidate_rows_keeps_the_same_files_under_another_bench_item_or_target(lister: ModuleType,
                                                                               other: dict[str, str]) -> None:
    files = files_for("same")
    first, second = trial_path(), trial_path(**other)
    rows, drops = lister.candidate_rows([(second, trial(files)), (first, trial(files))])
    assert cells(rows) == cells([expected_row(0, first, files), expected_row(0, second, files)])
    assert [row.split("\t")[0] for row in rows] == ["1", "2"]
    assert counts(drops) == {}


# ---------------------------------------------------------------------------
# candidate_rows: order (contract point 2)


def test_candidate_rows_orders_by_item_then_model_then_sweep(lister: ModuleType) -> None:
    # Path order (sweep first) and an item, sweep, model order both differ from the contract's order.
    expected = [(COL_MAX, MODEL_A, SWEEP_A), (COL_MAX, MODEL_A, SWEEP_B), (COL_MAX, MODEL_B, SWEEP_A),
                (ROW_SUM, MODEL_A, SWEEP_A), (VECADD, MODEL_A, SWEEP_A)]
    given = [expected[index] for index in (3, 1, 4, 2, 0)]

    def entry(item: str, model: str, sweep: str) -> tuple[str, dict[str, str]]:
        """Return the SYNTHETIC path and final files of one (item, model, sweep)."""
        return trial_path(item=item, model=model, sweep=sweep), files_for(f"{item} {model} {sweep}")

    rows, drops = lister.candidate_rows([(path, trial(files)) for path, files in (entry(*key) for key in given)])
    assert rows == [expected_row(order, *entry(*key)) for order, key in enumerate(expected, 1)]
    assert counts(drops) == {}


# ---------------------------------------------------------------------------
# candidate_rows: the round trip through profile.py (contract point 2)


def test_every_row_reads_back_and_passes_candidate_files_with_allow_mismatch(lister: ModuleType, tracy: ModuleType,
                                                                            tmp_path: Path) -> None:
    entries = mixed_entries()
    rows, _ = lister.candidate_rows(entries)
    assert rows
    path = tmp_path / "candidates.tsv"
    path.write_text("".join(f"{line}\n" for line in ["# SYNTHETIC", HEADER, *rows]), encoding="ascii")
    found = tracy.read_candidates(path)
    assert [candidate.order for candidate in found] == list(range(1, len(rows) + 1))
    trials = dict(entries)
    for candidate in found:
        final = trials[candidate.trial]["attempts"][-1]
        assert candidate.files_sha1 == tracy.files_digest(final["files"])
        assert tracy.candidate_files(trials[candidate.trial], candidate.files_sha1, allow_mismatch=True) == \
            final["files"]


# ---------------------------------------------------------------------------
# main (contract point 3)


def outside_entries() -> list[tuple[str, dict[str, Any]]]:
    """Return SYNTHETIC trials main must not read: another sweep's prefix, a deeper path, and a non-run directory."""
    return [
        (trial_path(sweep="sweep22-SYNTHETIC-c"), trial(files_for("old sweep"))),
        (f"{SWEEP_A}/{ARM}/{MODEL_A}/{TT_PAR}/cpp-tt/{VECADD}/run01/extra/trial.json", trial(files_for("deep"))),
        (trial_path(item="vecadd_sharding", run="final"), trial(files_for("not a run"))),
    ]


def second_prefix_entry() -> tuple[str, dict[str, Any]]:
    """Return a SYNTHETIC kept trial under the second prefix (sweep24)."""
    return trial_path(item=PAD, sweep=SWEEP_D), trial(files_for("pad"), alignment=0.0)


def write_tree(root: Path, entries: Sequence[tuple[str, Mapping[str, Any]]]) -> None:
    """Write each entry's trial as JSON at its path under `root`."""
    for relative, content in entries:
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(content), encoding="utf-8")


@pytest.fixture
def runs_root(tmp_path: Path) -> Path:
    """Return a SYNTHETIC runs root holding the mixed entries, the second prefix's entry, and the outside ones."""
    root = tmp_path / "lassi-runs" / "runs"
    write_tree(root, [*mixed_entries(), second_prefix_entry(), *outside_entries()])
    return root


def main_lines(lister: ModuleType, capsys: pytest.CaptureFixture[str], root: Path) -> list[str]:
    """Run main on `root` with the prefixes sweep23 and sweep24 and return the lines it printed."""
    lister.main([str(root), "sweep23", "sweep24"])
    return capsys.readouterr().out.splitlines()


def main_expected_rows() -> list[str]:
    """Return the rows main must print for runs_root: the mixed entries' kept ones and the second prefix's entry."""
    path, content = second_prefix_entry()
    kept = sorted([*mixed_kept(), (path, content["attempts"][-1]["files"])], key=lambda pair: pair[0].split("/")[-3])
    return [expected_row(order, path, files) for order, (path, files) in enumerate(kept, 1)]


def test_main_prints_comments_the_header_and_the_rows_under_the_prefixes(lister: ModuleType, runs_root: Path,
                                                                        capsys: pytest.CaptureFixture[str]) -> None:
    lines = main_lines(lister, capsys, runs_root)
    assert HEADER in lines, lines
    index = lines.index(HEADER)
    assert index > 0, "a comment header comes first"
    assert all(line.startswith("#") for line in lines[:index]), lines[:index]
    assert lines[index + 1:] == main_expected_rows()


def test_main_prints_the_drop_counts_in_its_comment_header(lister: ModuleType, runs_root: Path,
                                                           capsys: pytest.CaptureFixture[str]) -> None:
    lines = main_lines(lister, capsys, runs_root)
    comments = lines[:lines.index(HEADER)] if HEADER in lines else lines
    for reason, count in MIXED_DROPS.items():
        near = re.compile(rf"(?<!\d){count}(?!\d)\D{{0,20}}{re.escape(reason)}|{re.escape(reason)}\D{{0,20}}"
                          rf"(?<!\d){count}(?!\d)")
        assert any(near.search(line) for line in comments), (reason, count, comments)


def test_main_output_reads_back_as_a_candidates_file(lister: ModuleType, tracy: ModuleType, runs_root: Path,
                                                     tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = tmp_path / "candidates-ttpar.tsv"
    path.write_text("".join(f"{line}\n" for line in main_lines(lister, capsys, runs_root)), encoding="ascii")
    found = tracy.read_candidates(path)
    assert len(found) == len(main_expected_rows())
    for candidate in found:
        saved = json.loads((runs_root / candidate.trial).read_text(encoding="utf-8"))
        files = tracy.candidate_files(saved, candidate.files_sha1, allow_mismatch=True)
        assert files == saved["attempts"][-1]["files"]


def test_main_writes_nothing(lister: ModuleType, runs_root: Path, tmp_path: Path,
                             capsys: pytest.CaptureFixture[str]) -> None:
    def tree() -> dict[str, bytes]:
        """Return every file under tmp_path with its bytes."""
        return {path.relative_to(tmp_path).as_posix(): path.read_bytes() for path in tmp_path.rglob("*")
                if path.is_file()}

    before = tree()
    main_lines(lister, capsys, runs_root)
    assert tree() == before
