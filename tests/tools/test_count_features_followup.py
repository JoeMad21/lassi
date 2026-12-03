"""Tests for plans/runs/window/count_features.py counting follow-up requests (task P17.80).

plans/p17-portable.md, task P17.80: loop.missing_file_followup records a
follow-up for the files a reply left out under its own request stage,
followup (lassi.core.stages FOLLOWUP), and count_features.py counts those
requests beside generate, compile_loop, run_loop, and restart.

The script is standard-library only and is imported here by its path. The
trial records are SYNTHETIC: their counts are fixture values, not
measurements.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from types import ModuleType

import pytest

REPO = Path(__file__).resolve().parents[2]
SCRIPT = REPO / "plans" / "runs" / "window" / "count_features.py"
FOLLOWUP = "followup"
# The request stages the script counted before this task, in its column order.
FORMER = ("generate", "compile_loop", "run_loop", "restart")
STAMP = "20261203-000000"
# A SYNTHETIC trial's requests: one generate, two follow-ups, and one of each other stage.
REQUEST_STAGES = ("generate", FOLLOWUP, "compile_loop", FOLLOWUP, "run_loop", "restart")


@pytest.fixture(scope="module")
def tool() -> ModuleType:
    """Import the script as a module."""
    spec = importlib.util.spec_from_file_location("count_features_under_test", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["count_features_under_test"] = module
    spec.loader.exec_module(module)
    return module


def write_trial(root: Path, stages: Sequence[str]) -> Path:
    """Write a SYNTHETIC trial.json whose requests carry `stages` under one sweep run tree; return its path."""
    folder = root / "runs" / f"sweep-{STAMP}-syn" / "proj" / "arm" / "syn-suite" / "cpp-tt" / "syn-item" / "run01"
    folder.mkdir(parents=True)
    trial = {
        "trial_id": "proj/arm/syn-suite/cpp-tt/syn-item/run01",
        "final": {"stage_reached": "S5", "alignment": 1.0, "corrections": len(stages) - 1, "end_reason": None},
        "requests": [{"index": index, "stage": stage, "diagnostics": []} for index, stage in enumerate(stages)],
    }
    path = folder / "trial.json"
    path.write_text(json.dumps(trial), encoding="ascii")
    return path


def test_followup_is_counted_beside_the_former_stages(tool: ModuleType) -> None:
    assert FOLLOWUP in tool.STAGES, f"count_features.py counts no {FOLLOWUP} requests: {tool.STAGES}"
    assert tuple(stage for stage in tool.STAGES if stage != FOLLOWUP) == FORMER, "the former columns stay in order"


def test_the_tsv_has_a_followup_column_with_each_trials_count(tool: ModuleType, tmp_path: Path) -> None:
    write_trial(tmp_path / "root", REQUEST_STAGES)
    out = tmp_path / "out" / "features.tsv"
    assert tool.main([str(tmp_path / "root"), STAMP, str(out)]) == 0
    header, row, *rest = [line.split("\t") for line in out.read_text(encoding="ascii").splitlines()]
    assert rest == [], "one trial, one row"
    columns = dict(zip(header, row, strict=True))
    assert columns.get(FOLLOWUP) == "2", columns
    assert [columns[stage] for stage in FORMER] == ["1", "1", "1", "1"], "each former stage counted as before"
