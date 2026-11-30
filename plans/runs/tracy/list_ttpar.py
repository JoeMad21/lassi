"""List the tt-par translations that ran to S5 on ttsim as a candidates file for the Tracy kit (task P17.75).

Run on the build host from a clean checkout, read-only, through `rx run` (python3 3.10, the standard library only):

    python3 plans/runs/tracy/list_ttpar.py "$LASSI_RUNS_ROOT/runs" sweep-20261129-2245 sweep-20261117-

It reads every <runs root>/<prefix>*/<arm>/<model>/<bench>/<direction>/<item>/run*/trial.json and prints a
candidates file (profile.py's COLUMNS) of the tt-par translations whose final attempt reached S5 on ttsim, a
simulator, whatever its alignment, and whose host-compute guard is not True: the programs profile.py
--include-mismatch would run on the cards once the owner answers OQ-135. A comment header counts the trials each
rule dropped. It prints to stdout and writes no file.
"""

from __future__ import annotations

import glob
import hashlib
import json
import os
import sys
from collections.abc import Mapping, Sequence
from typing import Any

COLUMNS = ("order", "suite", "item", "source", "target", "model", "sweep", "files_sha1", "trial")
BENCHES = ("tt-par-v0", "tt-par-v0-kh")
DIRECTIONS = {"cpp-tt": "tt", "cpp-ttkh": "ttkh"}
REASONS = ("not tt-par", "not S5", "host compute", "repeat")


def files_digest(files: Mapping[str, str]) -> str:
    """Return the first 10 hex digits of the sha1 of the files as sorted JSON (profile.py's files_digest)."""
    return hashlib.sha1(json.dumps(dict(files), sort_keys=True).encode()).hexdigest()[:10]


def _why_dropped(parts: Sequence[str], trial: Mapping[str, Any]) -> str | None:
    """Return the REASONS entry that drops a trial (before the repeat check), or None when it is kept."""
    if len(parts) < 8 or parts[-5] not in BENCHES or parts[-4] not in DIRECTIONS:
        return "not tt-par"
    attempts = trial.get("attempts") or []
    if not attempts or attempts[-1].get("stage_reached") != "S5":
        return "not S5"
    if (attempts[-1].get("guards") or {}).get("host_compute") is True:
        return "host compute"
    return None


def candidate_rows(entries: Sequence[tuple[str, Mapping[str, Any]]]) -> tuple[list[str], dict[str, int]]:
    """Return the candidates rows of `entries` (relative trial path, trial) and the drops counted by reason."""
    drops = {reason: 0 for reason in REASONS}
    kept: list[tuple[str, str, str, str, str, str, str]] = []
    seen: set[tuple[str, str, str, str]] = set()
    for path, trial in sorted(entries, key=lambda entry: entry[0]):
        parts = path.split("/")
        reason = _why_dropped(parts, trial)
        if reason is not None:
            drops[reason] += 1
            continue
        bench, target, item = parts[-5], DIRECTIONS[parts[-4]], parts[-3]
        digest = files_digest(trial["attempts"][-1].get("files") or {})
        if (bench, item, target, digest) in seen:
            drops["repeat"] += 1
            continue
        seen.add((bench, item, target, digest))
        kept.append((item, parts[-6], parts[-8], bench, target, digest, path))
    kept.sort(key=lambda row: (row[0], row[1], row[2]))
    rows = [f"{number}\t{bench}\t{item}\tcpp\t{target}\t{model}\t{sweep}\t{digest}\t{path}"
            for number, (item, model, sweep, bench, target, digest, path) in enumerate(kept, 1)]
    return rows, drops


def main(argv: Sequence[str]) -> int:
    """Print the candidates file for the runs root and sweep-directory prefixes in `argv`; return 0."""
    if len(argv) < 2:
        print("usage: list_ttpar.py RUNS_ROOT PREFIX [PREFIX ...]", file=sys.stderr)
        return 2
    root, prefixes = argv[0], argv[1:]
    entries = []
    for prefix in prefixes:
        for path in sorted(glob.glob(os.path.join(root, f"{prefix}*", "*", "*", "*", "*", "*", "run*", "trial.json"))):
            with open(path, encoding="utf-8") as handle:
                entries.append((os.path.relpath(path, root).replace(os.sep, "/"), json.load(handle)))
    rows, drops = candidate_rows(entries)
    print("# tt-par translations whose final attempt reached S5 on ttsim, any alignment, host-compute guard not True")
    print(f"# (plans/runs/tracy/list_ttpar.py over {', '.join(prefixes)}); trial is relative to the runs root.")
    print(f"# {len(entries)} trial files read, {len(rows)} kept")
    for reason in REASONS:
        print(f"# dropped, {reason}: {drops[reason]}")
    print("\t".join(COLUMNS))
    for row in rows:
        print(row)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
