#!/usr/bin/env bash
# The preflight of sweep28 (task P17.74), run through `rx run` from a clean checkout in the owner's window of
# 2026-12-15 03:00 to 09:00 EST, before the sweep. It holds the 1-byte core limit as run-suite.sh does, builds the
# two context packs and the two worked-example packs sweep28's recipes name as run-suite.sh builds them, checks that
# each rebuilt manifest equals the tracked one, runs the runner's stage checks (runner._settings, then
# runner._check_stages) on every sweep28 recipe and, since the owner's answer to OQ-140, every sweep29 recipe,
# and, for the owner's window of 2026-12-16 (OQ-146), every sweep30 recipe, then the built half of the held-out
# leak test (tests/bench/test_tt_par_heldout.py) and the same three-line check over the built example fragments,
# which that test does not read (they are gitignored): any run a held-out tt-par file shares with them fails the
# preflight, and the runs the development items share are printed for the record. No model is called and nothing
# runs on a device or on ttsim. It writes the packs' generated files and their manifests in the checkout, the
# tt-pairs-v0-kh sources under $LASSI_SCRATCH/bench, and uv's and pytest's caches.
set -euo pipefail
if ! prlimit --pid $$ --core=1:1 \
  || ! python3 -I -c 'import resource, sys; sys.exit(resource.getrlimit(resource.RLIMIT_CORE) != (1, 1))'; then
  echo "preflight: cannot hold RLIMIT_CORE at exactly 1 byte, soft and hard (prlimit, read back as (1, 1))" >&2
  exit 2
fi
toolchains=${LASSI_TOOLCHAINS:?LASSI_TOOLCHAINS must be set; the gate sets it}
tree="$toolchains/$(source toolchains/tt-metal.pin && echo "$PREFIX_NAME")"
[ -d "$tree" ] || { echo "no tt-metal install at $tree"; exit 1; }
uv run tools/build_tt_context.py --tree "$tree" --name tt-metalium-5280a9cf-full --limit-bytes 131072
uv run tools/build_tt_context.py --tree "$tree" --kernels
git diff --quiet HEAD -- assets/context \
  || { echo "a built context pack's manifest differs from the tracked one"; exit 1; }
uv run tools/build_tt_examples.py build --tree "$tree"
uv run tools/fetch_bench.py assets/bench/tt-pairs-v0-kh.yaml
uv run tools/build_tt_examples.py build --tree "$tree" --spec assets/examples/tt-kh-examples-v0/spec.yaml
git diff --quiet HEAD -- assets/examples \
  || { echo "a built example pack's manifest differs from the tracked one"; exit 1; }
uv run tools/build_tt_examples.py check
uv run tools/build_tt_examples.py check --spec assets/examples/tt-kh-examples-v0/spec.yaml
uv run python - <<'EOF'
from pathlib import Path

from lassi.core import runner
from lassi.core.recipe import load_recipe
from lassi.core.registry import DEFAULT_REGISTRY

paths = sorted(Path("projects/lassi-demo/sweep28").rglob("*.yaml"))
paths += sorted(Path("projects/lassi-demo/sweep29").rglob("*.yaml"))
paths += sorted(Path("projects/lassi-demo/sweep30").rglob("*.yaml"))
for path in paths:
    recipe = load_recipe(path)
    runner._check_stages(recipe, DEFAULT_REGISTRY, runner._settings(recipe))
print(f"the runner's stage checks passed for {len(paths)} sweep28, sweep29, and sweep30 recipes")
EOF
uv run pytest -q -m remote tests/bench/test_tt_par_heldout.py -k built
uv run python - <<'EOF'
import importlib.util
import sys
from pathlib import Path

spec = importlib.util.spec_from_file_location("leak", "tests/bench/test_tt_par_heldout.py")
leak = importlib.util.module_from_spec(spec)
spec.loader.exec_module(leak)
skip = {"spec.yaml", "MANIFEST.yaml"}
built = {}
for pack in ("tt-examples-v0", "tt-kh-examples-v0"):
    for path in sorted(Path("assets/examples", pack).rglob("*")):
        if path.is_file() and path.name not in skip:
            built[str(path)] = path.read_bytes().decode("utf-8", errors="replace")
if not built:
    sys.exit("no built example fragment found under assets/examples")
held = {name: text for item in leak.HELD_OUT for name, text in leak.held_out_files(item).items()}
dev = {}
for item in leak.DEV_ITEMS:
    for path in sorted(Path("assets/bench/tt-par-v0", item).rglob("*")):
        if path.is_file():
            dev[str(path)] = path.read_bytes().decode("utf-8", errors="replace")
held_hits, dev_hits = leak.shared_runs(held, built), leak.shared_runs(dev, built)
print(f"example fragments: {len(built)} files; runs of {leak.RUN_LINES} lines shared with held-out files: "
      f"{len(held_hits)}; with development files: {len(dev_hits)}")
for hit in dev_hits[:60]:
    print(f"  development: {hit}")
if held_hits:
    for hit in held_hits[:20]:
        print(f"  held-out: {hit}")
    sys.exit("a held-out tt-par file shares lines with a built example fragment")
EOF
