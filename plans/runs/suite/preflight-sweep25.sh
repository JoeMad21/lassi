#!/usr/bin/env bash
# The preflight of sweep25 (task P17.74; OQ-138), run through `rx run` from a clean checkout in the owner's window,
# before the sweep. It holds the 1-byte core limit as run-suite.sh does, builds the two context packs sweep25's
# recipes name as run-suite.sh builds them (tt-metalium-5280a9cf-full, tt-metalium-5280a9cf-kh), checks that each
# rebuilt MANIFEST.yaml equals the tracked one, runs the runner's stage checks (runner._settings, then
# runner._check_stages, whose lookup check needs the built packs) on every sweep25 and sweep24 recipe, then the
# built half of the held-out leak test (tests/bench/test_tt_par_heldout.py). No model is called and nothing runs on a device or on
# ttsim. It writes the packs' generated files and their manifests in the checkout, and uv's and pytest's caches.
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
git diff --quiet HEAD -- assets/context || { echo "a built pack's manifest differs from the tracked one"; exit 1; }
uv run python - <<'EOF'
from pathlib import Path

from lassi.core import runner
from lassi.core.recipe import load_recipe
from lassi.core.registry import DEFAULT_REGISTRY

paths = sorted(Path("projects/lassi-demo/sweep25").rglob("*.yaml"))
paths += sorted(Path("projects/lassi-demo/sweep24").rglob("*.yaml"))
for path in paths:
    recipe = load_recipe(path)
    runner._check_stages(recipe, DEFAULT_REGISTRY, runner._settings(recipe))
print(f"the runner's stage checks passed for {len(paths)} sweep25 and sweep24 recipes")
EOF
uv run pytest -q -m remote tests/bench/test_tt_par_heldout.py -k built
