# Spike: ttsim v1.19.0 Against The Pinned v1.3.4 (Task P17.83)

Date: 2026-12-16, about 03:20 EST, on the workstation. Read-only queries of GitHub's public API for
tenstorrent/ttsim; nothing was downloaded, built, or run. Every fact below is a published upstream fact, not a LASSI
measurement; the install and the reference runs on alpha01 (P17.83, OQ-146 step (2)) are what measure it.

## Why

tt-par attempts stopped at simulator gaps in sweep22 to sweep29 (results/sweep29-20261215, the not_verifiable table),
and the owner asked, on 2026-12-16, to overcome as much of the simulator gap as possible. The pin is v1.3.4 (task
P4.2), the release the pinned tt-metal commit's own CI ran; OQ-147 (a) lets the pin move to v1.19.0 only if all ten
tt-par references pass on it with the pinned tt-metal.

## The Release

Command:

    gh api repos/tenstorrent/ttsim/git/ref/tags/v1.19.0 --jq '.object'
    gh api repos/tenstorrent/ttsim/releases/tags/v1.19.0 \
      --jq '.published_at, (.assets[] | select(.name=="libttsim_wh.so") | {size, digest, browser_download_url})'

Output:

    {"sha":"94604793852c225bfc6cce67ab18ca8c0ee8f6f3","type":"commit","url":"https://api.github.com/repos/tenstorrent/ttsim/git/commits/94604793852c225bfc6cce67ab18ca8c0ee8f6f3"}
    2026-12-15T22:12:54Z
    {"browser_download_url":"https://github.com/tenstorrent/ttsim/releases/download/v1.19.0/libttsim_wh.so","digest":"sha256:81d6fd915eee23150aac3d797d8bb2725b2ad215c868a2885a26cee484064559","size":256256}

So: tag v1.19.0 is ttsim commit 94604793852c225bfc6cce67ab18ca8c0ee8f6f3, published 2026-12-15 22:12 UTC; its
Wormhole library libttsim_wh.so is 256256 bytes with GitHub's sha256 digest 81d6fd91...4064559. toolchains/ttsim.sh
re-hashes the download against the pin before it installs anything.

## Release Notes Bearing On LASSI

Command (the notes of every release after v1.3.4, filtered):

    gh api repos/tenstorrent/ttsim/releases --paginate --jq '.[] | "\(.tag_name) \(.published_at)\n\(.body)"'

Lines that bear on the executor or on the gaps tt-par met (each quoted from the release named):

- v1.13.0 (2026-10-21): "Renamed UnpredictableValueUsed error category to UnpredictableValue". The ttsim executor
  classes UnpredictableValueUsed as undefined behavior and any class it does not list as a gap
  (lassi/executors/ttsim.py, UB_CLASSES), so without a change a v1.19.0 run would read that finding as a gap.
- v1.10.1 (2026-08-14): "Fixed coordinate translation to obey NOC translation registers on WH". tt-par's
  coord_to_tile gaps are NOC coordinate lookups; whether this fix closes them is unmeasured.
- v1.11.5 (2026-10-17): "Added more RV32 FENCE mode support". decode_and_execute_fence and fence_i were among the
  functions behind tt-par's gaps; whether this closes them is unmeasured.
- v1.15.1 (2026-11-02), v1.17.0 (2026-11-23), and v1.17.1 (2026-12-03) reclassified refusals between classes: of
  features ttsim does not plan to implement, from UnimplementedFunctionality to UnsupportedFunctionality; of behavior
  not yet characterized, from UndefinedBehavior and AssertionFailure to UnsupportedFunctionality; of deterministic
  behavior ttsim does not model, from UndefinedBehavior, UnimplementedFunctionality, and UntestedFunctionality to
  UnsupportedFunctionality; v1.18.0 moved Src format codes 12 and 13 on Wormhole the same way, from
  UndefinedBehavior to UnsupportedFunctionality. Each of those target classes is a gap to the executor, so a
  construct that v1.3.4 reported as undefined behavior can be a gap on v1.19.0. The other way, v1.15.1
  "Reclassified refusals of misaligned or off-grid NOC requests, writes to read-only debug registers, and accesses
  to unmapped windows as UndefinedBehavior on WH/BH", so a NOC request v1.3.4 refused as a gap (coord_to_tile's
  UnimplementedFunctionality among them, if it is off-grid) can be undefined behavior on v1.19.0, fed back as a
  failed run; loop.coord_gap_as_error matches only the v1.3.4 line and may never fire there. v1.17.1 "Removed
  UntestedFunctionality error category". Gap counts on the two versions are therefore not like for like; a report
  names the version of every run.
- v1.17.0 lists vector-math speedups (MVMUL, GAPOOL, ELWADD/SUB/MUL; UNPACR). Simulator wall time is never
  performance (Agent Rule 2); any change in a run's wall time is reported, if at all, as simulator wall time.

## What Stays Open

- Whether v1.19.0 runs with the pinned tt-metal 5280a9cf and its UMD at all (the library interface and the soc
  descriptor UMD reads), and whether each tt-par reference still matches its C++ program on it: the reference runs
  answer both. In the owner's window of 2026-12-16 they refused at start on the gcc pin (rx job
  20261216-010222-ttsim1190-2d35), so both stay open for the next window.
- Answered in that job: toolchains/ttsim.sh installed v1.19.0 with the pinned sha256, and objdump reads GLIBC_2.33 as
  the highest C library version it needs (v1.3.4 needs GLIBC_2.14 at most; alpha01 has 2.35).
