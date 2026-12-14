# sweep27, 2026-12-14: gemma-4-31B on tt-par's development items, ttsim alone

Provenance: provenance.json (rx job 20261213-235620-sweep27-49ef; clean commit 9f0f33a34bc0a9f24bf513dd18e30d93483db06c;
alpha01, Ubuntu 22.04.5 LTS; started 2026-12-13 23:56:20 and ended 2026-12-14 00:50:18 host time, PST, so 02:56 to
03:50 EST; state done, rc 0; pins as provenance.json lists them, ttsim v1.3.4 on tt-metal 5280a9cf and gcc
12.3.0-1ubuntu1~22.04.4). It ran in the owner's window of 2026-12-14 02:40 to 04:30 EST (OQ-143), after the pin
check refused every recipe of the first launch (rx job 20261213-234136-sweep27-fdf1) and the owner moved the gcc pin
(OQ-144). The model, furiosa-ai/gemma-4-31B-it-FP8-block@v2026.4, was served with furiosa-venv-2026.4
(night/models-gemma4-31b.tsv) on RNGD npu0 to npu3 (night/sweep-1-gemma4-31b.log). Every TT program ran on ttsim, a
simulator; no TT program ran on a Tenstorrent card (night/tables/final_tests.tsv holds no row of this pass), and
nothing here is a simulator timing or a performance figure (Agent Rule 2). Development items only (Agent Rule 5).
Counts below are [MEASURED, ttsim v1.3.4 on alpha01].

## What ran

projects/lassi-demo/sweep27/gemma4-31b: fourteen recipes side by side, one trial per item, loop.max_corrections 8
(night/recipes/): sweep26's ten lookup rungs (bare, sk0, sk1, p2sk0, p2sk1, each host and kh), its two feedback rungs
(p2sk1fb-host, -kh, which have no lookup), and two rungs with every convergence opt-in but host_compute_as_error, which
waits on OQ-140 (p2sk1all-host, -kh). The sweep's own deadline, 04:00 EST (01:00 host time), ended the runs: each recipe
had "at most 3178 s" from the server's ready line and ended rc=124 at 00:50:01 host time (night/sweep-1-gemma4-31b.log,
output.log); trials still running then left no trial record in the pulled tables.

## Results

Thirteen trials finished, all on tt-par-v0 matmul_multicore_reuse (p2sk1fb-host finished none). None passed: every one
used all 8 corrections and ended at correction-cap (night/features-20261213-2356.tsv; night/tables/passes.tsv for this
pass).

| Final stage | Trials | Rungs |
| --- | --- | --- |
| S5, ran cleanly, outputs wrong (alignment 0.0) | 2 | p2sk1-host, sk1-kh |
| S4, compiled, run failed | 8 | p2sk0-host, p2sk1-kh, p2sk1all-host, p2sk1all-kh, p2sk1fb-kh, sk0-host, sk0-kh, sk1-host |
| S1, did not compile | 3 | bare-host, bare-kh, p2sk0-kh |

Of the 104 corrections, 78 were run-error corrections (run_loop) and 26 compile corrections (compile_loop). The lookup
rungs made 24 of those compile corrections and carried 21 looked-up notes among them (looked-up_notes); p2sk1fb has no
lookup. No missing-file follow-up was asked (the followup column is 0 in every row). night/tables/passes.tsv counts
simulator-gap attempts of p2sk0 (5), p2sk1 (3), and sk1 (1); night/tables/not_verifiable.tsv lists them, each an
UnimplementedFunctionality at S4.

## What this can and cannot say

- One model, one item, one trial per rung, under an hour of runs: too few trials to compare rungs or to say what the
  new opt-ins change. The p2sk1all rungs reached S4 on matmul like most others.
- sweep23, the control for the lookup rungs, has not been pulled into results/ yet (its run trees are on alpha01), so
  no side-by-side count is given here; sweep23 also ran card-0 final tests, so a later comparison keeps ttsim apart
  from the cards. The plan's comparison by class of lost attempt (plans/p17-portable.md, P17.74) is still owed.
- The spread correction never had a pass on one core to act on, and the missing-file follow-up was never triggered.
