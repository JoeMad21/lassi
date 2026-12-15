# sweep29, 2026-12-15: sweep28's gpt-oss-120b rungs with host compute as an error, ttsim alone

Provenance: provenance.json (rx job 20261215-015339-sweep29-3038; clean commit 87ced9aeb07844efd03d3dcc79995e60e85fe6bc;
alpha01, Ubuntu 22.04.5 LTS; started 2026-12-15 01:53:39 and ended 03:15:39 host time, PST, so 04:53 to 06:16 EST;
state done, rc 0; pins as provenance.json lists them, ttsim v1.3.4 on tt-metal 5280a9cf). It ran in the owner's window
of 2026-12-15 03:00 to 09:00 EST (OQ-145), after sweep28, as the owner's answer to OQ-140, option (a), named; it
started at 04:53 EST, not around 05:30 as that option's text said, because sweep28 ended at 04:46 EST. The model,
furiosa-ai/gpt-oss-120b@v2026.4, was already cached (inferred: output.log shows its download step start and end, rc 0,
in the same second) and was served with furiosa-venv-2026.4 (night/models-gpt-oss-120b.tsv) on RNGD npu0 to npu3 (night/sweep-1-gpt-oss-120b.log). Every TT program ran on ttsim,
a simulator; no TT program ran on a Tenstorrent card (night/tables/final_tests.tsv holds no row of this pass), and
nothing here is a simulator timing or a performance figure (Agent Rule 2). Development items only (Agent Rule 5); the
preflight (rx 20261215-015307-desktop-8r113ei-detached-87ced9ae-8caf) ran the stage checks on sweep28's and sweep29's
twelve recipes and found no run of 3 lines that the built worked-example files share with any tt-par file. Counts
below are [MEASURED, ttsim v1.3.4 on alpha01].

## What ran

projects/lassi-demo/sweep29/gpt-oss-120b: sweep28's six recipes (p2sk1, p2sk1all, and p2sk1allex, host and kh halves;
results/sweep28-20261215/summary.md), each extending sweep28's recipe of the same rung with loop.host_compute_as_error
true (night/recipes/): a clean run whose outputs pass while the CPU -> TT guard reads host compute is no pass and is
corrected with the template set's host_compute.txt. Same items (tt-par-v0's vecadd_multi_core, matmul_multicore_reuse,
and pad_multi_core; tt-par-v0-kh for the kh half), one trial per item, loop.max_corrections 8, the same sampling. The
server was ready at 04:55:34 EST; all six recipes ended rc 0 by 06:15:16 EST, before the sweep's deadline, so every
trial finished.

## Results

18 trials (night/tables/trials.tsv, pass 20261215-0153; night/features-20261215-0153.tsv).

| Final stage | Trials | Rung and item |
| --- | --- | --- |
| S5, outputs passed on ttsim, the guard reading no host compute | 2 | p2sk1all-host vecadd_multi_core (3 corrections); p2sk1allex-host vecadd_multi_core (7 corrections) |
| S5, ran cleanly, outputs wrong (alignment 0.0) | 3 | p2sk1-host pad; p2sk1all-host pad; p2sk1allex-host matmul |
| S4, compiled, run failed | 6 | p2sk1-host matmul; p2sk1all-host matmul; p2sk1all-kh matmul; p2sk1allex-host pad; p2sk1allex-kh pad and vecadd |
| S1, did not compile | 7 | p2sk1-host vecadd; p2sk1-kh matmul, pad, and vecadd; p2sk1all-kh pad and vecadd; p2sk1allex-kh matmul |

The tables count 2 trials at alignment 1.0 (night/tables/passes.tsv: p2sk1all 1, p2sk1allex 1). The guard's readings
come from a read-only read of the trial records on alpha01 after the job ended (rx 20261215-031952-exec-8803), not
from the pulled files: no attempt of the 18 trials read host_compute true, and no attempt carries the run-stage
host-compute error, so loop.host_compute_as_error never acted in this pass. Both passes read host_compute false, and,
from the same read, in each 72 of 80 worker cores ran a kernel (the ttsim executor's core count; a count, not a
time). The guard is a static check of the host source, not proof that the device did all the work.

Of the 138 corrections, 68 were compile corrections (compile_loop), 66 run-error corrections (run_loop), and 4
missing-file follow-ups (followup: p2sk1all-kh pad and vecadd 1 each, p2sk1allex-kh matmul 2); the lookup carried 39
looked-up notes. No restart was asked. Four attempts met a simulator gap, all in p2sk1-kh matmul_multicore_reuse
(attempts 3 to 6, UnimplementedFunctionality at S4; night/tables/not_verifiable.tsv); that trial ended at S1.

## Beside sweep28

sweep28 (results/sweep28-20261215) ran the same six recipes without the key, from the same model, items, and
sampling, earlier in the same window.

| Rung and item | sweep28 | sweep29 |
| --- | --- | --- |
| p2sk1-kh matmul_multicore_reuse | host-only match at attempt 0 | S1, cap |
| p2sk1-kh pad_multi_core | host-only match at attempt 0 | S1, cap |
| p2sk1all-kh pad_multi_core | pass, attempt 1 | S1, cap |
| p2sk1all-host vecadd_multi_core | S5 wrong outputs, cap | pass, attempt 3 |
| p2sk1allex-host vecadd_multi_core | pass, attempt 5 | pass, attempt 7 |

Every other trial ended at the cap in both. Totals: sweep28 2 passes the guard cleared and 2 host-only matches;
sweep29 2 passes the guard cleared and none host-only.

## What this can and cannot say

- The key never acted in sweep29, so no difference between the two sweeps can be credited to it. The model samples at
  temperature 0.2 with no seed, so the two p2sk1-kh trials that matched on the host in sweep28 took other paths in
  sweep29 from attempt 0: the differences above are run-to-run variation of one trial per cell.
- vecadd_multi_core on p2sk1allex-host (worked examples, every convergence opt-in) passed in both sweeps, the only cell
  to pass twice. Across the 36 trials of both sweeps, the 4 passes the guard cleared all came from the p2sk1all and
  p2sk1allex rungs, none from plain p2sk1; that is too few trials to rank the rungs.
- matmul_multicore_reuse passed on the device in neither sweep.
