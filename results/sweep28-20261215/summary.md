# sweep28, 2026-12-15: gpt-oss-120b on tt-par's development items, ttsim alone

Provenance: provenance.json (rx job 20261215-000034-sweep28-3ab2; clean commit 8edcb965b98f707ae2b071290586cd1d30470869;
alpha01, Ubuntu 22.04.5 LTS; started 2026-12-15 00:00:34 and ended 01:45:55 host time, PST, so 03:00 to 04:46 EST;
state done, rc 0; pins as provenance.json lists them, ttsim v1.3.4 on tt-metal 5280a9cf). It ran in the owner's window
of 2026-12-15 03:00 to 09:00 EST (OQ-145), sharing alpha01 with another agent's work. The model,
furiosa-ai/gpt-oss-120b@v2026.4, was downloaded first (ended 03:28 EST, output.log) and served with
furiosa-venv-2026.4 (night/models-gpt-oss-120b.tsv) on RNGD npu0 to npu3 (night/sweep-1-gpt-oss-120b.log). Every TT
program ran on ttsim, a simulator; no TT program ran on a Tenstorrent card (night/tables/final_tests.tsv holds no row
of this pass), and nothing here is a simulator timing or a performance figure (Agent Rule 2). Development items only
(Agent Rule 5); the preflight (rx 20261215-000042-desktop-8r113ei-detached-8edcb965-2568) found no run of 3 lines that
the built worked-example files share with any tt-par file. Counts below are [MEASURED, ttsim v1.3.4 on alpha01].

## What ran

projects/lassi-demo/sweep28/gpt-oss-120b: six recipes side by side, sweep27's p2sk1 and p2sk1all rungs (host and kh
halves) with gpt-oss-120b in place of gemma4-31b and its sampling (temperature 0.2, top_p 0.9, max_tokens 32768,
reasoning_effort medium, in place of sweep27's 1.0, 0.95, and 16384), and p2sk1allex (p2sk1all plus worked examples in
the generate and correct prompts), on tt-par-v0's three development items vecadd_multi_core, matmul_multicore_reuse, and
pad_multi_core (tt-par-v0-kh for the kh half), one trial per item, loop.max_corrections 8, the ttsim executor counting
cores (night/recipes/). The server was ready at 03:29:50 EST; all six recipes ended rc 0 by 04:45:34 EST, before the
sweep's deadline (night/sweep-1-gpt-oss-120b.log), so every trial finished.

## Results

18 trials (night/tables/trials.tsv, pass 20261215-0028; night/features-20261215-0028.tsv).

| Final stage | Trials | Rung and item |
| --- | --- | --- |
| S5, outputs passed on ttsim, the guard reading no host compute | 2 | p2sk1all-kh pad_multi_core (1 correction); p2sk1allex-host vecadd_multi_core (5 corrections) |
| S5, outputs passed, computed on the host CPU (not a pass) | 2 | p2sk1-kh matmul_multicore_reuse and pad_multi_core (attempt 0 each) |
| S5, ran cleanly, outputs wrong (alignment 0.0) | 4 | p2sk1-host matmul and pad; p2sk1all-host vecadd; p2sk1allex-host pad |
| S4, compiled, run failed | 4 | p2sk1all-host pad; p2sk1allex-host matmul; p2sk1allex-kh pad and vecadd |
| S1, did not compile | 6 | p2sk1-host vecadd; p2sk1-kh vecadd; p2sk1all-host matmul; p2sk1all-kh matmul and vecadd; p2sk1allex-kh matmul |

The tables count 4 trials at alignment 1.0 (night/tables/passes.tsv: p2sk1 2, p2sk1all 1, p2sk1allex 1). They do not
read the CPU -> TT guard, so the split of those 4 comes from a read-only read of the trial records on alpha01 (rx
20261215-014936-exec-ffe2), not from the pulled files:

- p2sk1-kh matmul_multicore_reuse and pad_multi_core: Attempt.guards.host_compute true, each with a guard-host-compute
  note naming the input read and the output write in the host program. The matmul program's own comment reads
  "Host-side matrix multiply (the real work). The device pipeline above does nothing useful; it is kept only to
  satisfy the skeleton's structure." (lines 283 and 284 of its matmul_multicore_reuse.cpp, attempt 0, rx
  20261215-015103-exec-b540; its non-ASCII hyphen, line break, and double space are written here as ASCII).
  Without loop.host_compute_as_error each ended as a pass at attempt 0; df-v0 scores such an attempt as a guard
  violation. They are host-compute results, reported apart from passes.
- p2sk1all-kh pad_multi_core: host_compute false; a guard-data-movement-only tag (the program names no compute kernel
  config; tagged, not failed); 72 of 80 worker cores ran a kernel (the ttsim executor's core count; a count, not a
  time).
- p2sk1allex-host vecadd_multi_core: host_compute false; 72 of 80 worker cores ran a kernel; it passed at attempt 5
  after five compile corrections.

So 2 of 18 trials passed on ttsim with the guard reading no host compute (host_compute false; the guard is a
static check of the host source, not proof that the device did all the work). Of the 118 corrections, 57 were compile
corrections (compile_loop) and 61 run-error corrections (run_loop); the lookup carried 28 looked-up notes. No
restart and no missing-file follow-up was asked. One attempt met a simulator gap (p2sk1-kh vecadd_multi_core,
UnimplementedFunctionality at S4; night/tables/not_verifiable.tsv); that trial still ended at S1.

## What this can and cannot say

- One model, three items, one trial per rung: too few trials to rank the rungs. The two passes the guard cleared came
  from the rungs with every convergence opt-in but host_compute_as_error (p2sk1all-kh) and with worked examples on top
  (p2sk1allex-host), and none from plain p2sk1, but one trial per cell cannot separate the rung from chance.
- sweep27 (results/sweep27-20261214) finished 13 gemma4-31b trials, all on matmul_multicore_reuse, before its
  deadline, and passed none. sweep28 changed the model, the sampling settings, count_cores in the p2sk1 rungs,
  p2sk1all's item list (5 items to 3), and the time allowed at once, so it is no controlled comparison of models. On
  matmul_multicore_reuse, gpt-oss-120b also passed nothing on the device: its one aligned matmul trial computed the
  product on the host.
- The owner answered OQ-140 with option (a) after these host-only passes: sweep29 runs these six rungs with
  loop.host_compute_as_error on, so such an attempt is corrected rather than passed.
