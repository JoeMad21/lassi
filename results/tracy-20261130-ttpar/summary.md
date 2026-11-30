# tt-par-v0's References On Wormhole Card 0, With The Device Profiler (Task P17.75)

STAGES THAT RAN: for each item, its C++ program built with the pinned g++ and run once on the host CPU in the sandbox,
then its tracked TT reference built with the pinned clang++-20 against tt-metal 5280a9cf-tracy and run once on card 0
(visible_card 0) through the sandboxed tt_silicon executor with tt-metal's device profiler on (device_profiler kernel),
its outputs judged by binary_io against the C++ outputs under the item's declared tolerance. First, the qualification:
tt-pairs-v0 loopback's C++ program and tracked reference. STAGES THAT DID NOT RUN: no model, no translation
(candidates-ttpar.tsv is header-only: no tt-par translation matched its reference in sweep22's first three models),
no correction, no ttsim. This is a silicon run: every device time below is from card 0, never from a simulator.

An agent started this run in the owner's window of 2026-11-30 (OQ-132 (a); plans/runs/tracy/README.md, Who Starts
It). Every card is in an identity IOMMU domain (report/provenance.json, device); the run used card 0 alone.

## Provenance

- rx job 20261129-223309-tracy-ttpar-ad4e on alpha01, from clean commit f3b3a8c92178c066b0caadf6f07982f4b5656185, rc 0,
  state done: provenance.json here (the gate's record).
- The kit's own record, report/provenance.json: task P17.75, commit f3b3a8c (dirty false), date
  2026-11-30T06:33:11+00:00, host alpha01, minutes 40, pause 20 s between card runs; references
  plans/runs/tracy/references-ttpar.tsv (sha256 f2a23562...931d17e6), candidates plans/runs/tracy/candidates-ttpar.tsv;
  pins tt-metal (BUILD tracy, clang++-20 20.1.8) and gcc (g++-12 12.3.0); device "Tenstorrent Wormhole n300 x 8
  (silicon)" with each card's serial, firmware bundle 19.5.0.0, ARC firmware 2.37.0.0, IOMMU group and type, the
  tenstorrent driver 2.8.0, and tt-metal; host CPU "AMD EPYC 9534 64-Core Processor".
- report/summary.tsv (one row per step), report/records.jsonl (one record per step), report/profiler/<step>/ (each
  card run's profiler files, profile_log_device.csv among them), pulled with `rx pull --path
  lassi-runs/tracy/20261129-223310/report`.

## Results

[MEASURED, Wormhole n300 card 0 (silicon) on alpha01, tt-metal 5280a9cf-tracy] All 22 steps ran and passed: every C++
program and every reference exited 0, and every reference's outputs agreed with its C++ program's under the item's
tolerance. Device kernel time is tt-metal's DEVICE KERNEL DURATION, from the first kernel start to the last kernel end
over every core and RISC, at the AICLK the card reported (1000 MHz for every run); each reference launched one program.
Cores is tt-metal's CORE COUNT for that program. These references' times are not self-reported (self_reported false):
a tracked reference's profiler files are its own, not a model's. Wall time (report/summary.tsv) includes process start,
device open, and the kernel JIT, so it is never the device time and is not shown here.

The qualification, tt-pairs-v0 loopback: passed, 44.291 us of device kernel time on 1 core.

Development items (split dev):

| Item | Passed on card 0 | Device kernel time (us) | Cores on card 0 |
| --- | --- | --- | --- |
| vecadd_multi_core | yes | 351.763 | 56 |
| vecadd_sharding | yes | 340.926 | 56 |
| pad_multi_core | yes | 441.913 | 56 |
| matmul_multicore_reuse | yes | 364.181 | 56 |
| matmul_multicore_reuse_mcast | yes | 440.113 | 56 |

Held-out items (split eval; evaluation results of the references written here, read for no prompt, skeleton, or
correction work, Agent Rule 5):

| Item | Passed on card 0 | Device kernel time (us) | Cores on card 0 |
| --- | --- | --- | --- |
| row_sum | yes | 349.977 | 56 |
| col_max | yes | 370.683 | 56 |
| transpose_2d | yes | 349.029 | 56 |
| row_softmax | yes | 405.467 | 56 |
| col_scale | yes | 355.437 | 56 |

On card 0 every tt-par reference ran on 56 cores, and tt-metal reported 56 available worker cores there (AVAILABLE
WORKER CORE COUNT in each run's profiler/<step>/.logs/cpp_device_perf_report.csv), against ttsim's 80. On ttsim, a
simulator, the same references ran their kernels on 72 or 56 of 80 worker cores (results/tt-par-v0-ttsim, Each
Reference's Cores On ttsim). The seven that ran on 72 there (vecadd_multi_core, pad_multi_core, row_sum, col_max,
transpose_2d, row_softmax, col_scale) split their tiles over the grid the device reports with split_work_to_cores,
so on the card they filled its 56; vecadd_sharding uses a fixed block of 56 cores, 8 wide by 7 tall, on any grid;
the two matmuls choose their blocks from the grid and used 56 cores on both devices. Core counts are counts, never
times, and no ttsim figure is a time (Agent Rule 2).

Every TT reference here opens one device (MeshDevice::create_unit_mesh): one chip of one n300 card. None launches on more
than one card (OQ-134).

These are the references' device times on the cards, the baseline a tt-par translation's card run is compared with
(P17.75); no translation had a card run here.
