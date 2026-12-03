# Improving The tt-par Translations: A Plan From The Window Of 2026-11-30

The owner asked, during the window (OQ-133): "When monitoring, check the Tracey results. If the programs are
significantly worse in performance in any metric compared to the reference program, then quickly work out a plan to
improve the output of these models that is useful, generalizable, and ethical in the vein of the original LASSI
publications." This is that plan. On 2026-12-02 the owner said: "Go ahead and get to work on resolving the low
ability to converge." (OQ-138). Step 3 (the lookup that exists) runs first, as sweep25 in the window of 2026-12-02
22:30 to 2026-12-03 04:30 EST; each other step is a P17 task for the planner.

## Where The Models Stand Against The References

The references set the bar. All ten tt-par references pass on ttsim, a simulator (results/tt-par-v0-ttsim), and all
ten pass on Wormhole card 0, each with a device kernel time of 340.926 to 441.913 us on 56 cores
(results/tracy-20261130-ttpar, rx 20261129-223309-tracy-ttpar-ad4e).

The translations are worse on the first metric, correctness, before any time can be compared. A read-only read of
the run trees on 2026-11-30 at 12:26 EST (rx 20261130-092623-exec-3237) covered sweep22's and sweep23's tt-par trials:
143 trial files, 1,287 attempts. 735 attempts ended at S1 (did not compile), 474 at S4 (compiled, then the run failed
or hung), 29 at S0 (no usable program), and 49 at S5 (ran cleanly to the oracle); all 49 failed the oracle on the
held-out inputs. These counts await the provenance of the sweep23 pull, and the read that gave them is under the
owner's review (OQ-139). The first error of each failed attempt groups as follows (counts from that read; one S4
attempt's first error fits none of the rows):

| Where attempts are lost | Attempts | Examples of the first error |
| --- | --- | --- |
| The host program used the tt-metal API at the pin wrongly | about 500 | an abstract class instantiated (153), no matching function (70), no member (59), unknown type (42), undeclared identifier (33), no viable conversion (31), header not found (30) |
| The expected file was not returned | 154 or more | "the expected file '...' is missing: return it in a fenced block ..." |
| A kernel did not compile | 104 | index out of range (38), not declared in this scope (60), header not found (5) |
| The run exited with an error | 344 | "the program exited with status N", with its stderr in the correction prompt |
| The run hung at its wall limit on ttsim | 63 | most likely a deadlock between kernels (circular buffer or semaphore counts) |
| A simulator gap | 66 | UnimplementedFunctionality and UnsupportedFunctionality from ttsim |
| Clean run, wrong output | 49 | oracle mismatches on the held-out inputs |

One sweep23 attempt reached a card: EXAONE-4.5-33B's pad_multi_core (rung p2sk0-kh) matched on ttsim at its first
attempt and ran on card 0, with its output byte for byte the C++ program's. Its main() pads the matrix on the host CPU
and creates no device, program, or kernel, so it is no translation; its trial was still running when the model's
share ended, so no trial record, host-compute verdict, or profiler file exists for it. No translation has yet run
device work on a card, so none has a device time or core count to compare with a reference's.

## Principles, As In The LASSI Papers

- Self-correction from tool feedback: every step adds or sharpens what the compiler, the simulator, the cards, or the
  profiler report back to the model, inside the existing loop and its one cap of corrections.
- General, never item-specific: no step names an item, a kernel, or a fix; each works from the toolchain's own output
  and the pinned tt-metal sources, so it carries to any tt-metal program and to new suites.
- Ethical measurement: development items only for every choice (Agent Rule 5); the held-out recipes are frozen before
  their one run; no reference source reaches a prompt (the leak test, tests/bench/test_tt_par_heldout.py, covers any
  new context); a translation's own profiler files are self-reported (it writes them), so a device time used as
  feedback or reported carries that label, and a claim of speed rests on a rerun the kit controls; measured beats
  judged (Agent Rule 14).
- Faithful mode stays faithful: each step is a named, opt-in recipe key, refused under faithful: true (Agent Rule 4).

## Steps

1. Host-only programs are corrected, not passed. A clean run whose host-compute guard reads true (the program computes
   its outputs on the host CPU) gets a run correction saying so, and never reaches the cards. Check: no trial passes
   with host_compute true.
2. Output-format repair (the 154 or more missing-file attempts). When the reply holds no block for an expected file,
   one short format-only reply is asked for ("return the file at this path"), without the full correction prompt and
   recorded as its own request kind. Check: on the development items, the share of attempts ending at "missing file"
   falls, measured over the same models and rungs.
3. Compiler-guided API lookup (about 600 compile errors). For each identifier a compile error names, the declarations
   of the pinned tt-metal 5280a9cf headers go into the correction prompt, with the nearest declared names for one the
   headers lack. The lookup exists (task P17.26) and was off in sweep22 and sweep23; sweep25 turns it on for compile
   corrections with no other change, so sweep23 is its control. A later rung adds, for an abstract class, its concrete
   factory (such as the create functions). Check: the share of S1 attempts falls on the development items.
4. Runtime feedback for failed and hung runs (the 344 exits and 63 hangs). For a failed run, the correction prompt
   gets tt-metal's own fatal message lines first (TT_FATAL, TT_THROW) ahead of the rest of stderr; for a hang, the
   Watcher's last complete dump (which cores ran which kernel, and where each stopped), from the sandboxed Watcher
   rerun that count_cores already uses (task P17.70). Check: fewer repeated S4 attempts with the same error.
5. The single-core correction (P17.73, planned): a translation that passes on one core while its output spans more
   tiles than the grid has cores gets one correction naming that and asking for the split over the grid.
6. Performance feedback once a translation passes (the owner's Tracy ask). After a pass on ttsim and on the cards,
   one more correction gives the model its own program's device kernel time and its CORE COUNT against the card's
   AVAILABLE WORKER CORE COUNT (both from the device profiler), asks for a faster program that keeps its outputs, and
   accepts the new program only when it passes again and a rerun the kit controls measures a lower device time. No
   reference number or source is given to the model, so the step is the same on held-out items. This is the LASSI-EE
   pattern of measured feedback for refactoring, with the device profiler in place of the energy meter.
7. More than one card (OQ-134): multi-device references and skeletons, then the same loop on a mesh of devices.

## What Each Step Needs

Steps 1 to 5 are local code and recipes (Windows and the tests) plus one development sweep in an owner window, on
ttsim, with card runs on the owner's terms. Step 6 needs card runs of model-written programs that pass, which wait on
steps 1 to 5 and the owner (OQ-127, OQ-135). Step 7 waits on OQ-134. Every sweep reports the attempts lost to each
class above, so each step's effect is measured, not judged.
