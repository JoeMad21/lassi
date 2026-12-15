# Spike: Reading A Watcher Dump At tt-metal 5280a9cf

Question: at the pinned tt-metal 5280a9cfb00998fd49667a29523d03aee905c129 (toolchains/tt-metal.pin), what do the
Watcher's waypoint codes and its rmsg, h_id, smsg, and k_ids fields mean? A later task turns the Watcher note of a hung
ttsim run (lassi.executors.ttsim, watcher_note) into plain words in a correction prompt. The line to read is a
worker-core line of a hung sweep27 attempt on ttsim (rx 20261215-000208-exec-4b2f, a read-only read of sweep27's run
tree on alpha01 in the window of OQ-145), shown wrapped. A second form, from the same read, ends in `K`, not `D`.

    Device 0 worker core(x= 0,y= 0) virtual(x=18,y=18): CWFW,CRBW,   K,MWDD,   D  rmsg:H0G|BNT h_id:  0
    smsg:GGGG k_ids:  3|  1|  2|  2|  2

Classification: factual. It was answered by reading the pinned source. Apart from the cited read that gave the
example line, nothing was run, no rx command was used, and nothing touched alpha01 or a device.

## Commands And Sources

All sources were read on 2026-12-15 from public GitHub at the pin; `<pin>` is the full sha. Citations are file:line at
the pin. A bare `:N` means watcher_device_reader.cpp in sections 1, 3, and 4, and dataflow_api.h in section 2's
data-movement list, unless a file is named earlier in the same item, which it then means. Quotes are kept short.
License: tenstorrent/tt-metal is Apache-2.0 (LICENSE is Apache License 2.0, every file read carries
`SPDX-License-Identifier: Apache-2.0`, and LICENSE_understanding.txt adds a patent note). tt-llk is also Apache-2.0.

- `gh api "repos/tenstorrent/tt-metal/git/trees/<pin>?recursive=1"` lists the paths (17701, not truncated).
- `gh api -H "Accept: application/vnd.github.raw" "repos/tenstorrent/tt-metal/contents/<path>?ref=<pin>"` fetched
  LICENSE, docs/source/tt-metalium/tools/watcher.rst, and under tt_metal/: impl/debug/watcher_device_reader.cpp and
  watcher_server.cpp, hw/inc/api/debug/waypoint.h, hw/inc/hostdev/dev_msgs.h, impl/kernels/kernel.cpp,
  impl/program/program.cpp and program_impl.hpp, tt_metal.cpp, jit_build/build.cpp, llrt/hal.cpp,
  llrt/hal/tt-1xx/hal_1xx_common.cpp, and llrt/hal/tt-1xx/wormhole/wh_hal_tensix.cpp.
- `curl -sSf https://raw.githubusercontent.com/tenstorrent/tt-metal/<pin>/<path>` fetched 394 files: every .h, .hpp,
  .cc, .cpp, and .inl under tt_metal/hw/firmware/src/tt-1xx/, tt_metal/hw/inc/ (but tt-2xx, quasar, and blackhole),
  and tt_metal/hw/ckernels/wormhole_b0/metal/. It also fetched jit_build/genfiles.cpp and
  api/tt-metalium/hal_types.hpp, and tenstorrent/tt-llk at the submodule pin
  f990966829c2831bf2a58d8ce31779acbb476139 (tt_llk_wormhole_b0/common/inc/ckernel.h, LICENSE).
- `grep -rn 'WAYPOINT("'` over the 394 files, each hit mapped to its enclosing function. `gh search code
  "PROCESSOR_INDEX=" --repo tenstorrent/tt-metal` (default branch) served only to find hal_1xx_common.cpp.

## 1. Processor Of Each Field

The fields are BRISC, NCRISC, TRISC0, TRISC1, and TRISC2, in that order. `WAYPOINT(x)` writes up to 4 characters to
`debug_waypoint[PROCESSOR_INDEX]` (waypoint.h:48, :54), a 5-entry array (dev_msgs.h:303; core_config.h:30).

PROCESSOR_INDEX is get_processor_index (hal_1xx_common.cpp:16-18): the type counts of the earlier classes plus the
type (hal.cpp:76-85). The class order is DM = 0, then COMPUTE = 1 (hal_types.hpp:13). On Wormhole Tensix, DM is
BRISC then NCRISC, and COMPUTE is TRISC0-2 (wh_hal_tensix.cpp:91-141).

DumpWaypoints prints the array in index order, joined by commas, and pads each code with `{:>4}`, so `K` reads
`   K` (:1010-1036). The legend (watcher_server.cpp:285) and watcher.rst:94 give the same order. On a compute
kernel, TRISC0 runs the unpack thread, TRISC1 math, and TRISC2 pack (UCK_CHLKC_UNPACK, _MATH, and _PACK, and
COMPILE_FOR_TRISC 0 to 2; hal_1xx_common.cpp:33-49).

## 2. Waypoint Codes

A final W means waiting at the top of a loop, and a final D means done waiting (watcher.rst:89-92). At the pin, each
xW is written just before a spin or a blocking call, and its xD just after. The legend's examples "NRW" and "NWD"
(watcher_server.cpp:293-294) are written by no file scanned.

Firmware (tt_metal/hw/firmware/src/tt-1xx/, in main unless named):

- I (brisc.cc:352, ncrisc.cc:109, trisc.cc:108): firmware initialization.
- GW, GD (brisc.cc:384, :421): BRISC waits for the go message RUN_MSG_GO or the preload flag (:391-393).
- W (ncrisc.cc:125, trisc.cc:132): waits for BRISC to start it (trisc.cc:133).
- R (brisc.cc:478, ncrisc.cc:163, trisc.cc:206): about to call the kernel.
- K, KD (brisck.cc:79/:81, ncrisck.cc:71/:73, trisck.cc:75/:77, in _start): just before and just after kernel_main,
  or run_kernel on a TRISC.
- NKFW, NKFD (brisck.cc:83/:91, ncrisck.cc:78/:85; dynamic NOC at brisc.cc:530/:541): asserts no NOC transaction is
  outstanding.
- D (brisc.cc:522, ncrisc.cc:178, trisc.cc:212): the kernel call returned.
- NTW, NTD (brisc.cc:317/:327, wait_ncrisc_trisc): BRISC waits for NCRISC and the TRISCs to report done.

Data movement (tt_metal/hw/inc/api/dataflow/dataflow_api.h; W line/D line):

- CRBW/CRBD :399/:409, cb_reserve_back: spins until the CB has num_pages free pages.
- CWFW/CWFD :476/:480, cb_wait_front: spins until num_pages pages have been pushed into it.
- NSW/NSD :1928/:1932, noc_semaphore_wait: spins until the L1 semaphore equals val. NSMW/NSMD :1954 is
  noc_semaphore_wait_min. SW/SD :338 is wait_for_sync_register_value.
- Barriers: NRBW :1736 noc_async_read_barrier, NWBW :1766 noc_async_write_barrier, NWFW :1795
  noc_async_writes_flushed, NPWW :1820 noc_async_posted_writes_flushed, NABW :1848 noc_async_atomic_barrier, and
  NFBW-NFFW with NFBD :1873-1905 noc_async_full_barrier.
- Transfers: noc_async_read_one_packet waits for the command buffer (RP2W/RP2D), then issues the read (NAOW/NAOD;
  :517-524). NARW :565 noc_async_read; NWPW :780 noc_async_write_one_packet; NAWW :837 noc_async_write; NMWW :948
  noc_async_write_multicast.
- Others: NASW, NATW, NAUW, NAVW (read state forms, :600-727); NSSW, NSNW, NSLW (semaphore set, :1507-1661); NMLW
  :1705; NWIW :2026-2151; NSIW :2177; NIMW :2222; and the transaction-id forms NRDW, NSTW, NWSW, NBTW, NWTW, NFTW
  (:2268-2536).

Compute (tt_metal/hw/ckernels/wormhole_b0/metal/llk_api/):

- MWDW/MWDD (llk_math_common_api.h:33/:35, llk_math_wait_for_dest_available): math waits for the dest register.
  tile_regs_acquire calls it (compute/reg_api.h:43).
- Unpack W/D pairs: UPAW llk_unpack_A (llk_unpack_A_api.h:69, :88); UABW llk_unpack_AB (:82) and its reduce form;
  UPMW matmul; UPRW reduce; UPTW tilize; UPUW untilize.
- Compute CB waits write no waypoint, so a TRISC blocked in one keeps its earlier code. cb_wait_front
  (compute/cb_api.h:41) calls llk_wait_tiles (llk_io_unpack.h:66-78); cb_reserve_back (:90-94) calls
  llk_wait_for_free_tiles (llk_io_pack.h:19).

Others: PASW (pause.h:18) waits for the user; DPW (dprint.h:355-409) waits for the host to drain the DPRINT buffer;
RCWF, RCRB, and RCBW are the remote-CB waits (remote_circular_buffer.h:213-311); NSDW is in
experimental/noc_semaphore.h:75. SEW/SED and REW/RED are Ethernet only, and BRISC's NABW (brisc.cc:336) is Blackhole
only (:333); none of these appears on a worker line.

## 3. rmsg, h_id, smsg, k_ids

These fields come from DumpLaunchMessage (:922-1008) and Dump (:532-618); the legend is watcher_server.cpp:297-300.
The launch message read is launch[launch_msg_rd_ptr], or the entry before it when that one has no enables
(:203-210).

- rmsg:<mode><noc><go>|<BNT>. mode: H is DISPATCH_MODE_HOST (slow dispatch), D is DISPATCH_MODE_DEV (:926-929;
  dev_msgs.h:109-112). noc: brisc_noc_id (:940). go: the go message's signal via DumpRunState (:889-905;
  dev_msgs.h:83-96): I init 0x40, G go 0x80, D done 0, R reset read pointer 0xc0; L, W, S the sync states 1, 2, 3.
  BNT: enables bits 0-2 (BRISC, NCRISC, TRISC0), upper case when set, lower case when clear (:972-989); bits 3 and 4
  are not printed. The host sets bit i for each processor a kernel uses (program.cpp:440-443).
- h_id: host_assigned_id (:991). A slow-dispatch launch sets it to program.get_runtime_id() (tt_metal.cpp:770),
  which defaults to 0 (program_impl.hpp:349). Unconfirmed: whether a 0 here is that default.
- smsg: subordinate_sync.map[0..3] (:994-1001), which belong to NCRISC, TRISC0, TRISC1, and TRISC2 (core_config.h:
  20-28; trisc.cc:71-73; ncrisc.cc:25). An entry is G while its processor runs; the processor stores D when its run
  ends (trisc.cc:216; ncrisc.cc:180).
- k_ids: watcher_kernel_ids[0..4] in the same processor order (:589-595). Each Kernel registers with the Watcher in
  its constructor (kernel.cpp:122, :147-155). The Watcher hands out ids from 1 in build order; 0 is "blank"
  (watcher_server.cpp:211-222, :317-319). CreateKernel builds one Kernel per call (tt_metal.cpp:1226-1255), and a
  compute kernel's id fills all three TRISC slots (program.cpp:437-443). So k_id N is the Nth CreateKernel only if
  nothing else built a Kernel first (unconfirmed for ttsim). The `k_id[%3d]: <path>` lines after the cores
  (:386-388) and kernel_names.txt (watcher_server.cpp:96) map each id to its source.

## 4. Reading The Example Line

This line is logical worker (0,0), virtual (18,18) (:495-500). rmsg H0G|BNT: slow dispatch, BRISC on NOC 0, go
signal GO, and BRISC, NCRISC, and TRISC0 enabled. h_id is 0. smsg GGGG: NCRISC and all three TRISCs are still at GO.
k_ids 3|1|2|2|2: kernel 3 is on BRISC, kernel 1 on NCRISC, and kernel 2 (compute) on TRISC0-2.

- BRISC (kernel 3), CWFW: in cb_wait_front, waiting for pages to be pushed into a CB.
- NCRISC (kernel 1), CRBW: in cb_reserve_back, waiting for free pages in a CB.
- TRISC0 (kernel 2, unpack), K: in its kernel with no waypoint since entry, so it has made no U* call. A wait in
  compute cb_wait_front, which writes no waypoint, would fit; that is unconfirmed.
- TRISC1 (kernel 2, math), MWDD: its last waypoint was acquiring the dest register; where it is now is not shown.
- TRISC2 (kernel 2, pack), D: its kernel returned (trisc.cc:210-212), but smsg is still G, so it has not stored DONE
  (trisc.cc:216). Between those lines is tensix_sync() (trisc.cc:215), whose read "will block until we're idle" (tt-llk
  ckernel.h:83-92). In the second form, `K`, the pack thread is still in its kernel.
- The dump does not show each wait's CB index, the page counts, or the kernel roles; the k_id lines name the files.

## Unconfirmed

- Whether the waypoints and smsg form one snapshot. They come from one read_core of the mailbox (:520-521), and its
  atomicity under ttsim was not checked.
- The meaning of h_id 0 beyond its default, and whether a non-host Kernel takes an id under ttsim.
- Codes from files not scanned: the rest of tt-llk, and the dispatch, fabric, and ttnn kernels. A model-written
  kernel may also add its own codes (watcher.rst:85).

## Finding, Confidence, Consequences

Finding: at the pin, a worker line's waypoint fields belong to BRISC, NCRISC, TRISC0 (unpack), TRISC1 (math), and
TRISC2 (pack), and k_ids gives their kernel ids in the same order. Section 4 reads the example.

Confidence: high for the order, the field layout, and where each code is written (all read at the pin). Medium for
"k_id N is the Nth CreateKernel". The items under Unconfirmed stay open. Consequences: the translator can be a
fixed table from code and processor position to words, adding the TRISC roles and the k_id lines' kernel names. It
must not say what a TRISC at K or MWDD, or a pack thread at D, waits on.

Proposed bible edit (ttsim Facts, after the "Watcher works" bullet, citing this spike): "Reading a Watcher dump: a
worker line's five waypoints are BRISC, NCRISC, TRISC0 (unpack), TRISC1 (math), and TRISC2 (pack). k_ids gives their
kernel ids in the same order, and the dump's k_id lines map them to source paths. A code ending in W is a wait in
progress, and one ending in D a wait passed. K is in the kernel with no waypoint since, and a lone D means the kernel
returned. Compute-side CB waits write no waypoint at the pin."
