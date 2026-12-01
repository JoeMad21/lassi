# tt-par On More Than One Device: The Mesh Run Of vecadd_multi_core (OQ-134)

The owner, 2026-11-30: "These applications are meant to be parallel, they must launch on more than one card." Every
tt-par program opens one device (MeshDevice::create_unit_mesh), one chip of one n300 card. This kit is the first
step past that: one development item, tt-par-v0 vecadd_multi_core (never a held-out item; Agent Rule 5), written
again for a mesh of N devices, run once on both chips of one n300 card and, only if that passes, once on two cards.
The owner answered OQ-134 with option (a) on 2026-11-30, and OQ-136 (its batch, item (4)) approves these runs as
the last step of the window of 2026-11-30 22:00 to 2026-12-01 06:00 EST.

What is new:

- assets/bench/tt-par-v0/vecadd_multi_core/tt/vecadd_multi_core_mesh.cpp: a tracked program written here, not
  model-written. It opens a 1 x N mesh with MeshDevice::create (N is its fourth argument, default 2), gives device j
  the j-th run of 640 / N tiles, runs the single-device reference's per-device multi-core program on every device
  through one MeshWorkload with the upstream kernels unmodified, reads each device's sums back, and writes the
  single-device reference's output format, so binary_io judges it against the C++ program under the item's
  tolerance (max_abs 0.3). No suite manifest lists it. It has never been built or run.
- The tt_silicon executor's visible_cards setting (a list of distinct card numbers; TT_VISIBLE_DEVICES=0,1). Every
  card's node stays bound, the one lock still covers every card, and a quarantine marker still names every card.
- plans/runs/multicard/mesh.py: builds the item's C++ program and the mesh program and runs them, the C++ program on
  the host CPU and the mesh program once on the cards through the sandboxed tt_silicon executor with the device
  profiler on (device_profiler kernel), visible_cards from --visible-cards, N from --devices, and the card run's wall
  limit from --wall-s. One card placement per run, never retried, and no qualification step (nothing model-written
  runs). The Tracy kit (plans/runs/tracy/profile.py) also takes --visible-cards now.

## Before The Window (Workstation)

From the commit that holds this kit, with the tree clean (a dirty tree goes to alpha01 as a snapshot, and its runs
are exploratory, never [MEASURED]):

    uv run pytest -q tests/tools/test_multicard_mesh.py tests/tools/test_tracy_profile.py
    uv run pytest -q --basetemp=<a directory outside /tmp> tests/executors/test_tt_silicon.py tests/executors/test_sandbox_tenstorrent.py

The executor tests need a basetemp outside /tmp, since the sandbox refuses a workdir there.

## Who Starts It, And What It Exposes

Every rx command below, the read-only ones included, needs the owner's approval in the working session (Agent Rule
17): ask once for the batch, naming what runs, for how long, and what it touches. Steps (c) and (d) put a program on
the cards while every card is in an identity IOMMU domain (OQ-078, OQ-132), with every card's node bound whatever
visible_cards says. OQ-132 (a) and OQ-133 (b) covered the ten tt-par references and sweep23's final tests in the
window of 2026-11-30 01:30 to 07:30 EST, not this program. OQ-136, item (4), covers this program in the window of
2026-11-30 22:00 to 2026-12-01 06:00 EST: an agent starts steps (c) and (d), and the owner accepts the DMA exposure
for that window alone. Any other window needs the owner's yes again.

A card run that hangs (the wall limit), crashes (any status above 127, so a tt-metal TT_FATAL, which ends in
std::terminate and exits 134, counts), is killed (a limit, or the rx job's own timeout while it runs), or raises in
the copy-back leaves $LASSI_SCRATCH/locks/tt-silicon.quarantine. Only a person who has checked the cards removes it;
until then every later card run on alpha01 is refused, sweep23's final tests included. So run (c) and (d) after
everything else that needs the cards that night, and never retry either one (Agent Rule 9).

## The Commands, In Order

Run each from the workstation, from the kit's commit, one at a time. `T` is the pinned tree,
$LASSI_TOOLCHAINS/tt-metal@5280a9cf-tracy (toolchains/tt-metal.pin, PREFIX_NAME).

### (a) Read-only checks of the pinned source (listing and grep only)

First `uv run tools/rx.py doctor`: the gate's tt_guard refuses command text that names tt-metal while the
tt_silicon class is disabled, so (a) runs only when devices_enabled lists tt_silicon.

a1. The tree is the pinned commit (the install record's first line names it), and the host is ready: free space,
any quarantine marker or lock holder, and the 1 GiB pages (the executor needs 2 free pages per card, 16 in all):

    uv run tools/rx.py exec -- 'T=$LASSI_TOOLCHAINS/tt-metal@5280a9cf-tracy; head -3 $T/lassi-install.txt; git -C $T rev-parse HEAD 2>/dev/null; df -h /mnt/nvme10; ls -la $LASSI_SCRATCH/locks; cat /sys/kernel/mm/hugepages/hugepages-1048576kB/free_hugepages; ls -la /dev/hugepages-1G'

a2. Each tt-metal name the mesh program uses that no tracked TT program uses (tests/tools/test_multicard_mesh.py,
MESH_ONLY), with the signature the program assumes:

    uv run tools/rx.py exec -- 'A=$LASSI_TOOLCHAINS/tt-metal@5280a9cf-tracy/tt_metal/api/tt-metalium; grep -n -B2 -A10 "WriteShard\|ReadShard" $A/distributed.hpp; grep -n "create(\|get_devices\|compute_with_storage_grid_size\|shape()" $A/mesh_device.hpp; grep -n -A6 "MeshDeviceConfig" $A/mesh_config.hpp; grep -n "class MeshShape\|MeshShape(\|class MeshCoordinate \|MeshCoordinate(\|class MeshCoordinateRange\|MeshCoordinateRange(" $A/mesh_coord.hpp; grep -n "class IDevice\|compute_with_storage_grid_size" $A/device.hpp; grep -n "CoreCoord(" $A/core_coord.hpp | head -5'

    And how UMD splits TT_VISIBLE_DEVICES (the executor joins visible_cards with commas, a separator the repository
    has not yet read at the pin; plans/spikes/tt-silicon-executor.md cites umd common/utils.hpp:76 and
    pcie/pci_device.cpp:256-316):

    uv run tools/rx.py exec -- 'U=$LASSI_TOOLCHAINS/tt-metal@5280a9cf-tracy/tt_metal/third_party/umd; grep -rn -B2 -A14 "TT_VISIBLE_DEVICES" $U --include=*.hpp --include=*.cpp | cut -c1-200 | head -60'

    What to see, else fix the program (or, for the separator, the executor) before (b):
    - TT_VISIBLE_DEVICES split on ",", each token a /dev/tenstorrent number.
    - WriteShard(MeshCommandQueue&, const std::shared_ptr<MeshBuffer>&, std::vector<T>&, const MeshCoordinate&, bool)
      and ReadShard(MeshCommandQueue&, std::vector<T>&, const std::shared_ptr<MeshBuffer>&, const MeshCoordinate&,
      bool), in that argument order (the order of EnqueueWriteMeshBuffer and EnqueueReadMeshBuffer, which the
      references use); ReadShard resizes its vector to one device's buffer.
    - MeshDevice::create(const MeshDeviceConfig&, ...) with every other parameter defaulted; MeshDevice::get_devices()
      returning std::vector<IDevice*>; IDevice::compute_with_storage_grid_size().
    - MeshDeviceConfig constructible from one MeshShape; MeshShape(uint32_t, uint32_t); MeshCoordinate(uint32_t,
      uint32_t); CoreCoord(x, y).

a3. Upstream's distributed programming examples at the pin, for how they open a mesh and move shards:

    uv run tools/rx.py exec -- 'D=$LASSI_TOOLCHAINS/tt-metal@5280a9cf-tracy/tt_metal/programming_examples/distributed; ls -R $D; grep -rn "MeshDevice::create\|MeshDeviceConfig\|MeshShape\|MeshCoordinate\|WriteShard\|ReadShard\|ShardedBufferConfig\|ReplicatedBufferConfig\|get_device" $D | cut -c1-200'

    And whether the slow-dispatch mesh queue the executor's TT_METAL_SLOW_DISPATCH_MODE=1 selects launches a
    MeshWorkload on its devices in turn or at once (provenance says only what this reading shows):

    uv run tools/rx.py exec -- 'S=$LASSI_TOOLCHAINS/tt-metal@5280a9cf-tracy/tt_metal/distributed; grep -n -A25 "enqueue_mesh_workload" $S/sd_mesh_command_queue.cpp | cut -c1-200 | head -60'

a4. Whether the control plane can map a mesh over two n300 cards with no ethernet link between the cards. With all
eight cards visible it fell back to a 2-chip mesh and create_unit_mesh(0) aborted with "Physical chip id 0 not found
in control plane chip mapping" (rx 20261116-192634-tracy-07f1; plans/p17-portable.md, P17.66):

    uv run tools/rx.py exec -- 'T=$LASSI_TOOLCHAINS/tt-metal@5280a9cf-tracy; ls $T/tt_metal/fabric/mesh_graph_descriptors 2>/dev/null; grep -rn "N300" $T/tt_metal/llrt/tt_cluster.cpp $T/tt_metal/fabric/control_plane.cpp 2>/dev/null | cut -c1-200 | head -40; grep -rn "not found in control plane chip mapping\|TT_MESH_GRAPH_DESC_PATH" $T/tt_metal --include=*.cpp | cut -c1-200 | head -10'

    Decide from it: (d) may run only if the source shows a 4-chip mesh descriptor that two unlinked n300 cards
    match (a 1 x 4 or 2 x 2 shape for 4 n300 chips, chosen without an ethernet link between the cards). Otherwise
    (d) would most likely abort at device open with exit 134 and quarantine every card: skip (d), and record the
    reading in OQ-134's spike (its option (a) begins with the fabric abort). TT_MESH_GRAPH_DESC_PATH is not on the
    sandbox's environment list, so no recipe can set a custom descriptor today.

a5. The item's upstream kernels are fetched (tools/fetch_bench.py copies them from the pinned tree):

    uv run tools/rx.py exec -- 'find $LASSI_SCRATCH/bench -maxdepth 1 -name "tt-par-v0@*"; find $LASSI_SCRATCH/bench/tt-par-v0@5280a9cfb00998fd49667a29523d03aee905c129 -path "*vecadd_multi_core/kernels*" -type f'

### (b) Build the mesh reference (no device)

If a5 listed no kernels, fetch first (idempotent; it only reads the pinned tree and writes under $LASSI_SCRATCH):

    uv run tools/rx.py run --timeout 900 -- 'uv run tools/fetch_bench.py assets/bench/tt-par-v0.yaml'

Then build both programs with the pinned toolchains; --build-only builds no executor, so no device is read or opened:

    uv run tools/rx.py run --timeout 1800 -- 'uv run python plans/runs/multicard/mesh.py --visible-cards 0 --devices 2 --build-only'

Exit 0: both built. Exit 1: the printed compiler tail names what to fix (most likely a signature from a2); fix it on
the workstation, run the local tests, commit, and build again. Stop here if it does not build.

### (c) One n300 card, both chips: visible_cards [0], N = 2

First check that the gate's tt_silicon class is enabled (devices_enabled) and that no big job runs:

    uv run tools/rx.py doctor

The run. --wall-s 300 is the program's own wall limit in the sandbox; --minutes 30 only keeps a step from starting
once too little time is left (it never ends a running card step); the job's --timeout, 2700 s (30 minutes plus
900 s), is the hard stop. The executor can wait up to 3600 s for another holder of the cards' lock, longer than that
timeout, and a job-timeout kill during the card run leaves a quarantine marker, so start only when rx doctor shows
no other job and the card poll shows no other user of the cards:

    uv run tools/rx.py job start --big --name multicard-n2 --timeout 2700 -- 'uv run python plans/runs/multicard/mesh.py --visible-cards 0 --devices 2 --minutes 30 --wall-s 300'
    uv run tools/rx.py job wait <job id> --timeout 600
    uv run tools/rx.py job tail <job id> -n 80

It passed only when all of these hold: the job's last line reads "multicard: exit 0"; in report/records.jsonl the
cpp record and the reference record both have passed true; and the reference record's device_timing.programs holds
two device_id values, so both chips ran a program (one value means the mesh did not span both chips; a null
device_timing means the profiler gave no reading, and its note says why: then read the device ids from
report/profiler/002-reference-vecadd_multi_core/ before calling it a pass). Exit 5 is a run that did not pass; exit 3
a stop (read the last record's reason; check for a quarantine marker).

Pull the job's provenance and the report (the builds stay on alpha01):

    uv run tools/rx.py pull <job id> --into results/multicard-20261130-n2
    uv run tools/rx.py pull --path lassi-runs/multicard/<stamp>/report --into results/multicard-20261130-n2/report

### (d) Two n300 cards: visible_cards [0, 1], N = 4

Only if (c) passed and a4 shows the control plane can map 4 chips over two unlinked cards. Same checks first, then:

    uv run tools/rx.py doctor
    uv run tools/rx.py job start --big --name multicard-n4 --timeout 2700 -- 'uv run python plans/runs/multicard/mesh.py --visible-cards 0,1 --devices 4 --minutes 30 --wall-s 300'
    uv run tools/rx.py job wait <job id> --timeout 600
    uv run tools/rx.py job tail <job id> -n 80
    uv run tools/rx.py pull <job id> --into results/multicard-20261130-n4
    uv run tools/rx.py pull --path lassi-runs/multicard/<stamp>/report --into results/multicard-20261130-n4/report

It passed under the same rules as (c), with four device_id values.

## Reading The Numbers

- provenance.json names the cards' device line (with "run on card 0 alone (TT_VISIBLE_DEVICES=0)" or "run on cards
  0, 1 alone (TT_VISIBLE_DEVICES=0,1)"), the mesh program's sha256, N, the visible cards, and the wall limit.
- device_timing.programs holds one row per program per device (device_id). kernel_ns_total sums every row, so for a
  mesh it is the sum of the devices' kernel durations, not the mesh's elapsed device time; read each device's row.
  Whether the devices' kernels overlap in time is not known: the executor runs with TT_METAL_SLOW_DISPATCH_MODE=1,
  and the pinned slow-dispatch mesh queue has not been read for how it launches a MeshWorkload over several devices
  (step a3 greps it). Per-chip profiler clocks are not synced (plans/spikes/tt-perf.md, device_program_profiler.rst
  lines 163 to 166), so no elapsed time over the mesh follows from these rows.
- The reference's device time is not self-reported: it is a tracked program, not a model's.
- Wall time is the whole sandboxed command, the mesh's open and the kernel JIT on every device included; it is never
  device time, and never performance. Nothing here comes from ttsim.
- Every number goes into results/ with its provenance (Agent Rule 1) and a summary.md that cites it; a run from a
  dirty tree is exploratory.
