"""The sandbox: the only module that runs generated code (Agent Rule 6; bible Sandbox).

Evidence: plans/spikes/p0-sandbox.md (probes 1 to 3 and both addenda)
measured the scope, the namespaces, prlimit --cpu, and the innermost timeout
on the build host (P0.10). plans/spikes/p0-sandbox-hardening.md measured the
P0.16 mechanisms there without root or systemctl, one at a time (probes A to
H and K, inline scripts with no repository code) and as one composite script
(probes I and J). Its fixer addendum ran an uncommitted tree's setup script
on the host; that run is exploratory, not a measurement, so what it saw is
cited as "observed (probe L, exploratory)". Those probes ran earlier forms of
the script below, not this code, so each step says what they covered. The
composition as written here is checked by
tests/executors/test_sandbox_remote.py and counts as proven only once those
tests pass from a clean commit. One command runs each program:

    prlimit --core=1 --
      env -i PATH=<SANDBOX_PATH> [XDG_RUNTIME_DIR=...] [DBUS_SESSION_BUS_ADDRESS=...]
        systemd-run --user --scope --quiet -p MemoryMax=... -p MemorySwapMax=0
            -p TasksMax=... -p RuntimeMaxSec=... -p TimeoutStopSec=1
          unshare -rinmpfu --mount-proc --kill-child
            sh -c SETUP_SCRIPT sh <workdir> <harness> <toolchains> <disk bytes> <N> <hidden roots...>
               <cpu> <wall> <kill-after> [ENVIRONMENT_MARKER <NAME=value...>] <argv...>

- prlimit --core=1 covers every process of the run, unshare included. The
  kernel aborts a core dump piped to the host handler when the soft core
  limit is exactly 1, where alpha01's systemd-coredump stores a core even at
  a limit of 0 (probes F and G).
- env -i starts the sandbox with only PATH=SANDBOX_PATH and the variables
  systemd-run needs to reach the user manager (PASSED_VARIABLES, when set).
  So no process inside, the setup shell included, holds the caller's
  environment (no API key, Agent Rule 12; no LD_PRELOAD or LD_LIBRARY_PATH),
  and every command the setup runs, before and after the program, comes from
  the system directories, never from one the program can write (observed,
  probe L, exploratory).
- systemd-run --user --scope puts the run in its own cgroup, which enforces
  the memory limit (a hog is killed, exit status 137) and sets a task limit
  (TasksMax, not exercised). RuntimeMaxSec is a backstop OUTER_MARGIN_S
  seconds past the wall limit and its kill grace; TimeoutStopSec=1 makes its
  SIGKILL follow one second after its SIGTERM. The backstop is not what
  enforces wall time, and it was not measured in this composition.
- unshare gives the run its own user, IPC, network, mount, pid, and UTS
  namespaces: no network, no view of host processes, and no SysV IPC or
  POSIX message queue shared with the host user's processes (IPC and UTS
  not measured). --kill-child makes the death of unshare kill the setup
  shell, pid 1 of the namespace, and with it every process in it: the
  runner's own timeout kills the process group that holds unshare, so no
  process of the sandbox survives it, not even one in its own session
  (probes H2 and J3).
- SETUP_SCRIPT runs inside the namespaces with `set -eu`, so a failed step
  stops it before the program starts. In order, it:
  1. checks that env, nice, setpriv, prlimit, timeout, python3, awk, and
     unshare are on PATH, and that the disk cap and root count are numbers
     without a leading zero;
  2. writes 0 to /proc/sys/user/max_user_namespaces while it holds its
     capabilities and /proc is writable. That sets the sandbox user
     namespace's own limit (the host value never changes), so the program
     cannot create a nested user namespace and regain capabilities there
     (P0.10). It also writes 0 to its own /proc/self/coredump_filter, which
     every later process inherits, so a core that still reached the host
     handler would hold no memory (the write observed, probe L, exploratory;
     its effect on a core, not measured);
  3. makes every mount read-only with one recursive mount_setattr call
     (READONLY_PROGRAM, run by python3 -I -S), stacked and covered mounts,
     /proc, and the cgroup tree included (probe B). Mounts made afterwards
     are the setup's own and stay writable;
  4. mounts a staging tmpfs on /tmp and binds the workdir (read-only), the
     harness, and the toolchains root (recursively) there;
  5. mounts a tmpfs capped at the disk cap (size=<disk bytes> and 4096
     inodes) and an overlay (userxattr) whose lower layer is the read-only
     workdir bind and whose upper layer is on that tmpfs, so a write past
     the cap fails inside with ENOSPC (probes D and I, with 8 MiB and 1024
     or 4096 inodes). The -o strings hold only constant staging paths and
     the checked number;
  6. builds a private /dev: a tmpfs holding binds of the host's null, zero,
     full, random, urandom, and tty, a new devpts instance, a private shm
     tmpfs, and the links fd, stdin, stdout, stderr, and ptmx; it is
     remounted read-only and moved onto /dev (probe C). Only with a
     device exposure (DEVICE_SETUP_SCRIPT, below) are the listed nodes
     bound there too, right after the six, and each listed /sys directory
     bound to a staging directory under /tmp while the host's /sys is
     still in view; only with a Tenstorrent exposure (below) is the run's
     hugepage directory then bound on a directory hugepages-1G there, its
     owner checked, and the one bind made writable again (noexec);
  7. hides each hidden root under a tmpfs, makes the path skeleton to the
     workdir, the harness, and the toolchains root, moves the overlay onto
     the workdir and the harness and toolchains binds back to their paths,
     and remounts each hiding tmpfs read-only (probe D);
  8. mounts an empty read-only tmpfs on /sys/class, /sys/bus, every entry
     of /sys/devices but system, and every entry of /var but tmp (symbolic
     links skipped), so device attribute files and the daemon sockets under
     /var (snap and container runtimes) are out of view (observed,
     probe L, exploratory). Only with a device exposure is each staged
     /sys directory then bound at its target below its cover, which is
     reopened for the mkdir and the bind and made read-only again (a
     Tenstorrent run first raises its /sys/bus cover's inode cap);
  9. mounts a private tmpfs on /var/tmp and /run when they exist, and on
     /tmp last. The /run mount hides the user and system bus sockets, so
     the program cannot ask a service manager to start anything outside;
  10. fails closed unless every writable mount in /proc/self/mountinfo is
      one of its own (MOUNT_CHECK: a lassi-* tmpfs, devpts, or overlay),
      before the ready marker (probe J2); a Tenstorrent run's check
      (TENSTORRENT_MOUNT_CHECK) also trusts its one hugepage bind;
  11. reads the clock (/proc/uptime: CLOCK_BOOTTIME cut to 10 ms, read with
      the read builtin, so no tool and no substitution) and runs the
      program in a nested `unshare --pid --ipc --fork --kill-child`, so the
      program is never pid 1, every process it starts dies with that
      namespace, and the System V IPC objects and POSIX message queues it
      leaves behind die with its own IPC namespace instead
      of staying charged to the run's memory while the copy-back runs (the
      composite probes ran it without --ipc and --kill-child; neither was
      measured on its own), under, in order:
      - env -i with only PATH (SANDBOX_PATH), HOME (the workdir), LANG, and
        TMPDIR=/tmp, so no secret in the caller's environment reaches
        generated code (Agent Rule 12);
      - nice -n 19, the lowest CPU priority;
      - setpriv --no-new-privs with empty inheritable and bounding sets: the
        program is uid 0 of its user namespace but holds no capability, so
        it cannot unmount or remount anything, nor raise the limit of step 2;
      - prlimit --cpu (a CPU-time cap of cpus x (the wall limit +
        KILL_AFTER_S + CPU_MARGIN_S) seconds per process, cpu_cap_seconds, so
        the wall limit stops a program that keeps at most `cpus` CPUs busy;
        the cgroup cpu controller is not delegated, OQ-011), --core=1
        again, and --fsize at the disk cap, so no file the program
        writes, sparse or not, grows past the cap
        (EFBIG, or SIGXFSZ when not ignored; observed, probe L, exploratory);
      - CONFINE_PROGRAM (python3 -I -S): a new session, so the program has
        no controlling terminal; a new session keyring, so it holds none of
        the caller's keys; and a seccomp filter that refuses any change of
        RLIMIT_CORE and any limit change of another process, so the
        program cannot lower its core limit to 0, which the host handler
        would honor by storing the core (probe G1); it also refuses AF_VSOCK
        sockets, io_uring, x32 syscalls, and kills any other ABI (observed,
        probe L, exploratory), and refuses the keyring calls add_key,
        request_key, and keyctl: a key's serial is global, so a host key
        (for example in the host user's @u, found through /proc/keys) would
        likely stay reachable by its serial, new session keyring or not (an
        inference from the kernel source, not measured; on this kernel @u
        itself resolves per user namespace). The refusal is what is checked
        (test_the_program_holds_none_of_the_callers_keys, remote). A
        Tenstorrent run that sets reset_filter embeds confine_program(True)
        instead, whose filter also refuses the driver's reset ioctl. Once the
        filter is in place it prints READY_MARKER on stderr and execs the
        timeout, so the marker follows every step of the chain before the
        program;
      - an innermost `timeout --kill-after`, which is what enforces wall
        time (the spike's second addendum measured exit status 124);
      - only when the spec sets the program's environment
        (SandboxSpec.environment, P0.20; every native executor run does,
        DEMO.2): `env -i -- NAME=value...` right before the program, so the
        program gets exactly those variables instead of the defaults above,
        while every tool of the chain, env included, still comes from
        SANDBOX_PATH;
  12. after that namespace has ended, sets an EXIT trap that prints
      "lassi-sandbox: the setup stopped after the program ended" on stderr,
      so any failure from here on ends stderr with a line of its own; reads
      the clock again; unmounts the private /tmp, /var/tmp, /run, and
      /dev/shm (freeing their memory) and the overlay, binds the host
      workdir read-write (the only writable host mount it ever makes, and
      only now), copies the upper layer's new regular files and directories
      into it (COPY_BACK_PROGRAM, under the disk cap and the COPY_DEPTH and
      COPY_PATH limits; not the spike's copy-back), clears the trap, and
      prints DONE_MARKER on stderr with its two clock readings, followed by
      " incomplete" when the copy-back left something out; then it exits
      with the program's status.

The sandbox's default runner, lassi.toolchains capped_runner, caps stdout and
stderr at OUTPUT_CAP_BYTES each (the runner's own timeout line comes on top
after a timeout), keeping the head and the tail, and
SandboxResult carries its truncation flags (probe K measured a head-only
capped reader; this head-and-tail runner is covered by tests). The workdir's
disk cap is SandboxSpec.disk_mb MiB (WORKDIR_DISK_MB unless set), but at most
half of the run's memory limit, since tmpfs pages count toward MemoryMax
(probe E): workdir_cap_bytes.

The script is a constant. Every value reaches it as a positional argument,
so no path or argument is ever parsed by a shell or put in a mount option.
A failure before the ready marker means the program never ran: a missing
tool, a failed mount or write, or a writable host mount stops the script,
and a failure of env, nice, setpriv, prlimit, or CONFINE_PROGRAM (which
prints a "lassi-sandbox confine:" line) ends the chain before the marker.
Sandbox.run reports each as SandboxUnavailableError, so a sandbox that never
started the program is never reported as the program's exit status. So is a
setup that exited normally after the program without its done line (the
copy-back did not finish): the EXIT trap puts a line of the setup's own
after anything the program printed, so a done line the program printed
itself never ends stderr then, and a done line counts only after a normal
exit, since a signal death means the setup died before its own. That one is
SandboxCopyBackError, the only subclass of SandboxUnavailableError, and the
only one raised after the program ran (task P17.16: the tt_silicon executor
keeps its cards quarantined for it, OQ-075 (3a)); every catch of the base
class still catches it. After a signal death (the backstop, a memory kill of
the setup, or the runner's own timeout) the result is returned as
classified, with workdir_incomplete set.
Only timeout's own failure (status 125), a failed exec of timeout right
after the marker (a "lassi-sandbox confine:" line and status 1), and, when
the spec sets the program's environment, env's own failure (125) or its
failure to run the program (126, or 127 when the program does not exist in
the view, each with an "env:" line) can still surface as the program's exit
status. For compiles the stage runner rules the last one out before the
first build: its --version check runs the pinned compiler through the same
compile runner (lassi.core.runner). Sandbox.run reports a death by signal
N as the shell does, 128 + N. Any OSError the runner raises (the command did
not start) is SandboxUnavailableError too. The hang test compares the
program's own time, the difference of the done line's two clock readings
(SandboxResult.program_s), with the wall limit, so neither setup nor
copy-back time counts; only when no done line counts (the whole sandbox was
killed) does it use the whole command's time (see classify).

Compiles (P0.20). SandboxedCompileRunner is the CommandRunner the stage
runner (lassi.core.runner.build_toolchain) gives every pinned toolchain, so
a compile of model-generated sources runs through this same command, not a
second isolation mechanism: its build dir is the workdir, the pinned
toolchains root is exposed read-only, and $HOME, the scratch root, and the
runs root are hidden roots, so an absolute `#include` under them finds no
file. SandboxSpec.environment carries the compile's environment (PATH,
LANG=C, LC_ALL=C, a private TMPDIR under the build dir, and each variable a
pin names), checked against ENVIRONMENT_NAMES, a fixed allowlist; each
variable reaches the command as one NAME=value element after SETUP_SCRIPT,
so no shell parses it. A spec without an environment keeps the program
defaults and the P0.16 command (environment None); the native executor
(lassi.executors.native) always sets one for program runs: the defaults
without HOME plus OMP_NUM_THREADS=<Limits.cpus> (DEMO.2), so the OpenMP
runtime's default thread count is the run's CPU count, not the host's. A
compile keeps each stream of the compiler's output whole up to
COMPILE_OUTPUT_CAP_BYTES (CappedRunner, far above any compile output seen,
exploratory: 3210 bytes; OUTPUT_CAP_BYTES is for generated programs), and a
line of the sandbox's own ends its stderr when a stream passed that cap, when a
limit killed the compile, or when its whole sandbox was killed, so nothing
is lost silently. Its wall limit is the toolchain's timeout, and its disk
and memory limits are COMPILE_DISK_MB and COMPILE_MEMORY_MB (see
SandboxedCompileRunner for why).

Device access (task P17.5; bible Sandbox, the gpu program runs bullet). A
spec without SandboxSpec.devices runs SETUP_SCRIPT, byte for byte the
script every earlier remote test measured, with the layout above, so
native, ttsim, and compile runs see the six nodes of the private /dev and
no more. The gpu executor (lassi.executors.gpu) sets devices to a
DeviceExposure: device nodes, each a DeviceBind of a host node under /dev
and a path inside the private /dev, and /sys directories, each a host
directory under /sys and a path strictly below an entry step 8 covers
(sys_cover). Such a spec runs DEVICE_SETUP_SCRIPT, which is SETUP_SCRIPT
with DEVICE_NODES_STEP (step 6) and DEVICE_SYS_STEP (step 8) added, and its
layout adds three blocks, each a count and then its values: the nodes
(source and target pairs) and the /sys sources after N, and the /sys
targets with the cover each lies under after the hidden roots. Nodes are
bound, never opened, by the setup; every bind stays read-only, since the
host is read-only from step 3 on. GPU_VISIBILITY_NAMES are on
ENVIRONMENT_NAMES, and a spec holds one only with a DeviceExposure. Each cover
is reopened and closed with `mount -t tmpfs -o remount,rw lassi-sys
<cover>` (and remount,ro): given the mount point alone, mount reads the
cover's options back from mountinfo, where tmpfs prints uid= and gid= in
the host's ids, which the user namespace cannot map, so the remount fails
(util-linux v2.37.2 libmount/src/context.c:2526-2535 and :2385; Linux
v5.15 mm/shmem.c:3572-3577 and :3398-3405; with a source and a point,
context.c:2498 reads no table). This was seen in WSL, not measured on
alpha01.

Tenstorrent access (tasks P17.15 and P17.54; bible Sandbox and Execution
Backends, the tt_silicon row; OQ-072, OQ-075; plans/spikes/
tt-silicon-executor.md, Findings 1 to 5). A silicon run's spec sets
devices to a TenstorrentExposure, which the tt_silicon executor (task
P17.16) builds: every card's node, bound at its numbered path
/dev/tenstorrent/<n>, since UMD opens each numbered node it lists there
(Finding 1); each card's PCI directory, beside the host's slot list
PCI_SLOTS at its own path, both of which UMD and hwloc read (Finding 2);
the run's own hugepage directory, strictly under HUGEPAGE_POINT, where UMD
makes its 1 GiB files under pass-through (Finding 3; OQ-075 (1b)), or None
for a run whose every card is in a DMA (translating) IOMMU domain, where
UMD maps its host memory without hugepages (umd
chip_helpers/silicon_sysmem_manager.cpp:55-61, :260-284); and
reset_filter, an explicit setting (OQ-075 (4a)). A node's source may be
any path under /dev, so the remote tests can bind stand-ins; the executor
binds each card's node at its own path. The driver version, the 1 GiB page
count, and /sys/kernel/iommu_groups stay in view on the host's /sys,
read-only, as in every run.

The IOMMU group view (task P17.54). UMD decides each card's IOMMU mode from
one file: PCIDevice's constructor calls detect_iommu (umd
pcie/pci_device.cpp:361), which reads the attribute iommu_group/type
through try_read_sysfs (:102-108, the attribute at :103) and counts a value
that starts with DMA as an IOMMU (:105); try_read_sysfs opens
/sys/bus/pci/devices/<domain>:<bus>:<device>.<function>/<attribute> (:47-77,
the path at :49-55, the open at :56), and a file it cannot open reads as no
IOMMU. On the host that bus path is a link to the card's device directory
below /sys/devices, whose iommu_group is a relative link that climbs as
many levels as the directory lies below /sys, to
/sys/kernel/iommu_groups/<n> (eight levels on alpha01; Finding 2, and the
read-only probe rx 20261029-191025-exec-99dd). A directory bound at the bus
path, four levels below /sys, made that link climb past the root, so UMD
inside read no IOMMU whatever the host's domain. So a PCI directory is a
DeviceBind whose source is the card's device directory, a path strictly
below a /sys/devices entry other than system that ends in the card's
address (what the host's bus link resolves to), and whose target is
/sys/bus/pci/devices/<address>: the setup binds the source read-only at
its own path, below its /sys/devices cover, and makes the target a
symbolic link with the host's text, pci_link_text (`../../../devices/`
and the source below /sys/devices). The walk of UMD's path then follows
that link to the bound directory, and the group link climbs from there,
mount point by mount point, to /sys/kernel/iommu_groups/<n>, which the
setup never covers: UMD inside reads the domain type the host reads, under
identity and DMA domains alike, and the group's devices list too.

Such a spec runs TENSTORRENT_SETUP_SCRIPTS[(reset_filter, hugepages)],
hugepages being whether the exposure has a hugepage directory:
DEVICE_SETUP_SCRIPT with, when it has one, HUGEPAGE_STEP after
DEVICE_NODES_STEP, which binds the directory on a directory hugepages-1G in
the private /dev, fails the setup closed (exit 2) unless the running user
owns that bind's root, and makes that one bind writable with
`mount -o remount,bind,rw,nosuid,nodev,noexec` (the user namespace locks
the host mount's nosuid and nodev, and a remount that dropped them would
fail with EPERM; Finding 5 item 3); then, before DEVICE_SYS_STEP,
BUS_COVER_STEP, which raises the /sys/bus cover's inode cap to
TENSTORRENT_BUS_INODES and its size to TENSTORRENT_BUS_SIZE, read-only, so
the cover holds the slot list's directory and every card's link, where the
8 inodes of every cover hold only four cards, and PCI_COVERS_STEP, which
raises each /sys/devices cover a card lies under to the inodes its
directories need (its root and every directory down to each card: 23 for
alpha01's eight cards below /sys/devices/pci0000:e2), read-only; after
DEVICE_SYS_STEP, PCI_LINK_STEP, which makes each card's link below the
/sys/bus cover, the cover reopened for it and made read-only again. With a
hugepage directory the script has its own mount check,
TENSTORRENT_MOUNT_CHECK, which trusts exactly one writable hugetlbfs mount
at HUGEPAGE_POINT whose root in its filesystem is the run's directory and
whose superblock has 1 GiB pages (HUGEPAGE_OPTION), and refuses every
other writable host mount, so a plain directory bound there fails the
setup closed; without one it keeps MOUNT_CHECK, which trusts none. Every
form has the confinement confine_program(reset_filter), whose filter with
reset_filter set also refuses ioctl(2) with the driver's reset request
RESET_IOCTL, _IO(0xFA, 6) (Finding 5 item 1). Its layout is
DEVICE_SETUP_SCRIPT's with the hugepage pair, the directory and that root,
after the /sys sources when there is one, the covers block before the /sys
targets, and the links block after them (_tenstorrent_layout). None of
this was measured: the remote tests
(tests/executors/test_sandbox_tenstorrent_remote.py) bind stand-ins and
open no device. Under the cards' identity domain nothing here isolates the
host from a silicon run's program: a card's DMA can reach host memory, and
the reset filter does not stop it (a reading, not run; Known limits;
OQ-078); a DMA domain for every card closes that, and the sandbox works
under it.

Setup took 88 to 107 ms in the composite probes (I1, J2b, J3). Not measured:
the backstop, TasksMax, the IPC and UTS namespaces, and the kernel warning
lines that each crash stopped by --core=1 prints (the user cannot read the
kernel log).

Known limits:
- tmpfs pages count toward MemoryMax, so workdir writes (and /tmp, /run,
  /var/tmp, /dev/shm) use the memory limit; workdir_cap_bytes keeps the
  disk cap at half of it, and the copy-back (python3) runs in the other
  half, so a memory limit of a few tens of MiB leaves it little room (an
  inference from the size of a python3 process, not measured).
- The kernel frees the program's IPC namespace, and the System V memory in
  it, from a work item after the namespace's last process has gone, so that
  memory may still count toward MemoryMax for a moment as the copy-back
  starts (an inference from the kernel source, not measured).
- If a core ever reaches the host handler anyway, systemd-coredump stores it
  under /var/lib/systemd/coredump on the alpha01 root filesystem (Agent
  Rule 7), root-owned; the seccomp filter and --core=1 are what keep it out.
- Copy-back returns regular files (with their permission bits, owner
  read-write added, group and other write removed) and directories only;
  symbolic links, devices, FIFOs, and deletions of host files are not
  applied, a host symbolic link is never written through, and an entry
  whose host counterpart has another type is skipped with everything under
  it. Each file is written under a temporary name and renamed over its
  target, so a host file with a hard link to a file outside the workdir (a
  build step could leave one) gets a new inode and the file outside keeps
  its bytes. When the new files total more than the disk cap, nothing is
  copied back, and entries more than COPY_DEPTH levels deep or COPY_PATH
  bytes of path are left out; either way SandboxResult.workdir_incomplete is
  set and the copy-back's "lassi-sandbox copy-back:" line ends stderr.
  Copy-back time counts against the backstop margin; a copy-back cut short
  by it leaves a partial host workdir, perhaps with one .lassi-copy-back.*
  temporary file, reported with workdir_incomplete.
- The disk cap counts the new files' sizes. The host's own blocks for the
  up to 4096 new entries (each directory, and each file's last partial
  block) come on top: at most 16 MiB with 4 KiB blocks (an inference from
  the inode cap, not measured).
- Paths outside $HOME, the scratch root, the runs root, /var, and the
  hidden /sys entries keep the host user's read permission (for example
  other users' directories on /mnt), and a pathname unix socket there stays
  reachable when its permissions allow: connect needs no writable mount,
  and the user's supplementary groups still apply inside. /proc/bus/pci and
  the rest of /sys stay readable.
- The program's /proc is the outer pid namespace's, so it sees the setup
  shell as pid 1. The setup shell's environment holds nothing secret:
  test_the_program_sees_only_the_allowed_environment (remote) checks that no
  environment the program can read holds a secret from the caller's, and
  the program in probe L, exploratory, saw the environ of pid 1 and of the
  nested unshare refused with EACCES. Whether ptrace rules keep the program from pid 1 and
  its capabilities is not measured.
- MOUNT_CHECK trusts a writable mount by its source name (lassi-*) and type,
  not by its mount point; every host mount is read-only before the setup
  mounts anything, so a host mount could pass only by carrying such a name.
  TENSTORRENT_MOUNT_CHECK trusts its hugepage bind by type, point, root,
  and page size only, and the expected root assumes the host's hugetlbfs at
  HUGEPAGE_POINT is mounted with root /; on a host where it is not, the
  check refuses the bind, so the run fails closed.
- The seccomp filter leaves the rest of an unprivileged user's syscall
  surface open, such as bpf and userfaultfd where the host's sysctls allow
  them. With the keyring calls refused, /proc/keys still lists the host
  user's keys the user may view (type, description, and permissions, not
  their payloads), since procfs is not filtered (an inference from the
  kernel source, not measured).
- program_s starts before the program's chain starts the innermost timeout
  and ends after the chain has ended, and each clock reading is cut to
  10 ms, so a program that stops itself with status 124, 137, or 143 within
  that margin of the wall limit (the chain's start and end, not measured,
  plus up to 20 ms) is reported as a hang.
- The runner kill relies on the parent-death signal that unshare's child
  sets right after it forks; a kill in that short window is not covered (the
  run scope's cgroup.kill, probe H2, is not used).
- The ready, done, and stop lines share stderr with the program. The EXIT
  trap covers every failure the setup shell sees, but a setup shell killed
  by SIGKILL prints nothing; that shows as a signal death, where no done
  line counts.
- Setup needs python3, and the program's chain needs it too, in
  SANDBOX_PATH, and mount_setattr (Linux 5.12 or later); the seccomp filter
  is written for x86_64.
- A compile gets the caller's PATH, but its directories under a hidden root
  show empty inside, so every tool a compiler starts (the host compiler,
  the linker) must come from the toolchains root or from elsewhere on the
  host (on alpha01, /usr/bin). Program runs get SANDBOX_PATH.
- Device access (known cases, not complete): a read-only mount does not
  stop I/O on a character device, so a bound node opens as its own
  permissions allow (intended, as for /dev/null); the private /dev tmpfs
  (64 KiB, 64 inodes) and each /sys cover (4 KiB, 8 inodes, or
  TENSTORRENT_BUS_INODES for a Tenstorrent run's /sys/bus) bound how many
  nodes and how deep a /sys target may be; a missing source, a cover that
  does not exist, or a source with mounts beneath it fails the setup
  before the ready marker, so nothing runs.
- Tenstorrent access (reading, not measured; spike, Findings 2 to 5): a
  bound card node gives the program the driver's whole interface to that
  card (its BARs, DMA, and the card and link resets; the driver checks no
  capability), and the reset filter refuses only the reset ioctl, not a
  reset through a register. Hugetlb pages count toward neither MemoryMax
  nor --fsize, so the program may map every free 1 GiB page while it
  runs; the P17.16 executor empties the run's directory before and after
  it. Under a DMA domain UMD maps its host memory as anonymous memory
  instead (umd chip_helpers/silicon_sysmem_manager.cpp:284, MAP_POPULATE,
  a channel of 1 GiB each, umd hugepage.cpp:47-68), which counts toward
  MemoryMax (an inference from the source, not measured). UMD's per-card
  locks live in /dev/shm, which stays private, so they do not reach other
  processes. Each card's iommu_group link resolves inside as on the host
  (the IOMMU group view, above); a tmpfs link of 128 bytes or more, its
  NUL included, takes a page of its cover (Linux v6.6 mm/shmem.c:97,
  :3470-3480), which TENSTORRENT_BUS_SIZE leaves room for.
- Under the cards' identity (pass-through) IOMMU domain the sandbox does
  not isolate the host from a silicon run's program (reading, not run;
  plans/spikes/tt-card-dma.md; OQ-078, answered on 2026-10-29: no gate in
  the software, task P17.53; agents do not launch model-generated programs
  on the cards while the domain is identity, a practice nothing here
  enforces):
  - on alpha01, card 0's IOMMU domain type reads identity
    (tt-silicon-executor.md, Finding 2, probe 59e3; the other cards' were
    not read), the passthrough type that iommu=pt gives (neither spike
    records the kernel command line), and an identity domain does not
    restrict which host memory a device's DMA reaches;
  - a program holding a card's node maps the card's BAR2, as UMD does for
    all device access, and can program the card's PCIe DMA engine or an
    outbound iATU region (the card's host-address window) with a host
    address it chooses, with plain stores and no capability check; under
    the identity domain the card reads or writes that host physical
    address untranslated (tt-card-dma.md, Findings 1 to 3);
  - those stores are not system calls, so no seccomp rule reaches them:
    the reset filter is not a host isolation boundary;
  - with every card bound, the driver's peer-BAR ioctl
    (TENSTORRENT_IOCTL_MAP_PEER_BAR, which needs another card's
    descriptor) now has peers to name, so a program can also reach
    another card (tt-card-dma.md, Finding 4), where the one-card design of
    the sibling spike's Finding 5 item 1 left it none.
  Only a translating (DMA) IOMMU domain for the cards closes this, a host
  change outside the sandbox (tt-card-dma.md, Finding 5; OQ-078); the
  sandbox gives UMD the same view of that domain as the host (task P17.54).
"""

from __future__ import annotations

import math
import os
import posixpath
import re
import shutil
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePath, PurePosixPath
from types import MappingProxyType

from lassi.core.interfaces import Limits
from lassi.toolchains import CappedRunner, CommandResult, CommandRunner, capped_runner
from lassi.toolchains._base import OUTPUT_TAIL_BYTES
from lassi.toolchains.pins import PREFIX_VARIABLES

# Grace seconds between the innermost timeout's SIGTERM and its SIGKILL.
KILL_AFTER_S = 2
# Seconds past the wall limit and KILL_AFTER_S that the CPU-time cap allows at `cpus` busy CPUs (cpu_cap_seconds), so
# the innermost timeout always stops a program that keeps at most `cpus` CPUs busy before the cap can.
CPU_MARGIN_S = 1
# Seconds past the wall limit and KILL_AFTER_S before the scope's RuntimeMaxSec backstop fires.
OUTER_MARGIN_S = 5
# Seconds past the backstop before the runner itself gives up on the command (returncode -1).
_RUNNER_MARGIN_S = 10
# The line SETUP_SCRIPT prints on stderr once setup is done, right before it runs the program.
READY_MARKER = "lassi-sandbox-ready"
# The line SETUP_SCRIPT prints on stderr last, once the copy-back of the workdir has finished.
DONE_MARKER = "lassi-sandbox-done"
# What SETUP_SCRIPT adds to the done line when the copy-back left part of the workdir out.
INCOMPLETE_SUFFIX = " incomplete"
# The steps per second of the clock SETUP_SCRIPT reads around the program's namespace: /proc/uptime prints
# CLOCK_BOOTTIME in seconds with two decimals, cut (not rounded) to the step.
UPTIME_STEPS_PER_S = 100
# The documented workdir disk cap in MiB: the size of the tmpfs that holds everything a run writes there.
WORKDIR_DISK_MB = 256
# The copy-back's limits: how many levels deep (path components), and how many bytes of relative path, an entry
# may be.
COPY_DEPTH = 32
COPY_PATH = 1024
# The directories SETUP_SCRIPT covers with a private tmpfs (/dev/shm inside the private /dev); anything under
# them is hidden inside.
PRIVATE_DIRS = ("/tmp", "/var/tmp", "/dev/shm", "/run")
# The directories whose entries SETUP_SCRIPT covers with an empty read-only tmpfs (/var/tmp and
# /sys/devices/system excepted), so no workdir, harness, or toolchains root may lie under them.
SYSTEM_DIRS = ("/var", "/sys")
# The only PATH inside the sandbox, for the setup and the program: the system directories.
SANDBOX_PATH = "/usr/sbin:/usr/bin:/sbin:/bin"
# The caller's environment variables the sandbox command keeps, when set: what systemd-run --user needs.
PASSED_VARIABLES = ("XDG_RUNTIME_DIR", "DBUS_SESSION_BUS_ADDRESS")
# The tt-metal settings the ttsim executor gives every program it runs (lassi.executors.ttsim; the bible's ttsim
# row: the pinned simulator library and tree, slow dispatch, SFPLOADMACRO off, the JIT cache and logs in the
# workdir, no Inspector server, and the thread pool's size), then TT_METAL_WATCHER, which it adds only to its rerun
# of a hung program. Each value is a path, a count, or a flag.
TT_METAL_NAMES = (
    "TT_METAL_SIMULATOR",
    "TT_METAL_SLOW_DISPATCH_MODE",
    "TT_METAL_DISABLE_SFPLOADMACRO",
    "TT_METAL_RUNTIME_ROOT",
    "TT_METAL_CACHE",
    "TT_METAL_LOGS_PATH",
    "TT_METAL_INSPECTOR_RPC",
    "TT_METAL_THREADCOUNT",
    "TT_METAL_WATCHER",
)
# The GPU runtimes' device lists and CUDA's device order, which only the gpu executor sets (lassi.executors.gpu,
# task P17.5), to the in-sandbox indices 0,...,n-1; SandboxSpec refuses each without a DeviceExposure.
GPU_VISIBILITY_NAMES = ("CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES")
# tt-metal's device profiler, which only the tt_silicon executor sets, with device_profiler kernel (task P17.42;
# lassi.executors.tt_profiler profiler_environment): SandboxSpec refuses each without a TenstorrentExposure, so no
# ttsim or native run switches the profiler on (ttsim gives no device time; Agent Rule 2), and a compile never.
TT_PROFILER_NAMES = (
    "TT_METAL_DEVICE_PROFILER",
    "TT_METAL_PROFILER_CPP_POST_PROCESS",
    "TT_METAL_PROFILER_DISABLE_PUSH_TO_TRACY",
    "TT_METAL_PROFILER_DIR",
)
# UMD's card list, which only the tt_silicon executor sets, with visible_card (task P17.66) or visible_cards (OQ-134,
# the numbers joined by commas): UMD reads it as /dev/tenstorrent/<n> device numbers (umd pcie/pci_device.cpp:256-316;
# plans/spikes/tt-silicon-executor.md).
# SandboxSpec refuses it without a TenstorrentExposure, and a compile never holds it.
TT_VISIBILITY_NAMES = ("TT_VISIBLE_DEVICES",)
# HOME is never on ENVIRONMENT_NAMES. A program's SandboxSpec.environment may still set it, only to an absolute path
# at or under the spec's own workdir (_check_home), so no host HOME reaches a program (Agent Rule 12): the
# ttmlir-ttsim executor sets it to a reserved directory there (the owner's answer to OQ-115). A compile never sets it.
HOME_NAME = "HOME"
# The only names SandboxSpec.environment may hold (P0.20), by group: PATH, the locale (LANG, LC_ALL), and TMPDIR,
# which programs and compiles get; each variable a pin names (lassi.toolchains.pins PREFIX_VARIABLES,
# NVHPC_CUDA_HOME), for compiles; OMP_NUM_THREADS, the OpenMP runtime's default thread count, which the native
# executor sets to Limits.cpus (DEMO.2); TT_METAL_NAMES, which the ttsim executor sets (task P4.11), so a
# program on ttsim finds the pinned simulator and tree and keeps its JIT cache in its own workdir; and
# GPU_VISIBILITY_NAMES, which the gpu executor sets (task P17.5), only with a device exposure; and TT_PROFILER_NAMES
# and TT_VISIBILITY_NAMES, which the tt_silicon executor sets (tasks P17.42 and P17.66), only with a Tenstorrent
# exposure. HOME, loader variables
# (LD_PRELOAD, LD_LIBRARY_PATH), variables that change a compile silently (NVCC_PREPEND_FLAGS, CPATH), any other
# TT_METAL_* name (such as TT_METAL_KERNEL_PATH or TT_METAL_HOME), and credentials are never on it (Agent Rule 12).
# It is fixed: nothing adds a name at run time.
ENVIRONMENT_NAMES = frozenset(
    {
        "PATH",
        "LANG",
        "LC_ALL",
        "TMPDIR",
        "OMP_NUM_THREADS",
        *PREFIX_VARIABLES.values(),
        *TT_METAL_NAMES,
        *GPU_VISIBILITY_NAMES,
        *TT_PROFILER_NAMES,
        *TT_VISIBILITY_NAMES,
    }
)
# The names the private /dev already holds: the six bound nodes, pts and shm, and the five links. No device node
# may be bound on one of them, or under it.
RESERVED_DEV_NAMES = frozenset(
    {"null", "zero", "full", "random", "urandom", "tty", "pts", "shm", "fd", "stdin", "stdout", "stderr", "ptmx"}
)
# One segment of a device bind's path: no blank, no shell character, no leading dot, so no "." or "..".
_DEVICE_SEGMENT = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:-]*")
# UMD's fixed hugepage directory (umd hugepage.cpp:28; plans/spikes/tt-silicon-executor.md, Finding 3): a
# Tenstorrent run binds its own directory, which lies strictly under the host's, there.
HUGEPAGE_POINT = "/dev/hugepages-1G"
# The superblock option of a hugetlbfs with 1 GiB pages, which TENSTORRENT_MOUNT_CHECK requires as one whole element
# of mountinfo's last field (the super options). hugetlbfs prints ",pagesize=%lu%c" for every mount, with no
# condition, 1048576 KiB as 1024M (Linux v6.6 fs/hugetlbfs/inode.c:1185-1191), and mountinfo puts those options
# last (v6.6 fs/proc_namespace.c:186-191); UMD looks for the same element in /proc/mounts (umd hugepage.cpp:111).
# The Tenstorrent steps' kernel citations are read at v6.6, the base of alpha01's 6.6.29 kernel (uname -r,
# plans/spikes/p0-sandbox.md); the Device access paragraph's are read at v5.15. The UMD citations are read at
# 0450f1be, the UMD of tt-metal 5280a9cf; none of them is a run.
HUGEPAGE_OPTION = "pagesize=1024M"
# The host's PCI slot list, which UMD reads for every card (umd pcie/pci_device.cpp:134-175; Finding 2): a
# Tenstorrent run gets it read-only at its own path.
PCI_SLOTS = "/sys/bus/pci/slots"
# The inode cap of a Tenstorrent run's /sys/bus cover (BUS_COVER_STEP), where every cover gets 8: its root, pci,
# slots, devices, and one directory per card take 4 + n, 12 for alpha01's eight cards, so 32 holds up to
# TENSTORRENT_CARDS_MAX = 28 cards' PCI directories; SandboxSpec refuses more.
TENSTORRENT_BUS_INODES = 32
TENSTORRENT_CARDS_MAX = TENSTORRENT_BUS_INODES - 4
# The /sys/bus cover's size in a Tenstorrent run (BUS_COVER_STEP), where every cover gets 4k: a page for each inode it
# may hold, since a card's link of 128 bytes or more, its NUL included, takes a page of its tmpfs (Linux v6.6
# mm/shmem.c:97, :3470-3480; task P17.54).
TENSTORRENT_BUS_SIZE = f"{4 * TENSTORRENT_BUS_INODES}k"
# The host's PCI device list, where a Tenstorrent run gets each card's link, and the device tree the links point
# into, where it gets each card's directory at its own path (task P17.54; the IOMMU group view, module docstring).
PCI_DEVICES = "/sys/bus/pci/devices"
SYS_DEVICES = "/sys/devices"
# The tenstorrent driver's reset ioctl request, _IO(0xFA, 6) (umd pcie/ioctl.h:24; Finding 5 item 1), which the
# filter of confine_program(True) refuses.
RESET_IOCTL = 0xFA06
# A Tenstorrent exposure's node target, /dev/tenstorrent/<n> with n in decimal and no leading zero (UMD opens only
# all-digit names there; Finding 1), and its PCI directory target, /sys/bus/pci/devices/<address> (the kernel's
# <domain>:<bus>:<device>.<function>, in lower-case hex).
_TENSTORRENT_NODE = re.compile(r"/dev/tenstorrent/(?:0|[1-9][0-9]*)")
_PCI_DIRECTORY = re.compile(r"/sys/bus/pci/devices/[0-9a-f]{4,8}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]")
# The positional element that tells SETUP_SCRIPT that the program's environment follows it, one NAME=value
# element per variable, right before the program argv. sandbox_command refuses a program argv that starts with it.
ENVIRONMENT_MARKER = "lassi-sandbox-environment"
# A compile's private temporary directory under its build dir (SandboxedCompileRunner). No model file path may
# start with "@" (lassi.core.files), so no generated file can take its place.
COMPILE_TMPDIR = "@lassi-tmp"
# A compile's limits (SandboxedCompileRunner), chosen with wide margin over what the 14 fixture scenarios and
# one benchmark app (cuda with nvcc, omp with nvc++) needed on alpha01 in an exploratory run
# (plans/spikes/p0-compile-hardening.md; a dirty snapshot, so not a measurement): at most 1.4 s of CPU, 1.7 s of
# wall time, 216 MiB of RSS in one process, 5.5 MiB and 18 entries in TMPDIR, and 1 MiB of outputs.
# The workdir disk cap in MiB: the tmpfs that holds everything the compiler writes in its build dir, its private
# TMPDIR included, and its file size limit.
COMPILE_DISK_MB = 2048
# The memory limit in MiB (MemoryMax, tmpfs pages included): at least twice COMPILE_DISK_MB (here four times), so
# workdir_cap_bytes never halves the disk cap, and a full disk cap still leaves 6 GiB for the compiler itself.
COMPILE_MEMORY_MB = 8192
# The CPU count for the CPU-time cap: each process may use cpu_cap_seconds of the compile's limits, COMPILE_CPUS x
# (the timeout + KILL_AFTER_S + CPU_MARGIN_S) seconds of CPU (1206 s at the default 600 s timeout), room for a
# compiler that runs two threads for the whole wall limit.
COMPILE_CPUS = 2
# A compile's output cap in bytes, for each of stdout and stderr (the CappedRunner SandboxedCompileRunner uses by
# default): 64 MiB, over 20000 times the largest compiler stderr the fixture scenarios and the layout app printed in
# the same exploratory run (3210 bytes), so a compile like those keeps its whole output. It bounds what the host process
# holds, since the runner's buffers lie outside the sandbox's memory limit, and what compile.stderr takes on disk,
# when a generated source makes the compiler print without end (review finding). A stream past it
# keeps its head and its last OUTPUT_TAIL_BYTES bytes, and a "lassi-sandbox:" line at the end of stderr says so.
COMPILE_OUTPUT_CAP_BYTES = 64 << 20
# How much of a failed setup's stderr a SandboxUnavailableError quotes.
_STDERR_TAIL = 2000
# SETUP_SCRIPT's done line: the marker, the two /proc/uptime readings, and the incomplete mark when set.
_DONE_LINE = re.compile(
    re.escape(DONE_MARKER) + r" ([0-9]+)\.([0-9]{2}) ([0-9]+)\.([0-9]{2})(" + re.escape(INCOMPLETE_SUFFIX) + r")?\n"
)

# Run as `python3 -I -S -c READONLY_PROGRAM`: mount_setattr(AT_FDCWD, "/", AT_RECURSIVE, {attr_set=MOUNT_ATTR_RDONLY})
# through syscall 442 (x86_64 and the generic table); a failure exits nonzero, which stops the setup.
READONLY_PROGRAM = """import ctypes, sys
libc = ctypes.CDLL(None, use_errno=True)
attr = (ctypes.c_uint64 * 4)(1, 0, 0, 0)
if libc.syscall(442, -100, b"/", 0x8000, attr, 32) != 0:
    sys.exit("mount_setattr: errno %d" % ctypes.get_errno())
"""

# Run as `python3 -I -S -c CONFINE_PROGRAM <argv...>` right before the program's timeout: it starts a new session,
# joins a new anonymous session keyring (keyctl KEYCTL_JOIN_SESSION_KEYRING, syscall 250; ENOSYS means the kernel
# has no keyrings), installs FILTER with prctl(PR_SET_SECCOMP, SECCOMP_MODE_FILTER) under the no_new_privs flag
# setpriv set, prints READY_MARKER on stderr, and execs argv. FILTER, for x86_64: any other ABI is killed; x32
# syscalls, io_uring (425 to 427), the keyring calls add_key, request_key, and keyctl (248 to 250),
# socket(AF_VSOCK), setrlimit(RLIMIT_CORE), and a prlimit64 that sets RLIMIT_CORE or any limit of another
# process fail with EPERM; everything else is allowed. A failure exits
# nonzero with a "lassi-sandbox confine:" line, before the ready line when it comes before the exec, and argv
# never runs. Importing it under another __name__ only defines FILTER and confine (the local tests do that). A
# Tenstorrent run that sets reset_filter embeds confine_program(True) instead (task P17.15).
CONFINE_PROGRAM = """from __future__ import annotations
import ctypes, errno, os, struct, sys
NR, ARCH, ARG0, ARG1, ARG2, ARG2_HIGH = 0, 4, 16, 24, 32, 36
LOAD, JEQ, JGE, RET = 0x20, 0x15, 0x35, 0x06
ALLOW, EPERM, KILL = 0x7FFF0000, 0x00050001, 0x80000000
# Row n is (code, jt, jf, k); a jump goes to row n + 1 + jt when its test holds, else to row n + 1 + jf.
FILTER = [
    (LOAD, 0, 0, ARCH),  # 0: load the audit architecture
    (JEQ, 1, 0, 0xC000003E),  # 1: x86_64 -> 3, else 2
    (RET, 0, 0, KILL),  # 2: any other ABI: kill the process
    (LOAD, 0, 0, NR),  # 3: load the syscall number
    (JGE, 20, 0, 0x40000000),  # 4: an x32 syscall -> 25 EPERM, else 5
    (JEQ, 6, 0, 160),  # 5: setrlimit -> 12, else 6
    (JEQ, 7, 0, 302),  # 6: prlimit64 -> 14, else 7
    (JEQ, 14, 0, 41),  # 7: socket -> 22, else 8
    (JGE, 15, 0, 428),  # 8: 428 and above -> 24 ALLOW, else 9
    (JGE, 15, 0, 425),  # 9: io_uring (425 to 427) -> 25 EPERM, else 10
    (JGE, 13, 0, 251),  # 10: 251 to 424 -> 24 ALLOW, else 11
    (JGE, 13, 12, 248),  # 11: add_key, request_key, keyctl (248 to 250) -> 25 EPERM, else 24 ALLOW
    (LOAD, 0, 0, ARG0),  # 12: setrlimit: load the resource
    (JEQ, 11, 10, 4),  # 13: RLIMIT_CORE -> 25 EPERM, else 24 ALLOW
    (LOAD, 0, 0, ARG2),  # 14: prlimit64: load the low half of new_limit
    (JEQ, 0, 2, 0),  # 15: low half 0 -> 16, else 18
    (LOAD, 0, 0, ARG2_HIGH),  # 16: load the high half of new_limit
    (JEQ, 6, 0, 0),  # 17: new_limit NULL, a read -> 24 ALLOW, else 18
    (LOAD, 0, 0, ARG0),  # 18: load the pid
    (JEQ, 0, 5, 0),  # 19: pid 0, itself -> 20, else 25 EPERM
    (LOAD, 0, 0, ARG1),  # 20: load the resource
    (JEQ, 3, 2, 4),  # 21: RLIMIT_CORE -> 25 EPERM, else 24 ALLOW
    (LOAD, 0, 0, ARG0),  # 22: socket: load the address family
    (JEQ, 1, 0, 40),  # 23: AF_VSOCK -> 25 EPERM, else 24 ALLOW
    (RET, 0, 0, ALLOW),  # 24: allow the call
    (RET, 0, 0, EPERM),  # 25: fail the call with EPERM
]
def confine() -> None:
    libc = ctypes.CDLL(None, use_errno=True)
    os.setsid()
    if libc.syscall(250, 1, None) < 0 and ctypes.get_errno() != errno.ENOSYS:
        raise OSError(ctypes.get_errno(), "keyctl KEYCTL_JOIN_SESSION_KEYRING failed")
    code = b"".join(struct.pack("=HBBI", *rule) for rule in FILTER)
    rules = ctypes.create_string_buffer(code, len(code))
    program = ctypes.create_string_buffer(struct.pack("=HxxxxxxQ", len(FILTER), ctypes.addressof(rules)), 16)
    if libc.prctl(22, 2, program, 0, 0) != 0:
        raise OSError(ctypes.get_errno(), "prctl PR_SET_SECCOMP failed")
    os.write(2, b"@READY_MARKER@\\n")
    os.execvp(sys.argv[1], sys.argv[1:])
if __name__ == "__main__":
    try:
        confine()
    except OSError as exc:
        sys.exit("lassi-sandbox confine: %s" % exc)
""".replace("@READY_MARKER@", READY_MARKER)

# The FILTER of confine_program(True): CONFINE_PROGRAM's rows with ioctl(2), x86_64 syscall 16, sent to rows 25
# and 26, which fail it with EPERM when its request is RESET_IOCTL and allow it otherwise, and every jump offset
# moved to match. The request is compared in its low 32 bits, since the kernel reads it as an unsigned int, so high
# bits set in the register still mean the reset. No other syscall or request changes (tests compare both filters).
_RESET_FILTER = """FILTER = [
    (LOAD, 0, 0, ARCH),  # 0: load the audit architecture
    (JEQ, 1, 0, 0xC000003E),  # 1: x86_64 -> 3, else 2
    (RET, 0, 0, KILL),  # 2: any other ABI: kill the process
    (LOAD, 0, 0, NR),  # 3: load the syscall number
    (JGE, 23, 0, 0x40000000),  # 4: an x32 syscall -> 28 EPERM, else 5
    (JEQ, 7, 0, 160),  # 5: setrlimit -> 13, else 6
    (JEQ, 8, 0, 302),  # 6: prlimit64 -> 15, else 7
    (JEQ, 15, 0, 41),  # 7: socket -> 23, else 8
    (JEQ, 16, 0, 16),  # 8: ioctl -> 25, else 9
    (JGE, 17, 0, 428),  # 9: 428 and above -> 27 ALLOW, else 10
    (JGE, 17, 0, 425),  # 10: io_uring (425 to 427) -> 28 EPERM, else 11
    (JGE, 15, 0, 251),  # 11: 251 to 424 -> 27 ALLOW, else 12
    (JGE, 15, 14, 248),  # 12: add_key, request_key, keyctl (248 to 250) -> 28 EPERM, else 27 ALLOW
    (LOAD, 0, 0, ARG0),  # 13: setrlimit: load the resource
    (JEQ, 13, 12, 4),  # 14: RLIMIT_CORE -> 28 EPERM, else 27 ALLOW
    (LOAD, 0, 0, ARG2),  # 15: prlimit64: load the low half of new_limit
    (JEQ, 0, 2, 0),  # 16: low half 0 -> 17, else 19
    (LOAD, 0, 0, ARG2_HIGH),  # 17: load the high half of new_limit
    (JEQ, 8, 0, 0),  # 18: new_limit NULL, a read -> 27 ALLOW, else 19
    (LOAD, 0, 0, ARG0),  # 19: load the pid
    (JEQ, 0, 7, 0),  # 20: pid 0, itself -> 21, else 28 EPERM
    (LOAD, 0, 0, ARG1),  # 21: load the resource
    (JEQ, 5, 4, 4),  # 22: RLIMIT_CORE -> 28 EPERM, else 27 ALLOW
    (LOAD, 0, 0, ARG0),  # 23: socket: load the address family
    (JEQ, 3, 2, 40),  # 24: AF_VSOCK -> 28 EPERM, else 27 ALLOW
    (LOAD, 0, 0, ARG1),  # 25: ioctl: load the low half of the request, all the kernel reads
    (JEQ, 1, 0, @RESET_IOCTL@),  # 26: the tenstorrent reset request _IO(0xFA, 6) -> 28 EPERM, else 27 ALLOW
    (RET, 0, 0, ALLOW),  # 27: allow the call
    (RET, 0, 0, EPERM),  # 28: fail the call with EPERM
]
""".replace("@RESET_IOCTL@", f"0x{RESET_IOCTL:04X}")


def _reset_confine_program() -> str:
    """Return CONFINE_PROGRAM with _RESET_FILTER in place of its FILTER assignment, which must occur once."""
    head, opened, rest = CONFINE_PROGRAM.partition("FILTER = [\n")
    _rows, closed, tail = rest.partition("\n]\n")
    if not (opened and closed) or opened in rest:
        raise AssertionError("CONFINE_PROGRAM must hold exactly one FILTER assignment")
    return head + _RESET_FILTER + tail


_RESET_CONFINE_PROGRAM = _reset_confine_program()


def confine_program(reset_filter: bool) -> str:
    """Return the confinement program a run embeds for its reset setting (task P17.15; OQ-075 (4a)).

    confine_program(False) is CONFINE_PROGRAM byte for byte, the program of
    every run; confine_program(True), for a Tenstorrent run that asks for
    the reset filter, differs from it only in FILTER (_RESET_FILTER): ioctl
    with the request RESET_IOCTL fails with EPERM, and nothing else
    changes. Raise ValueError when `reset_filter` is not a bool.
    """
    if not isinstance(reset_filter, bool):
        raise ValueError(f"reset_filter must be True or False, got {reset_filter!r}")
    return _RESET_CONFINE_PROGRAM if reset_filter else CONFINE_PROGRAM


# Run as `python3 -I -S -c COPY_BACK_PROGRAM <upper> <target> <cap bytes>` once the program's namespace has ended.
# It lists the upper layer's directories and regular files first, leaving out entries more than COPY_DEPTH
# levels deep (path components) or with more than COPY_PATH bytes of relative path. If the listed files total
# more than the cap (each hard link counted, a sparse file at its full size), it copies nothing; otherwise it
# copies them into the target, with their permission bits (owner read-write added, group and other write
# removed), reading at most the listed size of each. Each file is written to a new file under a temporary name
# (.lassi-copy-back.<pid>.<n>, created exclusively) in its target directory and renamed over the target, so a
# host file is never opened for writing and a hard link it has to a file outside is never written through. When
# it left anything out it prints one "lassi-sandbox copy-back:" line and exits 3.
# Symbolic links and special files (FIFOs, devices, overlay whiteouts) are skipped, a symbolic link in the target
# is never followed or replaced, an entry whose target has another type is skipped with everything under it, and
# nothing else in the target changes. Any other failure exits 1 with a "copy-back failed:" line, after removing
# the temporary file it was writing. Silent on success.
COPY_BACK_PROGRAM = """from __future__ import annotations
import os, stat, sys
MAX_DEPTH, MAX_PATH, BLOCK = @COPY_DEPTH@, @COPY_PATH@, 1048576
FLAGS = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0)
def kind(path: str) -> int | None:
    try:
        return stat.S_IFMT(os.lstat(path).st_mode)
    except FileNotFoundError:
        return None
def listing(upper: str) -> tuple[list[tuple[str, os.stat_result]], list[str]]:
    entries, skipped, stack = [], [], [("", 0)]
    while stack:
        relative, depth = stack.pop()
        with os.scandir(os.path.join(upper, relative)) as found:
            children = sorted((entry.name, entry.stat(follow_symlinks=False)) for entry in found)
        for name, info in children:
            path = os.path.join(relative, name)
            if not (stat.S_ISDIR(info.st_mode) or stat.S_ISREG(info.st_mode)):
                continue
            if depth >= MAX_DEPTH or len(os.fsencode(path)) > MAX_PATH:
                skipped.append(path)
                continue
            entries.append((path, info))
            if stat.S_ISDIR(info.st_mode):
                stack.append((path, depth + 1))
    return entries, skipped
def create(directory: str, mode: int) -> tuple[int, str]:
    for number in range(1000):
        path = os.path.join(directory, ".lassi-copy-back.%d.%d" % (os.getpid(), number))
        try:
            return os.open(path, FLAGS, mode), path
        except FileExistsError:
            continue
    raise FileExistsError("no free temporary name in " + directory)
def copy_file(source: str, target: str, info: os.stat_result) -> None:
    mode = (stat.S_IMODE(info.st_mode) & 0o755) | 0o600
    handle, path = create(os.path.dirname(target), mode)
    try:
        with os.fdopen(handle, "wb") as writer, open(source, "rb") as reader:
            if hasattr(os, "fchmod"):
                os.fchmod(writer.fileno(), mode)
            left = info.st_size
            while left > 0:
                block = reader.read(min(left, BLOCK))
                if not block:
                    break
                writer.write(block)
                left -= len(block)
        os.replace(path, target)
    except OSError:
        try:
            os.unlink(path)
        except OSError:
            pass
        raise
def copy(upper: str, target: str, entries: list[tuple[str, os.stat_result]]) -> None:
    blocked = set()
    for path, info in entries:
        if os.path.dirname(path) in blocked:
            blocked.add(path)
            continue
        dest = os.path.join(target, path)
        existing = kind(dest)
        if stat.S_ISDIR(info.st_mode):
            if existing is None:
                os.mkdir(dest, 0o755)
            elif existing != stat.S_IFDIR:
                blocked.add(path)
        elif existing in (None, stat.S_IFREG):
            copy_file(os.path.join(upper, path), dest, info)
def main(upper: str, target: str, cap: int) -> int:
    entries, skipped = listing(upper)
    total = sum(info.st_size for _path, info in entries if stat.S_ISREG(info.st_mode))
    if total > cap:
        note = "the new files total %d bytes, over the %d-byte workdir cap; none was copied back" % (total, cap)
        print("lassi-sandbox copy-back: " + note, file=sys.stderr)
        return 3
    copy(upper, target, entries)
    if skipped:
        note = "left out %d entries more than %d levels deep or %d bytes of path, the first %r" % (
            len(skipped), MAX_DEPTH, MAX_PATH, skipped[0][:200])
        print("lassi-sandbox copy-back: " + note, file=sys.stderr)
        return 3
    return 0
try:
    status = main(sys.argv[1], sys.argv[2], int(sys.argv[3]))
except OSError as exc:
    sys.exit("copy-back failed: %s" % exc)
sys.exit(status)
""".replace("@COPY_DEPTH@", str(COPY_DEPTH)).replace("@COPY_PATH@", str(COPY_PATH))

# Run as `awk MOUNT_CHECK /proc/self/mountinfo`: prints "writable host mount: <point> <fstype> <source>" on stderr
# for each mount whose per-mount options start with rw, unless it is one of the setup's own (source lassi-*, type
# tmpfs, devpts, or overlay), and then exits 1. Silent on success. It trusts the setup's mounts by name and type,
# not by mount point (see Known limits in the module docstring).
MOUNT_CHECK = """{
  fs = ""
  src = ""
  for (i = 7; i <= NF; i++) {
    if ($i == "-") {
      j = i + 1
      k = i + 2
      fs = $j
      src = $k
      break
    }
  }
  split($6, options, ",")
  if (options[1] == "rw" && !(src ~ /^lassi-/ && (fs == "tmpfs" || fs == "devpts" || fs == "overlay"))) {
    print "writable host mount: " $5 " " fs " " src > "/dev/stderr"
    bad = 1
  }
}
END {
  exit bad
}"""

# MOUNT_CHECK's line that splits a mount's options, and the exception a Tenstorrent run's check puts right after
# it: the first writable hugetlbfs mount at HUGEPAGE_POINT whose root in its filesystem (mountinfo's fourth field)
# is the awk variable run_root, the run's own hugepage directory, and whose super options (the last field, $NF,
# since mountinfo ends each line with them) hold HUGEPAGE_OPTION as a whole element, is trusted; any
# other, a second such mount included, goes on to MOUNT_CHECK's refusal. The root is compared as a string
# ($4 ""), never as a number, so two roots that read as the same number (1 and 1.0) never match. An empty
# run_root matches no mount, so the check fails closed.
_OPTIONS_LINE = '  split($6, options, ",")\n'
_HUGEPAGE_EXCEPTION = """\
  if (options[1] == "rw" && fs == "hugetlbfs" && $5 == "@HUGEPAGE_POINT@" && ($4 "") == run_root && !pages &&
      index("," $NF ",", ",@HUGEPAGE_OPTION@,")) {
    pages = 1
    next
  }
""".replace("@HUGEPAGE_POINT@", HUGEPAGE_POINT).replace("@HUGEPAGE_OPTION@", HUGEPAGE_OPTION)
if MOUNT_CHECK.count(_OPTIONS_LINE) != 1:
    raise AssertionError("MOUNT_CHECK must split the options exactly once")
# Run as `awk -v run_root=<root> TENSTORRENT_MOUNT_CHECK /proc/self/mountinfo` in a Tenstorrent run (task P17.15):
# MOUNT_CHECK with _HUGEPAGE_EXCEPTION, so it trusts exactly one writable host mount, the run's hugepage bind, and
# refuses every other writable mount MOUNT_CHECK refuses, a plain directory bound at HUGEPAGE_POINT included.
TENSTORRENT_MOUNT_CHECK = MOUNT_CHECK.replace(_OPTIONS_LINE, _OPTIONS_LINE + _HUGEPAGE_EXCEPTION)

# Positional layout: workdir, harness or "", toolchains root or "", disk cap in bytes, N, the N hidden roots, cpu
# seconds, wall seconds, kill-after seconds, then, only when the spec sets the program's environment,
# ENVIRONMENT_MARKER and one NAME=value element per variable, then the program argv. The marker makes the
# program's argv `env -i -- NAME=value... <argv>`, so env, found on SANDBOX_PATH like every other tool the
# chain runs, gives the program exactly those variables. The steps and their order are listed in the
# module docstring. The script stays one constant text, not a set of smaller scripts, because it must be a single
# `sh -c` argument that takes every path and number as a positional parameter: a second script would have to be
# found on a path or passed through the first one's text. The staging tmpfs on /tmp holds: lower (the read-only
# workdir bind), harness, toolchains, layer (the capped tmpfs with upper and work), workdir (the overlay), dev,
# and target (the copy-back bind). The root loops count with a string's length, since the script holds no
# command or arithmetic substitution, and the clock readings for the done line come from the read builtin; the
# private /tmp covers the staging tmpfs until the copy-back unmounts it. The slot lines @DEVICE_NODES@ and
# @DEVICE_SYS@ are removed for SETUP_SCRIPT and filled with the device steps for DEVICE_SETUP_SCRIPT, whose
# layout adds the device blocks (module docstring, Device access; _device_layout). A Tenstorrent run's script
# fills them with the device steps and its own (HUGEPAGE_STEP, BUS_COVER_STEP) and has _TENSTORRENT_CHECK_CALL in
# place of _CHECK_CALL (module docstring, Tenstorrent access; _tenstorrent_layout).
_SETUP_TEMPLATE = r"""set -eu
for tool in env nice setpriv prlimit timeout python3 awk unshare; do
  command -v "$tool" > /dev/null
done
workdir=$1
harness=$2
toolchains=$3
disk=$4
count=$5
shift 5
for number in "$disk" "$count"; do
  case $number in
    '' | 0* | *[!0-9]*) exit 2 ;;
  esac
done
echo 0 > /proc/sys/user/max_user_namespaces
echo 0 > /proc/self/coredump_filter
python3 -I -S -c '@READONLY_PROGRAM@'
mount -t tmpfs -o size=1m,nr_inodes=64,mode=0700 lassi-stage /tmp
mkdir /tmp/lower /tmp/harness /tmp/toolchains /tmp/layer /tmp/workdir /tmp/dev /tmp/target
mount --bind "$workdir" /tmp/lower
if [ -n "$harness" ]; then
  mount --bind "$harness" /tmp/harness
fi
if [ -n "$toolchains" ]; then
  mount --rbind "$toolchains" /tmp/toolchains
fi
mount -t tmpfs -o "size=${disk},nr_inodes=4096,mode=0755" lassi-wd /tmp/layer
mkdir /tmp/layer/upper /tmp/layer/work
mount -t overlay -o userxattr,lowerdir=/tmp/lower,upperdir=/tmp/layer/upper,workdir=/tmp/layer/work lassi-workdir \
  /tmp/workdir
mount -t tmpfs -o size=64k,nr_inodes=64,mode=0755,nosuid,noexec lassi-dev /tmp/dev
for node in null zero full random urandom tty; do
  touch "/tmp/dev/$node"
  mount --bind "/dev/$node" "/tmp/dev/$node"
done
@DEVICE_NODES@
mkdir /tmp/dev/pts /tmp/dev/shm
mount -t devpts -o newinstance,ptmxmode=0666,mode=0620 lassi-devpts /tmp/dev/pts
mount -t tmpfs -o size=64m,mode=1777,nosuid,nodev lassi-shm /tmp/dev/shm
ln -s /proc/self/fd /tmp/dev/fd
ln -s /proc/self/fd/0 /tmp/dev/stdin
ln -s /proc/self/fd/1 /tmp/dev/stdout
ln -s /proc/self/fd/2 /tmp/dev/stderr
ln -s pts/ptmx /tmp/dev/ptmx
mount -o remount,bind,ro,nosuid,noexec /tmp/dev
mount --move /tmp/dev /dev
hidden=
for root in "$@"; do
  [ "${#hidden}" -lt "$count" ] || break
  mount -t tmpfs -o size=1m,nr_inodes=1024,mode=0755 lassi-hide "$root"
  hidden="${hidden}x"
done
mkdir -p "$workdir"
if [ -n "$harness" ]; then
  mkdir -p "$harness"
fi
if [ -n "$toolchains" ]; then
  mkdir -p "$toolchains"
fi
mount --move /tmp/workdir "$workdir"
if [ -n "$harness" ]; then
  mount --move /tmp/harness "$harness"
fi
if [ -n "$toolchains" ]; then
  mount --move /tmp/toolchains "$toolchains"
fi
hidden=
for root in "$@"; do
  [ "${#hidden}" -lt "$count" ] || break
  mount -o remount,bind,ro "$root"
  hidden="${hidden}x"
done
shift "$count"
for dir in /sys/class /sys/bus /sys/devices/* /var/*; do
  case $dir in
    /sys/devices/system | /var/tmp) ;;
    *)
      if [ -d "$dir" ] && [ ! -L "$dir" ]; then
        mount -t tmpfs -o ro,size=4k,nr_inodes=8,mode=0555 lassi-sys "$dir"
      fi
      ;;
  esac
done
@DEVICE_SYS@
for dir in /var/tmp /run; do
  if [ -d "$dir" ]; then
    mount -t tmpfs -o size=64m,mode=1777 lassi-private "$dir"
  fi
done
mount -t tmpfs -o size=64m,mode=1777 lassi-tmp /tmp
awk '@MOUNT_CHECK@' /proc/self/mountinfo
cd "$workdir"
cpu=$1
wall=$2
kill_after=$3
shift 3
if [ "$1" = @ENVIRONMENT_MARKER@ ]; then
  shift
  set -- env -i -- "$@"
fi
status=0
read -r started rest < /proc/uptime
unshare --pid --ipc --fork --kill-child -- env -i PATH="$PATH" HOME="$workdir" LANG=C.UTF-8 TMPDIR=/tmp \
  nice -n 19 \
  setpriv --no-new-privs --inh-caps=-all --bounding-set=-all -- \
  prlimit --cpu="$cpu" --core=1 --fsize="$disk" -- \
  python3 -I -S -c '@CONFINE_PROGRAM@' \
  timeout --kill-after="$kill_after" "$wall" "$@" || status=$?
trap 'echo "lassi-sandbox: the setup stopped after the program ended" >&2' EXIT
read -r ended rest < /proc/uptime
cd /
umount /tmp
for dir in /var/tmp /run; do
  if [ -d "$dir" ]; then
    umount "$dir"
  fi
done
umount /dev/shm
umount "$workdir"
mount --bind /tmp/lower /tmp/target
mount -o remount,bind,rw /tmp/target
copied=0
python3 -I -S -c '@COPY_BACK_PROGRAM@' /tmp/layer/upper /tmp/target "$disk" || copied=$?
case $copied in
  0) note= ;;
  3) note=' incomplete' ;;
  *) exit "$copied" ;;
esac
trap - EXIT
echo "lassi-sandbox-done $started $ended$note" >&2
exit "$status"
"""


def _embed(template: str, programs: dict[str, str]) -> str:
    """Return `template` with each @NAME@ replaced by its program, which must not hold a single quote."""
    for name, program in programs.items():
        if "'" in program or template.count(f"@{name}@") != 1:
            raise AssertionError(f"{name} cannot be embedded in single quotes exactly once")
        template = template.replace(f"@{name}@", program)
    return template


# DEVICE_SETUP_SCRIPT's step after the private /dev's six binds, while the host's /dev and /sys are in view: it
# reads the nodes block (a count, then source and target pairs) and binds each source on an empty file at its
# target under the private /dev (making the target's parent first when it is nested), then reads the /sys sources
# block (a count, then the sources) and binds each source on its staging directory /tmp/expose/<x...>, named by a
# string counter. A count that is empty, padded with a zero, or not digits exits 2 before that block's binds.
DEVICE_NODES_STEP = r"""nodes=$1
shift
case $nodes in
  '' | 0?* | *[!0-9]*) exit 2 ;;
esac
seen=
while [ "${#seen}" -lt "$nodes" ]; do
  name=${2#/dev/}
  case $name in
    */*) mkdir -p "/tmp/dev/${name%/*}" ;;
  esac
  touch "/tmp/dev/$name"
  mount --bind "$1" "/tmp/dev/$name"
  shift 2
  seen="${seen}x"
done
sysdirs=$1
shift
case $sysdirs in
  '' | 0?* | *[!0-9]*) exit 2 ;;
esac
seen=
while [ "${#seen}" -lt "$sysdirs" ]; do
  seen="${seen}x"
  mkdir -p "/tmp/expose/$seen"
  mount --bind "$1" "/tmp/expose/$seen"
  shift
done
"""

# DEVICE_SETUP_SCRIPT's step after the /sys and /var covers, before the private /tmp hides the staging
# directories: it reads the /sys targets block (a count, then target and cover pairs, in the sources' order) and,
# for each, reopens the cover read-write, makes the target, binds the staged source there, and makes the cover
# read-only again. Each remount names its type and source, so mount reads no options back from mountinfo (module
# docstring, Device access). A bad count exits 2 before any cover is reopened.
DEVICE_SYS_STEP = r"""sysdirs=$1
shift
case $sysdirs in
  '' | 0?* | *[!0-9]*) exit 2 ;;
esac
seen=
while [ "${#seen}" -lt "$sysdirs" ]; do
  seen="${seen}x"
  mount -t tmpfs -o remount,rw lassi-sys "$2"
  mkdir -p "$1"
  mount --bind "/tmp/expose/$seen" "$1"
  mount -t tmpfs -o remount,ro lassi-sys "$2"
  shift 2
done
"""


# A Tenstorrent run's step right after DEVICE_NODES_STEP, while the host's /dev is in view: it reads the hugepage
# pair (the run's hugepage directory, and the root a bind of it shows in mountinfo, which TENSTORRENT_MOUNT_CHECK
# expects), binds the directory on an empty directory hugepages-1G in the private /dev, exits 2 unless the running
# user owns the bind's root, and makes that one bind writable again. Inside, uid 0 is the host user, and a
# directory of any other host user shows the overflow uid, so `[ -O ]` holds only for the user's own directory.
# The remount keeps nosuid and nodev, which the user namespace locks on the host mount, so a remount without them
# would fail (plans/spikes/tt-silicon-executor.md, Finding 5 item 3); naming no atime option, it keeps the mount's
# atime setting, which is locked too. It adds noexec, which the kernel allows, since it refuses only the clearing
# of a locked flag (Linux v6.6 fs/namespace.c:2744-2769), and which UMD does not need: it maps its hugepage files
# read-write, never executable (umd chip_helpers/silicon_sysmem_manager.cpp:153). Everything else in the private
# /dev stays read-only.
HUGEPAGE_STEP = r"""hugepages=$1
hugepages_root=$2
shift 2
mkdir /tmp/dev/hugepages-1G
mount --bind "$hugepages" /tmp/dev/hugepages-1G
[ -O /tmp/dev/hugepages-1G ] || exit 2
mount -o remount,bind,rw,nosuid,nodev,noexec /tmp/dev/hugepages-1G
"""

# A Tenstorrent run's step right before DEVICE_SYS_STEP: it raises the /sys/bus cover's inode cap from 8 to
# TENSTORRENT_BUS_INODES and its size from 4k to TENSTORRENT_BUS_SIZE and keeps it read-only, so DEVICE_SYS_STEP can
# make the slot list's directory and PCI_LINK_STEP every card's link below it. It names the cover's type and source,
# as DEVICE_SYS_STEP's remounts do (module docstring, Device access); tmpfs takes a new inode cap and size on remount
# (Linux v6.6 mm/shmem.c:4170-4175, shmem_reconfigure; read at v6.6, alpha01's kernel base, where the Device access
# paragraph reads v5.15).
BUS_COVER_STEP = (
    """mount -t tmpfs -o remount,ro,nr_inodes=@INODES@,size=@SIZE@ lassi-sys /sys/bus
""".replace("@INODES@", str(TENSTORRENT_BUS_INODES)).replace("@SIZE@", TENSTORRENT_BUS_SIZE)
)

# A Tenstorrent run's step right after BUS_COVER_STEP (task P17.54): it reads the covers block (a count, then cover and
# inode-count pairs; _pci_covers) and raises each /sys/devices cover a card's directory lies under to that many inodes,
# read-only, so DEVICE_SYS_STEP can make the path down to every card's directory below it. A count or an inode count
# that is empty, padded with a zero, or not digits exits 2 before that cover is remounted, and the -o string holds
# only the checked number.
PCI_COVERS_STEP = r"""covers=$1
shift
case $covers in
  '' | 0?* | *[!0-9]*) exit 2 ;;
esac
seen=
while [ "${#seen}" -lt "$covers" ]; do
  case $2 in
    '' | 0* | *[!0-9]*) exit 2 ;;
  esac
  mount -t tmpfs -o "remount,ro,nr_inodes=$2" lassi-sys "$1"
  shift 2
  seen="${seen}x"
done
"""

# A Tenstorrent run's step right after DEVICE_SYS_STEP (task P17.54): it reads the links block (a count, then link,
# text, and cover triples) and, for each, reopens the cover read-write, makes the link's parent, makes the link with
# that text (each card's /sys/bus/pci/devices/<address>, pointing at its directory as the host's does; pci_link_text),
# and makes the cover read-only again. A bad count exits 2 before any cover is reopened.
PCI_LINK_STEP = r"""links=$1
shift
case $links in
  '' | 0?* | *[!0-9]*) exit 2 ;;
esac
seen=
while [ "${#seen}" -lt "$links" ]; do
  seen="${seen}x"
  mount -t tmpfs -o remount,rw lassi-sys "$3"
  mkdir -p "${1%/*}"
  ln -s "$2" "$1"
  mount -t tmpfs -o remount,ro lassi-sys "$3"
  shift 3
done
"""

# The setup's mount check call, and a Tenstorrent run's, which hands TENSTORRENT_MOUNT_CHECK the expected root of
# the hugepage bind as an awk variable, one argv element (its segments hold no backslash for awk to unescape).
_CHECK_CALL = "awk '@MOUNT_CHECK@' /proc/self/mountinfo\n"
_TENSTORRENT_CHECK_CALL = "awk -v \"run_root=$hugepages_root\" '@MOUNT_CHECK@' /proc/self/mountinfo\n"


def _compose(nodes_step: str, sys_step: str, check_call: str, check: str, confine: str) -> str:
    """Return the template with its slot lines filled by the two steps and the check's call, then embedded.

    `check` and `confine` are the mount check and the confinement program
    embedded. Each replaced text must occur exactly once in the template.
    """
    template = _SETUP_TEMPLATE
    for slot, text in (("@DEVICE_NODES@\n", nodes_step), ("@DEVICE_SYS@\n", sys_step), (_CHECK_CALL, check_call)):
        if template.count(slot) != 1:
            raise AssertionError(f"the setup template must hold {slot.strip()} exactly once")
        template = template.replace(slot, text)
    return _embed(
        template,
        {
            "READONLY_PROGRAM": READONLY_PROGRAM,
            "MOUNT_CHECK": check,
            "CONFINE_PROGRAM": confine,
            "COPY_BACK_PROGRAM": COPY_BACK_PROGRAM,
            "ENVIRONMENT_MARKER": ENVIRONMENT_MARKER,
        },
    )


def _setup_script(device_steps: bool) -> str:
    """Return the setup script: the template's slot lines removed, or filled with the device steps, then embedded."""
    steps = (DEVICE_NODES_STEP, DEVICE_SYS_STEP) if device_steps else ("", "")
    return _compose(*steps, _CHECK_CALL, MOUNT_CHECK, CONFINE_PROGRAM)


def _tenstorrent_script(reset_filter: bool, hugepages: bool) -> str:
    """Return a Tenstorrent run's script: the device steps with the cover, PCI, and (with `hugepages`) hugepage steps.

    With `hugepages` it has HUGEPAGE_STEP and embeds TENSTORRENT_MOUNT_CHECK;
    without, neither, and it keeps MOUNT_CHECK. Either way it has
    BUS_COVER_STEP, PCI_COVERS_STEP, DEVICE_SYS_STEP, and PCI_LINK_STEP, and
    embeds confine_program(reset_filter).
    """
    nodes_step = DEVICE_NODES_STEP + (HUGEPAGE_STEP if hugepages else "")
    sys_step = BUS_COVER_STEP + PCI_COVERS_STEP + DEVICE_SYS_STEP + PCI_LINK_STEP
    if hugepages:
        check_call, check = _TENSTORRENT_CHECK_CALL, TENSTORRENT_MOUNT_CHECK
    else:
        check_call, check = _CHECK_CALL, MOUNT_CHECK
    return _compose(nodes_step, sys_step, check_call, check, confine_program(reset_filter))


# The script of every run without a device exposure: byte for byte the script before task P17.5.
SETUP_SCRIPT = _setup_script(device_steps=False)
# The script of a run with a device exposure (only the gpu executor's): SETUP_SCRIPT with the two device steps.
DEVICE_SETUP_SCRIPT = _setup_script(device_steps=True)
# The scripts of a run with a TenstorrentExposure (tasks P17.15 and P17.54), by (reset_filter, whether the exposure
# has a hugepage directory).
TENSTORRENT_SETUP_SCRIPTS: Mapping[tuple[bool, bool], str] = MappingProxyType(
    {
        (reset_filter, hugepages): _tenstorrent_script(reset_filter, hugepages)
        for reset_filter in (False, True)
        for hugepages in (False, True)
    }
)


class SandboxUnavailableError(RuntimeError):
    """The sandbox cannot run the program, or could not finish around it.

    A tool or the workdir is missing, setup failed or found a writable host
    mount, no root is hidden, or the setup ran the program but did not finish
    the copy-back (SandboxCopyBackError, the one case raised after the
    program ran). The program did not run, or its result is not reported,
    and nothing is ever run unsandboxed instead.
    """


class SandboxCopyBackError(SandboxUnavailableError):
    """The setup ran the program, then exited normally without finishing the copy-back of its workdir.

    It is the only SandboxUnavailableError raised after the program ran, so
    a caller that must know whether a program ran (the tt_silicon executor's
    quarantine, task P17.16; OQ-075 (3a)) catches it first; every other one
    means the program never started.
    """


def _dir_holding(path: PurePath, directories: Sequence[str]) -> str | None:
    """Return the entry of `directories` that `path` is or lies under, compared as normalized POSIX text, or None.

    The comparison is lexical: `..` segments are resolved, symbolic links are
    not followed.
    """
    text = posixpath.normpath(path.as_posix())
    if text.startswith("//"):
        text = "/" + text.lstrip("/")
    posix = PurePosixPath(text)
    for name in directories:
        directory = PurePosixPath(name)
        if posix == directory or directory in posix.parents:
            return name
    return None


def _check_mount_path(what: str, path: PurePath, *, exposed: bool) -> None:
    """Raise ValueError unless `path` is absolute and outside every directory SETUP_SCRIPT covers with tmpfs.

    An `exposed` path (the workdir, the harness, or the toolchains root) must
    also lie outside SYSTEM_DIRS, whose entries are hidden inside.
    """
    if not path.is_absolute():
        raise ValueError(f"the sandbox {what} must be an absolute path, got {str(path)!r}")
    private = _dir_holding(path, PRIVATE_DIRS)
    if private is not None:
        raise ValueError(f"the sandbox {what} {str(path)!r} lies under {private}, which a private tmpfs hides inside")
    system = _dir_holding(path, SYSTEM_DIRS) if exposed else None
    if system is not None:
        raise ValueError(f"the sandbox {what} {str(path)!r} lies under {system}, whose entries a tmpfs hides inside")


def _covers(outer: PurePath, inner: PurePath) -> bool:
    """Return True when `outer` is `inner` or one of its parents."""
    return outer == inner or outer in inner.parents


def _outermost(roots: Sequence[PurePath]) -> tuple[PurePath, ...]:
    """Return `roots` without duplicates and without roots under another root, in first-seen order."""
    unique = list(dict.fromkeys(roots))
    return tuple(root for root in unique if not any(other in root.parents for other in unique))


def _check_int(name: str, value: object) -> None:
    """Raise ValueError unless `value` is an int >= 1 (bool refused)."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be an integer >= 1, got {value!r}")


def _checked_environment(environment: object) -> dict[str, str] | None:
    """Return a copy of a program environment after checking it, or None for None (the program defaults).

    Raise ValueError, naming the variable, unless `environment` is a mapping
    (not a string) whose names are in ENVIRONMENT_NAMES, or HOME_NAME (which
    SandboxSpec admits only under its workdir, _check_home), and whose values
    are strings without NUL.
    """
    if environment is None:
        return None
    if isinstance(environment, (str, bytes)) or not isinstance(environment, Mapping):
        raise ValueError(f"a sandbox environment must be a mapping of names to values, got {environment!r}")
    checked: dict[str, str] = {}
    for name, value in environment.items():
        if not isinstance(name, str) or name not in {*ENVIRONMENT_NAMES, HOME_NAME}:
            allowed = ", ".join(sorted(ENVIRONMENT_NAMES))
            raise ValueError(f"the sandbox environment may not set {name!r}; allowed names: {allowed}")
        if not isinstance(value, str) or "\0" in value:
            raise ValueError(f"the sandbox environment's {name} must be a string without NUL, got {value!r}")
        checked[name] = value
    return checked


def _check_home(environment: Mapping[str, str] | None, workdir: Path) -> None:
    """Raise ValueError unless the environment's HOME, when set, is an absolute path at or under `workdir`.

    A path with a ".." part is refused, so HOME cannot leave the workdir
    by name; no host HOME reaches a program (Agent Rule 12).
    """
    if environment is None or HOME_NAME not in environment:
        return
    home = Path(environment[HOME_NAME])
    if not home.is_absolute() or ".." in home.parts or not _covers(workdir, home):
        raise ValueError(
            f"the sandbox environment's {HOME_NAME} must be an absolute path at or under the workdir "
            f"{str(workdir)!r}, got {environment[HOME_NAME]!r}"
        )


@dataclass(frozen=True)
class DeviceBind:
    """One bind of a device exposure: the host path `source`, bound at the path `target` inside the sandbox."""

    source: PurePosixPath
    target: PurePosixPath


@dataclass(frozen=True)
class DeviceExposure:
    """What a run sees beyond the private /dev's six nodes (task P17.5; only the gpu executor sets one).

    `nodes` are device nodes bound into the private /dev; `sys_dirs` are /sys
    directories bound read-only below the entries the setup covers. Both
    are kept as tuples; SandboxSpec checks every bind (_check_devices).
    """

    nodes: tuple[DeviceBind, ...]
    sys_dirs: tuple[DeviceBind, ...] = ()

    def __post_init__(self) -> None:
        """Keep both sequences as tuples."""
        object.__setattr__(self, "nodes", tuple(self.nodes))
        object.__setattr__(self, "sys_dirs", tuple(self.sys_dirs))


def sys_cover(target: PurePosixPath) -> str:
    """Return the entry SETUP_SCRIPT covers that a /sys path lies strictly below, as POSIX text.

    The covered entries are /sys/class, /sys/bus, and each /sys/devices/<x>
    but system; anything else under /sys is in view already. Raise
    ValueError for a path below no covered entry, or equal to one.
    """
    parts = PurePosixPath(target).parts
    if parts[:2] == ("/", "sys") and len(parts) > 3 and parts[2] in ("class", "bus"):
        return f"/sys/{parts[2]}"
    if parts[:3] == ("/", "sys", "devices") and len(parts) > 4 and parts[3] != "system":
        return f"/sys/devices/{parts[3]}"
    raise ValueError(
        f"the /sys target {str(target)!r} must lie strictly below /sys/class, /sys/bus, or a /sys/devices entry "
        "other than system, which the setup covers"
    )


def _bind_text(what: str, path: object, top: str) -> str:
    """Return a device bind's path as POSIX text after checking it, or raise ValueError naming `what`.

    It must be a PurePath, absolute, under /<top>/, and each segment must
    match _DEVICE_SEGMENT (so no NUL, blank, shell character, "." or "..").
    """
    text = path.as_posix() if isinstance(path, PurePath) else ""
    segments = text.split("/")
    if not text.startswith(f"/{top}/") or not all(_DEVICE_SEGMENT.fullmatch(part) for part in segments[1:]):
        raise ValueError(
            f"the device {what} {path!r} must be an absolute path under /{top}/ whose segments match "
            f"{_DEVICE_SEGMENT.pattern}"
        )
    return text


def _check_devices(devices: object) -> None:
    """Raise ValueError, naming the entry, unless `devices` is a DeviceExposure the setup can apply.

    It needs at least one node. Node sources and targets lie under /dev,
    and a target's first segment is not one of RESERVED_DEV_NAMES; /sys
    sources lie under /sys, and targets strictly below a covered entry
    (sys_cover). No target appears twice.
    """
    if not isinstance(devices, DeviceExposure):
        raise ValueError(f"devices must be a DeviceExposure, a TenstorrentExposure, or None, got {devices!r}")
    if not devices.nodes:
        raise ValueError("a device exposure needs at least one device node")
    targets: list[str] = []
    for kind, top, binds in (("node", "dev", devices.nodes), ("/sys", "sys", devices.sys_dirs)):
        for bind in binds:
            if not isinstance(bind, DeviceBind):
                raise ValueError(f"a device exposure holds DeviceBinds, got {bind!r}")
            _bind_text(f"{kind} source", bind.source, top)
            target = _bind_text(f"{kind} target", bind.target, top)
            if top == "dev" and target.split("/")[2] in RESERVED_DEV_NAMES:
                raise ValueError(f"the device node target {target!r} is a name the private /dev already holds")
            if top == "sys":
                sys_cover(PurePosixPath(target))
            if target in targets:
                raise ValueError(f"the device target {target!r} is named twice")
            targets.append(target)


@dataclass(frozen=True)
class TenstorrentExposure:
    """What a Tenstorrent silicon run sees beyond the private /dev's six nodes (task P17.15; OQ-072, OQ-075).

    `nodes` are the cards' device nodes, each bound at its numbered path
    /dev/tenstorrent/<n> in the private /dev (a source may be any path
    under /dev, so the remote tests can bind stand-ins; the P17.16
    executor binds each card's node at its own path); `pci_dirs` are the
    cards' PCI sysfs directories (task P17.54): each source is the card's
    device directory, strictly below a /sys/devices entry other than
    system and ending in the card's address, bound read-only at its own
    path, and each target /sys/bus/pci/devices/<address>, made a link to
    it with the host's text (pci_link_text), so UMD reads the card's IOMMU
    group as the host does (module docstring, the IOMMU group view),
    beside the host's slot list PCI_SLOTS, which such a run always gets
    read-only at its own path; `hugepages` is the run's own hugepage
    directory, strictly under HUGEPAGE_POINT, bound there writable (OQ-075
    (1b)), or None for a run whose every card is in a DMA domain, where
    UMD maps no hugepage; `reset_filter` is True when the seccomp filter
    refuses the driver's reset ioctl (OQ-075 (4a); confine_program), an
    explicit setting with no default. hugepages has no default either.
    Both sequences are kept as tuples; SandboxSpec checks every field
    (_check_tenstorrent).
    """

    nodes: tuple[DeviceBind, ...]
    pci_dirs: tuple[DeviceBind, ...]
    hugepages: PurePosixPath | None
    reset_filter: bool

    def __post_init__(self) -> None:
        """Keep both sequences as tuples."""
        object.__setattr__(self, "nodes", tuple(self.nodes))
        object.__setattr__(self, "pci_dirs", tuple(self.pci_dirs))


def _check_card_binds(
    field: str, binds: tuple[object, ...], top: str, target: re.Pattern[str], *, same_name: bool = False
) -> None:
    """Raise ValueError naming `field` unless each bind is a DeviceBind from under /<top>/ to a distinct `target`.

    Both paths must pass _bind_text, and the target must match `target`
    whole. With `same_name`, the source's last segment must also be the
    target's (for a PCI directory, its address).
    """
    seen: set[str] = set()
    for bind in binds:
        if not isinstance(bind, DeviceBind):
            raise ValueError(f"the Tenstorrent exposure's {field} hold DeviceBinds, got {bind!r}")
        source = _bind_text(f"{field} source", bind.source, top)
        text = _bind_text(f"{field} target", bind.target, top)
        if not target.fullmatch(text):
            raise ValueError(f"the Tenstorrent exposure's {field} target {text!r} must match {target.pattern}")
        if same_name and source.rsplit("/", 1)[1] != text.rsplit("/", 1)[1]:
            raise ValueError(
                f"the Tenstorrent exposure's {field} source {source!r} must end in its target's last segment "
                f"{text.rsplit('/', 1)[1]!r}"
            )
        if text in seen:
            raise ValueError(f"the Tenstorrent exposure's {field} name the target {text!r} twice")
        seen.add(text)


def _hugepage_root(path: object) -> str:
    """Return the root a bind of the run's hugepage directory `path` shows in mountinfo, or raise ValueError.

    `path` must be a PurePath strictly under HUGEPAGE_POINT whose every
    segment below it matches _DEVICE_SEGMENT; the root is its path below
    HUGEPAGE_POINT, as /<segment>..., the host's hugetlbfs there being
    mounted with root / (module docstring, Known limits).
    """
    text = path.as_posix() if isinstance(path, PurePath) else ""
    below = text[len(HUGEPAGE_POINT) :] if text.startswith(HUGEPAGE_POINT + "/") else ""
    if not below or not all(_DEVICE_SEGMENT.fullmatch(part) for part in below.split("/")[1:]):
        raise ValueError(
            f"the Tenstorrent exposure's hugepages {path!r} must be the run's own directory, a path strictly under "
            f"{HUGEPAGE_POINT} whose segments match {_DEVICE_SEGMENT.pattern}"
        )
    return below


def pci_source_problem(source: str) -> str | None:
    """Return why a card's device directory cannot be bound at its own path, or None when it can (task P17.54).

    It must lie strictly below a /sys/devices entry other than system (one
    the setup covers; sys_cover), every segment matching _DEVICE_SEGMENT.
    """
    text = PurePosixPath(source).as_posix()
    if not text.startswith(SYS_DEVICES + "/"):
        return f"{text!r} does not lie below {SYS_DEVICES}"
    try:
        _bind_text("pci_dirs source", PurePosixPath(text), "sys")
        sys_cover(PurePosixPath(text))
    except ValueError as error:
        return str(error)
    return None


def pci_link_text(source: PurePosixPath) -> str:
    """Return the text of a card's /sys/bus/pci/devices/<address> link to its device directory `source` (P17.54).

    It is the host's form, relative from /sys/bus/pci/devices: up three
    levels to /sys, then the source below it (`../../../devices/...`).
    ValueError when `source` does not lie below /sys/devices.
    """
    text = PurePosixPath(source).as_posix()
    if not text.startswith(SYS_DEVICES + "/"):
        raise ValueError(f"a card's device directory lies below {SYS_DEVICES}, got {text!r}")
    return "../../.." + text[len("/sys") :]


def _check_pci_sources(binds: tuple[DeviceBind, ...]) -> None:
    """Raise ValueError naming pci_dirs unless every source can be bound at its own path and none lies under another."""
    sources = [bind.source.as_posix() for bind in binds]
    for text in sources:
        problem = pci_source_problem(text)
        if problem is not None:
            raise ValueError(
                f"the Tenstorrent exposure's pci_dirs source {text!r} cannot be bound at its own path: {problem}; it "
                f"must be the card's device directory, strictly below a {SYS_DEVICES} entry other than system "
                "(task P17.54)"
            )
        under = [other for other in sources if text.startswith(other + "/")]
        if under:
            raise ValueError(f"the Tenstorrent exposure's pci_dirs source {text!r} lies under another, {under[0]!r}")


def _check_tenstorrent(devices: TenstorrentExposure) -> None:
    """Raise ValueError, naming the field, unless the Tenstorrent exposure `devices` is one the setup can apply.

    nodes: at least one, each a DeviceBind of a source under /dev at a
    target /dev/tenstorrent/<n>, n in decimal without a leading zero, no
    target twice; the source may be any path under /dev (the remote tests'
    stand-ins), and the P17.16 executor binds each card's node at its own
    path. pci_dirs: at most TENSTORRENT_CARDS_MAX, each a DeviceBind of a
    source whose last segment is its target's address, at a target
    /sys/bus/pci/devices/<address>, no target twice; each source a card's
    device directory the setup can bind at its own path, none under
    another (_check_pci_sources). hugepages: None, or as _hugepage_root
    takes it, so never the host's whole HUGEPAGE_POINT. reset_filter: a
    bool.
    """
    if not devices.nodes:
        raise ValueError("the Tenstorrent exposure's nodes need at least one card node")
    _check_card_binds("nodes", devices.nodes, "dev", _TENSTORRENT_NODE)
    if len(devices.pci_dirs) > TENSTORRENT_CARDS_MAX:
        raise ValueError(
            f"the Tenstorrent exposure's pci_dirs hold {len(devices.pci_dirs)} directories; its /sys/bus cover "
            f"holds at most {TENSTORRENT_CARDS_MAX}"
        )
    _check_card_binds("pci_dirs", devices.pci_dirs, "sys", _PCI_DIRECTORY, same_name=True)
    _check_pci_sources(devices.pci_dirs)
    if devices.hugepages is not None:
        _hugepage_root(devices.hugepages)
    if not isinstance(devices.reset_filter, bool):
        raise ValueError(f"the Tenstorrent exposure's reset_filter must be True or False, got {devices.reset_filter!r}")


@dataclass(frozen=True)
class SandboxSpec:
    """Where a sandboxed run may write, what it sees, and its disk cap.

    `workdir` is the per-trial build directory, the only writable host
    directory; the program writes to an overlay of it capped at `disk_mb`
    MiB (at most half the memory limit, workdir_cap_bytes), and its new files
    are copied back afterwards. `hidden_roots` are host directories hidden
    behind tmpfs inside (for example the scratch root, $HOME, and the runs
    root), except for the path skeleton to the workdir, the harness, and the
    toolchains root; at least one is required, and duplicates and roots
    under another root are dropped (first-seen order kept). `harness` and
    `toolchains`, when set, are bind-mounted read-only at their own paths.
    `tasks_max` caps the tasks in the run's cgroup. `environment` is the
    program's environment: None keeps the program defaults (PATH=
    SANDBOX_PATH, HOME=<workdir>, LANG=C.UTF-8, TMPDIR=/tmp) and the P0.16
    command; a mapping gives the program exactly those variables, with
    names from ENVIRONMENT_NAMES and string values without NUL, and is kept
    as a read-only copy. `devices` is the gpu executor's DeviceExposure
    (task P17.5) or a silicon run's TenstorrentExposure (task P17.15):
    None, the default, exposes nothing beyond the private /dev's six nodes
    and runs SETUP_SCRIPT; a DeviceExposure runs DEVICE_SETUP_SCRIPT, and
    only then may the environment hold any of GPU_VISIBILITY_NAMES; a
    TenstorrentExposure runs TENSTORRENT_SETUP_SCRIPTS[(reset_filter,
    whether it has a hugepage directory)], and
    only then may the environment hold any of TT_PROFILER_NAMES (task
    P17.42) or TT_VISIBILITY_NAMES (task P17.66). ValueError is raised for
    an exposure _check_devices or _check_tenstorrent refuses, for a
    visibility name without a DeviceExposure, for a profiler name or a
    card-list name without a TenstorrentExposure,
    when a path is relative or lies under one of PRIVATE_DIRS (the private
    tmpfs would hide it), when the workdir, the harness, or the toolchains
    root lies under one of SYSTEM_DIRS, when a hidden root is a filesystem
    root, when the workdir is or contains a hidden root, when the harness or
    the toolchains root is, contains, or lies under the workdir, or is or
    contains a hidden root, when tasks_max or disk_mb is not an integer
    >= 1, or when the environment is not such a mapping. The checks are
    lexical; callers resolve symbolic links first
    (lassi.executors.native does). Paths are stored as Path and the roots as
    a tuple.
    """

    workdir: Path
    hidden_roots: tuple[Path, ...]
    harness: Path | None = None
    toolchains: Path | None = None
    tasks_max: int = 256
    disk_mb: int = WORKDIR_DISK_MB
    environment: Mapping[str, str] | None = None
    devices: DeviceExposure | TenstorrentExposure | None = None

    def __post_init__(self) -> None:
        """Normalize the paths to Path, copy the environment, and check every field; ValueError on the first problem."""
        if isinstance(self.hidden_roots, (str, os.PathLike)):
            raise ValueError(f"hidden_roots must be a sequence of paths, got {self.hidden_roots!r}")
        roots = tuple(Path(root) for root in self.hidden_roots)
        object.__setattr__(self, "workdir", Path(self.workdir))
        for name in ("harness", "toolchains"):
            if getattr(self, name) is not None:
                object.__setattr__(self, name, Path(getattr(self, name)))
        if not roots:
            raise ValueError("a sandbox needs at least one hidden root")
        exposures = [(name, getattr(self, name)) for name in ("harness", "toolchains") if getattr(self, name)]
        _check_mount_path("workdir", self.workdir, exposed=True)
        for what, path in [*(("hidden root", root) for root in roots), *exposures]:
            _check_mount_path(what, path, exposed=what != "hidden root")
        if any(root.parent == root for root in roots):
            raise ValueError("a hidden root cannot be a filesystem root, which a tmpfs on it would not hide")
        if any(_covers(self.workdir, root) for root in roots):
            raise ValueError(f"the workdir {str(self.workdir)!r} cannot be or contain a hidden root")
        for what, path in exposures:
            if _covers(path, self.workdir) or _covers(self.workdir, path) or any(_covers(path, r) for r in roots):
                raise ValueError(
                    f"the {what} {str(path)!r} cannot be, contain, or lie under the workdir, or be or contain a "
                    "hidden root"
                )
        object.__setattr__(self, "hidden_roots", _outermost(roots))
        _check_int("tasks_max", self.tasks_max)
        _check_int("disk_mb", self.disk_mb)
        environment = _checked_environment(self.environment)
        _check_home(environment, self.workdir)
        if isinstance(self.devices, TenstorrentExposure):
            _check_tenstorrent(self.devices)
        elif self.devices is not None:
            _check_devices(self.devices)
        if not isinstance(self.devices, DeviceExposure):
            for name in GPU_VISIBILITY_NAMES:
                if name in (environment or {}):
                    raise ValueError(f"the sandbox environment may set {name} only with a DeviceExposure (a GPU's)")
        if not isinstance(self.devices, TenstorrentExposure):
            for name in TT_PROFILER_NAMES:
                if name in (environment or {}):
                    raise ValueError(
                        f"the sandbox environment may set {name} only with a TenstorrentExposure (a silicon run's): "
                        "tt-metal's device profiler runs on the cards, never on ttsim (Agent Rule 2)"
                    )
            for name in TT_VISIBILITY_NAMES:
                if name in (environment or {}):
                    raise ValueError(
                        f"the sandbox environment may set {name} only with a TenstorrentExposure (a silicon run's): "
                        "it names the Wormhole card UMD may use (task P17.66)"
                    )
        object.__setattr__(self, "environment", None if environment is None else MappingProxyType(environment))


@dataclass(frozen=True)
class SandboxResult:
    """How a sandboxed run ended.

    `returncode` is in the shell's form (a death by signal N is 128 + N; -1
    is the runner's own timeout). `stderr` is the program's, without the
    setup script's ready and done lines; when `workdir_incomplete` is set,
    the copy-back's "lassi-sandbox copy-back:" line follows it. `wall_s` is
    the elapsed time of the whole sandbox command, setup and copy-back
    included. `hang` means the program reached the wall limit and ended by a
    timeout or a kill; `killed` means a SIGKILL death before the wall limit,
    which may be a memory or CPU-time limit kill or the program killing
    itself (see classify). `stdout_truncated` and `stderr_truncated` are the
    runner's flags: that stream passed the output cap and only its head and
    tail are kept. `workdir_incomplete` means the copy-back left part of what
    the program wrote in the workdir out (all of it when the new files total
    more than the disk cap; the entries past COPY_DEPTH or COPY_PATH
    otherwise), or did not finish because the whole sandbox was killed (the
    runner's own timeout, the backstop, or a memory kill of the setup), so
    the host workdir may lack any of it. `program_s` is the program's own
    time: the difference of the two /proc/uptime readings the setup took
    right before and right after the program's namespace, from its done
    line, in 10 ms steps (each reading is cut to a step, so the time itself
    may be up to 10 ms longer or shorter); it covers the program's chain
    (env to the innermost timeout) and not the setup or the copy-back. It
    is None when no done line counts (the whole sandbox was killed).
    """

    returncode: int
    stdout: str
    stderr: str
    wall_s: float
    hang: bool
    killed: bool
    stdout_truncated: bool = False
    stderr_truncated: bool = False
    workdir_incomplete: bool = False
    program_s: float | None = None


def _check_request(argv: Sequence[str], limits: Limits, environment: Mapping[str, str] | None = None) -> None:
    """Raise ValueError unless argv is a non-empty sequence of strings and the limits can be enforced.

    The program may not be named ENVIRONMENT_MARKER, which SETUP_SCRIPT
    reads as the start of the program's environment. With an `environment`,
    the program runs as `env -i -- NAME=value... <argv>`, so argv[0] may not
    hold "=" (env would read it as a variable) or be "-".
    """
    if isinstance(argv, str) or not argv:
        raise ValueError(f"argv must be a non-empty sequence of strings, got {argv!r}")
    if not all(isinstance(part, str) for part in argv):
        raise ValueError(f"every argv element must be a string, got {list(argv)!r}")
    if argv[0] == ENVIRONMENT_MARKER:
        raise ValueError(f"the program may not be named {ENVIRONMENT_MARKER!r}, the sandbox's environment marker")
    if environment is not None and ("=" in argv[0] or argv[0] == "-"):
        raise ValueError(f"with an environment, the program's name may not hold '=' or be '-', got {argv[0]!r}")
    if not (isinstance(limits.wall_s, (int, float)) and math.isfinite(limits.wall_s) and limits.wall_s > 0):
        raise ValueError(f"wall_s must be a finite number > 0, got {limits.wall_s!r}")
    for name in ("memory_mb", "cpus"):
        value = getattr(limits, name)
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be an integer >= 1, got {value!r}")


def _wall_seconds(limits: Limits) -> int:
    """Return the whole-second wall limit the innermost timeout enforces: wall_s rounded up, at least 1."""
    return max(1, math.ceil(limits.wall_s))


def cpu_cap_seconds(limits: Limits) -> int:
    """Return the CPU-time cap of each process of a run, in seconds: cpus x (wall + KILL_AFTER_S + CPU_MARGIN_S).

    `wall` is the whole-second wall limit the innermost timeout enforces
    (wall_s rounded up, at least 1). prlimit --cpu sets the cap as both the
    soft and the hard RLIMIT_CPU of the program's chain, and each process
    it starts inherits it, so a process whose own CPU time (all its
    threads) reaches the cap dies by SIGKILL, status 137. CPU is capped as
    CPU time because the cgroup cpu controller is not delegated (OQ-011).

    A process that keeps at most `cpus` CPUs busy spends at most cpus x t
    seconds of CPU in t seconds, so it cannot reach the cap before the
    timeout's SIGTERM at the wall limit or its SIGKILL KILL_AFTER_S later:
    stopped there, it reads as a hang (classify). With the earlier cap of
    wall_s x cpus, such a program met the cap just before the wall limit,
    died by SIGKILL, and read as killed, not hang (task P4.15, question 2 of
    plans/spikes/p4-p2-review.md: exit status 137 and hang false at about
    the wall limit). A process that burns more than that budget, on more
    busy threads than `cpus`, still meets the cap first and reads as killed.
    """
    return limits.cpus * (_wall_seconds(limits) + KILL_AFTER_S + CPU_MARGIN_S)


def workdir_cap_bytes(spec: SandboxSpec, limits: Limits) -> int:
    """Return the workdir disk cap a run gets, in bytes: spec.disk_mb MiB, but at most half of limits.memory_mb.

    tmpfs pages count toward the run's memory limit (plans/spikes/
    p0-sandbox-hardening.md, probe E), so a cap at half of it makes a write
    past the cap fail with ENOSPC rather than a memory kill, and leaves the
    other half for the program and the copy-back. The cap is at least 1 MiB.
    It is also the program's file size limit (prlimit --fsize).
    """
    return min(spec.disk_mb, max(1, limits.memory_mb // 2)) << 20


def _passed_variables() -> list[str]:
    """Return NAME=value for each of PASSED_VARIABLES that is set and not empty in this process's environment."""
    return [f"{name}={os.environ[name]}" for name in PASSED_VARIABLES if os.environ.get(name)]


def sandbox_command(spec: SandboxSpec, argv: Sequence[str], limits: Limits) -> list[str]:
    """Return the command that runs `argv` in the sandbox described by `spec` under `limits`.

    The wall limit is wall_s rounded up to whole seconds (at least 1). The
    CPU-time cap of each process is cpu_cap_seconds(limits), cpus x (the
    wall limit + KILL_AFTER_S + CPU_MARGIN_S), so the wall limit, not the
    cap, stops a program that keeps at most `cpus` CPUs busy.
    The backstop RuntimeMaxSec is the wall limit plus KILL_AFTER_S plus
    OUTER_MARGIN_S. The disk cap is workdir_cap_bytes. env -i gives the
    sandbox PATH=SANDBOX_PATH and, from this process's environment when set,
    PASSED_VARIABLES, read when called. Every path and argument is its own
    element after SETUP_SCRIPT (read when called), in the script's
    positional layout. When spec.environment is set, ENVIRONMENT_MARKER and
    one NAME=value element per variable, in name order, come right before
    argv, which stays the command's tail; with None the command is the
    P0.16 command. With a DeviceExposure the script is
    DEVICE_SETUP_SCRIPT and the device blocks (_device_layout) go into the
    layout: the nodes and the /sys sources after the root count, the /sys
    targets after the hidden roots; with a TenstorrentExposure the script is
    TENSTORRENT_SETUP_SCRIPTS[(reset_filter, hugepages)] and the layout the
    same with the hugepage pair (when there is a hugepage directory) after
    the /sys sources, the covers block before the /sys targets, and the
    links block after them (_tenstorrent_layout); without an exposure the
    command is exactly the one before task P17.5. Raise
    ValueError when argv is empty or names the program
    as _check_request refuses, or wall_s is not > 0, or memory_mb or cpus
    is below 1.
    """
    _check_request(argv, limits, spec.environment)
    wall = _wall_seconds(limits)
    cpu = cpu_cap_seconds(limits)
    optional = ["" if path is None else str(path) for path in (spec.harness, spec.toolchains)]
    roots = [str(root) for root in spec.hidden_roots]
    environment = ["env", "-i", f"PATH={SANDBOX_PATH}", *_passed_variables()]
    scope = ["systemd-run", "--user", "--scope", "--quiet"]
    scope += ["-p", f"MemoryMax={limits.memory_mb}M", "-p", "MemorySwapMax=0", "-p", f"TasksMax={spec.tasks_max}"]
    scope += ["-p", f"RuntimeMaxSec={wall + KILL_AFTER_S + OUTER_MARGIN_S}", "-p", "TimeoutStopSec=1"]
    namespaces = ["unshare", "-rinmpfu", "--mount-proc", "--kill-child"]
    head = [str(spec.workdir), *optional, str(workdir_cap_bytes(spec, limits)), str(len(roots))]
    script, layout = _script_and_layout(spec.devices, head, roots)
    layout += [str(cpu), str(wall), str(KILL_AFTER_S)]
    if spec.environment is not None:
        layout += [ENVIRONMENT_MARKER, *(f"{name}={spec.environment[name]}" for name in sorted(spec.environment))]
    setup = ["sh", "-c", script, "sh", *layout]
    return ["prlimit", "--core=1", "--", *environment, *scope, *namespaces, *setup, *argv]


def _script_and_layout(
    devices: DeviceExposure | TenstorrentExposure | None, head: list[str], roots: list[str]
) -> tuple[str, list[str]]:
    """Return the setup script for `devices` and its layout up to the limits: `head`, the blocks, and the roots.

    `head` is the workdir, the harness, the toolchains root, the disk cap,
    and the root count; `roots` the hidden roots.
    """
    if devices is None:
        return SETUP_SCRIPT, [*head, *roots]
    if isinstance(devices, TenstorrentExposure):
        blocks = _tenstorrent_layout(devices)
        script = TENSTORRENT_SETUP_SCRIPTS[(devices.reset_filter, devices.hugepages is not None)]
        before = [*blocks.nodes, *blocks.sources, *blocks.hugepages]
        return script, [*head, *before, *roots, *blocks.covers, *blocks.targets, *blocks.links]
    nodes, sources, targets = _device_layout(devices)
    return DEVICE_SETUP_SCRIPT, [*head, *nodes, *sources, *roots, *targets]


@dataclass(frozen=True)
class _TenstorrentBlocks:
    """A Tenstorrent run's layout blocks, each a list of positional elements (_tenstorrent_layout)."""

    nodes: list[str]
    sources: list[str]
    hugepages: list[str]
    covers: list[str]
    targets: list[str]
    links: list[str]


def _tenstorrent_layout(devices: TenstorrentExposure) -> _TenstorrentBlocks:
    """Return a Tenstorrent run's blocks: nodes, /sys sources, hugepage pair, covers, /sys targets, and links.

    The nodes and both /sys blocks are _device_layout's for the nodes and
    the /sys directories PCI_SLOTS (at its own path, under the /sys/bus
    cover) and then each card's device directory at its own path, under
    its /sys/devices cover (task P17.54). The hugepage pair is the run's
    directory and the root a bind of it shows in mountinfo (_hugepage_root),
    and empty without a hugepage directory. The covers block is
    _pci_covers'; the links block a count, then each card's
    /sys/bus/pci/devices/<address>, its pci_link_text, and the /sys/bus
    cover.
    """
    slots = DeviceBind(PurePosixPath(PCI_SLOTS), PurePosixPath(PCI_SLOTS))
    mirrored = tuple(DeviceBind(bind.source, bind.source) for bind in devices.pci_dirs)
    nodes, sources, targets = _device_layout(DeviceExposure(nodes=devices.nodes, sys_dirs=(slots, *mirrored)))
    hugepages = [] if devices.hugepages is None else [devices.hugepages.as_posix(), _hugepage_root(devices.hugepages)]
    links = [str(len(devices.pci_dirs))]
    for bind in devices.pci_dirs:
        links += [bind.target.as_posix(), pci_link_text(bind.source), sys_cover(bind.target)]
    covers = _pci_covers([bind.source.as_posix() for bind in devices.pci_dirs])
    return _TenstorrentBlocks(nodes, sources, hugepages, covers, targets, links)


def _pci_covers(sources: Sequence[str]) -> list[str]:
    """Return the covers block: a count, then each /sys/devices cover the sources lie under and the inodes it needs.

    A cover needs one inode for its root and one for every directory from
    it down to each source, the bind's mount point included, each counted
    once; the covers come in the order their first source does.
    """
    needed: dict[str, set[str]] = {}
    for source in sources:
        cover = sys_cover(PurePosixPath(source))
        directories = needed.setdefault(cover, set())
        path = source
        while path != cover:
            directories.add(path)
            path = posixpath.dirname(path)
    block = [str(len(needed))]
    for cover, directories in needed.items():
        block += [cover, str(1 + len(directories))]
    return block


def _device_layout(devices: DeviceExposure) -> tuple[list[str], list[str], list[str]]:
    """Return DEVICE_SETUP_SCRIPT's three blocks for `devices`, each a count and then its values.

    The nodes block holds each node's source and target; the sources block
    each /sys directory's source; the targets block each /sys directory's
    target and the cover it lies under (sys_cover), in the same order, so
    the staging names the two device steps count match.
    """
    pairs = ((bind.source.as_posix(), bind.target.as_posix()) for bind in devices.nodes)
    nodes = [str(len(devices.nodes)), *(part for pair in pairs for part in pair)]
    sources = [str(len(devices.sys_dirs)), *(bind.source.as_posix() for bind in devices.sys_dirs)]
    targets = [str(len(devices.sys_dirs))]
    for bind in devices.sys_dirs:
        targets += [bind.target.as_posix(), sys_cover(bind.target)]
    return nodes, sources, targets


def classify(returncode: int, wall_s: float, limit_wall_s: float) -> tuple[bool, bool]:
    """Return (hang, killed) for a sandboxed run's exit status and elapsed wall time.

    `returncode` is in the shell's form, as the spike recorded it with bash:
    a death by signal N is 128 + N, and -1 is the runner's own timeout.
    Sandbox.run converts the runner's -N (Popen's form) before calling this,
    so the backstop's SIGKILL reaching the runner as -9 arrives here as 137.
    The mapping follows the exit statuses in plans/spikes/p0-sandbox.md and
    its addenda. `wall_s` is the elapsed time Sandbox.run measured: the
    program's own time (SandboxResult.program_s) plus one 10 ms step, since
    each clock reading is cut to a step and a timeout that fired must never
    be missed, or the whole command's time when no done line counts (the
    whole sandbox was killed, past the program's end). A hang needs both the
    status and that time, so setup and copy-back time never count, and a
    program cannot pass for a hang by exiting 124, 137, or 143 itself before
    the wall limit, except within the program's own time's margin of it:
    the time its chain takes to start the innermost timeout and to end after
    it (not measured) plus up to 20 ms of clock steps:

    - 124, 137, 143, or -1 with wall_s >= limit_wall_s: hang. The run
      reached the wall limit, so the stop counts as the wall limit's: 124
      is the innermost timeout, 137 its kill after the grace or the scope's
      RuntimeMaxSec backstop (which also gives 143), and -1 the runner's own
      timeout (lassi.toolchains capped_runner).
    - 137 with wall_s < limit_wall_s: killed. A SIGKILL death before the
      wall limit: a memory (cgroup MemoryMax) or CPU-time (prlimit --cpu)
      limit kill, or the program killing itself, which the status cannot
      tell apart. The CPU-time cap (cpu_cap_seconds) comes before the wall
      limit only for a process that keeps more than `cpus` CPUs busy, so a
      program within its CPU budget stopped at the wall limit is a hang.
    - Anything else: (False, False), the program's own exit status. That
      includes 124, 143, and -1 before the wall limit, and a crash (139,
      134).
    """
    if returncode in (124, 137, 143, -1) and wall_s >= limit_wall_s:
        return True, False
    if returncode == 137:
        return False, True
    return False, False


def _shell_status(returncode: int, elapsed_s: float, timeout_s: float) -> int:
    """Return the runner's exit status in the shell's form that classify reads.

    The runner (Popen) reports a death by signal N as -N, where a shell and
    the spike's measurements give 128 + N. -1 stays -1 only when the runner's
    own timeout expired (elapsed_s >= timeout_s); before that it is a death by
    SIGHUP, 129.
    """
    if returncode == -1 and elapsed_s >= timeout_s:
        return -1
    if returncode < 0:
        return 128 - returncode
    return returncode


def _split_ready(stderr: str) -> tuple[bool, str]:
    """Return whether stderr holds the ready line, and stderr with that first line removed.

    CONFINE_PROGRAM prints the line once the program's chain is confined,
    right before it execs the program's timeout. The line counts only at the
    start of a line. Only the setup's and the chain's output can come before
    it, since the program starts after it, so the program cannot forge a
    sandbox that started.
    """
    line = READY_MARKER + "\n"
    if stderr.startswith(line):
        return True, stderr[len(line) :]
    index = stderr.find("\n" + line)
    if index < 0:
        return False, stderr
    return True, stderr[: index + 1] + stderr[index + 1 + len(line) :]


def _split_done(stderr: str) -> tuple[int | None, bool, str]:
    """Return the program's own time in clock steps from SETUP_SCRIPT's done line, its incomplete mark, and the rest.

    The done line is DONE_MARKER, the setup's two /proc/uptime readings
    (right before and right after the program's namespace), and
    INCOMPLETE_SUFFIX when the copy-back left something out. The setup
    prints it last, after the program's namespace has ended, so it follows
    the program's last byte even when that is not a newline, and nothing the
    program prints can come after it: the last marker in stderr is the
    setup's. The time, in UPTIME_STEPS_PER_S steps, is the second reading
    minus the first; it is None, with stderr kept whole, when stderr does
    not end with such a line or the second reading comes before the first.
    """
    index = stderr.rfind(DONE_MARKER)
    match = _DONE_LINE.fullmatch(stderr, index) if index >= 0 else None
    if match is None:
        return None, False, stderr
    started = int(match[1]) * UPTIME_STEPS_PER_S + int(match[2])
    ended = int(match[3]) * UPTIME_STEPS_PER_S + int(match[4])
    if ended < started:
        return None, False, stderr
    return ended - started, match[5] is not None, stderr[:index]


def _setup_failure(result: CommandResult) -> str:
    """Return the SandboxUnavailableError message for a run whose setup or confinement never reached the program."""
    tail = result.stderr.strip()[-_STDERR_TAIL:] or "(no stderr)"
    return (
        f"the sandbox setup or the program's confinement failed (exit status {result.returncode}); "
        f"the program did not run: {tail}"
    )


def _start_failure(exc: OSError, tool: str, workdir: Path) -> str:
    """Return the SandboxUnavailableError message for a sandbox command the runner could not start."""
    if isinstance(exc, FileNotFoundError):
        missing = exc.filename or tool
        return f"the sandbox cannot start: {missing} was not found (a tool it needs, or the workdir); nothing ran"
    where = f" ({exc.filename})" if exc.filename else ""
    reason = exc.strerror or str(exc) or type(exc).__name__
    return f"the sandbox cannot start: running {tool} in the workdir {workdir} failed: {reason}{where}; nothing ran"


def _copy_back_failure(result: CommandResult) -> str:
    """Return the SandboxUnavailableError message for a run whose setup exited without finishing the copy-back."""
    tail = result.stderr.strip()[-_STDERR_TAIL:] or "(no stderr)"
    return (
        f"the sandbox ran the program but did not finish the copy-back of its workdir (exit status "
        f"{result.returncode}); the result is not reported: {tail}"
    )


class Sandbox:
    """Runs a program only inside the sandbox; nothing ever runs unsandboxed."""

    def __init__(self, *, runner: CommandRunner | None = None) -> None:
        """Keep the command runner; None means lassi.toolchains capped_runner, which caps stdout and stderr."""
        self.runner: CommandRunner = capped_runner if runner is None else runner

    def run(self, spec: SandboxSpec, argv: Sequence[str], limits: Limits) -> SandboxResult:
        """Run `argv` in the sandbox described by `spec` under `limits` and classify how it ended.

        The runner gets sandbox_command(spec, argv, limits), the workdir as
        its cwd, and a timeout 10 s past the backstop. Wall time is measured
        with time.monotonic around the runner call. The runner's status is
        converted to the shell's form (_shell_status). The ready line
        (CONFINE_PROGRAM's) and the setup's final done line are removed from
        stderr, and the runner's truncation flags are kept. The done line
        counts only after a normal exit (a status >= 0): the setup exits
        normally right after printing it, so a done line at the end of a
        signal death's stderr is the program's, and stderr is then kept as
        it is. classify compares the program's own time from the done line
        (program_s) plus one clock step, or the whole command's time when no
        done line counts, with the whole-second wall limit the innermost
        timeout enforces. workdir_incomplete is the done line's incomplete
        mark, or True when no done line counts (the copy-back did not
        finish). Validation errors raise ValueError before anything runs.
        SandboxUnavailableError is raised when the runner raises any OSError
        (the command did not start: a missing, unreadable, or unexecutable
        tool or workdir, or a refused cwd, named in the message), when stderr
        lacks the ready line (the setup or the confinement failed before it,
        so the program never ran), and when the ready line is there but the
        done line is not while the runner saw a normal exit (the copy-back
        did not finish, after the program ran: SandboxCopyBackError, its
        subclass); the message quotes the stderr. After a signal death
        or the runner's own timeout, the whole sandbox was killed, and the
        result is returned as classified.
        """
        command = sandbox_command(spec, argv, limits)
        wall = _wall_seconds(limits)
        timeout_s = wall + KILL_AFTER_S + OUTER_MARGIN_S + _RUNNER_MARGIN_S
        start = time.monotonic()
        try:
            result = self.runner(command, spec.workdir, timeout_s)
        except OSError as exc:
            raise SandboxUnavailableError(_start_failure(exc, command[0], spec.workdir)) from exc
        elapsed = time.monotonic() - start
        ready, stderr = _split_ready(result.stderr)
        if not ready:
            raise SandboxUnavailableError(_setup_failure(result))
        exited = result.returncode >= 0
        steps, incomplete, stderr = _split_done(stderr) if exited else (None, False, stderr)
        if exited and steps is None:
            raise SandboxCopyBackError(_copy_back_failure(result))
        returncode = _shell_status(result.returncode, elapsed, timeout_s)
        measured = elapsed if steps is None else (steps + 1) / UPTIME_STEPS_PER_S
        hang, killed = classify(returncode, measured, wall)
        return SandboxResult(
            returncode=returncode,
            stdout=result.stdout,
            stderr=stderr,
            wall_s=elapsed,
            hang=hang,
            killed=killed,
            stdout_truncated=result.stdout_truncated,
            stderr_truncated=result.stderr_truncated,
            workdir_incomplete=incomplete or steps is None,
            program_s=None if steps is None else steps / UPTIME_STEPS_PER_S,
        )


def _timed_out(stderr: str, timeout_s: float) -> str:
    """Return `stderr` ending with a "timed out" line, as the toolchains' runners end a timed-out command's."""
    lines = stderr.rstrip("\n").split("\n")
    if lines[-1].startswith("timed out"):
        return stderr
    if stderr and not stderr.endswith("\n"):
        stderr += "\n"
    return stderr + f"timed out after {timeout_s:g} s\n"


def _compile_stderr(result: SandboxResult, cap_bytes: int | None, timeout_s: float) -> str:
    """Return a compile's stderr ending with a "lassi-sandbox:" line for each thing the sandbox cut or stopped.

    In order: a line for each stream past the output cap `cap_bytes` (None
    when the runner does not name its cap); one when a limit killed the
    compile before its wall limit (SandboxResult.killed: the memory limit or
    the CPU-time limit); one when the whole sandbox was killed before its
    done line (program_s None), so the build dir may lack the compiler's
    outputs; and after a hang the "timed out" line last (_timed_out). A
    compile that ended on its own and within the cap gets none.
    """
    cap = "the compile output cap" if cap_bytes is None else f"the compile output cap of {cap_bytes} bytes"
    cuts = (("stdout", result.stdout_truncated), ("stderr", result.stderr_truncated))
    notes = [
        f"lassi-sandbox: the compiler's {stream} was longer than {cap}; only its head and its last "
        f"{OUTPUT_TAIL_BYTES} bytes are kept"
        for stream, cut in cuts
        if cut
    ]
    if result.killed:
        cpu = cpu_cap_seconds(Limits(wall_s=timeout_s, memory_mb=COMPILE_MEMORY_MB, cpus=COMPILE_CPUS))
        notes.append(
            f"lassi-sandbox: the compile was killed before its wall limit, probably by its memory limit "
            f"({COMPILE_MEMORY_MB} MiB) or its CPU-time limit ({cpu} s per process), or by a SIGKILL from within"
        )
    if result.program_s is None and not result.hang:
        notes.append(
            "lassi-sandbox: the compile sandbox was killed before it finished, so the build dir may lack the "
            "compiler's outputs"
        )
    stderr = result.stderr
    if notes:
        if stderr and not stderr.endswith("\n"):
            stderr += "\n"
        stderr += "".join(f"{note}\n" for note in notes)
    return _timed_out(stderr, timeout_s) if result.hang else stderr


class SandboxedCompileRunner:
    """A CommandRunner that compiles model-generated sources only inside the sandbox (P0.20).

    Each call runs the compiler command as sandbox_command builds it for
    spec(cwd) and limits(timeout_s), through Sandbox.run, so the P0.16
    mechanisms cover the compile too: prlimit --core=1 (a compiler crash
    stores no core with the host handler, Agent Rule 7), the namespaces, the
    read-only host, and the capped overlay on the build dir. What the
    compiler can read:

    - its build dir (`cwd`, build()'s workdir), the one writable host
      directory, and the pinned toolchains root `toolchains`, read-only;
    - nothing else under the hidden roots, which the stage runner sets to
      $HOME, the scratch root ($LASSI_SCRATCH), and the runs root
      ($LASSI_RUNS_ROOT, and the run's own runs root; those set): only the
      path skeleton to the build dir and the toolchains root shows there, so
      a generated `#include` of an absolute path under them, another trial
      included, finds no file;
    - files elsewhere keep the host user's read permission, as for program
      runs (Known limits in the module docstring): the sandbox hides those
      roots, not the rest of the host.

    The compiler's environment is exactly `environment` (names from
    ENVIRONMENT_NAMES; HOME and TMPDIR refused) plus TMPDIR, its private
    directory COMPILE_TMPDIR under the build dir, which the call creates
    fresh (mode 0700) before the compile and removes afterwards. So its
    temporary files stay in its own view, count toward the workdir disk
    cap, and never land in the scratch root's shared temporary directory.

    Limits: the wall limit is the toolchain's timeout (600 s by default);
    memory, disk, and CPU time are COMPILE_MEMORY_MB, COMPILE_DISK_MB, and
    COMPILE_CPUS, set with wide margin over what the fixture scenarios and
    one benchmark app needed on alpha01 (exploratory, see the constants).
    The setup adds about 0.3 s to each compile there (same run).

    Output: the default inner runner is CappedRunner(COMPILE_OUTPUT_CAP_BYTES),
    so each of stdout and stderr passes through whole up to that cap, far
    above any compile's output (the P0.15 contract keeps compile.stderr
    whole; OUTPUT_CAP_BYTES is for generated programs only), while a
    generated source that makes the compiler print without end fills neither
    the host's memory (the runner's buffers lie outside the sandbox's memory
    limit) nor the disk under compile.stderr. Nothing is cut or stopped
    silently: a "lassi-sandbox:" line ends stderr for each stream past the
    cap (its head and its last OUTPUT_TAIL_BYTES bytes are kept), for a
    compile a limit killed before its wall limit (status 137: the memory or
    the CPU-time limit), and for one whose whole sandbox was killed (the
    build dir may lack its outputs). The status is the compiler's in the
    shell's form (a crash by SIGSEGV is 139). A compile that reaches the wall
    limit returns -1 with stderr ending in a "timed out" line, as the
    toolchains' runners do, so build() reports it as a timeout.
    SandboxUnavailableError propagates, so nothing ever compiles unsandboxed
    instead. env's own statuses (125, 126, 127) come back as the compiler's
    (module docstring); the stage runner's --version check runs through this
    same runner before the first build, so a compiler missing from the view
    stops the run before any build.
    """

    def __init__(
        self,
        *,
        environment: Mapping[str, str],
        toolchains: Path,
        hidden_roots: Sequence[Path],
        runner: CommandRunner | None = None,
    ) -> None:
        """Keep a copy of the environment, the toolchains root, the hidden roots, and the inner runner.

        `runner` None means CappedRunner(COMPILE_OUTPUT_CAP_BYTES), read
        when the runner is made. Raise ValueError when the environment holds
        a name outside ENVIRONMENT_NAMES, a value that is not a string
        without NUL, TMPDIR (each compile gets its own), HOME, or one of
        GPU_VISIBILITY_NAMES, TT_PROFILER_NAMES, or TT_VISIBILITY_NAMES (a
        compile has no device exposure), or when no hidden root is given.
        """
        checked = _checked_environment(environment)
        if checked is None or "TMPDIR" in checked:
            raise ValueError("a compile environment is a mapping without TMPDIR; each compile gets its own TMPDIR")
        if HOME_NAME in checked:
            raise ValueError(f"a compile environment may not set {HOME_NAME}; only a program's run may, in its workdir")
        visible = sorted(set(checked) & {*GPU_VISIBILITY_NAMES, *TT_PROFILER_NAMES, *TT_VISIBILITY_NAMES})
        if visible:
            raise ValueError(f"a compile environment may not set {', '.join(visible)}; a compile sees no device")
        if isinstance(hidden_roots, (str, os.PathLike)) or not hidden_roots:
            raise ValueError(f"a compile needs a sequence of hidden roots, got {hidden_roots!r}")
        self.environment: dict[str, str] = checked
        self.toolchains = Path(toolchains)
        self.hidden_roots: tuple[Path, ...] = tuple(Path(root) for root in hidden_roots)
        self.runner: CommandRunner = CappedRunner(COMPILE_OUTPUT_CAP_BYTES) if runner is None else runner

    def __repr__(self) -> str:
        """Show the class, the environment's variable names (never their values), and the roots."""
        return (
            f"{type(self).__name__}(names={sorted(self.environment)!r}, toolchains={str(self.toolchains)!r}, "
            f"hidden_roots={[str(root) for root in self.hidden_roots]!r})"
        )

    def spec(self, workdir: Path) -> SandboxSpec:
        """Return the SandboxSpec of a compile in the build dir `workdir`; it depends on `workdir` alone.

        The workdir, the toolchains root, and the hidden roots are resolved
        (symbolic links followed), so a link cannot carry a hidden root into
        view. There is no harness, the disk cap is COMPILE_DISK_MB, and the
        environment is the compile environment plus TMPDIR=<build
        dir>/COMPILE_TMPDIR. SandboxSpec raises ValueError for a layout it
        refuses.
        """
        build = Path(workdir).resolve()
        return SandboxSpec(
            workdir=build,
            hidden_roots=tuple(root.resolve() for root in self.hidden_roots),
            toolchains=self.toolchains.resolve(),
            disk_mb=COMPILE_DISK_MB,
            environment={**self.environment, "TMPDIR": str(build / COMPILE_TMPDIR)},
        )

    def limits(self, timeout_s: float) -> Limits:
        """Return a compile's Limits: the toolchain's timeout as wall time, COMPILE_MEMORY_MB, and COMPILE_CPUS."""
        return Limits(wall_s=timeout_s, memory_mb=COMPILE_MEMORY_MB, cpus=COMPILE_CPUS)

    def __call__(self, argv: Sequence[str], cwd: Path, timeout_s: float) -> CommandResult:
        """Compile `argv` in the build dir `cwd` inside the sandbox; return the compiler's status and output.

        The output is whole up to the runner's cap, and stderr ends with the
        sandbox's own lines as _compile_stderr adds them. Raise
        SandboxUnavailableError when the private TMPDIR cannot be created or
        the sandbox cannot run the compile, and ValueError for a spec or
        request the sandbox refuses.
        """
        spec = self.spec(cwd)
        tmpdir = spec.workdir / COMPILE_TMPDIR
        shutil.rmtree(tmpdir, ignore_errors=True)
        try:
            tmpdir.mkdir(mode=0o700)
        except OSError as exc:
            raise SandboxUnavailableError(f"cannot create the compile's private TMPDIR {tmpdir}: {exc}") from exc
        try:
            result = Sandbox(runner=self.runner).run(spec, argv, self.limits(timeout_s))
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)
        return CommandResult(
            -1 if result.hang else result.returncode,
            result.stdout,
            _compile_stderr(result, getattr(self.runner, "cap_bytes", None), timeout_s),
            stdout_truncated=result.stdout_truncated,
            stderr_truncated=result.stderr_truncated,
        )
