"""What this machine can give a build, and which build strategy fits.

Resources: usable CPUs (affinity and cgroup CPU quota), available memory (MemAvailable on
Linux, vm_stat on macOS, capped by cgroup memory limits), free disk in the work dir and
whether that disk is really RAM (tmpfs).

cgroups: the process's own cgroup is read from /proc/self/cgroup and every level from it
up to the hierarchy root is checked (cgroup v2 memory.max, memory.high, cpu.max; v1
memory.limit_in_bytes, cpu.cfs_quota_us); the tightest limit wins. Memory that cannot
be read is None (unknown), never 0; 0 means none is available.

Strategies (neve.build.build_month), all giving bit-identical packs and manifests:
  normal      the parent keeps the month's encoded blobs in RAM; next day prefetched
  low-memory  the parent spills each finished day's blobs to disk (one file per
              product) and assembles the packs at the end: parent RAM ~ one day
  micro       one encode process, no in-memory prefetch; each variable-day is staged
              to disk (.npy, read through np.memmap) and decoded into a memmap
              (target: 2 GB of RAM). With the Rust encoder the decoded day is held in
              RAM instead (one tier at a time, two with NEVE_ENCODE_THREADS > 1): micro
              keeps its 2 GB target because the Rust process is smaller than the Python
              one even so, and the model below counts it (RUST_*).

Cost model (GB; see DESIGN.md, "Products, the planner and build strategies"):
  encode process     Python encoder: PROC_GB (micro: MICRO_PROC_GB)
                     Rust encoder:   RUST_PROC_GB + DAY_GB per decoded tier held
                                     (1, or 2 with threads > 1) + RUST_THREAD_GB per thread
                                     (+ DAY_GB for the input day outside micro)
  parent, normal     PARENT_BASE_GB + DAY_COPIES * vars * DAY_GB + OUT_FACTOR * month output
  parent, low-memory PARENT_BASE_GB + DAY_COPIES * vars * DAY_GB
  parent, micro      MICRO_PARENT_GB
  disk (work dir)    month output * months in flight; spilling strategies add the largest
                     product (its spill file goes only after its pack is written and
                     checked); micro adds its staging (2 staged days, + the decoded
                     memmap with the Python encoder). On tmpfs the disk figure is RAM too.
Month output is estimated from bits per value per tier (BPV).
"""
import os, platform, re, shutil, subprocess
from dataclasses import dataclass, field

GB = 1e9
DAY_GB = 24 * 721 * 1440 * 4 / GB      # one variable-day of float32: 0.0997 GB
PROC_GB = 1.5           # one encode process at its peak (input, decoded copy, codec state)
PARENT_BASE_GB = 1.0    # interpreter, xarray/zarr/gcsfs, fetch threads
DAY_COPIES = 3          # day being encoded + prefetched day + pickled copies in flight
OUT_FACTOR = 5.0        # RAM per byte of month output held as small blobs (observed: a 15-variable
                        # standard+fine month, ~5 GB of output, took the parent to ~29 GB)
MICRO_PARENT_GB = 0.6
MICRO_PROC_GB = 0.9
# Rust encoder process (NEVE_ENCODER=rust): interpreter, NumPy and neve_rs, no numba.
# Measured (3 real days, 18 variables, standard+fine, arm64): largest encode process
# 0.66 GB normal / low-memory (1 thread), 0.45 GB micro (1 thread), 0.79 GB micro
# (4 threads); the Python encoder's: 0.75 GB, micro 0.49 GB.
RUST_PROC_GB = 0.45
RUST_THREAD_GB = 0.05   # per encode thread: a tile, its blob and decoded tile in flight
MEM_USE = 0.85          # fraction of available memory a build may plan for
UNKNOWN_FRACTION = 0.5  # available memory unknown, total known: plan for this much of the total
UNKNOWN_GB = 2.0        # nothing known: plan for this (micro's target)
# compressed size, bits per value, by tier: between the median and the largest variable
# of a published month (2016-01: tier 2 1.2 / 1.6, tier 4 up to 4.2 for i10fg);
# used only to size memory and disk
BPV = {0: 0.6, 1: 0.9, 2: 1.4, 3: 1.8, 4: 3.2}
VALUES_PER_DAY = 24 * 721 * 1440
STRATEGIES = ("normal", "low-memory", "micro")
SYS_CGROUP, PROC = "/sys/fs/cgroup", "/proc"
UNLIMITED = 1 << 60     # cgroup v1 reports "no limit" as a huge number
RAM_FS = ("tmpfs", "ramfs")


def parse_size(s):
    """'2G', '512M', '1.5GB', '2GiB', '3000000000' -> bytes (K/M/G/T are powers of 1024)."""
    if s is None:
        return None
    m = re.fullmatch(r"\s*([\d.]+)\s*([kmgt]?)(i?b)?\s*", str(s).lower())
    if not m:
        raise ValueError(f"bad size {s!r} (e.g. 2G, 512M)")
    return int(float(m[1]) * 1024 ** " kmgt".index(m[2] or " "))


def _read(p):
    try:
        with open(p) as f:
            return f.read().strip()
    except OSError:
        return None


def _int(s):
    try:
        return int(s)
    except (TypeError, ValueError):
        return None


# ------------------------------------------------------------------ cgroups

_V1_DIRS = {"memory": ("memory",), "cpu": ("cpu,cpuacct", "cpu", "cpuacct,cpu")}


def _levels(base, path):
    """Existing directories from base/path up to base (inclusive), deepest first. A
    path that does not exist under base (a container without its own cgroup namespace
    sees the host's path) leaves just the levels that do, at least base itself."""
    parts = [p for p in (path or "").strip("/").split("/") if p and p != ".."]
    out = [os.path.join(base, *parts[:i]) for i in range(len(parts), 0, -1)]
    return [d for d in out if os.path.isdir(d)] + [base]


def cgroup_dirs(controller, sys_root=SYS_CGROUP, proc_root=PROC):
    """(version, directories) holding this process's cgroup files for `controller`
    ("memory" or "cpu"), from its own cgroup up to the root; (None, []) without cgroups."""
    v2, v1 = None, None
    for line in (_read(os.path.join(proc_root, "self/cgroup")) or "").splitlines():
        hid, _, rest = line.partition(":")
        ctrls, _, path = rest.partition(":")
        if hid == "0" and ctrls == "":
            v2 = path
        elif controller in ctrls.split(","):
            v1 = path
    if v1 is not None:                  # v1 (or hybrid: the controller is on a v1 hierarchy)
        for name in _V1_DIRS[controller]:
            base = os.path.join(sys_root, name)
            if os.path.isdir(base):
                return 1, _levels(base, v1)
    if v2 is not None:
        return 2, _levels(sys_root, v2)
    # no /proc/self/cgroup: whatever is at the mount point
    if os.path.exists(os.path.join(sys_root, "cgroup.controllers")):
        return 2, [sys_root]
    for name in _V1_DIRS[controller]:
        if os.path.isdir(os.path.join(sys_root, name)):
            return 1, [os.path.join(sys_root, name)]
    return None, []


def _inactive_file(stat):
    for line in (stat or "").splitlines():
        k, _, v = line.partition(" ")
        if k in ("inactive_file", "total_inactive_file"):
            return _int(v) or 0
    return 0


def cgroup_memory(sys_root=SYS_CGROUP, proc_root=PROC):
    """(limit, available) bytes from this process's cgroups: the tightest over every
    level (limit - usage + reclaimable file cache, at least 0). None where no level
    sets a limit."""
    ver, dirs = cgroup_dirs("memory", sys_root, proc_root)
    lim = avail = None
    for d in dirs:
        if ver == 2:
            ls = [_int(_read(os.path.join(d, f))) for f in ("memory.max", "memory.high")]
            cur = _int(_read(os.path.join(d, "memory.current")))
        else:
            ls = [_int(_read(os.path.join(d, "memory.limit_in_bytes")))]
            cur = _int(_read(os.path.join(d, "memory.usage_in_bytes")))
        ls = [x for x in ls if x is not None and x < UNLIMITED]     # "max" -> None
        if not ls:
            continue
        level = min(ls)
        lim = level if lim is None else min(lim, level)
        a = level if cur is None else max(0, level - cur + _inactive_file(_read(os.path.join(d, "memory.stat"))))
        avail = a if avail is None else min(avail, a)
    return lim, avail


def cgroup_cpus(sys_root=SYS_CGROUP, proc_root=PROC):
    """Whole CPUs allowed by the tightest CPU quota in this process's cgroups, or None."""
    ver, dirs = cgroup_dirs("cpu", sys_root, proc_root)
    n = None
    for d in dirs:
        if ver == 2:
            q = (_read(os.path.join(d, "cpu.max")) or "").split()
            quota, period = (_int(q[0]), _int(q[1])) if len(q) >= 2 else (None, None)
        else:
            quota = _int(_read(os.path.join(d, "cpu.cfs_quota_us")))
            period = _int(_read(os.path.join(d, "cpu.cfs_period_us")))
        if quota and period and quota > 0 and period > 0:
            k = max(1, quota // period)
            n = k if n is None else min(n, k)
    return n


def cpu_count(sys_root=SYS_CGROUP, proc_root=PROC):
    """CPUs this process may use: affinity mask, then a cgroup CPU quota if lower."""
    n = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    q = cgroup_cpus(sys_root, proc_root)
    return max(1, min(n, q) if q else n)


def _meminfo(proc_root=PROC):
    out = {}
    for line in (_read(os.path.join(proc_root, "meminfo")) or "").splitlines():
        k, _, v = line.partition(":")
        n = _int(v.split()[0]) if v.split() else None
        if n is not None:
            out[k] = n * 1024
    return out


def memory(sys_root=SYS_CGROUP, proc_root=PROC, system=None):
    """(total, available) bytes for this process; either is None when unknown."""
    if (system or platform.system()) == "Darwin":
        total = int(subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True).stdout)
        vm = subprocess.run(["vm_stat"], capture_output=True, text=True).stdout
        page = int(re.search(r"page size of (\d+)", vm)[1])
        pages = {k.strip(): int(v.strip(" .")) for k, v in re.findall(r"^([^:\n]+):\s+(\d+)\.?$", vm, re.M)}
        avail = page * sum(pages.get(k, 0) for k in ("Pages free", "Pages inactive", "Pages speculative", "Pages purgeable"))
        return total, min(total, avail)
    mi = _meminfo(proc_root)
    total = mi.get("MemTotal")
    avail = mi.get("MemAvailable", mi.get("MemFree"))
    lim, cg = cgroup_memory(sys_root, proc_root)
    if lim is not None:
        total = lim if total is None else min(total, lim)
    if cg is not None:
        avail = cg if avail is None else min(avail, cg)
    return total, avail


def disk_in_ram(path, proc_root=PROC):
    """True if `path` is on tmpfs/ramfs (Linux): files written there use memory."""
    mounts = _read(os.path.join(proc_root, "self/mounts")) or _read(os.path.join(proc_root, "mounts"))
    if not mounts:
        return False
    p = os.path.realpath(path)
    best, fs = "", None
    for line in mounts.splitlines():
        f = line.split()
        if len(f) < 3:
            continue
        mnt = f[1].replace("\\040", " ")
        inside = p == mnt or p.startswith(mnt.rstrip("/") + "/")
        if inside and len(mnt) >= len(best):
            best, fs = mnt, f[2]
    return fs in RAM_FS


@dataclass
class Machine:
    cpus: int
    mem_total: int           # bytes, or None (unknown)
    mem_avail: int           # bytes, or None (unknown); 0 is "none available"
    disk_free: int
    disk_in_ram: bool = False

    def __str__(self):
        g = lambda b: "?" if b is None else f"{b / GB:.1f}"
        return (f"{self.cpus} CPUs, {g(self.mem_avail)} of {g(self.mem_total)} GB memory available, "
                f"{self.disk_free / GB:.0f} GB free disk" + (" (tmpfs: in RAM)" if self.disk_in_ram else ""))


def machine(work_dir=".", memory_budget=None, disk_budget=None, sys_root=SYS_CGROUP, proc_root=PROC,
            system=None):
    """This machine's resources; a budget (bytes) caps what is reported available.
    Memory that cannot be read is reported as None (unknown). sys_root / proc_root /
    system: for tests (fake trees)."""
    try:
        total, avail = memory(sys_root, proc_root, system)
    except Exception:
        total = avail = None
    if memory_budget:
        avail = memory_budget if avail is None else min(avail, memory_budget)
    os.makedirs(work_dir, exist_ok=True)
    free = shutil.disk_usage(work_dir).free
    if disk_budget:
        free = min(free, disk_budget)
    return Machine(cpu_count(sys_root, proc_root), total, avail, free, disk_in_ram(work_dir, proc_root))


def _want(tiers, vars_=None):
    from .build import ARCO
    vars_ = list(vars_ or (tiers if isinstance(tiers, dict) else ARCO))
    return {v: list(tiers.get(v, []) if isinstance(tiers, dict) else tiers) for v in vars_}


def _product_bytes(t, days):
    return BPV.get(int(t), 3.0) * VALUES_PER_DAY / 8 * days


def unit_shape(tiers, vars_=None, days=31):
    """(variables, products, estimated month output bytes) for a unit's tiers/vars."""
    want = _want(tiers, vars_)
    n_prod = sum(len(t) for t in want.values())
    out = sum(_product_bytes(t, days) for ts in want.values() for t in ts)
    return len(want), n_prod, out


def largest_product(tiers, vars_=None, days=31):
    """Estimated bytes of the unit's largest product (one variable and tier)."""
    return max((_product_bytes(t, days) for ts in _want(tiers, vars_).values() for t in ts), default=0.0)


@dataclass
class Plan:
    strategy: str
    workers: int
    est_peak: float          # bytes, whole build
    est_disk: float          # bytes in the work dir for this unit
    why: str
    notes: list = field(default_factory=list)
    encoder: str = "numba"
    mem_ok: bool = True      # est_peak within usable memory (known)
    disk_ok: bool = True     # est_disk within free disk

    def __str__(self):
        s = (f"strategy {self.strategy}, {self.workers} encode process{'es' if self.workers != 1 else ''}"
             f" ({self.encoder}), est. peak {self.est_peak / GB:.1f} GB RAM, {self.est_disk / GB:.1f} GB disk: {self.why}")
        return s + "".join(f"; {n}" for n in self.notes)


def encoder_setting():
    """(encoder, threads per encode process) builds started now would use."""
    try:
        from . import backend
        enc = backend.encoder()
    except Exception:                    # rust asked for but unusable: the build will refuse
        enc = os.environ.get("NEVE_ENCODER", "numba").strip().lower() or "numba"
    try:
        threads = max(1, int(os.environ.get("NEVE_ENCODE_THREADS", "1")))
    except ValueError:
        threads = 1
    return enc, (threads if enc == "rust" else 1)


def proc_gb(strategy, encoder="numba", threads=1):
    """One encode process at its peak."""
    if encoder != "rust":
        return MICRO_PROC_GB if strategy == "micro" else PROC_GB
    held = 2 if threads > 1 else 1                       # decoded tiers in RAM
    inp = 0 if strategy == "micro" else 1                # micro: input read through a memmap
    return RUST_PROC_GB + (held + inp) * DAY_GB + threads * RUST_THREAD_GB


def parent_gb(strategy, n_vars, out_bytes):
    if strategy == "micro":
        return MICRO_PARENT_GB
    p = PARENT_BASE_GB + DAY_COPIES * n_vars * DAY_GB
    return p + (OUT_FACTOR * out_bytes / GB if strategy == "normal" else 0.0)


def peak_gb(strategy, workers, n_vars, out_bytes, encoder="numba", threads=1):
    return parent_gb(strategy, n_vars, out_bytes) + workers * proc_gb(strategy, encoder, threads)


def disk_bytes(strategy, out_bytes, largest, months_in_flight=2, encoder="numba"):
    """Peak bytes in the work dir: this month's output plus the months still being sent;
    spilling adds the largest product (spill and pack both on disk while it is
    assembled); micro adds two staged days and, with the Python encoder, the decoded
    memmap."""
    d = out_bytes * months_in_flight
    if strategy != "normal":
        d += largest
    if strategy == "micro":
        d += (2 if encoder == "rust" else 3) * DAY_GB * GB
    return d


def choose(m, tiers, vars_=None, days=31, workers=None, strategy=None, months_in_flight=2,
           encoder=None, threads=None):
    """Pick strategy and encode processes for one unit on machine m.
    workers / strategy: explicit choices, kept as given (strategy None or "auto": pick).
    months_in_flight: the worker sends one month while it builds the next.
    encoder / threads: the encoder and its threads per process (default: what
    NEVE_ENCODER / set_encoder and NEVE_ENCODE_THREADS say now).

    Unknown memory (None) is never taken as plenty: normal is not picked and the plan
    assumes half the total memory (or UNKNOWN_GB if that is unknown too). Plan.mem_ok /
    disk_ok say whether the estimates fit; a caller may wait instead of building."""
    enc0, th0 = encoder_setting()
    encoder = encoder or enc0
    threads = max(1, threads or (th0 if encoder == enc0 else 1)) if encoder == "rust" else 1
    n_vars, n_prod, out = unit_shape(tiers, vars_, days)
    big = largest_product(tiers, vars_, days)
    notes = []
    unknown = m.mem_avail is None
    if unknown:
        if m.mem_total:
            avail = m.mem_total * UNKNOWN_FRACTION
            notes.append(f"WARNING available memory unknown: planning for {UNKNOWN_FRACTION:g} of "
                         f"{m.mem_total / GB:.1f} GB total, month not held in RAM")
        else:
            avail = UNKNOWN_GB * GB
            notes.append(f"WARNING memory unknown: planning for {UNKNOWN_GB:g} GB, month not held in RAM")
    else:
        avail = max(0, m.mem_avail)
    mem = avail * MEM_USE / GB
    jobs = max(1, min(m.cpus // threads, n_vars))   # one job per variable per day: more are idle

    def disk(s):
        return disk_bytes(s, out, big, months_in_flight, encoder)

    def ram_disk(s):                    # tmpfs: what goes to the work dir takes memory too
        return disk(s) / GB if m.disk_in_ram else 0.0

    def fit(s):
        if s == "micro":
            return 1
        if s == "normal" and unknown:
            return 0
        room = mem - parent_gb(s, n_vars, out) - ram_disk(s)
        return max(0, min(jobs, int(room // proc_gb(s, encoder, threads))))

    if strategy in (None, "auto"):
        w_norm, w_low = fit("normal"), fit("low-memory")
        spill_disk_ok = disk("low-memory") <= m.disk_free
        if w_norm >= 1 and (w_norm >= w_low or not spill_disk_ok):
            strategy, why = "normal", (f"month held in RAM (est. {parent_gb('normal', n_vars, out):.1f} GB parent) "
                                       f"fits next to {w_norm} processes in {mem:.1f} GB usable")
            if w_norm < w_low:
                why += (f"; spilling would allow {w_low} but needs ~{disk('low-memory') / GB:.1f} GB disk, "
                        f"{m.disk_free / GB:.1f} GB free")
        elif w_low >= 1:
            strategy, why = "low-memory", (
                f"holding the month in RAM ({OUT_FACTOR:g} x {out / GB:.1f} GB output) "
                + ("is not planned for with memory unknown" if unknown else
                   f"would leave room for only {w_norm} processes" if w_norm else "does not fit")
                + f"; spilling to disk allows {w_low} in {mem:.1f} GB usable")
        else:
            strategy, why = "micro", (f"{mem:.1f} GB usable is too little for even one process next to "
                                      f"a day of {n_vars} variables in RAM ({parent_gb('low-memory', n_vars, out):.1f} GB)")
    else:
        if strategy not in STRATEGIES:
            raise ValueError(f"unknown strategy {strategy!r} (one of {', '.join(STRATEGIES)})")
        why = "strategy given explicitly"
    if workers:
        if strategy == "micro" and workers != 1:
            notes.append(f"micro uses 1 encode process (asked for {workers})")
            workers = 1
        else:
            why += f"; {workers} process{'es' if workers != 1 else ''} given explicitly"
    else:
        workers = 1 if strategy == "micro" else max(1, fit(strategy))
    if encoder == "rust":
        why += f"; Rust encoder, {threads} thread{'s' if threads != 1 else ''} per process"
    est = peak_gb(strategy, workers, n_vars, out, encoder, threads) * GB + ram_disk(strategy) * GB
    mem_ok = est <= avail * MEM_USE
    if not mem_ok:
        notes.append(f"WARNING est. peak {est / GB:.1f} GB exceeds {mem:.1f} GB usable")
    d = disk(strategy)
    disk_ok = d <= m.disk_free
    if not disk_ok:
        notes.append(f"WARNING needs ~{d / GB:.1f} GB disk, {m.disk_free / GB:.1f} GB free")
    if m.disk_in_ram:
        notes.append(f"work dir is on tmpfs: its ~{d / GB:.1f} GB count as memory")
    return Plan(strategy, workers, est, d, f"{n_vars} vars, {n_prod} products, ~{out / GB:.1f} GB output; " + why,
                notes, encoder, mem_ok, disk_ok)
