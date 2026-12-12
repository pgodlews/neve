"""neve.hw on fake /sys/fs/cgroup and /proc trees: the process's own cgroup and every
level above it, the tightest limit wins; unknown memory is None, 0 available is 0."""
import os, pathlib, sys
import pytest
sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "src"))
from neve import hw

G = 1 << 30


def tree(tmp_path, cgroup, files, meminfo=None, mounts=None):
    """A fake (sys_root, proc_root): `files` maps paths under the cgroup root to contents."""
    sys_root, proc = tmp_path / "sys", tmp_path / "proc"
    sys_root.mkdir(parents=True)
    (proc / "self").mkdir(parents=True)
    if cgroup is not None:
        (proc / "self" / "cgroup").write_text(cgroup)
    if meminfo is not None:
        (proc / "meminfo").write_text(meminfo)
    if mounts is not None:
        (proc / "self" / "mounts").write_text(mounts)
    for rel, text in files.items():
        p = sys_root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(str(text))
    return str(sys_root), str(proc)


MEMINFO = f"MemTotal:       {64 * G // 1024} kB\nMemFree:  {10 * G // 1024} kB\nMemAvailable:   {40 * G // 1024} kB\n"


def test_v2_nested_cgroup_tightest_level_wins(tmp_path):
    """systemd service in a slice: root has no limits; the slice's memory is nearly used
    up, the service sets memory.max, memory.high and cpu.max."""
    s, p = tree(tmp_path, "0::/system.slice/neve.service\n", {
        "cgroup.controllers": "cpu memory",
        "system.slice/memory.max": 8 * G, "system.slice/memory.current": 7 * G,
        "system.slice/memory.stat": "anon 1\ninactive_file 0\n",
        "system.slice/cpu.max": "max 100000",
        "system.slice/neve.service/memory.max": 4 * G,
        "system.slice/neve.service/memory.high": 3 * G,
        "system.slice/neve.service/memory.current": 1 * G,
        "system.slice/neve.service/memory.stat": f"anon 5\ninactive_file {G // 2}\n",
        "system.slice/neve.service/cpu.max": "250000 100000",
    }, MEMINFO)
    assert hw.cgroup_memory(s, p) == (3 * G, 1 * G)          # limit from memory.high; room from the slice
    assert hw.memory(s, p, system="Linux") == (3 * G, 1 * G)
    assert hw.cgroup_cpus(s, p) == 2
    assert hw.cpu_count(s, p) == min(2, len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity")
                                     else os.cpu_count())
    m = hw.machine(tmp_path, sys_root=s, proc_root=p, system="Linux")
    assert (m.mem_total, m.mem_avail) == (3 * G, 1 * G)


def test_v2_root_only_limits_still_read(tmp_path):
    """cgroup namespace (container): /proc/self/cgroup says 0::/ and the limits are at the root."""
    s, p = tree(tmp_path, "0::/\n", {"memory.max": 6 * G, "memory.current": 2 * G,
                                      "memory.stat": "inactive_file 0\n", "cpu.max": "300000 100000"}, MEMINFO)
    assert hw.memory(s, p, system="Linux") == (6 * G, 4 * G)
    assert hw.cgroup_cpus(s, p) == 3


def test_v2_host_path_missing_in_container_falls_back_to_root(tmp_path):
    s, p = tree(tmp_path, "0::/docker/abc123\n", {"memory.max": 6 * G, "memory.current": 1 * G}, MEMINFO)
    assert hw.cgroup_memory(s, p) == (6 * G, 5 * G)


def test_memory_pressure_is_zero_not_unknown(tmp_path):
    """usage above the limit: nothing available (0), and the plan says it does not fit."""
    s, p = tree(tmp_path, "0::/w\n", {"w/memory.max": 4 * G, "w/memory.current": 5 * G,
                                      "w/memory.stat": "inactive_file 0\n"}, MEMINFO)
    assert hw.memory(s, p, system="Linux") == (4 * G, 0)
    m = hw.machine(tmp_path, sys_root=s, proc_root=p, system="Linux")
    assert m.mem_avail == 0
    plan = hw.choose(m, {"t2m": [2, 4], "u10": [2, 4]})
    assert plan.strategy == "micro" and plan.workers == 1 and not plan.mem_ok


def test_v1_nested_cgroup(tmp_path):
    s, p = tree(tmp_path, "5:memory:/docker/abc\n4:cpu,cpuacct:/docker/abc\n1:name=systemd:/docker/abc\n", {
        "memory/memory.limit_in_bytes": 9223372036854771712,      # v1 "unlimited"
        "memory/memory.usage_in_bytes": 30 * G,
        "memory/docker/memory.limit_in_bytes": 16 * G,
        "memory/docker/memory.usage_in_bytes": 10 * G,
        "memory/docker/memory.stat": f"total_inactive_file {G}\n",
        "memory/docker/abc/memory.limit_in_bytes": 12 * G,
        "memory/docker/abc/memory.usage_in_bytes": 4 * G,
        "memory/docker/abc/memory.stat": f"cache 1\ntotal_inactive_file {2 * G}\n",
        "cpu,cpuacct/cpu.cfs_quota_us": -1, "cpu,cpuacct/cpu.cfs_period_us": 100000,
        "cpu,cpuacct/docker/abc/cpu.cfs_quota_us": 150000, "cpu,cpuacct/docker/abc/cpu.cfs_period_us": 100000,
    }, MEMINFO)
    # abc: 12 - 4 + 2 = 10 G; docker: 16 - 10 + 1 = 7 G (tighter); limit: 12 G
    assert hw.cgroup_memory(s, p) == (12 * G, 7 * G)
    assert hw.memory(s, p, system="Linux") == (12 * G, 7 * G)
    assert hw.cgroup_cpus(s, p) == 1


def test_no_cgroup_limits_use_meminfo(tmp_path):
    s, p = tree(tmp_path, "0::/user.slice\n", {"cgroup.controllers": "memory", "user.slice/memory.max": "max",
                                                "memory.max": "max"}, MEMINFO)
    assert hw.cgroup_memory(s, p) == (None, None)
    assert hw.memory(s, p, system="Linux") == (64 * G, 40 * G)
    assert hw.cgroup_cpus(s, p) is None


def test_unknown_memory_is_none_and_plans_safely(tmp_path):
    s, p = tree(tmp_path, None, {})                            # no /proc/meminfo, no cgroups
    assert hw.memory(s, p, system="Linux") == (None, None)
    m = hw.machine(tmp_path, sys_root=s, proc_root=p, system="Linux")
    assert m.mem_avail is None and m.mem_total is None and "?" in str(m)
    plan = hw.choose(m, {v: [2, 4] for v in ("t2m", "u10", "v10", "msl")})
    assert plan.strategy != "normal" and "memory unknown" in str(plan)
    m = hw.machine(tmp_path, memory_budget=3 * G, sys_root=s, proc_root=p, system="Linux")   # a budget is known memory
    assert m.mem_avail == 3 * G
    # unreadable memory: None too, not 0
    def boom(*a, **k):
        raise OSError("no vm_stat")
    orig = hw.memory
    hw.memory = boom
    try:
        assert hw.machine(tmp_path, sys_root=s, proc_root=p, system="Linux").mem_avail is None
    finally:
        hw.memory = orig


def test_tmpfs_work_dir_is_detected(tmp_path):
    work = tmp_path / "work"
    work.mkdir()
    real = os.path.realpath(work)
    s, p = tree(tmp_path, None, {}, MEMINFO, mounts=(
        "/dev/sda1 / ext4 rw 0 0\n"
        f"tmpfs {os.path.dirname(real)} tmpfs rw,nosuid 0 0\n"))
    assert hw.disk_in_ram(work, p)
    assert hw.machine(work, sys_root=s, proc_root=p, system="Linux").disk_in_ram
    s2, p2 = tree(tmp_path / "b", None, {}, MEMINFO, mounts=(
        f"tmpfs {os.path.dirname(real)} tmpfs rw 0 0\n/dev/sdb1 {real} ext4 rw 0 0\n"))
    assert not hw.disk_in_ram(work, p2)                      # a disk mounted inside the tmpfs
