"""Build strategies (normal, low-memory, micro) give bit-identical packs and the same
manifest content hash; hardware-aware choice of strategy and processes."""
import hashlib, json, os, pathlib, sys
import numpy as np
import pytest
sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "src"))
from neve import backend, build, hw, pack


class FakeSource:
    """Deterministic synthetic ARCO stand-in: a (24, 721, 1440) float32 day per (var, date)."""
    final_until = t5_until = np.datetime64("2100-01-01")

    def __init__(self):
        self.calls = []

    def _field(self, var, date):
        r = np.random.default_rng(sum(map(ord, var + date)))
        y = np.linspace(0, 3, pack.NY)[:, None]; x = np.linspace(0, 6, pack.NX)[None, :]
        if var == "tp":
            w = np.stack([np.maximum(0, np.sin(3 * x + h / 4) * np.cos(2 * y) - 0.3) for h in range(24)])
            return (w * 2e-3 + (w > 0) * r.random(w.shape) * 1e-4).astype(np.float32)
        base = 270 + 20 * np.cos(y) + 5 * np.sin(x)
        a = np.stack([base + h * 0.1 + r.normal(0, 0.2, base.shape) for h in range(24)]).astype(np.float32)
        if var == "sst":
            a[:, 200:330, 300:520] = np.nan
            a[:, :, 1400:] = np.nan
        return a

    def day(self, var, date, out=None):
        self.calls.append((var, date, out is not None))
        a = self._field(var, date)
        if out is None:
            return a
        for i in range(24):
            out[i] = a[i]
        return out

    def product(self, date):
        return "era5"


TIERS = {"t2m": [0, 2], "sst": [2], "tp": [2]}


@pytest.fixture(scope="module")
def builds(tmp_path_factory):
    out = {}
    for s, w in (("normal", 2), ("low-memory", 2), ("micro", 3)):
        d = tmp_path_factory.mktemp(s)
        src = FakeSource()
        m, mp = build.build_month("2001-02.x", d, TIERS, list(TIERS), days=2, workers=w,
                                  label=s, strategy=s, source=src, log=lambda *_: None)
        out[s] = (d, m, src)
    return out


def test_strategies_bit_identical(builds):
    d0, m0, _ = builds["normal"]
    assert [f["path"] for f in m0["files"]] == ["tier0/t2m/2001/2001-02.e5c", "tier2/t2m/2001/2001-02.e5c",
                                                "tier2/sst/2001/2001-02.e5c", "tier2/tp/2001/2001-02.e5c"]
    for s in ("low-memory", "micro"):
        d, m, _ = builds[s]
        assert m["content_sha256"] == m0["content_sha256"], s
        assert m["files"] == m0["files"], s                      # paths, sizes, SHA-256 of every pack
        for f in m0["files"]:
            assert (d / f["path"]).read_bytes() == (d0 / f["path"]).read_bytes()
        assert m["days"] == m0["days"], s                        # every row, in the same order
        assert m["worker"]["strategy"] == s
        assert not (d / ".build").exists()                       # spill / staging removed
    assert builds["micro"][1]["worker"]["processes"] == 1


def test_strategies_match_the_reference_encoder(builds):
    """The tile-by-tile checks give what the whole-day code gave: same hashes and worst error."""
    d0, m0, src = builds["normal"]
    x = src._field("sst", "2001-02-01")
    r = build.encode_day("sst", x, (2,))[2]
    row = next(r_ for r_ in m0["days"] if r_["var"] == "sst" and r_["date"] == "2001-02-01")
    assert row["encoded_sha256"] == r["encoded_sha256"] and row["decoded_sha256"] == r["decoded_sha256"]
    assert row["source_sha256"] == build.sha(x.astype("<f4").tobytes())
    y, _, _ = pack.Pack(str(d0 / "tier2/sst/2001/2001-02.e5c")).read(days=[0])
    m = ~np.isnan(x)
    worst = np.abs(y[m].astype(np.float64) - x[m].astype(np.float64)).max() / 0.1
    assert row["max_err_over_eb"] == float(worst)
    assert build.sha(np.ascontiguousarray(y, "<f4").tobytes()) == row["decoded_sha256"]


def test_micro_stages_to_disk(builds):
    _, _, src = builds["micro"]
    assert src.calls and all(staged for _, _, staged in src.calls)
    _, _, src = builds["normal"]
    assert not any(staged for _, _, staged in src.calls)


def test_encode_day_from_npy_and_memmap(tmp_path):
    x = FakeSource()._field("t2m", "2001-01-01")
    p = tmp_path / "x.npy"; np.save(p, x)
    a = build.encode_day("t2m", x, (0,))[0]
    b = build.encode_day("t2m", str(p), (0,), dec_dir=str(tmp_path))[0]
    assert a == b
    assert list(tmp_path.iterdir()) == [p]                       # decoded memmap removed
    assert build.sha_npy(p) == build.sha_array(x) == build.sha(x.tobytes())


def test_spill_store_round_trip(tmp_path):
    s = build.BlobStore(tmp_path / "sp")
    days = [[bytes([d, t]) * (t + 1) for t in range(5)] for d in range(3)]
    for d in days:
        s.add(("t2m", 2), d)
    got = s.days(("t2m", 2))
    assert len(got) == 3 and [list(day) for day in got] == days and got[2][4] == days[2][4]
    got.close(); s.drop(("t2m", 2))
    assert not list((tmp_path / "sp").iterdir())


# --- choosing a strategy ----------------------------------------------------------

MAIN = {v: [2, 4] for v in build.ARCO if v not in ("tp", "sp", "tcc")}     # the running main pass


def M(cpus, gb, disk_gb=500):
    return hw.Machine(cpus, int(gb * 1e9), int(gb * 1e9 * 0.95), int(disk_gb * 1e9))


def test_choose_main_pass_on_observed_machines():
    # 4 vCPU / 32 GB: holding the month in RAM was OOM-killed -> spill to disk
    p = hw.choose(M(4, 32), MAIN)
    assert p.strategy == "low-memory" and p.workers == 4 and p.est_peak < 32e9 * 0.95
    # 8 vCPU / 64 GB was stable with the month in RAM
    p = hw.choose(M(8, 64), MAIN)
    assert p.strategy == "normal" and p.workers == 8
    # 2 GB: one process, everything staged on disk
    p = hw.choose(M(4, 2), MAIN)
    assert p.strategy == "micro" and p.workers == 1 and p.est_peak < 2e9


def test_choose_never_more_processes_than_variables_or_cpus():
    assert hw.choose(M(64, 512), {"tcc": [0, 2, 4]}, ["tcc"]).workers == 1
    assert hw.choose(M(3, 512), MAIN).workers == 3


def test_choose_explicit_overrides():
    p = hw.choose(M(4, 32), MAIN, workers=2, strategy="normal")
    assert (p.strategy, p.workers) == ("normal", 2) and "WARNING" in str(p)   # told, but warned
    p = hw.choose(M(16, 256), MAIN, strategy="micro", workers=8)
    assert (p.strategy, p.workers) == ("micro", 1)
    p = hw.choose(M(16, 256, disk_gb=1), MAIN)
    assert "WARNING needs" in str(p)
    with pytest.raises(ValueError):
        hw.choose(M(4, 32), MAIN, strategy="fast")


def test_parse_size_and_machine(tmp_path):
    assert hw.parse_size("2G") == 2 << 30 and hw.parse_size("512m") == 512 << 20
    assert hw.parse_size("1.5GiB") == int(1.5 * (1 << 30)) and hw.parse_size("1000") == 1000
    with pytest.raises(ValueError):
        hw.parse_size("lots")
    m = hw.machine(tmp_path, memory_budget=hw.parse_size("2G"), disk_budget=10 ** 9)
    assert m.cpus >= 1 and 0 < m.mem_avail <= 2 << 30 and m.disk_free <= 10 ** 9 and m.mem_total > 0


def test_choose_with_unknown_memory():
    """Unknown memory (None) is never taken as plenty; 0 available means none."""
    p = hw.choose(hw.Machine(6, None, None, int(1e12)), MAIN)
    assert p.strategy == "micro" and p.workers == 1 and "memory unknown" in str(p)
    p = hw.choose(hw.Machine(6, int(24e9), None, int(1e12)), MAIN)     # total known: half of it
    assert p.strategy == "low-memory" and 1 <= p.workers < 6 and "memory unknown" in str(p)
    p = hw.choose(hw.Machine(8, int(4e9), 0, int(1e11)), {v: [2, 4] for v in build.ARCO})
    assert p.strategy == "micro" and p.workers == 1 and not p.mem_ok and "WARNING est. peak" in str(p)
    assert hw.choose(hw.Machine(6, None, None, int(1e12)), MAIN, strategy="normal").strategy == "normal"



# --- disk and encoder in the cost model ---------------------------------------------

def test_disk_estimate_budgets_pack_assembly():
    """Spilling keeps a product's spill file until its pack is written and checked: the
    largest product is on disk twice (Codex #14: 1 product, 28 days, 150 MB free)."""
    out = hw.unit_shape([2], ["t2m"], 28)[2]
    p = hw.choose(hw.Machine(1, 10 ** 10, 10 ** 10, 150_000_000), [2], ["t2m"], 28,
                  strategy="low-memory", months_in_flight=1)
    assert p.est_disk >= 2 * out and not p.disk_ok and "WARNING needs" in str(p)
    p = hw.choose(hw.Machine(1, 10 ** 10, 10 ** 10, 150_000_000), [2], ["t2m"], 28,
                  strategy="normal", months_in_flight=1)
    assert p.est_disk == out and p.disk_ok
    # micro adds its staging: two staged days, plus the decoded memmap with the Python encoder
    m = hw.Machine(1, 10 ** 10, 10 ** 10, 10 ** 12)
    lo = hw.choose(m, [2], ["t2m"], 28, strategy="low-memory", months_in_flight=1).est_disk
    assert hw.choose(m, [2], ["t2m"], 28, strategy="micro", months_in_flight=1, encoder="numba").est_disk \
        == pytest.approx(lo + 3 * hw.DAY_GB * hw.GB)
    assert hw.choose(m, [2], ["t2m"], 28, strategy="micro", months_in_flight=1, encoder="rust").est_disk \
        == pytest.approx(lo + 2 * hw.DAY_GB * hw.GB)


def test_choose_keeps_the_month_in_ram_when_spilling_would_not_fit_the_disk():
    need_normal = hw.disk_bytes("normal", hw.unit_shape(MAIN)[2], hw.largest_product(MAIN), 2)
    need_low = hw.disk_bytes("low-memory", hw.unit_shape(MAIN)[2], hw.largest_product(MAIN), 2)
    disk_gb = (need_normal + need_low) / 2 / 1e9            # enough for normal, not for spilling
    p = hw.choose(M(8, 56), MAIN)
    assert (p.strategy, p.workers) == ("low-memory", 8)     # plenty of disk: spill, 8 processes
    p = hw.choose(M(8, 56, disk_gb=disk_gb), MAIN)
    assert (p.strategy, p.workers) == ("normal", 4) and p.disk_ok and "needs" in p.why
    p = hw.choose(M(4, 32, disk_gb=disk_gb / 10), MAIN)       # nothing fits: warned, flagged
    assert not p.disk_ok and "WARNING needs" in str(p)


def test_choose_counts_tmpfs_work_dir_as_memory():
    m = M(8, 32)
    on_disk = hw.choose(m, MAIN, strategy="low-memory")
    in_ram = hw.choose(hw.Machine(m.cpus, m.mem_total, m.mem_avail, m.disk_free, disk_in_ram=True), MAIN,
                       strategy="low-memory")
    n_vars, _, out = hw.unit_shape(MAIN)
    assert in_ram.est_peak == pytest.approx(hw.peak_gb("low-memory", in_ram.workers, n_vars, out) * hw.GB
                                            + in_ram.est_disk)
    assert in_ram.workers < on_disk.workers and "tmpfs" in str(in_ram)


def test_choose_models_the_rust_encoder():
    """Rust: no numba in the process, decoded tier(s) held in RAM (two with threads > 1);
    threads per process limit the processes; micro with Rust still plans under 2 GB."""
    assert hw.proc_gb("low-memory", "rust", 1) < hw.proc_gb("low-memory", "numba")
    assert hw.proc_gb("micro", "rust", 4) > hw.proc_gb("micro", "rust", 1) > hw.RUST_PROC_GB + hw.DAY_GB - 1e-9
    p = hw.choose(M(16, 256), MAIN, encoder="rust", threads=4)
    assert p.workers == 4 and p.encoder == "rust" and "4 threads" in p.why
    p = hw.choose(M(4, 2), MAIN, encoder="rust", threads=1)
    assert p.strategy == "micro" and p.est_peak < 2e9
    p = hw.choose(M(4, 2), MAIN, encoder="rust", threads=8)
    assert p.strategy == "micro" and p.est_peak < 2e9


def test_choose_reads_the_encoder_setting(monkeypatch):
    monkeypatch.setattr(hw, "encoder_setting", lambda: ("rust", 3))
    p = hw.choose(M(12, 256), MAIN)
    assert (p.encoder, p.workers) == ("rust", 4)


# --- retries, spill files and encoder choice in the month build ---------------------

class Constant:
    """Full-grid days of 270 + day-of-month K (as in the review's reproduction)."""
    final_until = t5_until = np.datetime64("2100-01-01")

    def day(self, var, date, out=None):
        if out is None:
            out = np.empty((24, pack.NY, pack.NX), np.float32)
        out.fill(270 + int(date[-2:]))
        return out

    def product(self, date):
        return "era5"


def _rust_ok():
    return backend.rust_encoder_problem() is None


ENCODERS = ["numba", pytest.param("rust", marks=pytest.mark.skipif(not _rust_ok(), reason="no Rust encoder"))]


@pytest.fixture
def encoder_env(monkeypatch):
    monkeypatch.delenv("NEVE_ENCODER", raising=False)
    yield
    backend.set_encoder(None)


@pytest.mark.parametrize("encoder", ENCODERS)
def test_retry_after_a_crash_ignores_stale_spill(tmp_path, encoder, encoder_env, monkeypatch):
    """Codex #1 / Antigravity B5: a crashed run left spill files (one day of 300 K blobs,
    the same length as the new ones) and other files in the scratch folder. A retry
    must neither append to nor read them, nor delete what it did not make; low-memory
    and micro must equal normal byte for byte."""
    monkeypatch.setenv("NEVE_ENCODER", encoder)          # spawned encode processes inherit it
    n = 2
    ref = tmp_path / "normal"
    m0, _ = build.build_month("2015-02", ref, [2], ["t2m"], days=n, workers=1, strategy="normal",
                              source=Constant(), log=lambda *a: None)
    stale = build.encode_day("t2m", np.full((24, pack.NY, pack.NX), 300, np.float32), [2])[2]["blobs"]
    new = build.encode_day("t2m", np.full((24, pack.NY, pack.NX), 271, np.float32), [2])[2]["blobs"]
    assert list(map(len, stale)) == list(map(len, new))     # same lengths: only the bytes differ
    for s in ("low-memory", "micro"):
        out = tmp_path / s
        old = out / ".build"
        for spill in (old / "spill", old / f"2015-02.leftover" / "spill"):
            st = build.BlobStore(spill)
            st.add(("t2m", 2), stale)
        sentinel = old / "other.txt"
        sentinel.write_text("not the build's")
        before = sorted(p.relative_to(old) for p in old.rglob("*"))
        m, _ = build.build_month("2015-02", out, [2], ["t2m"], days=n, workers=1, strategy=s,
                                 source=Constant(), log=lambda *a: None)
        rel = m0["files"][0]["path"]
        assert (out / rel).read_bytes() == (ref / rel).read_bytes(), s
        assert m["files"] == m0["files"] and m["content_sha256"] == m0["content_sha256"], s
        y = pack.Pack(str(out / rel), backend="numba")
        assert y.tile(0, 0).flat[0] == 271 and y.tile(n - 1, 255).flat[-1] == 270 + n
        assert sorted(p.relative_to(old) for p in old.rglob("*")) == before, s   # nothing more, nothing less
        assert m["worker"]["encoder"] == encoder


def test_build_month_makes_and_removes_only_its_own_scratch(tmp_path, encoder_env):
    scratch = tmp_path / "scratch"
    seen = []
    real = build.BlobStore.add

    def add(self, key, blobs):
        seen.append(self.dir.parent)
        return real(self, key, blobs)

    import unittest.mock as um
    with um.patch.object(build.BlobStore, "add", add):
        build.build_month("2015-02", tmp_path / "o", [2], ["t2m"], days=1, workers=1, strategy="low-memory",
                          source=Constant(), scratch=scratch, log=lambda *a: None)
    run = seen[0]
    assert run.parent == scratch and run.name.startswith("2015-02.")
    assert not scratch.exists()                              # made by this build, left empty: removed
    scratch.mkdir()
    build.build_month("2015-02", tmp_path / "o", [2], ["t2m"], days=1, workers=1, strategy="micro",
                      source=Constant(), scratch=scratch, log=lambda *a: None)
    assert scratch.is_dir() and not list(scratch.iterdir())  # given, so kept; its run folder gone


def test_spill_files_are_exclusive(tmp_path):
    sp = tmp_path / "sp"
    sp.mkdir()
    (sp / "t2m.t2.spill").write_bytes(b"OLD_RUN")
    s = build.BlobStore(sp)
    with pytest.raises(FileExistsError):
        s.add(("t2m", 2), [b"NEW"])
    s.add(("u10", 2), [b"a", b"bc"])
    with open(sp / "u10.t2.spill", "ab") as f:              # changed under the store
        f.write(b"x")
    with pytest.raises(RuntimeError, match="spill file"):
        s.add(("u10", 2), [b"d"])


def test_pack_is_checked_against_the_encoder_hashes(tmp_path, encoder_env):
    """Bytes that reach a pack but are not what the encoder returned for that day (any
    stale or mixed-up source) fail the build, even though the pack itself verifies."""
    real = build.BlobStore.add
    first = {}

    def add(self, key, blobs):                              # every day gets day 1's blobs
        return real(self, key, first.setdefault(key, blobs))

    import unittest.mock as um
    with um.patch.object(build.BlobStore, "add", add), pytest.raises(RuntimeError, match="differ from what was encoded"):
        build.build_month("2015-02", tmp_path, [2], ["t2m"], days=2, workers=1, strategy="normal",
                          source=Constant(), log=lambda *a: None)
    assert not list(tmp_path.rglob("*.e5c")) and not list(tmp_path.rglob("*.json"))   # pack removed, no manifest


@pytest.mark.skipif(not _rust_ok(), reason="no Rust encoder")
def test_set_encoder_reaches_the_encode_processes(tmp_path, encoder_env):
    """Codex #10: set_encoder("rust") in the parent (no NEVE_ENCODER) must be what the
    spawned encode processes use; the manifest says so, with library versions, outside
    the content hash."""
    backend.set_encoder("rust")
    logs = []
    m, _ = build.build_month("2015-02", tmp_path / "r", [2], ["t2m"], days=1, workers=1, strategy="micro",
                             source=Constant(), log=logs.append)
    w = m["worker"]
    assert w["encoder"] == "rust" and w["neve_rs"] == backend.neve_rs().__version__
    assert w["zstd"]["neve_rs"] == backend.neve_rs().zstd_version() and "pyzstd" in w["zstd"]
    assert w["encode_threads"] >= 1 and w["strategy"] == "micro" and w["processes"] == 1
    assert any("encoder rust" in str(x) for x in logs)
    backend.set_encoder("numba")
    n, _ = build.build_month("2015-02", tmp_path / "n", [2], ["t2m"], days=1, workers=1, strategy="normal",
                             source=Constant(), log=lambda *a: None)
    assert n["worker"]["encoder"] == "numba" and "neve_rs" not in n["worker"]
    assert n["content_sha256"] == m["content_sha256"] and n["files"] == m["files"] and n["days"] == m["days"]


@pytest.mark.skipif(not _rust_ok(), reason="no Rust encoder")
def test_encode_day_never_narrows_and_reads_tiers_once(encoder_env):
    """Codex #9 / Muse M2: under the Rust encoder, float64 input goes to the Python
    encoder (never cast to float32), and a tiers iterator is read once."""
    x = FakeSource()._field("t2m", "2001-01-01")
    backend.set_encoder("numba")
    ref = build.encode_day("t2m", x, (2,))
    backend.set_encoder("rust")
    assert build.encode_day("t2m", x, iter([2])) == ref
    assert list(build.encode_day("t2m", x, iter([0, 2]))) == [0, 2]
    big = np.full((24, pack.NY, pack.NX), 1e15 + 0.25)       # float64, out of the float32 contract
    backend.set_encoder("numba")
    with pytest.raises(Exception) as e_numba:
        build.encode_day("t2m", big, (4,))
    backend.set_encoder("rust")
    with pytest.raises(type(e_numba.value)):
        build.encode_day("t2m", big, (4,))


@pytest.mark.parametrize("enc", ["numba", "rust"])
def test_encode_day_error_ignores_infinities_and_keeps_them(enc, monkeypatch):
    """Codex #11, Python side: an inf in a tile used to make the error NaN."""
    from neve import backend, build
    if enc == "rust" and backend.rust_encoder_problem():
        pytest.skip("Rust encoder unavailable")
    monkeypatch.setattr(backend, "_forced_enc", enc)
    rng = np.random.default_rng(11)
    x = (280 + rng.standard_normal((24, 721, 1440))).astype(np.float32)
    x[3, 100, 200], x[5, 400, 900], x[7, 10, 10] = np.inf, -np.inf, np.nan
    out = build.encode_day("t2m", x, (0,))[0]
    assert np.isfinite(out["max_err_over_eb"]) and 0 < out["max_err_over_eb"] <= 1


def test_bound_break_in_a_tile_with_an_infinity_is_caught(monkeypatch):
    """A tile holding ±inf used to drop out of the error check (|inf-inf| is NaN, and
    max(err, nan) keeps err), so a broken bound there went unnoticed."""
    from neve import backend, build, safe
    monkeypatch.setattr(backend, "_forced_enc", "numba")
    real = safe.compress

    def off_by_2eb(t, eb, codec, lo, hi, return_decoded):
        b, y = real(t, eb, codec, lo, hi, return_decoded=True)
        if np.isinf(t).any():
            y = y.copy(); y[np.isfinite(y)] += np.float32(2 * eb)
        return b, y
    monkeypatch.setattr(safe, "compress", off_by_2eb)
    x = np.full((24, 721, 1440), 280, np.float32)
    x[3, 100, 200] = np.inf
    with pytest.raises(RuntimeError, match="bound broken"):
        build.encode_day("t2m", x, (0,))
