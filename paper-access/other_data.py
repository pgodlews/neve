"""Evidence for the "your own data" section: data other than ERA5.

Three parts, each writing one CSV beside this file.

  study   Recompute the totals of the hier2 study on the `research/hier2`
          branch (commit PIN) from its committed result files, read with
          `git show`.  Writes other_data_study.csv.
  repro   Encode the frozen study's fields with the *released* writer
          (`neve.write_pack`, one chunk) and compare the payload with the
          size the study recorded.  Writes other_data_repro.csv.
  recipe  Run the recipe end to end on four arrays: profile, write a
          chunked pack, check every value, read a point series, a sub-cube
          and a plane, counting bytes and requests.  Writes
          other_data_recipe.csv.

The source arrays are the study's cached downloads in ~/.cache/neve/grids
(their SHA-256 are in exp/independent.py and exp/transfer.py on the branch).

    .venv/bin/python paper-access/other_data.py study
    .venv/bin/python paper-access/other_data.py repro
    .venv/bin/python paper-access/other_data.py recipe

A fourth part repeats the comparison with SPERR as ClimateBenchPress builds
it, because the study's SPERR build is a weak one.  Writes other_data_sperr.csv.

    .venv/bin/python paper-access/other_data.py export WORKDIR      # needs scipy for WRF
    cd <ClimateBenchPress compressor checkout>
    .venv/bin/python <this file> sperr WORKDIR
"""
from __future__ import annotations

import csv
import io
import os
import statistics
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
PIN = "a6dce2742485c97c0dbf29adc5676427d59ba2b1"
CACHE = Path.home() / ".cache" / "neve" / "grids"


def branch_csv(name):
    text = subprocess.run(["git", "-C", str(REPO), "show", f"{PIN}:results/{name}.csv"],
                          check=True, capture_output=True, text=True).stdout
    return list(csv.DictReader(io.StringIO(text)))


# ---------------------------------------------------------------- study

def tally(rows, case, family, auto="hier2-auto"):
    """Per family: cases, wins, hier2 bytes, smallest passing other codec."""
    mine, best, size = {}, {}, {}
    for r in rows:
        if r["passed"] != "1":
            continue
        k, n = case(r), int(r["nbytes"])
        size[k] = int(r["values"]) if r.get("values") and "shape" not in r \
            else int(np.prod([int(d) for d in r["shape"].split("x")])) if "shape" in r else 0
        if r["codec"] == auto:
            mine[k] = n
        elif not r["codec"].startswith("hier2"):
            best[k] = min(best.get(k, n), n)
    assert set(mine) == set(best), (len(mine), len(best))
    out = defaultdict(lambda: [0, 0, 0, 0, 10 ** 12, 0])
    for k, n in mine.items():
        f = out[family(k)]
        f[0] += 1
        f[1] += n < best[k]
        f[2] += n
        f[3] += best[k]
        f[4] = min(f[4], size[k])       # values in the smallest array
        f[5] = max(f[5], size[k])       # and in the largest
    return out


GRID_FAMILY = {"grand_bank_level0": "glorys_native", "grand_bank_level24": "glorys_native",
               "atlantic_0m": "glorys_regrid", "pacific_541m": "glorys_regrid",
               "well_0.10": "well_mixing", "well_0.56": "well_mixing", "well_1.00": "well_mixing", "convection": "rayleigh_benard"}


def study():
    out = []

    def add(group, t, order):
        for fam in order:
            out.append([group, fam, *t[fam]])

    ind = branch_csv("independent") + branch_csv("independent_cliz")
    t = tally(ind, lambda r: (r["family"], r["sample"], r["field"], r["fraction"]), lambda k: k[0])
    add("frozen", t, ["oisst", "ncep", "wrf", "athena"])
    tot = [sum(v[i] for v in t.values()) for i in range(4)]
    assert tot[:4] == [48, 36, 12616499, 13652508], tot

    # The frozen study case by case, for the comparison with a second SPERR build.
    mine, best = {}, {}
    for r in ind:
        if r["passed"] != "1":
            continue
        k, n = (r["family"], r["sample"], r["field"], r["fraction"]), int(r["nbytes"])
        if r["codec"] == "hier2-auto":
            mine[k] = n
        elif not r["codec"].startswith("hier2") and (k not in best or n < best[k][0]):
            best[k] = (n, r["codec"])
    with open(HERE / "other_data_cases.csv", "w", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["family", "sample", "field", "fraction", "hier2_bytes", "best_other_bytes", "best_other_codec"])
        for k in sorted(mine):
            w.writerow([*k, mine[k], *best[k]])

    tr = branch_csv("transfer")
    t = tally(tr, lambda r: (r["family"], r["sample"], r["field"], r["fraction"]), lambda k: k[0])
    assert t["roms"][:4] == [6, 6, 2417878, 3559486] and t["f3"][:4] == [6, 6, 2693071, 2926360], dict(t)
    add("later", t, ["roms", "f3", "nyx"])

    nyx = branch_csv("nyx_relative")
    t = tally(nyx, lambda r: (r["field"], r["relative_limit"]), lambda k: "nyx_relative")
    add("later", t, ["nyx_relative"])

    # Nyx density at the tightest absolute bound: decoded values at or below zero.
    nd = [r for r in branch_csv("nyx_density") if r["codec"] == "hier2-auto"]
    r = min(nd, key=lambda r: float(r["fraction"]))
    assert r["fraction"] == "0.0001" and float(r["bound"]) > float(r["median_input"])
    out.append(["nyx_nonpositive", "nyx_nonpositive", int(r["count"]), 0,
                int(r["zero"]) + int(r["negative"]), int(r["count"]), 0, 0])

    gr = branch_csv("grids")
    t = tally(gr, lambda r: (r["sample"], r["field"], r["bound"]), lambda k: GRID_FAMILY[k[0]])
    tot = [sum(v[i] for v in t.values()) for i in range(4)]
    assert tot[:4] == [72, 68, 17949534, 19279199], tot
    add("exploratory", t, ["glorys_native", "glorys_regrid", "well_mixing", "rayleigh_benard"])

    im = branch_csv("imaging")
    t = tally(im, lambda r: (r["sample"], r["field"], r["bound"]), lambda k: "imaging_bound" + k[2])
    add("imaging", t, ["imaging_bound1", "imaging_bound16", "imaging_bound128"])
    assert sum(v[1] for v in t.values()) == 6

    sp = branch_csv("spectra")
    t = tally(sp, lambda r: (r["field"], r["bound"]), lambda k: "spectra_bound" + k[1])
    add("spectra", t, ["spectra_bound1", "spectra_bound16", "spectra_bound128"])
    auto = {k: v[2] for k, v in t.items()}
    assert sum(auto.values()) == 6240706, auto

    # The dedicated codec for imaging spectrometers: CCSDS 123, one fixed
    # setting (hybrid entropy coder, three prediction bands, 16 bits).
    cc = [r for r in branch_csv("ccsds") if r["task"] == "absolute" and r["coder"] == "hybrid"
          and r["bands"] == "3" and r["bits"] == "16" and float(r["max_error"]) <= float(r["bound"])]
    by = defaultdict(int)
    for r in cc:
        by[r["bound"]] += int(r["nbytes"])
    assert len(cc) == 9 and sum(by.values()) == 5390865, (len(cc), dict(by))
    for b in ("1", "16", "128"):
        n = t["spectra_bound" + b]
        out.append(["ccsds", "ccsds_bound" + b, n[0], int(n[2] < by[b]) * n[0], n[2], by[b], n[4], n[5]])

    # Speed, one worker, default SZ3 against hier2 (median of the repeats).
    sp = branch_csv("independent_speed")
    med = {}
    for codec in ("hier2-auto", "sz3"):
        rows = [r for r in sp if r["codec"] == codec and r["workers"] == "1"]
        assert rows, codec
        raw = int(rows[0]["raw_bytes"])
        assert len({r["raw_bytes"] for r in sp}) == 1
        med[codec] = (raw / statistics.median(int(r["read_ns"]) for r in rows) * 1e3,
                      raw / statistics.median(int(r["write_ns"]) for r in rows) * 1e3)
    with open(HERE / "other_data_study.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["group", "family", "cases", "wins", "hier2_bytes", "best_other_bytes", "min_values", "max_values"])
        w.writerows(out)
        for codec, (rd, wr) in med.items():
            w.writerow(["speed", codec, 0, 0, round(rd), round(wr), raw, raw])  # MB/s read, write; bytes timed
    for r in out:
        if r[0] == "nyx_nonpositive":
            continue
        print(f"{r[0]:12s} {r[1]:18s} {r[3]:2d}/{r[2]:2d}  {r[4]:>10,d} {r[5]:>10,d}  {100 * (1 - r[4] / r[5]):+6.2f}%  {r[6]:,d}-{r[7]:,d}")
    print("speed MB/s (read, write):", med)


# ---------------------------------------------------------------- arrays

def dods(name, shape, packed=False):
    _, raw = (CACHE / name).read_bytes().split(b"Data:\n", 1)
    v = np.frombuffer(raw, ">i4" if packed else ">f4", offset=8).reshape(shape)
    if packed:
        return np.where(v == 32767, np.nan, v * .01).astype("f")
    return np.where(v < -1e30, np.nan, v).astype("f")


def vtk(t, field):
    raw = (CACHE / f"athena{t}.vtk").read_bytes()
    tag = f"SCALARS {field} float\nLOOKUP_TABLE default\n".encode()
    start = raw.index(tag) + len(tag)
    return np.frombuffer(raw, ">f4", count=128 ** 3, offset=start).reshape((128,) * 3).astype("f")


def frozen_fields():
    """The sixteen fields of the frozen study, cut as in exp/independent.py."""
    for t in (120, 360):
        yield "oisst", str(t), "sst", dods(f"sst{t}.dods", (16, 180, 360), True)
    air = dods("air21.dods", (345, 73, 144))
    for t in (0, 180):
        yield "ncep", str(t), "air", np.ascontiguousarray(air[t:t + 16])
    try:
        from scipy.io import netcdf_file
    except ImportError:
        print("scipy missing: WRF fields skipped", file=sys.stderr)
    else:
        for year in (2003, 2005):
            with netcdf_file(CACHE / f"wrf{year}.nc", mmap=False) as f:
                for name in ("T", "U"):
                    yield "wrf", str(year), name, f.variables[name][0].astype("f", order="C")
    for t in (18903, 19403):
        for name in ("dens", "velx", "vely", "velz"):
            yield "athena", str(t), name, vtk(t, name)


def repro():
    from neve import cloudpack
    ref = {(r["family"], r["sample"], r["field"], r["fraction"]): r
           for r in branch_csv("independent") if r["codec"] == "hier2-stack"}
    tmp = Path(tempfile.mkdtemp(prefix="neve-other-"))
    with open(HERE / "other_data_repro.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["family", "sample", "field", "shape", "fraction", "bound", "study_bytes",
                    "released_payload_bytes", "released_pack_bytes"])
        for fam, sample, field, x in frozen_fields():
            span = float(np.nanmax(x)) - float(np.nanmin(x))
            for fr in ("0.01", "0.001", "0.0001"):
                r = ref[(fam, sample, field, fr)]
                eb = span * float(fr)
                assert abs(eb - float(r["bound"])) <= 1e-12 * abs(eb), (eb, r["bound"])
                info = cloudpack.write_pack(tmp / "a.nvpk", x, eb, chunks=x.shape)
                w.writerow([fam, sample, field, "x".join(map(str, x.shape)), fr, r["bound"],
                            r["nbytes"], info["payload_bytes"], info["total_bytes"]])
                fh.flush()
                print(fam, sample, field, fr, r["nbytes"], info["payload_bytes"], flush=True)


# ---------------------------------------------------------------- SPERR

def export(work):
    """Save the frozen study's fields for the SPERR step."""
    work.mkdir(parents=True, exist_ok=True)
    for fam, sample, field, x in frozen_fields():
        np.save(work / f"{fam}-{sample}-{field}.npy", x)
        print(fam, sample, field, x.shape, flush=True)


def sperr(work):
    """SPERR as ClimateBenchPress builds it (numcodecs-wasm-sperr, point-wise
    error mode) on the same fields and bounds.  The study ran SPERR through
    the HDF5 filter in hdf5plugin, which Section 7.1 of the paper found to be
    far from SPERR's best.  Run in the benchmark's compressor environment."""
    import numcodecs_wasm_sperr
    with open(HERE / "other_data_sperr.csv", "w", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["family", "sample", "field", "fraction", "bound", "sperr_bytes", "sperr_max_error_over_bound"])
        for p in sorted(work.glob("*.npy")):
            fam, sample, field = p.stem.split("-")
            x = np.load(p)
            assert np.isfinite(x).all(), p
            span = float(x.max()) - float(x.min())
            for fr in ("0.01", "0.001", "0.0001"):
                eb = span * float(fr)
                c = numcodecs_wasm_sperr.Sperr(mode="pwe", pwe=eb)
                b = c.encode(x)
                n = b.nbytes if hasattr(b, "nbytes") else len(bytes(b))
                y = np.asarray(c.decode(b)).reshape(x.shape).astype(np.float32)
                over = float(np.abs(y.astype(np.float64) - x).max() / eb)
                w.writerow([fam, sample, field, fr, repr(eb), n, f"{over:.6f}"])
                fh.flush()
                print(fam, sample, field, fr, n, over, flush=True)


# ---------------------------------------------------------------- recipe

class Meter:
    def __init__(self):
        self.bytes = self.requests = 0

    def __call__(self, kind, **info):
        if kind == "read":
            self.bytes += info.get("bytes", 0)
            self.requests += info.get("requests", 0)


def roms_salt():
    import h5py
    with h5py.File(CACHE / "ROMS_example.nc") as f:
        salt = f["salt"]
        x = salt[0].astype("f")
        x[x == salt.attrs["_FillValue"].item()] = np.nan
    return x


def remote_cost(p, key):
    """Requests and bytes the reader asks a remote host for: the chunks the
    selection touches, merged as `CloudPack._fetch` merges them.  (A local
    pack is read by the Rust reader, which the meter does not see.)"""
    from neve import cloudpack, pack as e5pack
    slices, _ = cloudpack._normalize_selector(p.shape, key)
    ranges = []
    for c in p._touched_chunks(list(slices)):
        n = int(p.index[c]["length"])
        if n:
            a = p.data0 + int(p.index[c]["offset"])
            ranges.append((a, a + n))
    reqs = e5pack.merge_ranges(ranges, gap=None, max_request=None) if ranges else []
    return sum(b - a for a, b in reqs), len(reqs)


def recipe():
    from neve import cloudpack, pack as e5pack
    from neve.profile import profile_array
    air = dods("air21.dods", (345, 73, 144))
    nyx = np.fromfile(CACHE / "nyx-baryon_density.bin", "<f4").reshape(16, 512, 512)
    cases = [
        # name, array, eb, rtol
        ("ncep_air", air, 0.05, None),
        ("roms_salt", roms_salt(), 0.01, None),               # 25 % of it is land (NaN)
        ("athena_dens", vtk(18903, "dens"), None, None),     # 0.1 % of the range (profiler default)
        ("nyx_density", nyx, None, 0.01),
    ]
    tmp = Path(tempfile.mkdtemp(prefix="neve-recipe-"))
    with open(HERE / "other_data_recipe.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["name", "shape", "nan_fraction", "eb", "rtol", "raw_bytes", "profile_s",
                    "est_pack_bytes", "chunks", "order", "write_s", "pack_bytes", "header_index_bytes",
                    "one_chunk_bytes", "max_error_over_bound", "open_bytes", "open_requests",
                    "point_bytes", "point_requests", "cube_bytes", "cube_requests",
                    "plane_bytes", "plane_requests"])
        for name, x, eb, rtol in cases:
            x = np.ascontiguousarray(x)
            t0 = time.perf_counter()
            rep = profile_array(x, eb=eb, rtol=rtol)
            t_prof = time.perf_counter() - t0
            eb_used, rtol_used = rep.eb, rep.rtol
            lay = next(l for l in rep.layouts if l.name == "spatial-major-tiles")
            kw = dict(rtol=rtol_used) if rtol_used else dict(eb=eb_used)
            path = tmp / f"{name}.nvpk"
            t0 = time.perf_counter()
            info = cloudpack.write_pack(path, x, chunks=lay.chunks, order=lay.order, **kw)
            t_write = time.perf_counter() - t0
            one = cloudpack.write_pack(tmp / "one.nvpk", x, chunks=x.shape, **kw)["total_bytes"]

            m_open = Meter()
            e5pack._observers.append(m_open)
            p = cloudpack.CloudPack(str(path))
            e5pack._observers.remove(m_open)
            assert p.rank == 3 and p.progressive_stride is None
            T, Y, X = p.shape
            pt = remote_cost(p, (slice(None), Y // 2, X // 2))
            cube = remote_cost(p, (slice(T // 4, T // 2), slice(Y // 4, Y // 2), slice(X // 4, X // 2)))
            plane = remote_cost(p, (T // 2,))
            y = np.asarray(p[:])
            p.close()
            assert np.array_equal(np.isnan(x), np.isnan(y))
            ok = ~np.isnan(x)
            d = np.abs(y[ok].astype(np.float64) - x[ok].astype(np.float64))
            worst = float((d / np.abs(x[ok].astype(np.float64))).max() / rtol_used) if rtol_used \
                else float(d.max() / eb_used)
            assert worst <= 1.0, (name, worst)
            row = [name, "x".join(map(str, x.shape)), f"{float(np.isnan(x).mean()):.4f}",
                   "" if rtol_used else f"{eb_used:.6g}", rtol_used or "", x.size * 4, f"{t_prof:.2f}",
                   lay.est_archive_bytes, "x".join(map(str, lay.chunks)), lay.order, f"{t_write:.2f}",
                   info["total_bytes"], info["header_index_bytes"], one, f"{worst:.6f}",
                   m_open.bytes, m_open.requests, *pt, *cube, *plane]
            w.writerow(row)
            fh.flush()
            print(*row, flush=True)


if __name__ == "__main__":
    if sys.argv[1] in ("export", "sperr"):
        {"export": export, "sperr": sperr}[sys.argv[1]](Path(sys.argv[2]))
    else:
        {"study": study, "repro": repro, "recipe": recipe}[sys.argv[1]]()
