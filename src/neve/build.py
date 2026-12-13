"""Build one month: fetch every day from ARCO-ERA5, encode each variable and tier
tile by tile through safe.py, decode and verify every tile, hash everything, and
write month packs plus a provenance manifest.

usage: python -m neve.build YYYY-MM OUT_DIR [--tiers 2 | --profiles compact,standard]
                             [--vars t2m,u10] [--days N] [--label NAME]
                             [--workers N] [--strategy auto|normal|low-memory|micro]
                             [--memory-budget 2G] [--disk-budget 50G]

OUT_DIR gets the same layout as the published dataset (products.path):
    tier<k>/<var>/<YYYY>/<YYYY-MM>.e5c
    manifests/<YYYY>/<YYYY-MM>.json   (an add-on pass: <YYYY-MM>.<group>.json)
A provisional unit, YYYY-MM.era5t, builds the days of the month that ERA5T holds so far
(or --days) into era5t/tier<k>/... and era5t/manifests/<YYYY>/<YYYY-MM>.json; its
packs carry a per-day "products" header key. Any other unit is final ERA5 only: a day
that is still ERA5T upstream is refused.

Strategies (neve.hw picks one from the machine unless told): "normal" keeps the
month's encoded blobs in RAM until the packs are written; "low-memory" appends each
finished day's blobs to one spill file per product and assembles the packs at the
end; "micro" also stages every variable-day on disk (.npy, read through np.memmap),
decodes into a memmap and runs one encode process. All three write bit-identical
packs and the same manifest content hash.

Encoder: NEVE_ENCODER=rust or neve.backend.set_encoder("rust") in the parent; the choice
is passed on to every encode process and recorded in the manifest (worker.encoder). The
Rust day encoder keeps a tier's decoded day in RAM (about 0.1 GB, two tiers' worth
with NEVE_ENCODE_THREADS > 1) instead of micro's decoded memmap; neve.hw budgets that.
"""
import argparse, calendar, datetime as dt, hashlib, json, os, pathlib, platform, shutil, subprocess, sys, tempfile, time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import numpy as np

from . import pack
from .products import FORMAT, Product, path as product_path, is_provisional, manifest_path
from .tiers import TIERS, NONNEG, UNIT_INTERVAL

STORE = "gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3"
ARCO = {
    "t2m": "2m_temperature", "d2m": "2m_dewpoint_temperature", "skt": "skin_temperature",
    "sst": "sea_surface_temperature", "u10": "10m_u_component_of_wind",
    "v10": "10m_v_component_of_wind", "u100": "100m_u_component_of_wind",
    "v100": "100m_v_component_of_wind", "i10fg": "instantaneous_10m_wind_gust",
    "msl": "mean_sea_level_pressure", "sp": "surface_pressure", "tcc": "total_cloud_cover",
    "tp": "total_precipitation", "sd": "snow_depth", "tcwv": "total_column_water_vapour",
    "ssrd": "surface_solar_radiation_downwards",
    "cape": "convective_available_potential_energy",
    "swh": "significant_height_of_combined_wind_waves_and_swell",
}
CODEC = "hier2"
# Rain goes through wetdry.py: wet/dry map + per-tile mass correction (README, "Rain
# totals"): exact rain occurrence and global totals within 0.02 % at tier 2.
WETDRY = {"tp"}
# Rain at or below this is dry. ERA5 stores dry as 0 on most days but as -1.86e-9 m or
# +1.86e-9 m (rarely +-0.93e-9 or +-3.73e-9) on others, a packing offset; the smallest real
# rain is about 5e-7 m. With 0 here, the +offset days' dry points were coded as light rain
# and could decode as drizzle up to the bound (neve <= 0.3.x builds; fixed in 0.4.0).
DRY_BELOW = 1e-8


def codec_for(var):
    return f"wetdry+{CODEC}" if var in WETDRY else CODEC


def sha(b):
    return hashlib.sha256(b).hexdigest()


def sha_array(a):
    """sha(np.ascontiguousarray(a, "<f4").tobytes()), one hour at a time (no full copy)."""
    h = hashlib.sha256()
    for i in range(a.shape[0]):
        h.update(np.ascontiguousarray(a[i], "<f4").data)
    return h.hexdigest()


def sha_npy(path, chunk=1 << 22):
    """SHA-256 of the data of a C-order .npy file, read in chunks (no mapping)."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        fmt = np.lib.format
        v = fmt.read_magic(f)
        shape, fortran, dtype = (fmt.read_array_header_1_0 if v == (1, 0) else fmt.read_array_header_2_0)(f)
        if fortran or dtype != np.dtype("<f4"):
            raise ValueError(f"{path}: expected C-order <f4")
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def limits(var):
    return (0.0 if var in NONNEG else -np.inf), (1.0 if var in UNIT_INTERVAL else np.inf)


def code_commit():
    here = pathlib.Path(__file__).resolve().parents[2]
    f = here / "VERSION"
    if f.exists():
        return f.read_text().strip()
    try:
        return subprocess.run(["git", "-C", str(here), "rev-parse", "HEAD"], capture_output=True,
                              text=True, check=True).stdout.strip()
    except Exception:
        return "unknown"


def encode_day(var, x, tiers, dec_dir=None):
    """x: (24, 721, 1440) float32, or the path of such a .npy file (read through a memmap).
    Encode every tile at every tier, decode, verify. dec_dir: keep the decoded day in a
    memmap file there instead of RAM (micro builds).
    Returns {tier: dict(blobs, encoded_sha256, decoded_sha256, max_err_over_eb, bytes)}.

    Checks run tile by tile (the tiles partition the grid), so the results equal those
    of whole-day checks: the missing-value mask must be unchanged everywhere, ±inf must come back exactly, and
    max_err_over_eb is the largest |decoded - original| over the finite values, divided by eb.

    The Rust encoder (NEVE_ENCODER=rust) takes float32 (T, 721, 1440) input only;
    anything else goes through the Python encoder, never narrowed to float32."""
    from . import safe, wetdry
    tiers = tuple(int(t) for t in tiers)            # an iterator would be used up by the first pass
    if isinstance(x, (str, os.PathLike)):
        x = np.load(x, mmap_mode="r")
    lo, hi = limits(var)
    from . import backend
    if backend.encoder() == "rust" and _rust_day_input(x):   # same bytes, Rust (neve_rs)
        from . import rust_encode
        return rust_encode.encode_day(var, np.ascontiguousarray(x), tiers)   # no copy if C-order
    out = {}
    for ti in tiers:
        eb = TIERS[var][ti]
        if dec_dir:
            dpath = os.path.join(dec_dir, f"{var}.t{ti}.{os.getpid()}.dec.npy")
            dec = np.lib.format.open_memmap(dpath, "w+", "<f4", x.shape)
        else:
            dec = np.empty(x.shape, np.float32)
        blobs, err_max, any_valid = [], np.float64(0), False
        for (y0, y1), (x0, x1) in pack.TILES:
            t = np.ascontiguousarray(x[:, y0:y1, x0:x1])
            if var in WETDRY:
                b, y = wetdry.compress(t, eb, CODEC, dry_below=DRY_BELOW, return_decoded=True)
            else:
                b, y = safe.compress(t, eb, CODEC, lo, hi, return_decoded=True)   # y = decompress(b)
            dec[:, y0:y1, x0:x1] = y
            blobs.append(b)
            d = np.asarray(dec[:, y0:y1, x0:x1])         # as stored (float32)
            nan = np.isnan(t)
            if not np.array_equal(np.isnan(d), nan):
                raise RuntimeError(f"{var} tier {ti}: missing-value mask changed")
            fin = np.isfinite(t)
            inf = ~fin & ~nan
            if inf.any() and not np.array_equal(d[inf], t[inf]):
                raise RuntimeError(f"{var} tier {ti}: an infinite value did not come back exactly")
            m = fin                                     # the bound is over finite values
            if m.any():
                any_valid = True
                err_max = max(err_max, np.abs(d[m].astype(np.float64) - t[m].astype(np.float64)).max())
        worst = float(err_max / eb) if any_valid else 0.0
        if worst > 1.0:
            raise RuntimeError(f"{var} tier {ti}: bound broken, worst {worst:.6f} x bound")
        if dec_dir:
            dec.flush(); del dec
            dsha = sha_npy(dpath)
            os.unlink(dpath)
        else:
            dsha = sha_array(dec)
        out[ti] = dict(blobs=blobs, encoded_sha256=sha(b"".join(blobs)), decoded_sha256=dsha,
                       max_err_over_eb=worst, bytes=sum(map(len, blobs)))
    return out


def _rust_day_input(x):
    return (isinstance(x, np.ndarray) and x.dtype == np.dtype("<f4") and x.ndim == 3
            and x.shape[1:] == (pack.NY, pack.NX))


def _init_encoder(name):
    """Encode-process initializer: the parent's encoder choice (set_encoder is per process)."""
    from . import backend
    backend.set_encoder(name)


def _encode_job(var, x, tiers, dec_dir=None):
    """encode_day in an encode process; also says which encoder it used."""
    from . import backend
    return backend.encoder(), encode_day(var, x, tiers, dec_dir)


class BlobStore:
    """Encoded blobs of a month, per product: in RAM, or (spill_dir given) appended to one
    file per product as each day finishes, with only offsets kept in RAM. days(key)
    gives what pack.write takes: a sequence over days of sequences over tiles of bytes.
    A spill file is created exclusively (an existing file, say from an earlier run, is
    an error, never appended to) and must still have the size this store wrote."""

    def __init__(self, spill_dir=None):
        self.dir = pathlib.Path(spill_dir) if spill_dir else None
        self.mem, self.index, self.size = {}, {}, {}
        if self.dir:
            self.dir.mkdir(parents=True, exist_ok=True)

    def _file(self, key):
        return self.dir / f"{key[0]}.t{key[1]}.spill"

    def add(self, key, blobs):
        if self.dir is None:
            self.mem.setdefault(key, []).append(blobs)
            return
        p, new = self._file(key), key not in self.size
        pos, offs = self.size.get(key, 0), []
        with open(p, "xb" if new else "ab") as f:
            if f.tell() != pos:
                raise RuntimeError(f"{p}: spill file is {f.tell()} bytes, this build wrote {pos}")
            for b in blobs:
                f.write(b); offs.append((pos, len(b))); pos += len(b)
        self.size[key] = pos
        self.index.setdefault(key, []).append(offs)

    def days(self, key):
        if self.dir is None:
            return self.mem[key]
        return _SpilledDays(self._file(key), self.index[key])

    def drop(self, key):
        if self.dir is None:
            self.mem.pop(key, None)
        else:
            self._file(key).unlink(missing_ok=True)
            self.index.pop(key, None)
            self.size.pop(key, None)


class _SpilledDays:
    def __init__(self, path, index):
        self.fd = os.open(path, os.O_RDONLY)
        self.index = index

    def __len__(self):
        return len(self.index)

    def __getitem__(self, d):
        return _SpilledDay(self.fd, self.index[d])

    def __iter__(self):
        return (self[d] for d in range(len(self)))

    def close(self):
        os.close(self.fd)


class _SpilledDay:
    def __init__(self, fd, offs):
        self.fd, self.offs = fd, offs

    def __len__(self):
        return len(self.offs)

    def __getitem__(self, t):
        o, n = self.offs[t]
        b = os.pread(self.fd, n, o)
        if len(b) != n:
            raise IOError(f"spill file truncated at {o}")
        return b

    def __iter__(self):
        return (self[t] for t in range(len(self)))


HOUR_THREADS = 6        # Source.day(out=...): hours read at once (each ~4 MB in RAM)


class Source:
    def __init__(self, store=STORE):
        import xarray as xr
        self.ds = xr.open_zarr(store, chunks=None, storage_options=dict(token="anon"))
        self.store = store
        self.final_until = np.datetime64(self.ds.attrs.get("valid_time_stop", "1900-01-01"))
        self.t5_until = np.datetime64(self.ds.attrs.get("valid_time_stop_era5t", "1900-01-01"))

    def has_day(self, date, var="t2m", hours=(0, 12, 23)):
        """Do these hours of `var` on `date` hold values? ARCO-ERA5 has listed days that
        were still all missing (see era5t.complete_until). Reads len(hours) chunks."""
        t = [np.datetime64(f"{date}T{h:02d}") for h in hours]
        try:
            a = self.ds[ARCO[var]].sel(time=t).values
        except KeyError:
            return False
        return bool(np.isfinite(a).any(axis=(1, 2)).all())

    def day(self, var, date, out=None):
        """One variable-day as (24, 721, 1440) float32. out: an array to fill hour by
        hour instead (e.g. a .npy memmap), so at most one hour is held in RAM."""
        t0 = np.datetime64(date, "h")
        sel = self.ds[ARCO[var]].sel(time=slice(t0, t0 + np.timedelta64(23, "h")))
        want = t0 + np.arange(24).astype("timedelta64[h]")
        got = sel["time"].values.astype("datetime64[h]")
        if got.shape != want.shape or (got != want).any():
            raise RuntimeError(f"{var} {date}: hours {got.tolist()} are not the 24 hours of the day")
        if out is not None:
            def hour(i):
                h = sel.isel(time=i).values
                if h.shape != (pack.NY, pack.NX):
                    raise RuntimeError(f"{var} {date} hour {i}: got shape {h.shape}")
                out[i] = np.asarray(h, np.float32)
            with ThreadPoolExecutor(HOUR_THREADS) as ex:       # a few 4 MB hours in flight
                list(ex.map(hour, range(24)))
            return out
        a = sel.values
        if a.shape != (24, pack.NY, pack.NX):
            raise RuntimeError(f"{var} {date}: got shape {a.shape}")
        return np.ascontiguousarray(a, np.float32)

    def product(self, date):
        d = np.datetime64(date)
        if d <= self.final_until:
            return "era5"
        if d <= self.t5_until:
            return "era5t"
        raise RuntimeError(f"{date} is not in the store yet (ERA5T until {self.t5_until})")


def available_days(src, month):
    """How many days of month "YYYY-MM", from the 1st, the source holds (final or ERA5T)."""
    until = np.datetime64(src.t5_until, "D")
    return sum(1 for d in range(1, calendar.monthrange(*map(int, month.split("-")))[1] + 1)
               if np.datetime64(f"{month}-{d:02d}") <= until)


STRATEGIES = ("normal", "low-memory", "micro")


def build_month(month, out, tiers=(2,), vars_=None, days=None, workers=None, label="local",
                heartbeat=None, log=print, strategy="normal", scratch=None, fmt=None, source=None):
    """Build one unit. strategy: normal | low-memory | micro (see the module docstring);
    scratch: folder under which this build makes its own fresh subfolder for spill and
    staging files (default OUT/.build); only that subfolder is removed at the end (and
    the folder itself if this build created it and it is left empty).
    fmt: the pack format the unit asks for (refused unless it is the one this code
    writes); source: a Source-like object (default: ARCO-ERA5).

    Every pack is read back once written: each day's blobs, in tile order, must hash to
    the encoded_sha256 the encoder returned for that day, or the build fails."""
    # month is "YYYY-MM", or "YYYY-MM.<group>" for an add-on pass (say, one more
    # variable later): same data files, its own manifest manifests/YYYY/YYYY-MM.<group>.json
    unit, month = month, month.split(".")[0]
    provisional = is_provisional(unit)
    if fmt and fmt != FORMAT:
        raise ValueError(f"{unit}: asks for format {fmt}, this code writes {FORMAT}")
    if strategy not in STRATEGIES:
        raise ValueError(f"unknown strategy {strategy!r}")
    year, mon = map(int, month.split("-"))
    vars_ = list(vars_ or ARCO)
    # tiers: one list for every variable, or {var: [tiers]} (from publishing profiles)
    if not isinstance(tiers, dict):
        tiers = tuple(tiers)            # read once per variable: an iterator would run dry
    want = {v: tuple(int(t) for t in (tiers[v] if isinstance(tiers, dict) else tiers)) for v in vars_}
    out = pathlib.Path(out)
    src = source if source is not None else Source()
    if provisional and not days:
        days = available_days(src, month)       # what ERA5T holds of the month so far
        if not days:
            raise ValueError(f"{unit}: the source holds no day of {month} yet")
    n_days = days or calendar.monthrange(year, mon)[1]
    dates = [dt.date(year, mon, d).isoformat() for d in range(1, n_days + 1)]
    day_product = {d: src.product(d) for d in dates}     # raises for a day not in the store
    if not provisional and (t5 := [d for d in dates if day_product[d] != "era5"]):
        raise ValueError(f"{unit}: {t5[0]} is provisional ERA5T upstream (final ERA5 until "
                         f"{src.final_until}); final paths hold final ERA5 only: build {month}.era5t")
    from . import backend
    enc = backend.encoder()             # resolved here, handed to every encode process
    workers = 1 if strategy == "micro" else (workers or os.cpu_count())
    log(f"{unit}: strategy {strategy}, {workers} encode process{'es' if workers != 1 else ''}, encoder {enc}"
        + (f" ({_rust_threads()} thread{'s' if _rust_threads() != 1 else ''} each)" if enc == "rust" else ""))
    root = pathlib.Path(scratch) if scratch else out / ".build"
    made_root, run_dir = False, None
    if strategy != "normal":
        made_root = not root.exists()
        root.mkdir(parents=True, exist_ok=True)
        run_dir = pathlib.Path(tempfile.mkdtemp(prefix=f"{unit}.", dir=root))   # this build's alone
    rows = []
    t_start = time.time()

    def record(v, date, prod, src_sha, job):
        e, res = job
        if prod != day_product[date]:
            raise RuntimeError(f"{v} {date}: source says {prod}, the build planned {day_product[date]}")
        if e != enc:
            raise RuntimeError(f"{v} {date}: encoded with {e}, the build asked for {enc}")
        for t in want[v]:
            r = res[t]
            store.add((v, t), r.pop("blobs"))
            rows.append(dict(var=v, tier=t, eb=TIERS[v][t], date=date, product=prod,
                             source_sha256=src_sha, **r))

    def day_done(date, prod):
        if heartbeat:
            heartbeat()
        log(f"{month}: {date} done ({prod}), {time.time() - t_start:.0f}s")

    import multiprocessing as mp
    try:
        store = BlobStore(run_dir / "spill" if run_dir else None)
        # spawn: the parent holds network threads (ARCO reads); forking those is unsafe
        with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn"),
                                 initializer=_init_encoder, initargs=(enc,)) as pool:
            if strategy == "micro":
                _days_micro(src, pool, dates, vars_, want, run_dir, record, day_done)
            else:
                _days_ram(src, pool, dates, vars_, want, record, day_done)

        encoded = {(r["var"], r["tier"], r["date"]): r["encoded_sha256"] for r in rows}
        files = []
        for v in vars_:
            for t in want[v]:
                rel = pathlib.Path(product_path(Product(v, t, FORMAT), month, provisional))
                p = out / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                lo, hi = limits(v)
                header = dict(format=FORMAT, var=v, arco_name=ARCO[v], tier=t, eb=TIERS[v][t], codec=codec_for(v),
                              month=month, dates=dates, lo=None if np.isinf(lo) else lo,
                              hi=None if np.isinf(hi) else hi, hours_per_day=24,
                              source="ARCO-ERA5 " + STORE,
                              licence="CC-BY-4.0; contains modified Copernicus Climate Change Service information")
                if any(day_product[d] != "era5" for d in dates):
                    # only packs holding provisional days carry the key: final packs stay
                    # byte-identical to those written before it existed
                    header["products"] = [day_product[d] for d in dates]
                day_blobs = store.days((v, t))
                try:
                    pack.write(p, header, day_blobs)
                finally:
                    if hasattr(day_blobs, "close"):
                        day_blobs.close()
                store.drop((v, t))
                try:
                    fsha = _check_pack(p, [encoded[(v, t, d)] for d in dates])
                except Exception:
                    p.unlink(missing_ok=True)     # in place but not what was encoded: never leave it
                    raise
                files.append(dict(path=str(rel), sha256=fsha, bytes=p.stat().st_size))
    finally:
        if run_dir is not None:
            shutil.rmtree(run_dir, ignore_errors=True)
            if made_root:
                try:
                    root.rmdir()            # only if empty: never anything this build did not make
                except OSError:
                    pass
    # content hash: everything that must match between two workers, nothing else (not
    # the encoder, library versions, strategy or processes: those go in "worker")
    core = sha(json.dumps(sorted((r["var"], r["tier"], r["date"], r["source_sha256"],
                                  r["encoded_sha256"], r["decoded_sha256"]) for r in rows)).encode())
    manifest = dict(
        unit=unit, format=FORMAT, codec=CODEC, codecs={v: codec_for(v) for v in vars_},
        code_commit=code_commit(),
        created_utc=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        source=dict(store=STORE, final_until=str(src.final_until), era5t_until=str(src.t5_until)),
        worker=_worker_info(label, strategy, workers, enc),
        tiles=[pack.TY, pack.TX], content_sha256=core, files=files, days=rows,
        seconds=round(time.time() - t_start, 1))
    if provisional:
        t5 = [d for d in dates if day_product[d] == "era5t"]
        manifest["provisional"] = dict(first_date=dates[0], last_date=dates[-1], days=len(dates),
                                       era5t_from=t5[0] if t5 else None)
    mp = out / manifest_path(unit)
    mp.parent.mkdir(parents=True, exist_ok=True)
    mp.write_text(json.dumps(manifest, indent=1))
    return manifest, mp


def _sha_file(p, chunk=1 << 24):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def _check_pack(p, day_sha):
    """Read a written pack once, front to back: returns its SHA-256, after checking
    that each day's blobs, in tile order, hash to day_sha[d] (the encoder's
    encoded_sha256 for day d). So the pack holds exactly the bytes this build encoded,
    not, say, leftovers of another run that happen to have the right shape."""
    pk = pack.Pack(str(p), backend="numba")         # header and index only; nothing decoded
    idx, data0 = pk.index, pk.data0
    pk.f.close()
    nt, nd = idx.shape[:2]
    if nd != len(day_sha):
        raise RuntimeError(f"{p}: {nd} days in the pack, {len(day_sha)} encoded")
    whole, days = hashlib.sha256(), [hashlib.sha256() for _ in range(nd)]
    with open(p, "rb") as f:
        head = f.read(data0)
        whole.update(head)
        pos = 0
        for t in range(nt):
            for d in range(nd):
                o, n = int(idx[t, d, 0]), int(idx[t, d, 1])
                b = f.read(n)
                if o != pos or len(b) != n:
                    raise RuntimeError(f"{p}: tile {t} day {d}: blob not where the index says")
                whole.update(b); days[d].update(b)
                pos += n
        if f.read(1):
            raise RuntimeError(f"{p}: bytes after the last blob")
    for d in range(nd):
        if days[d].hexdigest() != day_sha[d]:
            raise RuntimeError(f"{p}: day {d}: blobs in the pack differ from what was encoded")
    return whole.hexdigest()


def _rust_threads():
    from . import rust_encode
    return rust_encode._threads()


def _zstd_versions(rs=None):
    """zstd library versions the encoders link (masks and exception lists go through zstd)."""
    v = {}
    try:
        import pyzstd
        v["pyzstd"] = pyzstd.zstd_version
    except ImportError:
        pass
    try:
        from compression import zstd as cz            # Python >= 3.14
        v["compression.zstd"] = ".".join(map(str, cz.zstd_version_info))
    except ImportError:
        pass
    if rs is not None:
        v["neve_rs"] = rs.zstd_version()
    return v


def _worker_info(label, strategy, workers, enc):
    """Provenance of the build (manifest "worker"); none of it is in content_sha256."""
    from . import backend
    try:
        import numba
        numba_version = numba.__version__
    except ImportError:                  # e.g. Intel Macs: neve-rs encodes, numba is absent
        numba_version = None
    rs = backend.neve_rs() if enc == "rust" else None
    w = dict(label=label, machine=platform.machine(), python=platform.python_version(),
             numpy=np.__version__, numba=numba_version, strategy=strategy, processes=workers,
             encoder=enc)
    if rs is not None:
        w.update(neve_rs=rs.__version__, encode_threads=_rust_threads())
    w["zstd"] = _zstd_versions(rs)
    return w


def _days_ram(src, pool, dates, vars_, want, record, day_done):
    """normal / low-memory: each day's variables fetched into RAM (next day prefetched),
    one encode job per variable."""
    fetch_pool = ThreadPoolExecutor(6)

    def fetch(date):
        return date, {v: fetch_pool.submit(src.day, v, date) for v in vars_}

    try:
        nxt = fetch(dates[0])
        for i, date in enumerate(dates):
            date, futs = nxt
            data = {v: f.result() for v, f in futs.items()}
            if i + 1 < len(dates):
                nxt = fetch(dates[i + 1])       # prefetch while this day encodes
            prod = src.product(date)
            jobs = {v: pool.submit(_encode_job, v, data[v], want[v]) for v in vars_}
            for v in vars_:
                res = jobs.pop(v).result()
                record(v, date, prod, sha_array(data.pop(v)), res)
            day_done(date, prod)
    finally:
        fetch_pool.shutdown(cancel_futures=True)


def _days_micro(src, pool, dates, vars_, want, run_dir, record, day_done):
    """micro: one variable-day at a time, staged to disk hour by hour (the next one is
    fetched to disk while the current one encodes); the encoder reads it through a
    memmap and (Python encoder) decodes into a memmap. The Rust encoder reads the same
    memmap but holds the decoded tier in RAM (~0.1 GB; neve.hw counts it)."""
    stage, dec_dir = run_dir / "stage", run_dir / "dec"
    stage.mkdir(parents=True, exist_ok=True); dec_dir.mkdir(parents=True, exist_ok=True)
    seq = [(date, v) for date in dates for v in vars_]

    def fetch_to(date, v, slot):
        p = stage / f"slot{slot}.npy"
        a = np.lib.format.open_memmap(p, "w+", "<f4", (24, pack.NY, pack.NX))
        src.day(v, date, out=a)
        a.flush(); del a
        return p

    fetcher = ThreadPoolExecutor(1)
    try:
        nxt = fetcher.submit(fetch_to, *seq[0], 0)
        for k, (date, v) in enumerate(seq):
            p = nxt.result()
            if k + 1 < len(seq):
                nxt = fetcher.submit(fetch_to, *seq[k + 1], (k + 1) % 2)
            res = pool.submit(_encode_job, v, str(p), want[v], str(dec_dir)).result()
            record(v, date, src.product(date), sha_npy(p), res)
            if v == vars_[-1]:
                day_done(date, src.product(date))
    finally:
        fetcher.shutdown(cancel_futures=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("month"); ap.add_argument("out")
    ap.add_argument("--tiers", default="2"); ap.add_argument("--vars")
    ap.add_argument("--profiles", help="e.g. compact,standard,fine (overrides --tiers)")
    ap.add_argument("--days", type=int); ap.add_argument("--workers", type=int)
    ap.add_argument("--label", default="local")
    ap.add_argument("--strategy", default="auto", choices=("auto",) + STRATEGIES)
    ap.add_argument("--memory-budget", help="RAM this build may plan for, e.g. 2G (default: what is available)")
    ap.add_argument("--disk-budget", help="disk this build may plan for, e.g. 50G (default: free space)")
    a = ap.parse_args()
    from . import hw
    from .tiers import profile_tiers
    tiers = profile_tiers(a.profiles.split(",")) if a.profiles else [int(t) for t in a.tiers.split(",")]
    vars_ = a.vars.split(",") if a.vars else None
    m_ = hw.machine(a.out, hw.parse_size(a.memory_budget), hw.parse_size(a.disk_budget))
    plan = hw.choose(m_, tiers, vars_, a.days or 31, a.workers, a.strategy, months_in_flight=1)
    print(f"machine: {m_}\nplan: {plan}", flush=True)
    m, p = build_month(a.month, a.out, tiers, vars_, a.days, plan.workers, a.label,
                       strategy=plan.strategy)
    tot = sum(f["bytes"] for f in m["files"])
    print(f"wrote {p}: {len(m['files'])} files, {tot / 1e6:.1f} MB, {m['seconds']} s, content {m['content_sha256'][:12]}")


if __name__ == "__main__":
    main()
