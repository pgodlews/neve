"""Month pack: one variable, one precision tier, one month, in one file.

    b"E5CM" | u16 version | u32 header length | sha256(header + index) | header (JSON)
    | index | blobs

Tile-major: blobs are stored tile by tile, and within a tile day by day, so one
place's whole month is ONE contiguous byte range (one HTTP request on Hugging Face).

The index is an int64 array (tiles, days, 3): offset from the start of the blobs,
length, and a 64-bit digest of the blob bound to its position (variable, tier, date,
tile). Every blob is a self-contained safe.compress() blob (or, for rain, a
wetdry.py blob wrapping one) with its own CRC32; the
digest additionally proves the reader got the blob it asked for, not a valid blob
from another day or tile. The SHA-256 in the preamble covers header and index. The
whole file's SHA-256 is in the month's manifest.

Every day holds exactly `hours_per_day` hours (24 in the dataset); the writer checks
each blob's shape before writing and the reader checks it again after decoding.

Final ERA5 or provisional ERA5T, per day: a pack that holds any provisional day
carries the header key `products`, one "era5" or "era5t" per entry of `dates`. A pack
without the key holds final ERA5 only (every pack at the final paths; the key is never
written there, so those packs are byte-identical to packs written before the key
existed). `Pack.products` gives the list either way.

The grid is the ERA5 0.25 deg grid: 721 latitudes from 90 to -90, 1440 longitudes
from 0 to 359.75. Tiles are a 16 x 16 split of it (about 45 x 90 points).
"""
import hashlib, json, os, struct, threading, time
import numpy as np

from . import backend as _backend

MAGIC = b"E5CM"
VERSION = 2
NY, NX = 721, 1440
TY = TX = 16
# Opening a pack reads its first HEAD_READ bytes in one request: the 42-byte preamble, the
# JSON header (about 0.9 kB) and the index (256 tiles x days x 24 bytes: 190,464 bytes for
# 31 days). 192 KiB covers a 31-day month with 4 kB to spare for the header, so the open
# is one round trip; a longer header costs one more exact read. For a short month the
# read also returns the first few kB of blobs (24 kB for February), which are discarded.
HEAD_READ = 192 << 10
# Range reads: the byte ranges of the tile-days asked for are sorted and merged when they
# touch or are at most MERGE_GAP apart (a round trip costs more than 32 kB), up to
# MAX_REQUEST bytes per request; the remaining requests run up to FETCH_THREADS at once
# for remote files. No read-ahead: nothing outside those ranges is fetched.
MERGE_GAP = 32 << 10
MAX_REQUEST = 16 << 20
FETCH_THREADS = 16
LAT = np.linspace(90.0, -90.0, NY)
LON = np.arange(NX) * 0.25


# ---------------------------------------------------------------- observers
# Callbacks for cost accounting (neve.mcp.meter uses them): fn(kind, **info) with
#   kind "read":   bytes, requests, seconds, local (True for a local file)
#   kind "decode": blobs, seconds
# called from the reading thread. Exceptions in an observer propagate.
_observers = []
_obs_lock = threading.Lock()


def add_observer(fn):
    with _obs_lock:
        if fn not in _observers:
            _observers.append(fn)


def remove_observer(fn):
    with _obs_lock:
        if fn in _observers:
            _observers.remove(fn)


def _note(kind, **info):
    for fn in list(_observers):
        fn(kind, **info)


_pool = None


def _fetch_pool():
    global _pool
    with _obs_lock:
        if _pool is None:
            from concurrent.futures import ThreadPoolExecutor
            _pool = ThreadPoolExecutor(FETCH_THREADS, thread_name_prefix="neve-fetch")
        return _pool


_shared_fs = {}


def url_to_fs(src):
    """fsspec.core.url_to_fs, except that hf:// URLs share one Hugging Face file system
    across threads. HfFileSystem keeps one instance per thread and each new one looks the
    repository up again (about 90 kB per thread for this dataset); reader threads are
    short-lived, so that cost would recur on every call."""
    import fsspec
    s = os.fspath(src) if isinstance(src, os.PathLike) else str(src)
    if s.startswith("hf://"):
        with _obs_lock:
            fs = _shared_fs.get("hf")
            if fs is None:
                fs = _shared_fs["hf"] = fsspec.core.url_to_fs(s)[0]
        return fs, fs._strip_protocol(s)
    return fsspec.core.url_to_fs(src)


def merge_ranges(ranges, gap=None, max_request=None):
    """Sorted, merged [start, end) requests covering `ranges`: ranges that overlap, touch
    or are at most `gap` bytes apart (default MERGE_GAP) become one request, unless it
    would exceed `max_request` bytes (default MAX_REQUEST; a single range larger than
    that stays one request)."""
    gap = MERGE_GAP if gap is None else gap
    max_request = MAX_REQUEST if max_request is None else max_request
    out = []
    for a, b in sorted(set((int(a), int(b)) for a, b in ranges)):
        if out and a - out[-1][1] <= gap and max(b, out[-1][1]) - out[-1][0] <= max_request:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return [(a, b) for a, b in out]


def split(n, k):
    edges = [int(e) for e in np.linspace(0, n, k + 1).round()]
    return list(zip(edges[:-1], edges[1:]))


YT, XT = split(NY, TY), split(NX, TX)
TILES = [(y, x) for y in YT for x in XT]   # row-major
ROW_TILE = np.concatenate([np.full(b - a, k) for k, (a, b) in enumerate(YT)])   # grid row -> tile row
COL_TILE = np.concatenate([np.full(b - a, k) for k, (a, b) in enumerate(XT)])   # grid column -> tile column


def touched_tiles(yi, xi):
    """Tile indexes (sorted) that grid rows yi and columns xi touch."""
    ty, tx = np.unique(ROW_TILE[np.asarray(yi, int)]), np.unique(COL_TILE[np.asarray(xi, int)])
    return (ty[:, None] * TX + tx[None, :]).ravel()


def tiles_of(a):
    """(T, 721, 1440) -> list of (T, ty, tx) views, in TILES order."""
    return [a[:, y0:y1, x0:x1] for (y0, y1), (x0, x1) in TILES]


def digest(header, date, t, blob):
    key = json.dumps([header.get("var"), header.get("tier"), date, t]).encode()
    return int.from_bytes(hashlib.blake2b(key + blob, digest_size=8).digest(), "little", signed=True)


def lon_index(lon):
    """Longitude interval (west, east) -> column indexes, going east from `west` and
    wrapping at 0/360. A span of 360 degrees or more either way is the whole circle, in
    grid order (0 .. 359.75); equal endpoints are one meridian. For the whole circle
    starting elsewhere, give a span of 359.75 from a grid longitude, e.g. (180, 539.75)."""
    a, b = float(lon[0]), float(lon[1])
    if not (np.isfinite(a) and np.isfinite(b)):
        raise ValueError(f"longitude interval {lon} is not finite")
    if abs(b - a) >= 360:
        return np.arange(NX)
    lo = a % 360
    span = (b - a) % 360
    idx = np.flatnonzero(((LON - lo) % 360) <= span + 1e-9)
    return idx[np.argsort((LON[idx] - lo) % 360, kind="stable")]


def lon_labels(idx):
    """Longitude labels for columns from lon_index, increasing along the box: when the
    box crosses 0, the part west of it is labelled negative (lon=(350, 10) gives -10 .. 10),
    so the axis stays sorted for xarray's sel/slice. Other boxes keep 0 .. 359.75."""
    v = LON[np.asarray(idx)].astype(np.float64)
    if len(v) > 1:
        cut = np.flatnonzero(np.diff(v) < 0)
        if len(cut):
            v[:cut[0] + 1] -= 360
    return v


PRODUCTS = ("era5", "era5t")


def check_products(products, n_days, src="pack"):
    """The header's `products` list (None: absent, all final) checked against n_days:
    one "era5" or "era5t" per day. Returns the per-day list."""
    if products is None:
        return ["era5"] * n_days
    if not isinstance(products, list) or len(products) != n_days or any(x not in PRODUCTS for x in products):
        raise ValueError(f"{src}: header products must list one of {PRODUCTS} per day ({n_days} days)")
    return list(products)


def write(path, header, day_blobs):
    """header: dict (JSON-able) with at least `dates` (one per day) and normally `var`,
    `tier`, `hours_per_day`; optional `products` (one "era5"/"era5t" per day, only for
    packs holding provisional days). day_blobs: list over days of lists over tiles of
    bytes. Writes to a temporary file, re-reads and checks it, then moves it into place."""
    from . import wetdry
    D, NT = len(day_blobs), len(TILES)
    dates = list(header.get("dates", []))
    if D == 0 or len(dates) != D:
        raise ValueError(f"{D} days of blobs but {len(dates)} dates in the header")
    if "products" in header:
        check_products(header["products"], D, path)
    H = int(header.get("hours_per_day", 24))
    for d, tb in enumerate(day_blobs):
        if len(tb) != NT:
            raise ValueError(f"day {dates[d]}: {len(tb)} tiles, expected {NT}")
        for t, b in enumerate(tb):
            (y0, y1), (x0, x1) = TILES[t]
            s = wetdry.peek_any(b)["s"]
            if s != [H, y1 - y0, x1 - x0]:
                raise ValueError(f"day {dates[d]} tile {t}: shape {s}, expected {[H, y1 - y0, x1 - x0]}")
    h = dict(header, version=VERSION, n_days=D, tiles=[TY, TX], grid=[NY, NX], hours_per_day=H,
             layout="tile-major")
    idx = np.zeros((NT, D, 3), "<i8")
    off = 0
    for t in range(NT):
        for d in range(D):
            b = day_blobs[d][t]
            idx[t, d] = (off, len(b), digest(h, dates[d], t, b))
            off += len(b)
    h["index_bytes"] = idx.nbytes
    hb = json.dumps(h, separators=(",", ":"), sort_keys=True).encode()
    tmp = f"{path}.tmp"
    with open(tmp, "wb") as f:
        f.write(MAGIC + struct.pack("<HI", VERSION, len(hb))
                + hashlib.sha256(hb + idx.tobytes()).digest() + hb + idx.tobytes())
        for t in range(NT):
            for d in range(D):
                f.write(day_blobs[d][t])
    try:
        Pack(tmp).verify()
    except Exception:
        os.unlink(tmp)
        raise
    os.replace(tmp, path)


def _local_file(src):
    """The local path of `src` if it is a plain path to an existing file, else None
    (URLs, including file://, are read through fsspec)."""
    if isinstance(src, os.PathLike) or (isinstance(src, str) and "://" not in src):
        p = os.fspath(src)
        return p if os.path.isfile(p) else None
    return None


class Pack:
    """Read a month pack from a local path or URL, decoding only the tiles needed.

    backend: "rust" (the neve_rs extension), "numba" (the reference decoder) or None
    for the default (see neve.get_backend). Both give bit-identical values. With "rust", a
    local file is read and decoded entirely in Rust; a URL is read through fsspec and
    its blobs are decoded in Rust. Safe to use from several threads.

    Reading: opening costs one read of HEAD_READ bytes (preamble, header and index). A
    read of several tile-days fetches exactly their byte ranges, merged where they are
    adjacent or nearly so (see merge_ranges) and, for a URL, fetched up to FETCH_THREADS
    at a time: one tile-day is one request, a tile's month one request, a global day 256
    requests in flight 16 at a time. There is no read-ahead."""

    def __init__(self, src, backend=None):
        self.src = src
        self.backend = _backend.resolve(backend)
        self._lock = threading.Lock()       # one file handle: seek + read must not interleave
        self._rs_pack = None
        self.local = _local_file(src) is not None
        # No read-ahead (cache_type "none"): fsspec's default (a 5 MiB read-ahead block)
        # would fetch megabytes for a tile-day of a few tens of kB.
        fs, path = url_to_fs(src)
        self.f = fs.open(path, "rb", cache_type="none")
        # Stateless range reads (fsspec's AbstractBufferedFile._fetch_range, e.g. Hugging
        # Face, HTTP, S3) can run concurrently without the seek lock.
        self._ranged = None if self.local else getattr(self.f, "_fetch_range", None)
        t = time.perf_counter()
        with self._lock:
            self.f.seek(0)
            first = self.f.read(HEAD_READ)     # one request: preamble, header and index
        _note("read", bytes=len(first), requests=1, seconds=time.perf_counter() - t, local=self.local)
        pre = first[:42]
        if len(pre) < 42:
            raise ValueError(f"{src}: truncated")
        if pre[:4] != MAGIC:
            raise ValueError(f"{src}: not a month pack")
        ver, hl = struct.unpack("<HI", pre[4:10])
        if ver != VERSION:
            raise ValueError(f"{src}: unsupported pack version {ver}")
        need = 42 + hl
        hb = first[42:need] if len(first) >= need else self._read(42, hl)
        self.header = h = json.loads(hb)
        n = h["index_bytes"]
        ib = first[need:need + n] if len(first) >= need + n else self._read(need, n)
        if hashlib.sha256(hb + ib).digest() != pre[10:42]:
            raise ValueError(f"{src}: header/index checksum mismatch")
        self.dates = h["dates"]
        self.H = h["hours_per_day"]
        # per day: "era5" (final) or "era5t" (provisional); no key means all final
        self.products = check_products(h.get("products"), h["n_days"], src)
        self.index = np.frombuffer(ib, "<i8").reshape(len(TILES), h["n_days"], 3)
        self.data0 = 42 + hl + n

    @property
    def _rs(self):
        """neve_rs.Pack on the same file (Rust backend, local file), opened on first use."""
        if self.backend != "rust" or self._rs_pack is False:
            return None
        if self._rs_pack is None:
            path = _local_file(self.src)
            rs = _backend.neve_rs().Pack(path) if path else False
            # products: neve_rs builds before the key have no getter (nothing to compare)
            if rs and (rs.dates != list(self.dates) or rs.hours_per_day != self.H
                       or getattr(rs, "products", self.products) != self.products):
                raise ValueError(f"{self.src}: changed while open")
            self._rs_pack = rs
        return self._rs_pack or None

    def _read(self, off, n):
        """Exactly n bytes at offset off: one request."""
        t = time.perf_counter()
        if self._ranged is not None:
            b = self._ranged(off, off + n)
        else:
            with self._lock:
                self.f.seek(off)
                b = self.f.read(n)
        _note("read", bytes=len(b), requests=1, seconds=time.perf_counter() - t, local=self.local)
        if len(b) != n:
            raise ValueError(f"{self.src}: truncated (wanted {n} bytes at {off}, got {len(b)})")
        return b

    def _fetch(self, ranges):
        """Bytes of each [start, end) in `ranges` (absolute offsets), as memoryviews in the
        same order. Merged into as few requests as merge_ranges allows; remote requests run
        concurrently."""
        reqs = merge_ranges(ranges)
        if len(reqs) > 1 and self._ranged is not None:
            got = list(_fetch_pool().map(lambda r: self._read(r[0], r[1] - r[0]), reqs))
        else:
            got = [self._read(a, b - a) for a, b in reqs]
        starts = [a for a, _ in reqs]
        views = [memoryview(g) for g in got]
        out = []
        import bisect
        for a, b in ranges:
            k = bisect.bisect_right(starts, a) - 1
            out.append(views[k][a - starts[k]:b - starts[k]])
        return out

    def _decode(self, t, d, b):
        from . import wetdry
        if digest(self.header, self.dates[d], t, b) != self.index[t, d, 2]:
            raise ValueError(f"{self.src}: tile {t} day {self.dates[d]} does not match its index digest")
        a = wetdry.decode_any(b)
        (y0, y1), (x0, x1) = TILES[t]
        if a.shape != (self.H, y1 - y0, x1 - x0):
            raise ValueError(f"{self.src}: tile {t} day {self.dates[d]} has shape {a.shape}")
        return a

    def _note_local(self, tiles, days, seconds):
        """Report a read + decode done in Rust on a local file (observers only)."""
        if _observers:
            t, d = np.asarray(tiles, int), np.asarray(days, int)
            n = int(self.index[t[:, None], d[None, :], 1].sum())
            _note("read", bytes=n, requests=0, seconds=0.0, local=True)
            _note("decode", blobs=len(t) * len(d), seconds=seconds)

    def tiles_days(self, tiles, days, threads=None):
        """Decode the given tiles for the given day indexes: {tile: [(hours, tile rows,
        tile columns) array per day]}. Only those tile-days' bytes are fetched (see the
        class docstring). threads: Rust backend only (default all cores)."""
        tiles, days = [int(t) for t in tiles], [int(d) for d in days]
        if not tiles or not days:
            return {t: [] for t in tiles}
        rs = self._rs
        if rs is not None:
            t0 = time.perf_counter()
            out = {}
            for t in tiles:
                a = rs.tile_days(t, days, threads)
                out[t] = [a[k * self.H:(k + 1) * self.H] for k in range(len(days))]
            self._note_local(tiles, days, time.perf_counter() - t0)
            return out
        keys = [(t, d) for t in tiles for d in days]
        rng = [(self.data0 + int(self.index[t, d, 0]),
                self.data0 + int(self.index[t, d, 0] + self.index[t, d, 1])) for t, d in keys]
        blobs = [bytes(v) for v in self._fetch(rng)]
        for (t, d), b in zip(keys, blobs):
            if digest(self.header, self.dates[d], t, b) != self.index[t, d, 2]:
                raise ValueError(f"{self.src}: tile {t} day {self.dates[d]} does not match its index digest")
        t0 = time.perf_counter()
        if self.backend == "rust":                  # not a local file: Rust decodes the bytes
            spans, o = [], 0
            for b in blobs:
                spans.append((o, len(b)))
                o += len(b)
            arrs = _backend.neve_rs().decode_blobs(b"".join(blobs), spans, threads)
        else:
            from . import wetdry
            arrs = [wetdry.decode_any(b) for b in blobs]
        _note("decode", blobs=len(blobs), seconds=time.perf_counter() - t0)
        out = {t: [] for t in tiles}
        for (t, d), a in zip(keys, arrs):
            (y0, y1), (x0, x1) = TILES[t]
            if a.shape != (self.H, y1 - y0, x1 - x0):
                raise ValueError(f"{self.src}: tile {t} day {self.dates[d]} has shape {a.shape}")
            out[t].append(a)
        return out

    def tile_days(self, t, days, threads=None):
        """Decode tile t for the given day indexes: a list of (hours, tile rows, tile
        columns) arrays. A run of consecutive days is one contiguous read. threads: Rust
        backend only (default all cores; the days are decoded in parallel)."""
        days = [int(d) for d in days]
        if not days:
            return []
        return self.tiles_days([t], days, threads)[int(t)]

    def tile(self, day, t):
        return self.tile_days(t, [day])[0]

    def verify(self):
        """Structure and digests of every blob, without decoding: offsets contiguous,
        file length exact, every blob bound to its (date, tile). Returns blob count."""
        flat = self.index.reshape(-1, 3)
        if flat[0, 0] != 0 or (flat[1:, 0] != flat[:-1, 0] + flat[:-1, 1]).any() or (flat[:, 1] <= 0).any():
            raise ValueError(f"{self.src}: index offsets are not contiguous")
        end = self.data0 + int(flat[-1, 0] + flat[-1, 1])
        with self._lock:
            self.f.seek(0, 2)
            size = self.f.tell()
        if size != end:
            raise ValueError(f"{self.src}: file is {size} bytes, index says {end}")
        for t in range(len(TILES)):
            o0 = int(self.index[t, 0, 0])
            buf = self._read(self.data0 + o0, int(self.index[t, -1, 0] + self.index[t, -1, 1]) - o0)
            for d in range(len(self.dates)):
                o, n = int(self.index[t, d, 0]) - o0, int(self.index[t, d, 1])
                if digest(self.header, self.dates[d], t, buf[o:o + n]) != self.index[t, d, 2]:
                    raise ValueError(f"{self.src}: tile {t} day {self.dates[d]} digest mismatch")
        return flat.shape[0]

    def read(self, days=None, lat=(-90, 90), lon=(0, 360), threads=None):
        """Decode a box. days: indexes into the month (default all). lat/lon in degrees;
        lon may wrap (e.g. (350, 10)); a 360-degree span is the whole globe.
        Returns (array (hours, ny, nx), lats, lons)."""
        yi = np.flatnonzero((LAT >= lat[0]) & (LAT <= lat[1]))
        xi = lon_index(lon)
        return self.read_index(days, yi, xi, threads), LAT[yi], LON[xi]

    def read_index(self, days, yi, xi, threads=None):
        """Decode days (indexes into the month; None: all) at grid rows `yi` (ascending)
        and grid columns `xi` (any order): (hours, len(yi), len(xi)) float32. The tiles
        the box touches are fetched together (see the class docstring)."""
        days = list(range(len(self.dates))) if days is None else [int(d) for d in days]
        yi, xi = np.asarray(yi, int), np.asarray(xi, int)
        rs = self._rs
        if rs is not None and days and len(yi) and len(xi) and \
                np.array_equal(yi, np.arange(yi[0], yi[0] + len(yi))):
            t0 = time.perf_counter()
            a = rs.read_index(days=days, rows=(int(yi[0]), int(yi[-1]) + 1),
                              cols=xi.tolist(), threads=threads)
            if _observers:
                self._note_local(touched_tiles(yi, xi), days, time.perf_counter() - t0)
            return a
        H = self.H
        out = np.full((len(days) * H, len(yi), len(xi)), np.nan, np.float32)
        touched = self._touched(yi, xi)
        if not days or not touched:
            return out
        ypos = {y: i for i, y in enumerate(yi)}; xpos = {x: i for i, x in enumerate(xi)}
        got = self.tiles_days([t for t, _, _ in touched], days, threads)
        for t, ys, xs in touched:
            (y0, _), (x0, _) = TILES[t]
            for k, a in enumerate(got[t]):
                sub = a[:, ys[0] - y0:ys[-1] - y0 + 1][:, :, [x - x0 for x in xs]]
                out[k * H:(k + 1) * H, ypos[ys[0]]:ypos[ys[-1]] + 1, [xpos[x] for x in xs]] = sub
        return out

    @staticmethod
    def _touched(yi, xi):
        """[(tile, rows in it, columns in it)] for the tiles the rows/columns touch."""
        yset, xset = set(int(y) for y in yi), set(int(x) for x in xi)
        out = []
        for t, ((y0, y1), (x0, x1)) in enumerate(TILES):
            ys = [y for y in range(y0, y1) if y in yset]
            xs = [x for x in range(x0, x1) if x in xset]
            if ys and xs:
                out.append((t, ys, xs))
        return out
