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

The grid is the ERA5 0.25 deg grid: 721 latitudes from 90 to -90, 1440 longitudes
from 0 to 359.75. Tiles are a 16 x 16 split of it (about 45 x 90 points).
"""
import hashlib, json, os, struct
import numpy as np

MAGIC = b"E5CM"
VERSION = 2
NY, NX = 721, 1440
TY = TX = 16
HEAD_READ = 1 << 18          # 256 KiB: a 31-day index is 190 KiB
LAT = np.linspace(90.0, -90.0, NY)
LON = np.arange(NX) * 0.25


def split(n, k):
    edges = [int(e) for e in np.linspace(0, n, k + 1).round()]
    return list(zip(edges[:-1], edges[1:]))


YT, XT = split(NY, TY), split(NX, TX)
TILES = [(y, x) for y in YT for x in XT]   # row-major


def tiles_of(a):
    """(T, 721, 1440) -> list of (T, ty, tx) views, in TILES order."""
    return [a[:, y0:y1, x0:x1] for (y0, y1), (x0, x1) in TILES]


def digest(header, date, t, blob):
    key = json.dumps([header.get("var"), header.get("tier"), date, t]).encode()
    return int.from_bytes(hashlib.blake2b(key + blob, digest_size=8).digest(), "little", signed=True)


def lon_index(lon):
    """Longitude interval (west, east) -> column indexes, going east from `west` and
    wrapping at 0/360. A span of 360 degrees or more either way is the whole circle;
    equal endpoints are one meridian."""
    a, b = float(lon[0]), float(lon[1])
    if abs(b - a) >= 360:
        return np.arange(NX)
    lo = a % 360
    span = (b - a) % 360
    idx = np.flatnonzero(((LON - lo) % 360) <= span + 1e-9)
    return idx[np.argsort((LON[idx] - lo) % 360, kind="stable")]


def write(path, header, day_blobs):
    """header: dict (JSON-able) with at least `dates` (one per day) and normally `var`,
    `tier`, `hours_per_day`. day_blobs: list over days of lists over tiles of bytes.
    Writes to a temporary file, re-reads and checks it, then moves it into place."""
    from . import wetdry
    D, NT = len(day_blobs), len(TILES)
    dates = list(header.get("dates", []))
    if D == 0 or len(dates) != D:
        raise ValueError(f"{D} days of blobs but {len(dates)} dates in the header")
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


class Pack:
    """Read a month pack from a local path or URL, decoding only the tiles needed."""

    def __init__(self, src):
        import fsspec
        self.src = src
        self.f = fsspec.open(src, "rb").open()
        self.f.seek(0)
        first = self.f.read(HEAD_READ)     # one request covers preamble, header and index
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
        self.index = np.frombuffer(ib, "<i8").reshape(len(TILES), h["n_days"], 3)
        self.data0 = 42 + hl + n

    def _read(self, off, n):
        self.f.seek(off)
        b = self.f.read(n)
        if len(b) != n:
            raise ValueError(f"{self.src}: truncated (wanted {n} bytes at {off}, got {len(b)})")
        return b

    def _decode(self, t, d, b):
        from . import wetdry
        if digest(self.header, self.dates[d], t, b) != self.index[t, d, 2]:
            raise ValueError(f"{self.src}: tile {t} day {self.dates[d]} does not match its index digest")
        a = wetdry.decode_any(b)
        (y0, y1), (x0, x1) = TILES[t]
        if a.shape != (self.H, y1 - y0, x1 - x0):
            raise ValueError(f"{self.src}: tile {t} day {self.dates[d]} has shape {a.shape}")
        return a

    def tile_days(self, t, days):
        """Decode tile t for the given day indexes with one contiguous read."""
        days = list(days)
        if not days:
            return []
        d0, d1 = min(days), max(days)
        o0 = int(self.index[t, d0, 0])
        o1 = int(self.index[t, d1, 0] + self.index[t, d1, 1])
        buf = self._read(self.data0 + o0, o1 - o0)
        out = []
        for d in days:
            o, n = int(self.index[t, d, 0]) - o0, int(self.index[t, d, 1])
            out.append(self._decode(t, d, buf[o:o + n]))
        return out

    def tile(self, day, t):
        return self.tile_days(t, [day])[0]

    def verify(self):
        """Structure and digests of every blob, without decoding: offsets contiguous,
        file length exact, every blob bound to its (date, tile). Returns blob count."""
        flat = self.index.reshape(-1, 3)
        if flat[0, 0] != 0 or (flat[1:, 0] != flat[:-1, 0] + flat[:-1, 1]).any() or (flat[:, 1] <= 0).any():
            raise ValueError(f"{self.src}: index offsets are not contiguous")
        end = self.data0 + int(flat[-1, 0] + flat[-1, 1])
        self.f.seek(0, 2)
        if self.f.tell() != end:
            raise ValueError(f"{self.src}: file is {self.f.tell()} bytes, index says {end}")
        for t in range(len(TILES)):
            o0 = int(self.index[t, 0, 0])
            buf = self._read(self.data0 + o0, int(self.index[t, -1, 0] + self.index[t, -1, 1]) - o0)
            for d in range(len(self.dates)):
                o, n = int(self.index[t, d, 0]) - o0, int(self.index[t, d, 1])
                if digest(self.header, self.dates[d], t, buf[o:o + n]) != self.index[t, d, 2]:
                    raise ValueError(f"{self.src}: tile {t} day {self.dates[d]} digest mismatch")
        return flat.shape[0]

    def read(self, days=None, lat=(-90, 90), lon=(0, 360)):
        """Decode a box. days: indexes into the month (default all). lat/lon in degrees;
        lon may wrap (e.g. (350, 10)); a 360-degree span is the whole globe.
        Returns (array (hours, ny, nx), lats, lons)."""
        days = list(range(len(self.dates))) if days is None else list(days)
        yi = np.flatnonzero((LAT >= lat[0]) & (LAT <= lat[1]))
        xi = lon_index(lon)
        H = self.H
        out = np.full((len(days) * H, len(yi), len(xi)), np.nan, np.float32)
        ypos = {y: i for i, y in enumerate(yi)}; xpos = {x: i for i, x in enumerate(xi)}
        for t, ((y0, y1), (x0, x1)) in enumerate(TILES):
            ys = [y for y in range(y0, y1) if y in ypos]
            xs = [x for x in range(x0, x1) if x in xpos]
            if not ys or not xs:
                continue
            for k, a in enumerate(self.tile_days(t, days)):
                sub = a[:, ys[0] - y0:ys[-1] - y0 + 1][:, :, [x - x0 for x in xs]]
                out[k * H:(k + 1) * H, ypos[ys[0]]:ypos[ys[-1]] + 1, [xpos[x] for x in xs]] = sub
        return out, LAT[yi], LON[xi]
