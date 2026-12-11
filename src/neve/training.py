"""Névé ERA5 as training data: shuffled, sharded, prefetched samples for PyTorch, JAX or NumPy.

    from neve.training import NeveDataset            # a torch IterableDataset
    ds = NeveDataset(
        variables=["2m_temperature", "10m_u_component_of_wind", "mean_sea_level_pressure"],
        profile="standard", start="1990-01-01", end="2019-12-31",
        patch=(128, 256), shuffle=True, seed=0, cache_dir="/big/disk/neve-cache",
    )
    loader = torch.utils.data.DataLoader(ds, batch_size=8, num_workers=4)
    for epoch in range(10):
        ds.set_epoch(epoch)
        for x in loader:                             # (8, 3, 128, 256) float32
            ...

    from neve.training import NeveStream             # the same without torch
    for x in NeveStream(...).batches(8):             # NumPy (8, C, Y, X); jax.device_put(x)
        ...

How it works. A stored blob holds one 16 x 16 tile (about 45 x 90 points) of one
variable for a whole day, so decoding one hour costs as much as decoding 24. The
dataset therefore works in *units* of one day (and, with patches, one patch position):
it decodes every variable for that day over only the tiles the unit needs, normalises
it once, and yields all its hours. Units are shuffled per epoch (seeded) and split
across distributed ranks and DataLoader workers, so each sample appears exactly once
per epoch; samples from the last few units are mixed in a shuffle buffer, and the next
unit is decoded in a background thread while the current one is consumed.

Sample shapes: (C, Y, X) per hour, or (W, C, Y, X) with `window=W` (W hours, every
`window_step` hours, starting at the sample's time). Channels follow `variables`.

Precision: every value is within `ds.error_bounds[name]` (in `ds.units[name]`) of
ERA5; after normalisation, within `ds.error_bounds_normalized[name]`.
"""
import calendar
import collections
import datetime as dt
import hashlib
import json
import os
import pathlib
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from . import backend as _backend
from . import pack
from .dataset import REPO, _short, _time_range
from .tiers import PROFILES, TIERS, UNITS

__all__ = ["NeveStream", "NeveDataset", "compute_stats", "load_stats"]

UNIT_BYTES_TARGET = 2 << 30          # automatic shuffle buffer: about 2 GiB of decoded units
MAX_OPEN_PACKS = 256


def _arco():
    from .build import ARCO
    return ARCO


def _rng(*key):
    return np.random.default_rng([int(k) & 0xFFFFFFFF for k in key])


class NeveStream:
    """Framework-agnostic training stream over Névé ERA5 (NumPy float32 samples).

    variables:   ARCO-ERA5 long names or ERA5 short names, in channel order.
    profile:     "compact", "standard" or "fine"; `tiers={"t2m": 4}` overrides per variable.
    start, end:  inclusive, as in neve.open_dataset (a date-only `end` is the whole day).
    lat, lon:    optional box in degrees, (south, north) and (west, east), lon may cross 0.
    patch:       (rows, cols): random patches of this size inside the box (or the globe,
                 where patches may wrap past 0 E). None: the whole box every sample.
    patches_per_hour: with `patch`, how many patches each hour contributes per epoch.
    window:      None: samples (C, Y, X). An int W: samples (W, C, Y, X), W frames
                 `window_step` hours apart starting at the sample's hour; only windows
                 that lie entirely inside [start, end] are used.
    hours_of_day: optional list of hours (0-23) to use as sample times, e.g. [0, 6, 12, 18].
    shuffle, seed: seeded shuffle of units and of samples within the shuffle buffer;
                 call set_epoch(e) before each epoch for a new order (and new patches).
    shuffle_buffer: units whose samples are mixed (default: as many as fit about 2 GiB,
                 at least 2, at most 32).
    prefetch:    units decoded ahead in a background thread (default 1; 0 = none).
    normalize:   False, or True to yield (x - mean) / std per variable, using `stats`.
    stats:       {name: {"mean": m, "std": s}} or a JSON file from compute_stats; with
                 normalize=True and no stats, they are computed from a sample of days
                 (stats_days) and saved as JSON in cache_dir (or stats_path).
    fill_nan:    None keeps NaN (land in sea_surface_temperature and wave height);
                 a number replaces NaN after normalisation.
    meta:        False yields arrays; True yields dicts {"x", "time" (hours since 1970),
                 "row", "col" (grid indexes of the top-left corner), "patch"}.
    root:        a local folder holding the dataset tree (tier{N}/{var}/{YYYY}/...).
                 Default: the Hugging Face dataset, month files downloaded on demand
                 into `cache_dir` (default: the Hugging Face cache).
    revision:    Hugging Face revision; resolved to a commit when the stream is created,
                 so every worker reads the same version (ds.revision_sha).
    missing:     "error" (default) if a needed month file is not published, or "skip"
                 to leave those days out.
    rank, world_size: distributed training (default: from torch.distributed when it is
                 initialised, else 0 and 1).
    even:        give every rank the same number of units per epoch by dropping up to
                 world_size - 1 units (different ones each epoch). Default False: every
                 sample exactly once per epoch; ranks may differ by one unit.
    threads:     decoder threads per process (default: CPU cores / processes per node).
    backend:     "rust", "numba" or None (default: neve.get_backend()).
    """

    def __init__(self, variables, profile="standard", start=None, end=None, *, lat=None, lon=None,
                 patch=None, patches_per_hour=1, window=None, window_step=1, hours_of_day=None,
                 shuffle=True, seed=0, shuffle_buffer=None, prefetch=1,
                 normalize=False, stats=None, stats_days=8, stats_path=None, fill_nan=None, meta=False,
                 root=None, repo=REPO, revision=None, cache_dir=None, missing="error",
                 rank=None, world_size=None, even=False, threads=None, backend=None, tiers=None):
        if start is None:
            raise ValueError("give start and end")
        if profile not in PROFILES:
            raise ValueError(f"unknown profile {profile!r}; choose from {sorted(PROFILES)}")
        if isinstance(variables, str):
            variables = [variables]
        self._packs = collections.OrderedDict()
        self._paths = {}
        self._lock = threading.Lock()
        arco = _arco()
        self.short = [_short(v) for v in variables]
        if len(set(self.short)) != len(self.short):
            raise ValueError(f"variables repeat: {variables}")
        self.channels = [arco[v] for v in self.short]
        self.profile = profile
        self.tiers = [int((tiers or {}).get(v, (tiers or {}).get(arco[v], PROFILES[profile][v])))
                      for v in self.short]
        self.error_bounds = {arco[v]: TIERS[v][t] for v, t in zip(self.short, self.tiers)}
        self.units = {arco[v]: UNITS[v] for v in self.short}

        self.s, self.e = _time_range(start, end)
        self.start, self.end = str(self.s), str(self.e)
        self.shuffle, self.seed, self.epoch = bool(shuffle), int(seed), 0
        self.prefetch = int(prefetch)
        self.fill_nan, self.meta = fill_nan, bool(meta)
        self.threads, self.backend = threads, backend
        self.even = bool(even)
        if missing not in ("error", "skip"):
            raise ValueError("missing: 'error' or 'skip'")

        # where the files are
        self.root = None if root is None else str(pathlib.Path(root).expanduser())
        if self.root is not None and "://" in self.root:
            raise ValueError("root must be a local folder (the Hugging Face dataset is the default)")
        self.repo, self.revision = repo, revision
        self.cache_dir = None if cache_dir is None else str(pathlib.Path(cache_dir).expanduser())
        self.revision_sha = None          # the commit `revision` resolved to (Hugging Face)

        # space: box rows (contiguous) and columns (may wrap), and patches
        if lat is None:
            self.y0, self.y1 = 0, pack.NY
        else:
            yi = np.flatnonzero((pack.LAT >= min(lat)) & (pack.LAT <= max(lat)))
            if len(yi) == 0:
                raise ValueError(f"lat={lat} contains no grid rows")
            self.y0, self.y1 = int(yi[0]), int(yi[-1]) + 1
        self.cols = np.arange(pack.NX) if lon is None else pack.lon_index(lon)
        if len(self.cols) == 0:
            raise ValueError(f"lon={lon} contains no grid columns")
        self.lat, self.lon = lat, lon
        self.wrap = len(self.cols) == pack.NX
        ny, nx = self.y1 - self.y0, len(self.cols)
        if patch is not None:
            ph, pw = int(patch[0]), int(patch[1])
            if not (0 < ph <= ny and 0 < pw <= nx):
                raise ValueError(f"patch {patch} does not fit the box ({ny} x {nx} points)")
            self.patch = (ph, pw)
            self.patches_per_hour = int(patches_per_hour)
        else:
            self.patch, self.patches_per_hour = None, 1
        self.sample_hw = self.patch or (ny, nx)

        # time: calendar days covering [start, end], the files they need, hours per day
        self._plan_time(missing)
        self.window = None if window is None else int(window)
        self.window_step = int(window_step)
        W = 1 if self.window is None else self.window
        if W < 1 or self.window_step < 1:
            raise ValueError("window and window_step must be positive")
        self.offsets = np.arange(W) * self.window_step          # in steps (hours when H = 24)
        self.hours_of_day = None if hours_of_day is None else sorted({int(h) for h in hours_of_day})
        self._plan_units()

        C = len(self.short)
        unit_bytes = 4 * C * self.H * self.sample_hw[0] * self.sample_hw[1]
        self.shuffle_buffer = int(shuffle_buffer) if shuffle_buffer is not None else \
            int(np.clip(UNIT_BYTES_TARGET // max(unit_bytes, 1), 2, 32))

        self.rank, self.world_size = _dist(rank, world_size)
        if not 0 <= self.rank < self.world_size:
            raise ValueError(f"rank {self.rank} not in 0..{self.world_size - 1}")

        # normalisation: stats are kept when given; applied only with normalize=True
        self.normalize = bool(normalize)
        self.stats = None
        if stats is not None:
            self.stats = load_stats(stats, self.channels)
        elif self.normalize:
            self.stats = self._auto_stats(stats_days, stats_path)
        self.mean = self.std = self.error_bounds_normalized = None
        if self.stats is not None:
            std = np.array([self.stats[c]["std"] for c in self.channels], np.float32)
            self.error_bounds_normalized = {c: self.error_bounds[c] / float(s)
                                            for c, s in zip(self.channels, std)}
            if self.normalize:
                self.mean = np.array([self.stats[c]["mean"] for c in self.channels], np.float32)
                self.std = std

    # ------------------------------------------------------------------ planning

    def _file(self, var, tier, month):
        return f"tier{tier}/{var}/{month[:4]}/{month}.e5c"

    def _plan_time(self, missing):
        d0, d1 = self.s.date(), self.e.date()
        self.days = [d0 + dt.timedelta(days=k) for k in range(int((d1 - d0).days) + 1)]
        months = sorted({f"{d.year:04d}-{d.month:02d}" for d in self.days})
        need = {(v, t, m) for v, t in zip(self.short, self.tiers) for m in months}
        if self.root is not None:
            present = {k for k in need if os.path.isfile(os.path.join(self.root, self._file(*k)))}
        else:
            present = self._hf_present(need)
        absent = sorted(need - present, key=lambda k: (k[2], k[0]))
        if absent and missing == "error":
            names = [self._file(*k) for k in absent]
            more = f" (and {len(names) - 3} more)" if len(names) > 3 else ""
            raise FileNotFoundError(f"not published (yet): {', '.join(names[:3])}{more}; "
                                    f"pass missing='skip' to leave those days out")
        bad_months = {k[2] for k in absent}
        # Hours per day and the dates each file holds: from the headers of local files
        # (a small read each); for the Hugging Face dataset 24 hours and whole calendar
        # months, checked when a file is opened.
        self.H = 24
        dates = collections.defaultdict(list)        # month -> [set of dates per variable]
        if self.root is not None:
            Hs = set()
            for (v, t, m) in sorted(present):
                hdr = _read_header(os.path.join(self.root, self._file(v, t, m)))
                Hs.add(int(hdr["hours_per_day"]))
                dates[m].append(set(hdr["dates"]))
            if len(Hs) > 1:
                raise ValueError(f"files disagree on hours per day: {sorted(Hs)}")
            if Hs:
                self.H = Hs.pop()
        if 24 % self.H:
            raise ValueError(f"{self.H} hours per day does not divide 24")
        self.day_month, self.day_ok = [], []
        for d in self.days:
            m, iso = f"{d.year:04d}-{d.month:02d}", d.isoformat()
            ok = m not in bad_months
            if ok and m in dates and not all(iso in ds for ds in dates[m]):
                if missing == "error":
                    raise FileNotFoundError(f"{iso} is missing from some {m} files under {self.root}")
                ok = False
            self.day_month.append(m)
            self.day_ok.append(ok)
        self.files = sorted(self._file(*k) for k in present)

    def _hf_present(self, need):
        from huggingface_hub import HfApi, try_to_load_from_cache
        try:
            api = HfApi()
            self.revision_sha = api.dataset_info(self.repo, revision=self.revision).sha
            listed = set(api.list_repo_files(self.repo, repo_type="dataset", revision=self.revision_sha))
            return {k for k in need if self._file(*k) in listed}
        except Exception as e:                    # offline: what the cache already holds
            present = set()
            for k in need:
                p = try_to_load_from_cache(self.repo, self._file(*k), cache_dir=self.cache_dir,
                                           revision=self.revision, repo_type="dataset")
                if isinstance(p, str):
                    present.add(k)
            if not present:
                raise ConnectionError(f"cannot list {self.repo} on Hugging Face and nothing is cached: {e}")
            return present

    def _plan_units(self):
        H, nd = self.H, len(self.days)
        step_h = 24 // H
        G = nd * H
        g = np.arange(G)
        t0 = np.datetime64(self.days[0].isoformat(), "h")
        self.step_time = t0 + g * np.timedelta64(step_h, "h")
        s, e = np.datetime64(self.s, "h"), np.datetime64(self.e, "h")
        inside = (self.step_time >= s) & (self.step_time <= e) & np.repeat(self.day_ok, H)
        last = int(self.offsets[-1])
        ok = inside.copy()
        for o in self.offsets[1:]:
            ok[:G - o] &= inside[o:]
        if last:
            ok[G - last:] = False
        if self.hours_of_day is not None:
            ok &= np.isin((g % H) * step_h, self.hours_of_day)
        self.anchor_ok = ok
        per_day = ok.reshape(nd, H).sum(1)
        days = np.flatnonzero(per_day)
        P = self.patches_per_hour
        self.unit_day = np.repeat(days, P)
        self.unit_j = np.tile(np.arange(P), len(days))
        self.unit_size = per_day[self.unit_day]
        if len(self.unit_day) == 0:
            raise ValueError("no samples: the range holds no hour with all its data available")

    # ------------------------------------------------------------------ public info

    def __len__(self):
        """Samples this rank yields per epoch (all its workers together)."""
        return int(sum(self.unit_size[u] for u in self._rank_units(self.epoch)))

    @property
    def num_samples_total(self):
        """Samples per epoch over all ranks (every unit once)."""
        return int(self.unit_size.sum())

    @property
    def sample_shape(self):
        C = len(self.channels)
        return ((C,) if self.window is None else (self.window, C)) + tuple(self.sample_hw)

    def coords(self):
        """(latitudes, longitudes) of the box (patches are slices of it, or wrap on the globe)."""
        return pack.LAT[self.y0:self.y1], pack.LON[self.cols]

    def set_epoch(self, epoch):
        """Set the epoch before iterating: it seeds the shuffle and the patch positions."""
        self.epoch = int(epoch)

    def describe(self):
        return {"channels": self.channels, "profile": self.profile,
                "tiers": dict(zip(self.channels, self.tiers)), "error_bounds": self.error_bounds,
                "units": self.units, "start": self.start, "end": self.end,
                "box": {"rows": [self.y0, self.y1], "cols": [int(self.cols[0]), int(self.cols[-1])]},
                "patch": self.patch, "window": self.window, "window_step": self.window_step,
                "samples_per_epoch": self.num_samples_total, "units_per_epoch": len(self.unit_day),
                "hours_per_day": self.H, "revision": self.revision_sha, "root": self.root}

    def __repr__(self):
        return (f"NeveStream({len(self.channels)} variables, {self.profile}, {self.start} .. {self.end}, "
                f"sample {self.sample_shape}, {self.num_samples_total} samples/epoch)")

    # ------------------------------------------------------------------ pickling (DataLoader workers)

    def __getstate__(self):
        st = self.__dict__.copy()
        st["_packs"], st["_lock"], st["_paths"] = None, None, {}
        return st

    def __setstate__(self, st):
        self.__dict__.update(st)
        self._packs = collections.OrderedDict()
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ files and packs

    def local_path(self, var, tier, month):
        """Local path of a month file, downloading it from Hugging Face if needed."""
        f = self._file(var, tier, month)
        if self.root is not None:
            return os.path.join(self.root, f)
        p = self._paths.get(f)
        if p is None:
            from huggingface_hub import hf_hub_download
            p = hf_hub_download(self.repo, f, repo_type="dataset", revision=self.revision_sha or self.revision,
                                cache_dir=self.cache_dir)
            self._paths[f] = p
        return p

    def download(self, max_workers=8):
        """Fetch every month file this stream needs now (otherwise on first use)."""
        if self.root is not None:
            return self.root
        from huggingface_hub import snapshot_download
        return snapshot_download(self.repo, repo_type="dataset", revision=self.revision_sha or self.revision,
                                 allow_patterns=self.files, cache_dir=self.cache_dir, max_workers=max_workers)

    def _pack(self, var, tier, month):
        key = (var, tier, month)
        with self._lock:
            P = self._packs.get(key)
            if P is not None:
                self._packs.move_to_end(key)
                return P
        P = pack.Pack(self.local_path(var, tier, month), backend=self.backend)
        if P.H != self.H:
            raise ValueError(f"{P.src}: {P.H} hours per day, expected {self.H}")
        with self._lock:
            self._packs[key] = P
            while len(self._packs) > MAX_OPEN_PACKS:
                self._packs.popitem(last=False)
        return P

    # ------------------------------------------------------------------ decoding

    def decode(self, g0, g1, rows, cols, threads=None):
        """Decode steps g0..g1 (end exclusive, along the stream's hour axis) for every
        variable at grid rows (y0, y1) and grid columns `cols`: (g1 - g0, C, Y, X)
        float32, not normalised."""
        H = self.H
        cols = np.asarray(cols, np.int64)
        out = np.empty((g1 - g0, len(self.short), rows[1] - rows[0], len(cols)), np.float32)
        items = []
        for c, (v, t) in enumerate(zip(self.short, self.tiers)):
            for k in range(g0 // H, (g1 - 1) // H + 1):
                h0, h1 = max(g0, k * H) - k * H, min(g1, (k + 1) * H) - k * H
                P = self._pack(v, t, self.day_month[k])
                iso = self.days[k].isoformat()
                if iso not in P.dates:
                    raise ValueError(f"{P.src} does not hold {iso}")
                d = P.dates.index(iso)
                items.append((P, d, h0, h1, k * H + h0 - g0, c))
        rs = [P._rs for P, *_ in items]
        if all(r is not None for r in rs):
            _backend.neve_rs().decode_into([(r,) + it[1:] for r, it in zip(rs, items)],
                                           (int(rows[0]), int(rows[1])), cols.tolist(), out, threads)
        else:
            yi = np.arange(rows[0], rows[1])
            for P, d, h0, h1, to, c in items:
                out[to:to + h1 - h0, c] = P.read_index([d], yi, cols, threads)[h0:h1]
        return out

    def _region(self, u, epoch):
        """Rows, columns and patch number of unit u."""
        if self.patch is None:
            return (self.y0, self.y1), self.cols
        ph, pw = self.patch
        r = _rng(self.seed, epoch, self.unit_day[u], self.unit_j[u], 0x9A7C)
        y = self.y0 + int(r.integers(0, self.y1 - self.y0 - ph + 1))
        if self.wrap:
            x0 = int(r.integers(0, pack.NX))
            cols = (x0 + np.arange(pw)) % pack.NX
        else:
            j = int(r.integers(0, len(self.cols) - pw + 1))
            cols = self.cols[j:j + pw]
        return (y, y + ph), cols

    def load_unit(self, u, epoch=None, threads=None):
        """Decode unit u: (list of samples, list of meta dicts)."""
        epoch = self.epoch if epoch is None else epoch
        H = self.H
        k = int(self.unit_day[u])
        anchors = np.flatnonzero(self.anchor_ok[k * H:(k + 1) * H]) + k * H
        g0, g1 = int(anchors[0]), int(anchors[-1] + self.offsets[-1]) + 1
        rows, cols = self._region(u, epoch)
        a = self.decode(g0, g1, rows, cols, threads)
        if self.mean is not None:
            a -= self.mean[None, :, None, None]
            a /= self.std[None, :, None, None]
        if self.fill_nan is not None:
            np.nan_to_num(a, copy=False, nan=float(self.fill_nan))
        xs, metas = [], []
        for g in anchors:
            i = int(g - g0)
            xs.append(a[i] if self.window is None else a[i + self.offsets])
            metas.append({"time": np.int64(self.step_time[g].astype("datetime64[h]").astype(np.int64)),
                          "row": np.int64(rows[0]), "col": np.int64(cols[0]),
                          "patch": np.int64(self.unit_j[u])})
        return xs, metas

    # ------------------------------------------------------------------ iteration

    def _epoch_units(self, epoch):
        n = len(self.unit_day)
        order = _rng(self.seed, epoch, 0x5EED).permutation(n) if self.shuffle else np.arange(n)
        if self.even:
            order = order[:n - n % self.world_size] if n >= self.world_size else order[:0]
        return order

    def _rank_units(self, epoch):
        return self._epoch_units(epoch)[self.rank::self.world_size]

    def shard_units(self, worker=0, num_workers=1, epoch=None):
        """Unit indexes this (rank, worker) processes in an epoch, in order."""
        epoch = self.epoch if epoch is None else epoch
        return self._rank_units(epoch)[worker::num_workers]

    def _default_threads(self, num_workers):
        if self.threads:
            return int(self.threads)
        local = int(os.environ.get("LOCAL_WORLD_SIZE", "1") or 1)
        return max(1, (os.cpu_count() or 1) // max(1, num_workers * local))

    def iter_samples(self, worker=0, num_workers=1, epoch=None):
        """Samples of one shard (this rank, worker `worker` of `num_workers`)."""
        epoch = self.epoch if epoch is None else epoch
        units = list(self.shard_units(worker, num_workers, epoch))
        threads = self._default_threads(num_workers)
        rng = _rng(self.seed, epoch, self.rank, worker, 0xB0F)
        cap = self.shuffle_buffer * self.H         # a unit holds at most H samples
        buf = []

        def emit(i):
            x, m = buf[i]
            buf[i] = buf[-1]
            buf.pop()
            return dict(m, x=x) if self.meta else x

        for xs, metas in self._loaded(units, epoch, threads):
            if not self.shuffle:
                for x, m in zip(xs, metas):
                    yield dict(m, x=x) if self.meta else x
                continue
            buf.extend(zip(xs, metas))
            while len(buf) > cap:
                yield emit(int(rng.integers(len(buf))))
        while buf:
            yield emit(int(rng.integers(len(buf))))

    def _loaded(self, units, epoch, threads):
        """Decoded units in order, `prefetch` of them decoded ahead in a thread."""
        if self.prefetch <= 0:
            for u in units:
                yield self.load_unit(u, epoch, threads)
            return
        ex = ThreadPoolExecutor(1, thread_name_prefix="neve-prefetch")
        q = collections.deque()
        it = iter(units)
        try:
            for u in it:
                q.append(ex.submit(self.load_unit, u, epoch, threads))
                if len(q) > self.prefetch:
                    break
            while q:
                res = q.popleft().result()
                for u in it:
                    q.append(ex.submit(self.load_unit, u, epoch, threads))
                    break
                yield res
        finally:
            for f in q:
                f.cancel()
            ex.shutdown(wait=False, cancel_futures=True)

    def __iter__(self):
        return self.iter_samples()

    def batches(self, batch_size, drop_last=False, worker=0, num_workers=1, epoch=None):
        """NumPy batches: arrays (B, ...) or, with meta=True, dicts of stacked arrays."""
        acc = []
        for s in self.iter_samples(worker, num_workers, epoch):
            acc.append(s)
            if len(acc) == batch_size:
                yield _stack(acc)
                acc = []
        if acc and not drop_last:
            yield _stack(acc)

    # ------------------------------------------------------------------ statistics

    def compute_stats(self, n_days=8, path=None, seed=None):
        """Per-variable mean and std over `n_days` random days in [start, end] (every hour,
        the stream's box, NaN ignored), in float64. Saved as JSON to `path` if given."""
        ok_days = np.flatnonzero(self.anchor_ok.reshape(len(self.days), self.H).any(1))
        r = _rng(self.seed if seed is None else seed, 0x57A7)
        pick = np.sort(r.choice(ok_days, size=min(n_days, len(ok_days)), replace=False))
        C = len(self.short)
        n = np.zeros(C)
        s1 = np.zeros(C)
        s2 = np.zeros(C)
        for k in pick:
            H = self.H
            a = self.decode(int(k) * H, int(k + 1) * H, (self.y0, self.y1), self.cols,
                            self._default_threads(1))
            for c in range(C):
                v = a[:, c]
                v = v[~np.isnan(v)].astype(np.float64)
                n[c] += v.size
                s1[c] += v.sum()
                s2[c] += (v * v).sum()
        mean = s1 / np.maximum(n, 1)
        std = np.sqrt(np.maximum(s2 / np.maximum(n, 1) - mean ** 2, 0))
        out = {"neve_stats": 1, "profile": self.profile, "start": self.start, "end": self.end,
               "box": {"rows": [self.y0, self.y1], "lat": self.lat, "lon": self.lon},
               "days": [self.days[k].isoformat() for k in pick],
               "variables": {c: {"mean": float(m), "std": float(sd) if sd > 0 else 1.0,
                                 "units": self.units[c], "count": int(cnt)}
                             for c, m, sd, cnt in zip(self.channels, mean, std, n)}}
        if path is not None:
            path = pathlib.Path(path)
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(path.suffix + ".tmp")
            tmp.write_text(json.dumps(out, indent=1))
            os.replace(tmp, path)
        return out

    def _auto_stats(self, n_days, path):
        if path is None:
            key = json.dumps([self.channels, self.tiers, self.start, self.end, self.y0, self.y1,
                              int(self.cols[0]), len(self.cols), n_days, self.seed])
            h = hashlib.sha256(key.encode()).hexdigest()[:12]
            base = pathlib.Path(self.cache_dir or self.root or ".")
            path = base / f"neve-stats-{h}.json"
        path = pathlib.Path(path)
        if path.exists():
            return load_stats(path, self.channels)
        return load_stats(self.compute_stats(n_days, path), self.channels)


def _stack(samples):
    if isinstance(samples[0], dict):
        return {k: np.stack([s[k] for s in samples]) for k in samples[0]}
    return np.stack(samples)


def _read_header(path):
    """Header of a local month pack (reads only the preamble and the JSON header)."""
    import struct
    with open(path, "rb") as f:
        pre = f.read(42)
        if pre[:4] != pack.MAGIC:
            raise ValueError(f"{path}: not a month pack")
        _, hl = struct.unpack("<HI", pre[4:10])
        return json.loads(f.read(hl))


def load_stats(stats, channels=None):
    """{name: {"mean", "std"}} from a dict (long or short names, or the JSON written by
    compute_stats) or a JSON file; checks that every channel is there."""
    if isinstance(stats, (str, os.PathLike)):
        stats = json.loads(pathlib.Path(stats).read_text())
    if "variables" in stats and isinstance(stats["variables"], dict):
        stats = stats["variables"]
    arco = _arco()
    out = {}
    for k, v in stats.items():
        name = arco[_short(k)]
        if isinstance(v, dict):
            m, s = v["mean"], v["std"]
        else:
            m, s = v
        out[name] = {"mean": float(m), "std": float(s)}
    for c in channels or []:
        if c not in out:
            raise KeyError(f"stats have no entry for {c}")
        if not out[c]["std"] > 0:
            raise ValueError(f"stats: std of {c} must be positive")
    return out


def compute_stats(variables, profile="standard", start=None, end=None, n_days=8, path=None, **kw):
    """Mean and std per variable from a sample of days; see NeveStream.compute_stats."""
    return NeveStream(variables, profile, start, end, shuffle=False, **kw).compute_stats(n_days, path)


def _dist(rank, world_size):
    if rank is not None and world_size is not None:
        return int(rank), int(world_size)
    try:
        import sys
        if "torch" in sys.modules:
            import torch.distributed as td
            if td.is_available() and td.is_initialized():
                return (td.get_rank() if rank is None else int(rank),
                        td.get_world_size() if world_size is None else int(world_size))
    except Exception:
        pass
    return (0 if rank is None else int(rank)), (1 if world_size is None else int(world_size))


# ---------------------------------------------------------------------- PyTorch

_TORCH_CLASS = None


def _torch_class():
    global _TORCH_CLASS
    if _TORCH_CLASS is not None:
        return _TORCH_CLASS
    try:
        import torch
        from torch.utils.data import IterableDataset, get_worker_info
    except ImportError as e:
        raise ImportError("neve.training.NeveDataset needs PyTorch (pip install torch); "
                          "NeveStream works without it") from e

    class NeveDataset(IterableDataset):
        """PyTorch IterableDataset over Névé ERA5; arguments as NeveStream.

        Shards by DataLoader worker (torch worker_info) and by distributed rank (rank /
        world_size, default from torch.distributed). Call set_epoch(e) before each epoch
        (with persistent_workers=True the workers keep the epoch they started with).
        Yields torch float32 tensors (C, Y, X) or (W, C, Y, X), or dicts with meta=True.
        """

        def __init__(self, *args, **kwargs):
            super().__init__()
            self.stream = kwargs.pop("stream", None) or NeveStream(*args, **kwargs)

        def __iter__(self):
            wi = get_worker_info()
            w, W = (wi.id, wi.num_workers) if wi is not None else (0, 1)
            if wi is not None:
                torch.set_num_threads(1)
            for s in self.stream.iter_samples(w, W):
                if isinstance(s, dict):
                    s = dict(s, x=torch.from_numpy(np.ascontiguousarray(s["x"])))
                    yield s
                else:
                    yield torch.from_numpy(np.ascontiguousarray(s))

        def __len__(self):
            return len(self.stream)

        def set_epoch(self, epoch):
            self.stream.set_epoch(epoch)

        def __getattr__(self, name):
            if name == "stream" or name.startswith("__"):
                raise AttributeError(name)
            return getattr(self.stream, name)

        def __repr__(self):
            return "NeveDataset" + repr(self.stream)[len("NeveStream"):]

    NeveDataset.__module__ = __name__
    NeveDataset.__qualname__ = "NeveDataset"
    _TORCH_CLASS = NeveDataset
    return NeveDataset


def __getattr__(name):
    if name == "NeveDataset":
        return _torch_class()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
