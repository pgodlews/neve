# neve-rs

Python bindings (PyO3) to [`neve-decode`](https://github.com/pgodlews/neve/tree/main/rust/neve-decode), the Rust decoder of the Névé
compressed ERA5 format, and [`neve-encode`](https://github.com/pgodlews/neve/tree/main/rust/neve-encode), its encoder. Values are
bit-identical to the Python reference decoder and blobs byte-identical to the Python
encoder; every call releases the GIL and works on its tile-day blobs in parallel.
From 0.5.0 it also carries [`neve-geo`](https://github.com/pgodlews/neve/tree/main/rust/neve-geo),
the fast path of `neve.geo` (coordinate conversions, British National Grid references,
catalogue tile lookup).

`neve` picks it up automatically when installed (`pip install "neve[fast]"`; on Intel
Macs `neve` installs it by default, in place of numba); set
`NEVE_BACKEND=numba` to force the pure-Python decoder, `NEVE_BACKEND=rust` to require
this one.

## Build

```sh
cd rust/neve-py
maturin develop --release            # into the active virtualenv
maturin build --release -o dist      # abi3 wheel: one per platform, Python 3.11+
```

## Use

```python
import neve_rs
p = neve_rs.Pack("tier2/t2m/1979/1979-01.e5c")      # local file; check_digest=True
p.dates, p.hours_per_day, p.header
p.products                                          # per day "era5" or "era5t" (ERA5T)
p.read(days=[0])                                    # (24, 721, 1440) float32
p.read(hours=(30, 54), lat=(35, 72), lon=(350, 40)) # hour range, box crossing 0 E
p.tile(133, 0)                                      # (24, 46, 90)
p.tile_days(133, range(p.n_days))                   # one tile, many days
p.read_tiles([0, 1, 16], days=[0, 1])               # several tiles: list of arrays

# many packs (variables) into one preallocated (T, C, Y, X) array, in one thread pool
out = np.empty((24, 2, 721, 1440), np.float32)
neve_rs.decode_into([(p_t2m, 0, 0, 24, 0, 0), (p_msl, 0, 0, 24, 0, 1)],
                    rows=(0, 721), cols=list(range(1440)), out=out, threads=8)
```

Encoding (same bytes as `neve.safe.compress`, `neve.wetdry.compress` and
`neve.build.encode_day`; `neve` uses these with `NEVE_ENCODER=rust`):

```python
blob, y = neve_rs.encode_safe(x, 0.1, "hier2", lo=-np.inf, hi=np.inf)  # x: (T, Y, X) float32
blob, y = neve_rs.encode_wetdry(rain, 1e-4)                             # EWD1 rain blob
day = neve_rs.encode_day(x, [(2, 0.1), (4, 0.01)], threads=18)        # x: (24, 721, 1440)
day[2]["blobs"], day[2]["encoded_sha256"], day[2]["decoded_sha256"], day[2]["max_err_over_eb"]
neve_rs.zstd_version()          # the linked zstd (1.5.7)
neve_rs.zstd_compress19(data)   # zstd level 19 as the encoder writes it
```

`neve` uses the Rust encoder only if `neve_rs.zstd_compress19` writes the same bytes
as `pyzstd.compress(.., 19)` on a set of golden payloads (`neve.backend.zstd_problem`);
zstd 1.5.7 (Python 3.14) and 1.6.0 (`backports.zstd`, Python 3.11-3.13) both do.
Inputs that are not C-contiguous (Fortran order, transposed or strided views) are
copied in logical order; `decode_into` refuses an `out` that is not C-contiguous.

Every encode decodes its blob again (digest checked) unless `verify=False`.
`encode_day` uses one thread by default (the build runs a process per variable).

Coordinates (`neve.geo` uses these when they are present; `NEVE_GEO_RUST=0` turns them off):

```python
lon, lat = neve_rs.geo_transform(e, n, 27700, 4326)      # float64 arrays, EPSG codes
neve_rs.geo_supported(32630)                              # 4326 4258 27700 2157 3857, UTM
neve_rs.geo_bng_refs(e, n, 10, " ")                       # ["TQ 30425 80800", ...]
neve_rs.geo_bng_tiles(e, n, 5000)                         # ["TQ38SW", ...]
e, n, size = neve_rs.geo_bng_parse(["TQ3080", "TQ38SW"])
idx = neve_rs.GeoTileIndex.irregular(bounds).lookup(x, y)  # tile of each point, -1 for none
```

## Platforms and licences

Wheels: Linux x86_64 and aarch64 (manylinux 2014 and musllinux 1.2), macOS arm64
(11.0+) and x86_64 (10.12+), Windows x64 and arm64; abi3, CPython 3.11 and later.
**Free-threaded CPython (3.13t, 3.14t) is not supported**: it cannot load abi3
wheels and this package is not tested there; use the regular build of CPython. The
sdist needs Rust and a C compiler (for zstd) to build.

Wheels and the sdist carry `LICENSE` (MIT) and `LICENSE-THIRD-PARTY.txt`, the licences
of the Rust crates compiled in, zstd's BSD licence among them
(`rust/third_party_licenses.py` writes it from the locked dependency graph).

`threads` defaults to all cores for decoding. Corrupted data raises `neve_rs.IntegrityError`
(a `ValueError`).
