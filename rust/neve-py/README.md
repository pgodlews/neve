# neve-rs

Python bindings (PyO3) to [`neve-decode`](../neve-decode), the Rust decoder of the Névé
compressed ERA5 format. Values are bit-identical to the Python reference decoder; every
call releases the GIL and decodes its tile-day blobs in parallel.

`neve` picks it up automatically when installed (`pip install "neve[fast]"`); set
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

`threads` defaults to all cores. Corrupted data raises `neve_rs.IntegrityError`
(a `ValueError`).
