# Cross-platform verification of the array reader

All 114 test cases encoded on an Apple M5 Max decoded to identical float32
bytes on an Intel Core i9-11900K. Both the Rust and Numba backends passed
on both hosts. There were 113 distinct streams because auto selected
slices for one WRF field that was also explicitly coded as slices.
Each backend also matched 228 indexed reads to the
corresponding planes of its full reconstruction. This tests reading
Apple-produced streams on the two hosts. It leaves encoding on other
platforms and differences across NumPy versions open.

| Environment | Python | NumPy | Numba | Rust extension |
|---|---|---|---|---|
| macOS arm64 | 3.14.3 | 2.5.5 | 0.68.1 | Research checkout release build |
| Linux x86-64 | 3.12.3 | 2.5.5 | 0.68.1 | neve-rs 0.2.0 wheel |

The Python array reader is from `b418edd` on both machines. For relative
streams the inverse transform is implemented in NumPy regardless of
the inner decoder. The Rust wheel only needs to read the existing
E5C1 blobs used by these cases. Older Python array readers cannot
interpret the new layout codes or the NVR1 envelope.

## Reproduction

The [driver](../exp/array_portability.py) regenerates 100 absolute
streams from [20 fields × five layouts](split.csv) and all 14
[relative streams](relative.csv). It checks each input stream hash
against the original benchmark. The [manifest](array_portability.csv)
contains SHA-256 digests of complete streams and the row-major bytes
of their full reconstructions. The mode column gives a layout for
absolute streams and a tolerance for relative streams.

Use the [benchmark environment](independent_reproduction.md) for the
encoder. Keep the generated directory local to the test machines.
Use the same Python source on both hosts. Only the decoder dependencies
are needed on the second host.

```sh
python exp/array_portability.py fixtures --prepare-from "$HOME/.cache/neve/grids"
cmp fixtures/manifest.csv results/array_portability.csv
```

Copy the fixtures unchanged and run the following on each host.

```sh
python exp/array_portability.py fixtures --verify rust
python exp/array_portability.py fixtures --verify numba
```

For each stream, verification checks the stream hash, compares the
middle and last indexed planes byte-for-byte with the full array,
then checks its output hash. These checks cover the NaN representation
as well as the finite samples. No benchmark timing is inferred from
the portability run.
