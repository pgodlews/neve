# Changelog

Decoded values of published data never change within a major version; see
[DESIGN.md](DESIGN.md#dataset-versioning-adopted-2026-12-11).

## neve 0.7.2, neve-mcp 0.7.2 (2026-12-24)

A fix for catalogue lookups in `neve.geo`; no format or data change. `neve-rs` stays at 0.5.0.

- Fix: in a catalogue, a point exactly on a tile's south edge was `not_covered`, even with a tile
  below it. It now reads the cell south of the line, as inside a pack; a point on the north edge
  of the northernmost tile is covered, and on the south edge of the southernmost one it is not.

## neve 0.7.1, neve-mcp 0.7.1 (2026-12-20)

A dependency fix; no code, format or data change. `neve-rs` stays at 0.5.0.

- Fix: `pip install neve` could not read a pack or catalogue from an `https://` URL
  (`ImportError: HTTPFileSystem requires "requests" and "aiohttp"`): neve now depends on
  `fsspec[http]`, which brings `aiohttp`. `hf://` paths and local files were not affected.
  Present since 0.6.0.
- The Claude plugin pins `neve[mcp]==0.7.1`; its lock now has `neve-rs` 0.5.0.

## neve 0.7.0, neve-mcp 0.7.0, neve-rs 0.5.0 (2026-12-19)

Reading packs by place (`neve.geo`), a network profiler (`neve.profile_network`), and a
faster, more accurate size profiler. `neve-rs` 0.5.0 adds the Rust side of `neve.geo`; the
decoder and encoder are unchanged. No format change, and published data are unchanged.
`neve` 0.7.0 works with `neve-rs` 0.4 or 0.5; `neve-mcp` 0.7.0 follows `neve` 0.7.0 with
its tools unchanged, and the Claude plugin pins `neve[mcp]==0.7.0`.

- **`neve.geo` in Rust (neve-rs 0.5.0).** A new crate, `rust/neve-geo` (no
  dependencies), does the built-in coordinate conversions, grid references and catalogue
  tile lookups on all cores; `neve.geo` uses it when neve-rs 0.5 or later is installed and
  falls back to NumPy otherwise (`NEVE_GEO_RUST=0` forces NumPy). The two agree to
  rounding (under 1e-10 degrees and 1e-6 m, checked in `tests/test_geo_rust.py`). Timed
  on an 18-core Apple M5 Max, NumPy against Rust: British National Grid to WGS84 for 1 M
  points 285 to 38 ms, WGS84 to UTM 117 to 8 ms; 100 k grid references 64 to 3.5 ms;
  a catalogue tile lookup for 1 M points 149 to 0.4 ms, and 174 to 0.1 ms for 100 k
  points over 2,000 irregular tiles.
- New array forms of the grid-reference helpers: `bng_refs`, `bng_tiles` (lists of
  strings) and `bng_parse_many` (arrays of eastings, northings and sizes). They name the
  first bad point in their ValueError. The one-point functions are unchanged.
- `Catalog.to_geojson` converts every tile outline in one call: 1.1 s to 0.14 s for
  9,100 tiles without Rust, 0.05 s with it. Coordinates are rounded with NumPy, which can
  differ from Python's `round` in the seventh decimal.
- Fix: a point with a NaN coordinate could be put in a tile by a regular catalogue on
  ARM machines (NaN cast to an integer gives 0 there). It is now in no tile on every
  platform, in both paths.
- **Profiler: about 5x faster.** `profile_array` measures with the Rust encoder whenever
  it works and no encoder was chosen (`encoder=`, `set_encoder` or `NEVE_ENCODER` still
  decide when given; both encoders write the same bytes), and encodes the sampled chunks
  in parallel. Sizes and errors are unchanged; `encode_ms` is now wall time. A 4000×4000
  array: 2.2 s to 0.44 s.
- neve's extras and its Intel-Mac dependency now accept neve-rs 0.4 or 0.5
  (`>=0.4,<0.6`). All Rust crates move to 0.5.0 together; only `neve-py` and the new
  `neve-geo` changed.

- **Profiler: exact zeros.** When at least 5% of a non-negative field is exactly 0,
  `neve.profile_array` measures an `exact-zero` recipe (`exact_zero=True`) and reports how
  many zeros the plain recipe returns as 0. It also warns when a uniform bound turns them into
  small non-zero values, and suggests the `write_pack` call. On the Environment Agency's
  vegetation height map (82% zeros, 1 cm bound), the plain bound returned 6% of the zeros as
  0; `exact_zero` kept all of them in 30% fewer bytes.
- **Profiler: samples whole chunks, stratified along axis 0.** Sizes used to come from
  one centre window: 16 planes of a 3-D array and a 362×362 square. On patchy fields and
  voxel grids that was out by up to 2× (LiDAR voxel counts: 496× predicted, 282× real).
  The profiler now encodes whole `chunks="auto"` chunks on their own, as `write_pack`
  does. They are spread along a Morton walk of each plane, with axis-0 slabs as strata:
  every slab is sampled, the rest of the budget goes where values vary most (Neyman
  allocation), and sizes are weighted back. The default budget is now about 4 M values
  (`max_sample_values`, 64 chunks; about 2 s per array). On EA LiDAR rasters and voxel
  grids, predictions came within ±4% of the real packs, against −26% to +98% before.
  `ProfileReport.sample_chunks` gives the number of chunks measured.
- **`neve.geo`: reading packs by place.** A pack can say where it lies
  (`write_pack(..., geo=Grid(...))`, stored as `attrs["geo"]`, CLOUD_PACK.md section 9),
  and then `pack.geo` samples points, reads boxes, plans their cost and lists their chunks
  in map coordinates, longitude/latitude or a British National Grid reference. 3-D packs
  can carry uneven layer edges (`Levels`), so a height or height range picks layers.
  `to_xarray()` gets x/y (and level) coordinates from it.
- **Misses cost nothing.** A point or box outside a pack is answered from the header
  already read. Results say `ok`, `nodata` (inside, no value) or `not_covered`;
  `on_missing` picks NaN padding, clipping or `NotCovered` for boxes. A `Catalog` (one
  JSON manifest over many packs, `write_catalog` / `open_catalog`) answers places with no
  tile without asking the server, mosaics boxes across tiles, and opens a tile in one
  request instead of two (`CloudPack(size=...)` skips the HEAD). A tile listed but gone
  from the server is reported as an out-of-date manifest, not as a gap.
- Coordinates without new dependencies: British National Grid references (`bng_ref`,
  `bng_parse`, `bng_tile`, including 5 km quadrants such as TQ38SW) and conversions
  between longitude/latitude and the British National Grid, Irish Transverse Mercator,
  UTM and web Mercator (Krüger series; within 1 mm of the Ordnance Survey worked example
  and of pyproj). WGS84 to British National Grid uses the OS Helmert datum shift, a few
  metres out in places; with pyproj installed, `engine="auto"` uses it, and with its
  OSTN15 grid that is about 0.1 m. `read_geotiff` reads north-up GeoTIFFs, including the
  Environment Agency's, with their Grid.
- **Network profiler** (`neve.profile_network`, `python -m neve.netprofile`;
  [NETPROFILE.md](NETPROFILE.md)). From one pack's header and index it works out what a
  monthly workload costs to serve from Hugging Face (the default), Cloudflare R2, AWS S3 +
  CloudFront, Azure Blob + Front Door or Oracle Object Storage: requests, bytes, cache fills
  (1 MiB on Cloudflare, 8 MB plus prefetch on Azure), the Hugging Face `/resolve/` quota,
  AWS flat plans and a modelled time per query. It recommends reader settings per host and,
  for several hosts, one chunk size, pack size and alignment with what each host gives up.
  `--measure` times real range reads: on an ERA5 month pack, reusing the Hub's CDN URL
  instead of resolving every request took a whole-map read from 4.5 s to 1.7 s.

## neve 0.6.1, neve-mcp 0.6.1 (2026-12-16)

A writer fix for exact-zero cloud packs (last entry). No format change, and published data
are unchanged. `neve-rs` stays at 0.4.0; `neve-mcp` 0.6.1 follows `neve` 0.6.1 with its tools
unchanged.

- **Globe viewer** (`web/globe/`, <https://pgodlews.github.io/neve/globe/>): ERA5-Land and
  ERA5 replayed hour by hour on a WebGPU globe, read with range requests straight from
  Hugging Face and decoded in Web Workers. Sun, Moon and eclipse shadows from computed
  positions, differences between hours, days or any two dates, a soil profile under a
  point, optional display upscaling, and playback that buffers ahead. GitHub Pages now
  opens on it; the map stays at `/map/`.
  Fifteen one-click stories (hurricanes, heat and cold waves, the 1987 storm, eclipses,
  El Niño), each looked up in the data, and a phone layout: the panel folds into a button.
- `neve-wasm`: bindings for NVPK cloud packs (`nvpk_chunk_digest`, `nvpk_decode_chunk`,
  `nvpk_decode_base`, `nvpk_decode_full`); `build.sh` takes an output directory.
- **Exact-zero packs keep chunk totals** (`neve.write_pack(exact_zero=True,
  mass_correct=True)`, `neve.wetdry.compress_v2`, `compress_progressive_v2`): the per-chunk
  value `c` can only add, and wet values that decode non-zero lean upward, so a chunk whose
  values sit just above the bound decoded with a surplus (one day of ERA5-Land runoff:
  +0.31 % in the global total, single chunks up to +23 %, every value within its bound). The
  writer now checks each chunk's total after `c` and encodes a chunk that is off again with
  half the bound, at most twice (`mass_retries`, `mass_rtol`, `mass_noise`): that day comes
  to +0.003 % for 8 % more bytes. No format change: a blob states its own bound, and the
  Python, Rust and WebAssembly readers of 0.6.0 / 0.4.0 read the new packs as they are.
  `mass_retries=0` writes the bytes of before. Published files are not re-encoded by this
  change; `EWD1` (ERA5 rain) is unchanged. [CLOUD_PACK.md](CLOUD_PACK.md) section 7.
  `neve.wetdry.stored_bound(blob)` returns the bound a stored blob states.

## neve 0.6.0, neve-rs 0.4.0, neve-mcp 0.6.0 (2026-12-15)

Published ERA5 data (`pgodlews/neve-era5`) are unchanged, and so are the month-pack format
and its readers.

### NVPK cloud packs (`neve.cloudpack`, [CLOUD_PACK.md](CLOUD_PACK.md))
- A generic container for one 2-D or 3-D array, read with HTTP range requests:
  `neve.write_pack`, `neve.open_pack` (`CloudPack`), `neve.open_pack_xarray`. Chunks that are
  all NaN take no bytes and no requests.
- Progressive packs (`progressive=4`): a coarse base band, stored time-major, gives a whole
  preview in one request; the detail band, stored space-major, completes a region to the
  full bound without fetching the base again (`neve.progressive`, containers `NVB1` and
  `NVD1`).
- Bounds: one absolute bound, value-range rules, a 2-D or 3-D bound map (`neve.varbound`), a
  relative bound (`rtol`), and exact zeros kept apart from NaN (`exact_zero`, the `EWD2`
  wrapper in `neve.wetdry`).
- `neve.profile_array` reports size and retrieval trade-offs for an array before packing;
  `neve.precision` builds bound maps (tight where a field changes fast, coarse where it is
  smooth); `neve.zarr_codec` is a Zarr v3 codec for hier2 chunks.
- All of it imports and runs without numba (Intel Macs) on neve-rs alone: the numba coders
  are loaded on first use.

### ERA5-Land (`neve.era5land`, `neve.era5land_ingest`, `neve.era5land_dispatch`)
- The 30 hourly variables and three profiles of the ERA5-Land dataset, the two 366-day LAI
  tables, and helpers computed from them (`relative_humidity`, `vapor_pressure_deficit` in
  Pa, `specific_humidity`, `wind_speed_dir`, `fao56_et0_hourly`, `nearest_valid_land`).
- Ingest from the ECMWF ARCO Zarr store, EODC and CDS GRIB, with accumulated variables
  turned into hourly values, and a job dispatcher (HTTP and SQLite) with an uploader to
  Hugging Face.
- A CDS GRIB month is checked to be complete and in hourly order before it is
  de-accumulated, and a pack is refused unless it holds exactly the hours of its month.
  The ingest command decodes one CDS variable at a time and uploads packs that are already
  on disk but missing on the Hub without downloading the source again.
- Manifests list each file by its path in the repository, size and SHA-256; a builder's
  local path is never written to them.
- Dispatcher: workers authenticate with a bearer token, a unit name from a request is
  checked before it is used as a folder name, and `/fail`, `/release` and the uploader's
  "uploaded" mark only act on a unit in the state they apply to.
- `fao56_et0_hourly(t2m, d2m, u10, v10, sp, ssr, str_net)` takes net radiation (`ssr`,
  `str`), not the downward `ssrd` and `strd`.

### neve-rs 0.4.0
- Reads NVPK packs (`neve_rs.CloudPack`), decodes and encodes progressive containers
  (`decode_progressive_bases`, `decode_progressive_full`, `encode_progressive`), and decodes
  `EWD2` and bound-map blobs (`HAS_VOXEL_BOUNDS`). `neve` 0.6.0 requires `neve-rs>=0.4,<0.5`
  in its extras: neve-rs 0.3.0 cannot decode `exact_zero` packs.

### Packaging
- `neve-mcp` 0.6.0 follows `neve` 0.6.0; its tools are unchanged. The Claude plugin pins
  `neve[mcp]==0.6.0`.

## neve 0.5.0, neve-mcp 0.5.0 (2026-12-13)

Published data are unchanged.

### MCP server (`neve-mcp`)
- `region_series`: area-weighted mean, minimum and maximum of a bounding box over time,
  with chart and CSV, without drawing an animation.
- `field_map` takes `end` and `reduce` (`mean`, `min`, `max`): one map of a period,
  showing the mean, minimum or maximum at each grid point.
- Expected refusals (`ValueError`, timeouts, cancellation) return as MCP `ToolError`
  messages so the model sees why a request was refused instead of a generic tool failure.
- Animation 6-frame filmstrips always keep the frames containing the global minimum and
  maximum.
- Catalog readiness: standalone `neve-mcp` PyPI wrapper package (`packages/neve-mcp/`,
  runnable with `uvx neve-mcp`), `server.json`, `glama.json`, `Dockerfile`, complete MCP
  `server_info` metadata and `ToolAnnotations`, typed JSON Schema enums and parameter
  descriptions, UTF-8 CSV output, and `--version` / `--help` CLI flags.

### Benchmark and documentation (from an external audit)
- `exp/rivals.py` never gave SZ3, ZFP and SPERR their missing-value mask back (they fill
  land to code sea surface temperature and waves, and carry the mask in their last blob),
  so all their sst and swh cases failed the mask check and were reported as not
  comparable, leaving 421 cases with no valid competitor. Fixed (with a test) and the 342
  sst/swh variable-days re-run for those codecs: Névé is now the smallest valid codec in
  85 % of the 9,234 cases (was 87 %), and every case has at least one valid competitor.
  `card_tables.py` now reports cases won by default and how float32-rounding overshoots
  (SPERR, Open-Meteo) would change the result (they do not).
- README: removed the array API section, which describes functions not on `main` yet;
  refreshed stale counts in README, DESIGN.md and examples/README.md.

## neve 0.4.0 (2026-12-13)

### Rain: dry days stored as a small positive value
- ERA5 stores dry rain as 0 on most days but as a tiny packing offset on others
  (-1.86e-9 m, +1.86e-9 m, rarely +-0.93e-9 or +-3.73e-9 m). The encoder treated values
  above 0 as rain, so on the days with a positive offset (16 % of the 171 sampled rain
  days, 1979-2024) every dry point was coded as light rain and could decode as drizzle up
  to the bound (0.1 mm at compact and standard, 0.01 mm at fine). Bounds and daily totals
  were kept. Rain at or below 1e-8 m (`build.DRY_BELOW`) is now dry: it decodes exactly 0
  on every day. The smallest real rain in ERA5 is about 5e-7 m. Rain files built by 0.4.0
  differ from earlier ones (the threshold is stored in each blob header); reading is
  unchanged, so earlier versions read them.
- The dataset is a pre-release, so this is fixed in place rather than as a new version: all
  572 months of rain (tiers 2 and 4) were re-encoded and replaced on Hugging Face `main`.
  Decoded values changed on 2,847 of 17,410 days (16.4 %), every year from 1979;
  `results/rain_dry_changes.csv.gz` lists every day and tier with its old and new decoded
  hash. Both builds read identical ERA5 values. On the 171 sampled days no dry point now
  decodes as rain, and files grow by about 1 % (0.469 to 0.474 bits per value at 0.1 mm).
- neve-rs 0.3.0: `encode_day(..., dry_below=)`; the build refuses an older neve_rs for
  encoding. Workers report version 4; rain re-encode units require it.

### Evidence
- `exp/card_tables.py`, `exp/rain_totals.py`, `exp/rain_dry_changes.py` and `results/`: the
  benchmark sample, per-variable tables, rain totals and dry/wet checks, read speed, and
  the list of changed rain days behind the dataset card.

## neve 0.3.2 (2026-12-13)

### Reading
- A lazy read (the default with dask) of part of a month fetches only the days that hold a
  requested hour. Chunks were one tile x the whole month, so one whole-globe day of 2 m
  temperature downloaded the month's 105.5 MB file instead of 3.4 MB; it now downloads
  about 5 MB from Hugging Face and is faster (5.6 s to 4.1 s from the UK). Reads with
  `lazy=False` were already exact.

### Refresh job
- `neve.refresh` publishes ERA5T only up to the day before the first upstream day that
  holds no values. ARCO-ERA5 listed ERA5T to 2026-12-07 while 2026-12-06 was still empty
  in every variable; the job had tried to build it and failed. It now logs a warning,
  publishes the complete days, and checks again on the next run.

## neve 0.3.1 (2026-12-13)

Published data are unchanged; this is a reader fix.

### Reading
- A box crossing 0 degrees longitude (e.g. `lon=(350, 10)` or `(-1, 1)`) now comes back
  with `longitude` labelled from negative west (-10 .. 10) instead of 350 .. 359.75, 0 .. 10.
  The axis is sorted, so `sel(..., method="nearest")` and slicing work on it; the values
  were already correct. Boxes that do not cross 0 keep 0 .. 359.75.

## neve 0.3.0, neve-rs 0.2.0

Published data are unchanged: every pack and manifest written by this version for the
main pass is byte-identical to the published ones.

### Reading
- Provisional ERA5T: `open_dataset(..., provisional=True)` reads months not yet final
  from `era5t/`; every dataset has a per-hour `product` coordinate (`era5` or `era5t`)
  and `era5_time_range` / `era5t_time_range` attributes. Packs holding ERA5T days carry
  an optional `products` header key (FORMAT.md); final packs are unchanged.
- Much faster reads from Hugging Face: merged and concurrent range requests, one shared
  file system object, a single 192 KiB request to open a pack. A 32-tile day went from
  10.6 s to about 0.65 s and a global day from 92 s to about 3 s, downloading only the
  bytes needed.
- `times=` for exact hours, exact range reads, UTC offsets converted to UTC, ends such
  as "2016-01" meaning the whole month.
- Intel Macs: `neve` installs `neve-rs` instead of numba (numba has no Intel macOS wheels
  after 0.62.1); `neve[reference]` adds numba back.

### Rust package (`neve-rs` 0.2.0)
- The Rust encoder: byte-identical to the Python encoder, about 1.3x faster with full
  verification and 2x without; enabled with `NEVE_ENCODER=rust`, and the default where
  numba is missing. It checks zstd by comparing output bytes, so Python 3.11 to 3.14
  all work.
- Hardened decoders (Rust, C, WebAssembly): checked sizes and offsets, refused short or
  malformed payloads, no panics or traps on corrupt input (fuzzed with about 50,000
  mutations); column-major arrays are encoded in logical order.
- Wheels: Linux (glibc and musl, x86_64 and aarch64), macOS (Intel and Apple Silicon),
  Windows (x86_64 and arm64); third-party licences included.

### MCP server and skill (new)
- `neve-mcp`: seven tools that let an AI assistant read, map, animate and summarise ERA5
  from the dataset, with cost estimates and limits before any download, area-weighted
  box means, whole-circle and dateline boxes, and availability read from the dataset.
  The skill is in `skills/neve-era5/`.

### Building
- Planner and combined passes: products are (variable, tier, format); `dispatch plan`
  queues what is wanted minus what is published or queued, for any mix of profiles.
- Hardware-aware workers: normal, low-memory and micro (2 GB) strategies, chosen from
  CPUs, memory (container limits included) and disk; all write the same bytes.
- Dispatcher: strict manifest and upload validation, lease checks on every call,
  rollback on errors, file-level cross-checks, stall detection, `release`, `min_worker`.
- Provisional ERA5T: `python -m neve.refresh` keeps `era5t/` up to date hourly and
  promotes a month to final in one commit when ECMWF publishes it.
- Manifests record the encoder, zstd and `neve-rs` versions (outside the content hash).
- Production workers refuse to start on a Python whose zstd writes other level-19 bytes
  than the published data (for example Ubuntu 24.04's system zstd 1.5.5); decoding is
  unaffected.
- The error bound is checked over finite values and infinities must decode exactly.

## neve 0.2.1, neve-rs 0.1.0 and earlier

See the git history up to tag `v0.2.1`.
