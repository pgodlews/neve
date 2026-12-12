# Névé ERA5 map overlay (prototype)

A static web page that shows historic ERA5 weather from the
[Névé dataset on Hugging Face](https://huggingface.co/datasets/pgodlews/neve-era5) on a
map. No server of its own: the browser reads the compressed month files directly from
Hugging Face with HTTP range requests and decodes them with the Rust decoder compiled to
WebAssembly.

## Run it

From the repository root:

```sh
python3 -m http.server 8000
```

then open <http://localhost:8000/web/map/>. Any static file server works (the page must
be served over http(s), not opened as a file, because it uses ES modules and module
workers). Nothing needs building: the WebAssembly decoder is committed in `wasm/`.

URL parameters (all optional):

| parameter | meaning | default |
|---|---|---|
| `var` | variable (`t2m`, `msl`, `u10`, ...) | `t2m` |
| `profile` | `standard` or `fine` | `standard` |
| `date` | `YYYY-MM-DD` | first day of the newest published month |
| `hour` | 0..23 (UTC) | 12 |
| `style` | a MapLibre style URL for the basemap, e.g. a local Protomaps server | OpenStreetMap raster tiles |
| `#zoom/lat/lon` | map view (kept up to date while you pan) | `#3/50/10` |

Example: `http://localhost:8000/web/map/?var=msl&date=1987-10-16&hour=0#5/51/0`.

The default basemap is the standard OpenStreetMap raster tile server, with its
attribution; it is meant for light, interactive use only
([tile usage policy](https://operations.osmfoundation.org/policies/tiles/)). For
development, automated testing or heavier use, pass `?style=` with your own MapLibre
style (vector or raster). When that style has symbol (label) layers, the overlay is
drawn above the basemap's land and water and below the first symbol layer, so labels stay
readable.

## What it does

* **Discovery.** Lists the dataset with the Hugging Face tree API: which variables exist
  at which tier (`tier2/`, `tier3/`, `tier4/`), which years and months are published
  (a month counts once its manifest `manifests/YYYY/YYYY-MM.json` is up). The pickers only
  offer what is there. Today that is 15 variables (`tp`, `tcc`, `sp` are not published),
  profiles `standard` and `fine` (tier per variable from `src/neve/tiers.py`), from 1979
  onwards with recent years still being uploaded.
* **Index once per month file.** One ranged GET of the first 256 KiB of
  `tier{T}/{var}/{YYYY}/{YYYY-MM}.e5c` covers the preamble, the JSON header and the index
  (256 tiles x days x (offset, length, digest)); the SHA-256 in the preamble is checked.
  Kept in memory for the session.
* **Only the tiles in view.** The grid is split into 16 x 16 tiles (45-46 rows x 90
  columns, 11.25 deg x 22.5 deg). For the current view (or the whole globe when zoomed
  out) it fetches one blob per tile for the chosen day: one ranged GET each, 16 at a time.
  One blob holds all 24 hours of that tile-day, so the hour slider and *Play* need no
  further requests. The first request of a file follows Hugging Face's redirect to its
  CDN; later ranges of that file go to the CDN URL directly (with a fallback to the hub
  URL if it has expired).
* **Decoding in Web Workers.** A pool of `min(hardwareConcurrency, 8)` module workers,
  each with its own instance of the WebAssembly decoder (`rust/neve-wasm`, which is
  `rust/neve-decode` built with a pure-Rust zstd). Tiles are independent, so there is no
  SharedArrayBuffer and no wasm threads (works without COOP/COEP headers, e.g. on GitHub
  Pages). Every blob is checked against its index digest (it is the right tile and day)
  and against the digest of its decoded values stored by the encoder.
* **Rendering.** A MapLibre custom WebGL2 layer. The hour is a 1440 x 721 float texture;
  for every screen pixel the shader converts the Web Mercator coordinate to latitude and
  longitude and fetches the nearest ERA5 grid point (`texelFetch`, no resampling), so cell
  edges are exact at every zoom, latitude spacing is correct, and the dateline wraps
  (longitude modulo 360; world copies work). Row 0 is 90 N, column 0 is 0 E. Missing
  values (land for `sst` and `swh`) and tiles not yet loaded are transparent. Colour
  range per variable, editable, with *fit* (1st-99th percentile of what is loaded).
* **Legend** with display units (K shown as deg C, Pa as hPa, m as mm, J/m2 per hour as
  W/m2) and the profile's error bound for the variable: every decoded value is within
  that of ERA5 at every grid point and hour.
* **Click** the map: value at the nearest grid point at the current hour, with units,
  `±bound`, and the raw float32 in native units.
* **Status line:** tiles in view, tiles fetched, bytes and requests, wall time of the
  view load, decode time per tile-day, the month index cost when it was fetched, and
  the session total.
* **Errors** are shown in the panel: month or file not published (HTTP 404), network
  failures (how many tiles failed), corrupted data (digest mismatch), dataset listing
  failures.

Files: `index.html`, `style.css`, `app.js` (UI, loading), `neve.js` (dataset layout,
profiles, tile geometry, range fetcher, pack index parsing; no DOM, also used by the
Node tests), `pool.js` + `decoder-worker.js` (workers), `overlay.js` (WebGL layer),
`colormaps.js`, `wasm/` (generated by `rust/neve-wasm/build.sh`). MapLibre GL JS 4.7.1
comes from unpkg.

## Measurements

All measured on 2026-12-12 on one Mac (Apple silicon, 18 cores) on a residential
broadband connection, reading from the Hugging Face CDN. Variable `t2m`, profile
`standard` (tier 2, bound 0.1 K). Network times vary a lot from run to run and depend
on whether the CDN already holds the bytes ("CDN-cold": the first read of that date in
these tests; "CDN-warm": a repeat read). Byte counts are exact.

**Bytes** (measured):

| | requests | bytes |
|---|---|---|
| month index (once per file) | 1 | 262,144 (header + index is 191,348; the request is 256 KiB) |
| one day over Europe, 20 tiles (lon -25..45, lat 34..72; Node) | 20 | 313,549 (1986-05-20), 329,633 (1979-01-15) |
| one day over Europe, 20 tiles (default view, zoom 3, 800 x 600 px; browser) | 20 | 354,931 (1990-03-10) |
| one whole-globe day, 256 tiles | 256 | 3,296,332 (1979-01-15), 3,330,453 (1986-05-20) |

For comparison, the same day as raw float32 is 24 x 721 x 1440 x 4 = 99.7 MB.

**Wall time** (measured):

| | browser (Chromium, 8 workers) | Node (`test/headless.mjs`) |
|---|---|---|
| index | 0.15-1.5 s | 0.4-1.8 s |
| Europe day, CDN-cold | 2.26 s view load, overlay complete 2.8 s after navigation (1990-03-10, index fetched in parallel) | 0.72 s fetch (1986-05-20, 16 parallel) |
| Europe day, CDN-warm | 0.39 s view load | 0.15-0.66 s fetch |
| globe day, CDN-cold | 7.8 s view load, 8.3 s after navigation (1983-07-04) | 4.8 s fetch for 236 tiles (1986-05-20) |
| globe day, CDN-warm | 1.6 s view load, 2.1 s after navigation | 0.8-4.9 s fetch (index + 256 tiles, 12-24 parallel; one run at 6 parallel took 7.0 s) |

Requests are what costs time: a globe day is 256 small ranged GETs (about 13 kB each),
since the blobs of one day are not contiguous in the tile-major files.

**Decode time per tile-day** (measured, same 256 blobs of 1979-01-15, single thread,
minimum of 3-5 runs per tile-day; `test/bench_wasm.mjs` and `test/compare_neve_rs.py`;
two sessions, both shown):

| decoder | median | mean | whole globe day (sum) |
|---|---|---|---|
| wasm, Node 26 (V8) | 1.99 / 2.34 ms | 2.09 / 2.48 ms | 535 / 634 ms |
| native `neve_rs` 0.1.0 (C zstd), 1 thread | 1.84 / 1.89 ms | 1.93 / 1.99 ms | 495 / 509 ms |

So wasm takes about 1.1-1.25x the native time. In the browser the workers report 3-4 ms per
tile-day (including the index digest check and the copy out of wasm memory), 0.7-0.8 s of
decode CPU per globe day, spread over 8 workers, so decoding is well under the network
time. Native with all 18 threads decodes the globe day in 35 ms. A build with wasm SIMD128
enabled was not measurably faster (2.36 ms median), so the committed build does not use it.

Sizes: `neve_wasm_bg.wasm` 200 kB (77 kB gzipped), the page's own JS 39 kB.

## Checks

* `node rust/neve-wasm/test/fixtures.mjs`: the wasm decoder on all 47 fixture blobs of
  `rust/neve-decode/tests/fixtures` (every payload method, mask kind, exceptions, bound
  maps, const tiles, rain wrapper); SHA-256 of the float32 output against `expected.txt`
  (the Python reference decoder). Result: 47/47 bit-identical; a corrupted blob is
  refused.
* `node web/map/test/headless.mjs OUT_DIR`: the page's data path end to end with the
  page's own modules (`neve.js` and the wasm decoder): discovery, month index, Europe and
  globe tile-days from Hugging Face. It assembles the globe day from the decoded tiles and
  compares its SHA-256 with `decoded_sha256` in the month manifest (written by the
  encoder), and the fetched blobs with `encoded_sha256`. Result: both match (1979-01-15,
  1986-05-20).
* `node web/map/test/products.mjs`: `openPack` on a pack with the optional `products`
  header key (per day `era5` / `era5t`, returned as `pack.products`; all `era5` when the
  key is absent), written by the Python `neve.pack.write`, and on edited copies: a list
  of the wrong length or with other values is refused. The map itself reads the final
  paths only, so it shows no ERA5T days.
* `python web/map/test/compare_neve_rs.py OUT_DIR` (needs `neve_rs`): decodes the same
  bytes natively. Result: 256/256 tile-days bit-identical, and identical values at sample
  points (e.g. London 1979-01-15 12 UTC: 277.3329772949219 K, also what the page's
  click popup shows).
* `cargo test --release` in `rust/neve-decode` (native, C zstd) passes unchanged; the
  same tests pass with `--no-default-features --features zstd-pure`.

## Rebuilding the decoder

```sh
rustup target add wasm32-unknown-unknown
cargo install wasm-bindgen-cli --version 0.2.130 --locked
rust/neve-wasm/build.sh          # writes web/map/wasm/
```

## Limits

* Prototype. Needs WebGL2 and module workers (current Chrome, Edge, Firefox, Safari).
  Tested in Chromium only, and in automated runs only with a vector basemap passed
  through `?style=`, not with the default OpenStreetMap tiles.
* Nearest grid point, no interpolation; maximum zoom 10. Web Mercator stops at 85.05 deg,
  so the polar caps are not shown.
* A whole-globe day is 256 requests; switching days refetches. Nothing is prefetched
  (one tile's days are contiguous, so a month of one tile could be one request).
* Range responses bypass the browser HTTP cache (`cache: "no-store"`): browsers lock the
  cache per URL, which would run parallel ranges of one file one after another. Decoded
  tile-days are kept in memory instead (up to 512, about 200 MB); a reload refetches.
* Hours are UTC. `ssrd` is the accumulation over the hour ending at the time shown,
  displayed as a mean in W/m2.
* Discovery relies on the Hugging Face tree API and manifests; a month whose files are
  only partly uploaded shows a 404 error for the missing variable.
