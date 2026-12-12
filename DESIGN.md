# Production build: design (as built for the 1979-2026 main pass)

Goal: an open Hugging Face dataset of ERA5 single-level fields, 1979 to now, at a few
chosen precision tiers, compressed with `hier2` through `safe.py`, with full
provenance, updated daily, and an MIT-licensed repo that lets anyone rebuild it.

## Source and licence

* Values: Google's ARCO-ERA5 Zarr store (`full_37-1h-0p25deg-chunk-1.zarr-v3`, read
  anonymously). Final ERA5 to 2026-08-31, preliminary ERA5T to about 6 days ago.
  Licence CC BY 4.0; dataset card says "Contains modified Copernicus Climate Change
  Service information", cites Hersbach et al. 2020 and ARCO-ERA5, states the error
  bound of every tier, and includes the Copernicus/ECMWF disclaimer.
* Start year 1979 (satellite era). Measured: ERA5's own ensemble spread in January
  1980 is 1.4-2.4x that of January 2025 (exp/RESULTS.md). 1940-1978 may follow as a
  separate, flagged subset.

## File layout (mirrors the HF repo)

    tier2/<var>/<YYYY>/<YYYY-MM>.e5c        month pack: one variable, one tier, one month
    manifests/<YYYY>/<YYYY-MM>.json         provenance for every (var, tier, day)
    era5t/tier2/<var>/<YYYY>/<YYYY-MM>.e5c  provisional ERA5T month (the days so far)
    era5t/manifests/<YYYY>/<YYYY-MM>.json   until the month is final ERA5

Month pack (`src/neve/pack.py`, format e5cm-2): magic, version, SHA-256 of
header + index, JSON header, int64 index (256 tiles x days x (offset, length,
digest)), then blobs, **tile-major**: all days of tile 0, then of tile 1, and so on.
A reader opens a pack with one 192 KiB range request, which covers the header and a
31-day index; then it fetches only the bytes of the tile-days it needs, merging ranges
that touch or are under 32 kB apart and fetching up to 16 at a time. A place's month is
contiguous, so it is one request whatever the number of days; days still decode
independently. Each (tile, day) blob is a self-contained `safe.compress` blob (own
header + CRC32); the index digest binds it to (variable, tier, date, tile), so a
valid blob from the wrong day or tile is caught. The writer refuses days that are
not exactly 24 hours, writes to a temporary file, verifies it and only then moves
it into place. Tiles: 16 x 16 split of the 721 x 1440 grid (about 45 x 90 points).
Each day is a 24-hour chunk: continuity is used within the day only (cost of
cutting at midnight measured at +1 % at tier 2, up to +8 % at tier 0).

Why months: one file per day would be about 620k files for 47 years x 18 vars x 2
tiers; HF recommends well under 100k files per repo. Months give about 20k.
Recent months are published from ERA5T under `era5t/`, a part-month pack replaced
as days are added; the final paths get the month once final ERA5 replaces ERA5T (2-3
months later), so published final month files never change (section "Provisional
ERA5T" below).

## Provenance

Per (var, tier, day) in the month manifest: SHA-256 of the source values as read
(float32, C order, shape 24 x 721 x 1440), SHA-256 of the encoded day (all tile
blobs in order), SHA-256 of the decoded float32 values, worst error / bound
(verified on decode), product (era5 or era5t), plus per file: SHA-256 and size.
Per manifest: code commit, codec and tier settings, source store path, worker
label, CPU architecture, numpy/numba versions. No hostnames.

## Compute: dispatcher and workers

* Unit of work: one month of a set of products (main pass: all 18 variables, standard
  and fine tiers; 572 units, 1979-01 to 2026-08). Add-on units are `YYYY-MM.<suffix>`;
  provisional ERA5T units are `YYYY-MM.era5t[-tag]` (see below).
* Dispatcher (`neve.dispatch`): a small HTTP service (stdlib + SQLite) on one always-on
  server, with per-worker bearer tokens that can only claim, heartbeat, release, fail,
  upload and complete.
  * `claim` gives a unit with a lease, renewed by `heartbeat`; an expired lease returns
    the unit to the queue (spot evictions). Workers send the formats they can write and
    their `WORKER_VERSION` (3); units can require a `min_worker`, and a worker never gets
    a unit it cannot build. Several processes may share one token: each sends its own
    instance id (`X-Neve-Instance`) and holds its own lease.
  * Leases stop renewing after `--max-unit-hours` (24); a worker hands a unit back
    (`release`, no attempt counted) if no day finishes within `--stall-minutes` (120).
  * `fail` counts attempts (max 3, then parked), and only for the caller's own live lease.
  * Every state change runs in one transaction that rolls back on any error, and
    manifests are validated before the transaction starts.
  * When the staging disk is full, cross-check copies are still handed out; otherwise
    `claim` answers 503 and workers wait. Staging space is estimated per unit.
* Validation on `complete`: the manifest must list exactly the files the unit's config
  implies (format, every product, every day of the month; a part month only for an
  ERA5T unit, only under `era5t/`), each with a SHA-256, and must equal the staged copy.
  Uploads (`PUT`) are accepted only from the primary copy's live lease and only for the
  unit's own paths; the lease is checked again before the file is moved into place.
  Files are hashed in chunks; broken uploads leave no partial files.
* Workers: identical code anywhere. `neve.hw` reads CPUs, memory (including container
  limits) and disk and picks a strategy: normal (month in RAM), low-memory (days spilled
  to disk) or micro (one process, source staged on disk). All three write the same
  bytes. Each build uses its own scratch folder, and every pack is read back and checked
  against the encoder's hashes before it is uploaded.
* Cross-checking: 5 % of units are built twice, on different machines; the content hash
  (per variable, tier and day: source, encoded and decoded SHA-256) and the sorted
  (path, SHA-256) of every file must match, otherwise the unit is a conflict. The main
  pass built 39 units twice with 0 conflicts, across Python 3.12 to 3.14, zstd 1.5.7 and
  1.6.0, AMD and Intel; by the end of version 1, 119 units had been built twice, all matching.
* Uploader: one process next to the staging area commits finished units to Hugging Face
  in batches, after repeating the dispatcher's checks, then deletes staging.
* Throughput: uploads to Hugging Face were the bottleneck in the main pass; reading ARCO
  and encoding kept up on 8-core workers.

## Products, the planner and build strategies

**Products.** A product is one (variable, tier, format version); each month of it is
one pack. `neve.products.path` is the only place that knows where it lives:
`tier<k>/<var>/<YYYY>/<YYYY-MM>.e5c` for format e5cm-4 (the first), and
`<format>/tier<k>/...` for any later format version. A profile is one tier per
variable, so profiles that agree on a variable share its files.

**Planner.** `neve.plan` computes per month: products wanted (profiles and/or an
explicit list), minus products published (Hugging Face tree listing, or a local
directory / fsspec URL with the same layout), minus products already covered by a
unit in the dispatcher's state DB (any state but `failed`). Then

    python -m neve.dispatch plan STATE --profiles compact,standard,fine --suffix all3 \
        [--products t2m:1,tp:4] [--from 1979-01 --to 2026-08] [--published hf|DIR] [--dry-run] [--hold]

prints the plan and (without `--dry-run`) queues one unit `YYYY-MM.<suffix>` per month
that misses anything. Its config keeps the schema older workers read
(`{"tiers": {var: [tiers]}, "vars": [...]}`) and adds `profiles`, `format` and
`products`, which they ignore. Units with a suffix are claimed after the main pass and
write their own manifest `manifests/YYYY/YYYY-MM.<suffix>.json`. The dispatcher
refuses a manifest whose `format` differs from the one the unit asks for, and a worker
whose code writes another format refuses the unit.

* New precision: add a tier to `TIERS[var]` (append; existing tier numbers are file
  paths) and use it in a profile or `--products`. The planner queues only that tier.
* New profile: add it to `PROFILES`. Only the (variable, tier) pairs no other profile
  already has are queued.
* New format version: change `products.FORMAT` together with the code that writes it.
  Every product of the new format is missing (new paths), so a plan queues them all;
  the old format's files stay where they are.
* Add-on units need a dispatcher that accepts unit names with a suffix (fixed with
  this change; the dispatcher at f6956cc refused their heartbeats and uploads). Units
  whose bytes depend on newer code (rain with the context-coded wet/dry map) should be
  queued with `--hold` and released when every worker runs that code.

**Build strategies.** One unit can be built three ways; all write bit-identical packs
and the same manifest content hash (tests/test_strategies.py, and one real day, below).

Measured 2026-12-12 on an 18-core arm64 Mac, 2016-01-01, t2m/sst/tp/tcc at the tiers
of compact+standard+fine (10 packs, 43.1 MB): the 10 packs were byte-identical across
strategies, as were the manifest rows and content hash.

| Strategy | Processes | Build time | Peak RSS, all processes | Parent | Largest encode process |
|---|---|---|---|---|---|
| normal | 4 | 12.4 s | 2.83 GB | 0.96 GB | 0.52 GB |
| low-memory | 4 | 12.8 s | 2.77 GB | 0.89 GB | 0.52 GB |
| micro | 1 | 41.4 s | 0.86 GB | 0.43 GB | 0.41 GB |

One day shows the per-process costs, not the month-long growth of a normal parent
(that is what low-memory removes; the 29 GB figure above is from production).

| Strategy | Parent process | Encode processes | Disk in the work dir |
|---|---|---|---|
| normal | the month's blobs in RAM until the packs are written | N | the month's packs |
| low-memory | each finished day appended to one spill file per product; packs assembled at the end, product by product (parent RAM ~ one day of input) | N | packs + spill (spill freed product by product) |
| micro | one variable-day at a time, written hour by hour to a `.npy` (the next one is fetched to disk while the current one encodes) | 1, reads the day through `np.memmap`, decodes into a memmap | as low-memory + 3 x 100 MB |

`neve.worker` (and `neve.build`) pick the strategy and the number of processes per
unit from the machine (`neve.hw`): CPUs (affinity, cgroup quota), available memory
(`MemAvailable`, a cgroup limit, `vm_stat` on macOS), free disk in the work dir. The
cost model (GB) is: encode process 1.5; parent 1.0 + 3 x 0.1 per variable (the day
being encoded, the prefetched day, pickled copies in flight); in normal, plus 5 x the
month's estimated output (the observed 29 GB parent for a ~5 GB, 15-variable month on
a 4-vCPU/32 GB VM); micro 0.6 + 0.9. A build plans for 85 % of available memory and
never runs more processes than variables (one job per variable-day). Normal is used
when it allows as many processes as low-memory, else low-memory, else micro.
`--workers` and `--strategy` override the choice, `--memory-budget 2G` and
`--disk-budget 50G` cap what is planned for; the choice and the reason are logged at
start-up and for every unit, and recorded in the manifest (`worker.strategy`,
`worker.processes`).

## Provisional ERA5T (era5t/)

ECMWF releases ERA5T, the preliminary ERA5, about 5 days behind real time; final ERA5
replaces it about 2-3 months later, normally with identical values. ARCO-ERA5's root
attributes say how far each reaches (`valid_time_stop`, `valid_time_stop_era5t`,
`last_updated`; one ~200-byte read, `neve.era5t.read_attrs`).

* **Paths.** `era5t/` + the usual layout (`products.path(p, month, provisional=True)`,
  `products.manifest_path`). Only `era5t/` may hold part-month packs: always the first
  N days of the month. The dispatcher and uploader still refuse part months anywhere
  else; a provisional unit is named `YYYY-MM.era5t` (or `YYYY-MM.era5t-<tag>`,
  `products.is_provisional`), may hold the first N days (its config's `days`) and maps
  to `era5t/` paths only. A final unit refuses any day that is ERA5T upstream.
* **Per-day product.** Manifest rows always had `product` (`era5`/`era5t`). Packs that
  hold an ERA5T day also carry the header key `products` (one per day; FORMAT.md
  section 2); final packs never do, so they stay byte-identical to earlier builds
  (`tests/test_era5t.py` holds golden hashes from before the change). `Pack.products`
  gives the list (all `era5` when the key is absent).
* **Reader.** `open_dataset(..., provisional=False)` reads final ERA5 only and, when a
  month is missing there but present under `era5t/`, says so. With `provisional=True` a
  month missing at the final paths is read from `era5t/`; a month present both ways is
  read from the final copy. Every dataset has a `product` coordinate along `time`
  (`era5`/`era5t`) and attrs `provisional` (0/1), `era5_time_range`, `era5t_time_range`.
* **MCP.** `timeseries`, `region_series`, `field_map`, `animate`, `storm_track` and `anomaly` (its period,
  never the reference years) take `provisional`; a result that used ERA5T says so in its
  summary and under `"provisional"` (hours, first, last). `list_coverage` reports the
  provisional range from `era5t/STATUS.json` (or the manifests).
* **Promotion.** When `valid_time_stop` passes a month's end, the month is built at the
  final paths (only the products not published there yet), its ERA5T and final day
  rows are compared by `source_sha256` per variable and day, the result goes into the
  final manifest as `replaced_provisional` (`days_differing`, ...), and ONE Hugging Face
  commit adds the final files and deletes every `era5t/` file of the month. Never one
  without the other: a failed commit changes nothing and the next run retries.
* **Refresh job** (`python -m neve.refresh`, hourly from cron or a systemd timer on the
  build host; `cloud/neve-refresh.*`). Reads the attributes; if neither date moved since
  its last successful run (state file), it stops. Otherwise it promotes months that
  became final and rebuilds every provisional month whose `era5t/` copy is missing or
  out of date (days, products, era5/era5t labels), with `neve.hw`'s strategy for the
  machine, `build_month`'s pack checks and the dispatcher's manifest rules, then one
  commit per month (its packs, manifest and `era5t/STATUS.json`; stale `era5t/` files
  of the month deleted in the same commit). Products are a config (`profiles`, `vars`,
  or `products: auto` for the latest final month's set). Lock file against overlapping
  runs, `--dry-run`, `--backfill` (plan every month now, ignoring the state file), the
  token from `HF_TOKEN` or `--token-file`, never printed. It rebuilds a provisional
  month from day 1 each time (simple and idempotent; reusing unchanged days' blobs is
  a possible later saving).
* **Planner.** `dispatch plan` reads ARCO's attributes (`--upstream arco`, the default;
  or a date, or `none`) and never queues final products for months that are not final
  upstream; `--provisional` queues `YYYY-MM.era5t-dNN` units (one copy, worker version
  3 or later) for workers to build, though the refresh job normally does this itself.
  Provisional units never count as queued final products, and the suffix is reserved.
  Run one of the two for a given month, not both.

## Known risks / open questions

* Determinism across CPUs: since measured. Builds and decodes are bit-identical on
  Apple arm64, AMD and Intel x86-64 and NVIDIA Jetson arm64, and the production
  cross-check matched all 119 twice-built units of version 1, file by file (exp/EDGE.md). New numba/LLVM
  versions still need the cross-check before they are used for production.
* Benchmarks: a 1 % stratified random sample of variable-days across 1979-2026, compared
  with other error-bounded codecs and common storage formats, is in
  `results/card_tables.md` (`exp/rivals.py`, `exp/card_tables.py`).
* ERA5 holds tiny negative values from its 16-bit packing; `safe.py` clamps
  excursions smaller than the bound to the physical limit.

## Dataset versioning (adopted 2026-12-11)

One Hugging Face dataset, `neve-era5`, holds every tier; the profiles (compact, standard,
fine) are named lists of its files, not separate repositories.

Promise: within a major version, decoded values never change. Each manifest carries the
SHA-256 of the decoded values per variable, tier and day, so anyone can check a copy.

| Change | Version |
|---|---|
| New days and months | none (the manifests record them) |
| New variable, tier or profile; smaller files whose decoded values are bit-identical | minor |
| Anything that changes decoded values, even within the bound | major, old major kept (git tag) for a stated period |
| ERA5T days replaced by final ERA5 | none; ERA5T lives only under `era5t/`, flagged per day; the final month replaces it in one commit (`replaced_provisional` records how many days differed) |

Readers keep every past method and format, so old files stay readable. A major version
means re-encoding and re-uploading, so it needs a real gain (roughly 15-20 % smaller) or a
fix to a guarantee. That is why version 1 started with the 15 variables whose coding was
settled; cloud cover, surface pressure and rain followed after their experiments, and all
18 are in version 1. One exception was made before release: rain was re-encoded on
13 December 2026, while version 1 was still a pre-release, to fix how dry was detected
(CHANGELOG, neve 0.4.0).
