# Production build: design (draft, before the long run)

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
    recent/tier2/<var>/<YYYY-MM-DD>.e5c     daily files until the month is final ERA5
    manifests/<YYYY>/<YYYY-MM>.json         provenance for every (var, tier, day)

Month pack (`src/neve/pack.py`, format e5cm-2): magic, version, SHA-256 of
header + index, JSON header, int64 index (256 tiles x days x (offset, length,
digest)), then blobs, **tile-major**: all days of tile 0, then of tile 1, and so on.
A reader does one HTTP range request for header + index, then ONE per tile touched,
whatever the number of days (a place's month is contiguous); days still decode
independently. Each (tile, day) blob is a self-contained `safe.compress` blob (own
header + CRC32); the index digest binds it to (variable, tier, date, tile), so a
valid blob from the wrong day or tile is caught. The writer refuses days that are
not exactly 24 hours, writes to a temporary file, verifies it and only then moves
it into place. Tiles: 16 x 16 split of the 721 x 1440 grid (about 45 x 90 points).
Each day is a 24-hour chunk: continuity is used within the day only (cost of
cutting at midnight measured at +1 % at tier 2, up to +8 % at tier 0).

Why months: one file per day would be about 620k files for 47 years x 18 vars x 2
tiers; HF recommends well under 100k files per repo. Months give about 20k.
Recent days stay as daily files and are packed into a month once the final ERA5
replaces ERA5T (2-3 months later), so published month files never change.

## Provenance

Per (var, tier, day) in the month manifest: SHA-256 of the source values as read
(float32, C order, shape 24 x 721 x 1440), SHA-256 of the encoded day (all tile
blobs in order), SHA-256 of the decoded float32 values, worst error / bound
(verified on decode), product (era5 or era5t), plus per file: SHA-256 and size.
Per manifest: code commit, codec and tier settings, source store path, worker
label, CPU architecture, numpy/numba versions. No hostnames.

## Compute: dispatcher and workers

* Unit of work: one month (all 18 variables, chosen tiers). About 560 units.
* Dispatcher: small HTTP service (stdlib + SQLite) on one always-on server.
  `claim` gives a worker a month with a lease (e.g. 20 min), renewed by
  `heartbeat`; an expired lease returns the month to the queue (spot evictions).
  `complete` records the manifest; `fail` counts attempts (max 3, then parked).
  Per-worker bearer tokens that can only claim/heartbeat/upload/complete.
* Workers: identical code anywhere (OVH servers, a 2-core Azure spot VM, home
  machines). Fetch a day of all variables from ARCO (threads), encode each variable
  in a process pool, decode and verify every tile, hash, write month packs and the
  manifest, PUT the files to the dispatcher's staging area (SHA-256 checked on
  arrival), then `complete`.
* Cross-checking: a fraction of months (e.g. 5 %) is given to a second worker on a
  different CPU (AMD vs Intel); the encoded and decoded hashes must match
  bit-for-bit, otherwise the unit is flagged. This also tests cross-platform
  determinism of the numba/float64 codec.
* Uploader: one process next to the staging area commits finished months to HF in
  batches (HF limits commit rate), then deletes staging. Dry-run mode first.
* Throughput estimate: reading from ARCO is the bottleneck (about 650 GB of float32
  per year of 18 variables; a few minutes per month at ~100 MB/s); encode + verify
  is about 6 core-hours per year per tier.

## Known risks / open questions

* Determinism across CPUs: since measured. Builds and decodes are bit-identical on
  Apple arm64, AMD and Intel x86-64 and NVIDIA Jetson arm64, and the production
  cross-check matched 21 of 21 twice-built months (exp/EDGE.md). New numba/LLVM
  versions still need the cross-check before they are used for production.
* One January week of benchmarks; a 12-month validation (one week per month) is
  planned before the long run.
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
| ERA5T days replaced by final ERA5 | none; ERA5T days are flagged as provisional in the manifest |

Readers keep every past method and format, so old files stay readable. A major version
means re-encoding and re-uploading, so it needs a real gain (roughly 15-20 % smaller) or a
fix to a guarantee. That is why version 1 starts with the 15 variables whose coding is
settled; cloud cover, surface pressure and rain follow after their experiments.
