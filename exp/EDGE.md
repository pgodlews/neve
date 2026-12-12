# Decoding on small devices (Jetson Orin), and cross-machine checks

Measured 2026-12-11 with `exp/edge_bench.py`, on January 2025 month files built on
a Mac (all three profiles). The decoder is the shipped Python + numba one: one CPU
core, tiles decoded one after another, GPU unused. Raw JSON is kept outside the repo.

| | Jetson AGX Orin dev kit | Jetson Orin Nano Super dev kit |
|---|---|---|
| CPU, memory | 12 Arm cores, 64 GB | 6 Arm cores, 8 GB |
| Power mode | MAXN | MAXN_SUPER |
| Software | JetPack 6.2.3 (L4T R36.5.2), Python 3.13, numba 0.68.1 | same |
| Storage | NVMe | NVMe |

## What a user does

| Task | AGX Orin | Orin Nano |
|---|---|---|
| First use: start Python, compile the decoder, decode one tile | 96 s | 115 s |
| Same, compiled code cached (every later use) | 0.9 s | 1.1 s |
| 48 hours of one variable over the UK (49-61 N, 11 W-2 E) | 0.12-0.15 s | 0.15-0.19 s |
| One month of one variable at one point (London) | 0.46-0.55 s | 0.58-0.69 s |
| One whole day of one variable, whole globe (256 tiles) | 3.6-4.5 s | 4.6-5.8 s |
| Peak memory of that process | 335-338 MB | 326-328 MB |

Ranges cover t2m (tiers 0, 2, 4), u10, tcc, ssrd (tier 2) and rain (wet/dry, tiers
2 and 4). Median of three runs each.

**Every decoded day was bit-identical to the values the Mac's builder recorded**
(8 of 8 files on each board, sha256 of the decoded float32 day).

## Power (board sensors, tegrastats)

| | AGX Orin | Orin Nano |
|---|---|---|
| Idle | 10.4 W (sum of module rails) | 6.5 W (board input) |
| While decoding a whole day | 11.2-11.6 W | 7.0-7.1 W |
| Extra energy per decoded variable-day | about 4 J | about 2.7 J |

The AGX reports no board input rail, so its figure is the sum of GPU+SoC, CPU+CV and
5 V system rails; the two boards' absolute numbers are not directly comparable.

## Other codecs on the same day (2024-10-15, tier 2 bound, single core)

| Codec | t2m bits/value | t2m decode, AGX / Nano | tcc decode, AGX / Nano | rain decode, AGX / Nano |
|---|---|---|---|---|
| ours (hier2; rain wet/dry) | 1.07 | 4.0 / 5.0 s | 4.2 / 5.3 s | 3.4 / 4.3 s (0.61 bpv) |
| SZ3 | 1.48 | 0.26 / 0.32 s | 0.25 / 0.30 s | 0.18 / 0.21 s |
| ZFP | 6.44 | 0.31 / 0.39 s | 0.30 / 0.38 s | 0.17 / 0.22 s |
| SPERR | 4.19 | 2.7 / 3.3 s | 3.0 / 3.6 s | 2.0 / 2.4 s |
| Open-Meteo (om) | 2.35 | 0.09 / 0.11 s | 0.09 / 0.11 s | 0.07 / 0.09 s |
| pcodec (lossless) | 12.24 | 0.12 / 0.15 s | 0.13 / 0.16 s | 0.18 / 0.23 s |
| float32 + zstd (lossless) | 15.95 | 0.02 / 0.03 s | 0.03 / 0.04 s | 0.02 / 0.04 s |

Honest reading: our files are the smallest, and region and point reads are fast
because only the tiles touched are decoded. Decoding a whole globe is 15-45 times
slower than SZ3 or Open-Meteo: the price of the context-modelled coder, single core.
The 256 tiles are independent, so a parallel or compiled (C/Rust) decoder is the
obvious next step; first use also needs the numba cache shipped or a compiled decoder.

## Cross-machine checks (encoder)

January 2025, all three profiles: 52 files, 1,612 (variable, tier, day) rows. Each
row records the SHA-256 of the source values, of the encoded blobs and of the decoded
values.

| Machine | CPU | OS, Python | Rows identical to the Mac | Build time |
|---|---|---|---|---|
| Mac (reference) | Apple M5 Max (arm64) | macOS, 3.14 | - | 8.3 min, 10 processes |
| Mini PC | AMD Ryzen 7 H 255 (x86-64) | Linux, 3.13 | 1,612 of 1,612 | 21 min, 12 processes, niced |
| Cloud VM | Intel Xeon, Cascade Lake (x86-64) | Linux, 3.12 | production cross-check: see below | |
| Jetson AGX Orin | Arm Cortex-A78AE (aarch64) | Linux, 3.13 | 1,612 of 1,612; all 52 files byte-identical | 42 min, 10 processes, niced |

All machines run numba 0.68.1 and numpy 2.5.5.

## Production cross-checks (to 12 December 2026)

The production dispatcher builds a share of months twice, on different workers, and
compares a hash over every (variable, tier, day) of the source, encoded and decoded
SHA-256. By 12 December 2026, 21 months had been built twice: **21 of 21 matched exactly**,
0 mismatches. The pairs covered Intel Xeon Cascade Lake against AMD EPYC Milan (4 months),
Apple arm64 against both, and several other x86-64 machines, so encoding and decoding are
bit-identical across Intel, AMD and Apple CPUs.
