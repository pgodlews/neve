# ClimateBenchPress: ifs-uncompressed

Compression ratio = bytes of the input array / encoded bytes. A ratio in ~~strike-through~~ did not keep the pointwise bound at every point (share of points over the bound in brackets).

Left out, same sizes as the compressor they wrap (which kept every bound): safeguarded-bitround-pco, safeguarded-sperr, safeguarded-sz3, safeguarded-zfp-round.

## low bound: 10u-abs_error=0.0056_10v-abs_error=0.0039_msl-abs_error=1.5

| Compressor | 10u | 10v | msl |
|---|---:|---:|---:|
| jpeg2000 | ~~14.17~~ (29 %) | ~~12.80~~ (29 %) | ~~47.72~~ (31 %) |
| neve-2d | 12.36 | 11.42 | 29.96 |
| neve | 11.88 | 10.97 | 25.84 |
| sperr | 11.13 | 10.31 | 25.58 |
| sz3 | 10.24 | 9.50 | 18.93 |
| stochround-pco | 9.65 | 9.20 | 17.12 |
| ebcc | 9.19 | 7.92 | 19.41 |
| bitround-pco-conservative-rel | 5.88 | 5.30 | 15.92 |
| zfp-round | 5.15 | 4.72 | 6.74 |
| zfp | 4.73 | 4.37 | 6.04 |
| stochround | 3.78 | 3.53 | 4.75 |
| bitround-conservative-rel | 3.24 | 2.82 | 4.63 |

neve against the best other compressor that kept the bound: 10u 1.07x (sperr), 10v 1.06x (sperr), msl 1.01x (sperr).
neve-2d against the best other compressor that kept the bound: 10u 1.11x (sperr), 10v 1.11x (sperr), msl 1.17x (sperr).

## mid bound: 10u-abs_error=0.062_10v-abs_error=0.061_msl-abs_error=6.0

| Compressor | 10u | 10v | msl |
|---|---:|---:|---:|
| jpeg2000 | ~~48.81~~ (31 %) | ~~49.29~~ (31 %) | ~~165.37~~ (28 %) |
| neve-2d | 30.40 | 31.05 | 66.32 |
| neve | 27.21 | 27.44 | 47.76 |
| sperr | 25.18 | 25.41 | 53.19 |
| sz3 | 21.70 | 21.55 | 34.34 |
| ebcc | 18.95 | 19.54 | 37.08 |
| stochround-pco | 17.16 | 17.60 | 24.06 |
| bitround-pco-conservative-rel | 8.97 | 7.70 | 24.43 |
| zfp-round | 7.02 | 7.02 | 8.73 |
| zfp | 6.27 | 6.26 | 7.62 |
| stochround | 5.48 | 5.41 | 5.91 |
| bitround-conservative-rel | 4.11 | 3.75 | 5.55 |

neve against the best other compressor that kept the bound: 10u 1.08x (sperr), 10v 1.08x (sperr), msl 0.90x (sperr).
neve-2d against the best other compressor that kept the bound: 10u 1.21x (sperr), 10v 1.22x (sperr), msl 1.25x (sperr).

## high bound: 10u-abs_error=0.1_10v-abs_error=0.1_msl-abs_error=7.9

| Compressor | 10u | 10v | msl |
|---|---:|---:|---:|
| jpeg2000 | ~~76.57~~ (32 %) | ~~77.58~~ (31 %) | ~~225.57~~ (27 %) |
| neve-2d | 39.60 | 40.89 | 79.69 |
| sperr | 32.05 | 32.58 | 62.48 |
| neve | 34.26 | 34.78 | 54.39 |
| sz3 | 27.31 | 27.23 | 38.98 |
| ebcc | 24.03 | 23.99 | 44.86 |
| stochround-pco | 19.36 | 19.83 | 25.46 |
| bitround-pco-conservative-rel | 8.97 | 8.67 | 29.66 |
| zfp-round | 7.99 | 7.98 | 8.73 |
| zfp | 7.02 | 7.02 | 7.62 |
| stochround | 5.74 | 5.70 | 5.82 |
| bitround-conservative-rel | 4.11 | 4.00 | 6.35 |

neve against the best other compressor that kept the bound: 10u 1.07x (sperr), 10v 1.07x (sperr), msl 0.87x (sperr).
neve-2d against the best other compressor that kept the bound: 10u 1.24x (sperr), 10v 1.25x (sperr), msl 1.28x (sperr).

## Speed and average error at the mid bound (mean over variables)

Throughput in MB of input per second, wall clock, one process; the baselines run as WebAssembly builds (the benchmark's choice, slower than native), Névé as native code.

| Compressor | encode MB/s | decode MB/s | PSNR dB | DSSIM |
|---|---:|---:|---:|---:|
| neve-2d | 116 | 340 | 69.4 | 0.9654 |
| neve | 106 | 326 | 69.4 | 0.9651 |
| zfp | 27 | 41 | 97.0 | 0.9984 |
| zfp-round | 27 | 44 | 92.3 | 0.9972 |
| sz3 | 20 | 27 | 69.5 | 0.9659 |
| bitround-conservative-rel | 12 | 12 | 86.2 | 0.9901 |
| bitround-pco-conservative-rel | 10 | 29 | 86.2 | 0.9901 |
| stochround | 10 | 13 | 71.8 | 0.9737 |
| stochround-pco | 7 | 22 | 71.8 | 0.9737 |
| sperr | 4 | 7 | 73.3 | 0.9800 |
| jpeg2000 | 3 | 13 | 63.6 | 0.9419 |
| ebcc | 0 | 9 | 80.8 | 0.9908 |
