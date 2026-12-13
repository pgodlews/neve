# Additional volume checks · frozen extension

The [first independent comparison](independent.md) included a global
surface analysis. Test a separate ocean model with depth as the first
axis, plus a seismic and a cosmological example. Freeze this extension
before compression. Keep these secondary results distinct from the
original 48. Retain the same algorithm, limits, primary controls, strict
checks and two supplementary comparisons as the [frozen plan](independent_protocol.md)
and [implementation](../exp/independent.py) at d628900.

* [ROMS sample](https://docs.xarray.dev/en/stable/examples/ROMS_ocean_model.html),
  both full salinity volumes in native order (30 × 191 × 371).
  Use the file's missing value as NaN. Verify missing masks on decode
  and charge every codec for mask storage.
* [SDRBench Nyx](https://huggingface.co/datasets/sdrbench/nyx),
  baryon density and temperature in linear units, central 16 planes
  (indices 248 through 263), all 512 × 512 cells. No log transform.
* [Netherlands F3 seismic](https://huggingface.co/datasets/Surojit-Utah/adasemseg-seismic-facies-datasets),
  both test arrays, central 16 planes along file axis zero, central
  200 rows and all 255 columns. Floor half differences for offsets.
  Convert supplied float64 amplitudes to float32 before computing range
  and checking error. Measure the conversion error separately.

Use height, latitude and longitude tags in CliZ as in the previous spatial
tests. The primary endpoint is bytes at verified absolute limits per
family. Reuse the original CPU measurements as a separate study without
extrapolating timing to these additional inputs. These six arrays come
from three sources. Snapshots, fields and crops are related.
