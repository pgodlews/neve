# Additional independent volumes

The [secondary protocol](transfer_protocol.md) tests six volumes from
three sources. The same hier2 auto default won **17 of 18** cases under
the [first independent study's rules](independent.md). We report this
extension separately because we selected these data after seeing that
study. The first two rows describe useful storage comparisons. The
cosmology result needs a qualification about accuracy.

| Grid | Auto wins | Auto bytes | Best passing control bytes | Saved |
|---|---:|---:|---:|---:|
| ROMS salinity | 6/6 | 2,417,878 | 3,559,486 | 32.07% |
| Netherlands F3 seismic | 6/6 | 2,693,071 | 2,926,360 | 7.97% |
| Nyx linear density and temperature | 5/6 | 992,255 | 1,216,982 | 18.47% |

The [324 attempts](transfer.csv) contain four hier2 policies, eleven
primary controls and three secondary controls for each case. All
hier2 outputs met their bounds. Both selectors chose joint stacks
throughout. Of the primary controls, CliZ missed eight limits, SPERR
four and MGARD-X one on the second F3 crop. The extra rounding and
Huffman controls passed every case and left the minima unchanged.
On the ten cases where all primary methods passed, auto won nine.

Each ROMS time step has 30 depth levels and 1,585,050 valid values.
The land mask covers 25.4% of the volume. Every stream is charged for
the mask, and every decode is checked against the source mask. Baselines
use the same row interpolation as earlier studies. The ROMS results
add evidence for joint coding of depth-varying salinity. Both outputs
come from the same model example.

F3 uses two crops of processed float64 seismic amplitudes. The largest
conversion error before compression was below 2.99 × 10⁻⁸, compared with
a tightest requested absolute tolerance of 0.0002 on the float32 arrays.
The two test volumes belong to one survey. No interpretation or facies
classification was evaluated.

## Why the Nyx absolute limits are misleading

The baryon density slab ranges from 0.081 to 32,048 with median 0.540.
Even the tightest absolute limit (0.01% of range) permits an error
of 3.205. On that case, auto returned **820,360 zeros and 1,346,823
negative values** out of 4,194,304 strictly positive inputs. Default
SZ3 also returned 335,123 negative values. The [density diagnostic](nyx_density.csv)
checks four configurations in original units. Strict absolute error
control by itself is insufficient here.

The only size loss in the extension was the loosest density case.
Hier2 took 2,236 bytes to SZ3 Lorenzo/regression's 1,013. Both had a
median absolute relative error of 100%. Tiny files at these limits
do not demonstrate useful fidelity.

## Follow-up with pointwise relative error

After observing this problem, we gave **all primary methods** the same
natural-log transformation on both positive Nyx fields. The targets now
apply to each original value individually. The [90 trials](nyx_relative.csv)
include the float32 output conversion. No hier2 value was zero or
negative, and every point met the requested relative limit.

| Field | Pointwise limit | Auto bytes | Best valid competitor | Bytes | Saved |
|---|---:|---:|---|---:|---:|
| Density | 1% | 1,009,014 | HPEZ | 1,112,828 | 9.33% |
| Density | 0.1% | 2,620,286 | HPEZ | 2,776,433 | 5.62% |
| Density | 0.01% | 4,467,574 | HPEZ | 4,588,580 | 2.64% |
| Temperature | 1% | 758,050 | HPEZ | 873,112 | 13.18% |
| Temperature | 0.1% | 2,249,392 | HPEZ | 2,421,863 | 7.12% |
| Temperature | 0.01% | 4,110,276 | SZ3 Lorenzo/regression | 4,303,056 | 4.48% |
| Total | | 15,214,592 | | 16,075,872 | 5.36% |

For requested fraction r, the log-space budget starts at log(1 + r).
An exact perturbation up to this size gives a multiplicative factor between
1/(1 + r) and 1 + r. We subtracted the largest measured log input casting
error and one float32 epsilon. We then exponentiated each decoded log value
in float64, cast to float32 and explicitly required |y − x| / x ≤ r.
One MGARD-X reconstruction failed at the tightest temperature limit.
The transform is agreed out of band for every method. This diagnostic
used two positive fields. A [subsequent array API experiment](relative.md)
includes the transform metadata and final output digests in the byte count.

## Sources and reproduction

* [Xarray ROMS example](https://docs.xarray.dev/en/stable/examples/ROMS_ocean_model.html)
  from [xarray-data](https://github.com/pydata/xarray-data/tree/a35297e9da2cc99c811014f0c8a4297345a5c28d).
* [SDRBench Nyx](https://huggingface.co/datasets/sdrbench/nyx/tree/39c39bf418c7928fbf7f1ac99eca4ae2dfbec7f7)
  from Zhao et al., *SDRBench*, IEEE Big Data 2020. See the
  [dataset terms](https://sdrbench.github.io/datasets.html).
* Netherlands F3, Alaudah et al., *A Machine Learning Benchmark for Facies
  Classification*, Interpretation, 2019. Processed arrays from Saha and
  Whitaker, [AdaSemSeg seismic datasets](https://huggingface.co/datasets/Surojit-Utah/adasemseg-seismic-facies-datasets/tree/2b06ef290f882685418fcb46feb7cfeba5315c74).
  We extracted central sections and converted to float32.

Use the [independent benchmark environment](independent_reproduction.md).
The [runner](../exp/transfer.py) checks all five hashes and downloads
72,362,222 bytes in total using byte ranges for Nyx and F3. The recorded
size runs used one process per family. Their rows are in ROMS, Nyx,
F3 order. Only derived metrics and checksums are published.

```sh
python exp/transfer.py "$cache" "$work/transfer.csv" --mgard "$mg" --qoz "$work/build/test/qoz" --cliz "$work/bin"
python exp/transfer.py "$cache" "$work/nyx_relative.csv" --relative --mgard "$mg" --qoz "$work/build/test/qoz" --cliz "$work/bin"
PYTHONPATH="$PWD/exp" python -c 'import independent_summary as s; s.transfer_summary()'
PYTHONPATH="$PWD/exp" python - "$cache" "$work" <<'PY'
from pathlib import Path
import sys
import transfer
transfer.study.write(transfer.density_checks(Path(sys.argv[1])), Path(sys.argv[2])/"nyx_density.csv")
PY
```
