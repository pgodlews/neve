# What makes hier2 compress well?

**Continuity mattered most for ocean fields. Local roughness mattered most for
turbulent mixing.** In the follow-up samples, removing the continuity estimate
from both prediction and coding increased ocean bytes by 22.74%. On turbulent
mixing it reduced bytes by 0.67%. Keeping the predictions but removing the
roughness buckets increased mixing bytes by 18.67%, with identical decoded values.

This experiment uses the Python reference implementation of hier2 in Névé.
It compares components inside the algorithm. It does not establish how other
algorithms would perform with hier2's context model.

## Paired experiments

For each field and tolerance we kept the full algorithm's layout, mask, scale,
traversal and requested error bound fixed. We changed the predictor or
probability model in both encoder and decoder. Values below are percentage
changes in total bytes relative to full hier2 within each column. Positive
numbers mean the change cost storage. Effects overlap and cannot be added.

| Change | Ocean, 24 original | Ocean, 24 follow-up | Mixing, 36 original | Mixing, 36 follow-up | Convection, 12 original |
|---|---:|---:|---:|---:|---:|
| Remove continuity from prediction and roughness | +18.03% | +22.74% | −0.55% | −0.67% | +0.06% |
| Remove continuity from prediction alone | +11.40% | +14.05% | −0.31% | −0.35% | −0.20% |
| Use equal predictor weights | +5.22% | +6.54% | +4.50% | +4.49% | +0.65% |
| Remove roughness buckets, retain level and pass | +3.54% | +4.24% | +18.58% | +18.67% | +1.61% |
| Pool contexts across roughness, level, pass and anchors | +3.43% | +4.13% | +18.19% | +18.32% | +1.53% |

All 48 ocean cases chose joint stacks. In mixing, 31/36 original and 30/36
follow-up cases chose slices. A single-plane stream has no prior plane, so its
continuity ablation has exactly zero effect. Even forcing stacks on the original
mixing samples, removing both uses of continuity reduced total size by 1.95%.
The larger roughness effect persisted across the four predictor variants.
Pooling increased mixing bytes by 17.87–19.12% on the original samples and
17.90–19.41% on the follow-up samples, each relative to the same predictor
with the full context model.

## Comparison on new windows

The 60 follow-up cases use different parts of the same cached source files.
No selector parameters changed. We repeated the [original benchmark](grids.md)
on the Mac, comparing to the smallest passing output per case from five SZ3
settings, 3-D and plane-wise HPEZ, ZFP and SPERR.

| Sample | hier2 smaller | Bytes saved in aggregate | Smaller layout chosen |
|---|---:|---:|---:|
| Native Grand Bank temperature | 6/6 | 22.6% | 6/6 |
| Regridded Atlantic and Indian Ocean | 18/18 | 24.5% | 18/18 |
| Turbulent radiative mixing | 34/36 | 12.1% | 30/36 |
| **Total** | **58/60** | **14.5%** | **54/60** |

The automatic layout used 6,124,839 bytes versus 7,159,743 for the sum of
per-case competitor minima. It passed all 46,490,928 finite point checks,
counting the three bounds separately. Both losses involved the first velocity
component at cooling time 1.00. SPERR missed 11 bounds. The HPEZ process
exited with SIGTRAP on one 2-D configuration for the deeper Grand Bank
temperature at 0.01 °C. Restricting the comparison to cases where every
competitor completed and passed gives 47 wins out of 48.

With the same layouts but pooled contexts, the number of wins falls from 58
to 42 on the follow-up samples and from 68 to 48 on the original samples.
All 16 lost wins in the follow-up came from mixing. Removing both uses of
continuity reduced the follow-up win count from 58 to 53, all five lost
wins in the ocean group.

The source attribution and physical tolerances are in the [data notes](grids.md#data-and-attribution).
The follow-up windows use zero-based indices with exclusive stops.

- GLORYS12 native temperature, Grand Bank, days 4383:4447 from 1 January
  2005 at levels 0 and 24.
- Njord regridded GLORYS12, same eight September 2023 days, temperature,
  salinity and eastward velocity. South Atlantic at 47 m, rows 144:272,
  columns 520:776. Indian Ocean at 222 m, rows 220:348, columns 980:1236.
- The Well radiative mixing, frames 72:96 of the same three trajectories,
  following frames 40:64 in the original experiment.

The original cases include convection. The follow-up excludes it because
the cache contains one convection window. The two aggregate percentages
therefore reflect different sample mixes. These windows check repeatability
within the source families. They share trajectories and regions with the
first round, and three bounds are applied to each field.

## Controls and verification

The [experiment](../exp/hier2_ablation.py) crosses three binary choices
in eight combinations. The defaults are continuity in the prediction,
adaptive inverse-square weights, and full contexts. The suffixes or names
`spatial`, `equal` and `pooled` turn off those choices, respectively.
`spatial` still interpolates along the first axis and still uses disagreement
with the continuity estimate in the roughness model. Two additional controls
are `no_continuity`, which also removes that disagreement signal, and
`level_pass`, which keeps level and pass but removes roughness. Pooling
retains adaptive probabilities and the same binary representation of residuals.
It shares the model for zero, sign and exponent across points. Mantissa
coding is unchanged in all variants.

The original round measures both layouts for all 72 cases, with the selected
one identified by the earlier CSV. The follow-up measures the chosen layout
for all 60 cases. Each comparison counts the actual payload plus unchanged
NVA1 and E5C1 overhead. Experimental payloads require their own decoder
settings and are discarded after verification. No format changes are needed.
The full control must match the regular encoder byte for byte. We verify
the reconstructed values, consumed byte count, masks and strict bound for
every variant. Context-only changes must leave the decoded hash unchanged.

Both the Apple M5 Max (arm64, Python 3.14.3) and Intel i9-11900K (x86-64,
Python 3.13.12) produced byte-identical CSVs covering 2,040 measurements
per machine. The files include SHA-256 digests of the length-prefixed
payloads and of the decoded little-endian float32 values. Every bound
check passed. The CPU runs used NumPy 2.5.5 and numba 0.68.1. GPU performance
was not measured.

- [Original component results, 1,440 rows](hier2_ablation.csv)
- [Follow-up component results, 600 rows](hier2_validation.csv)
- [Follow-up competitors and layout timings, 720 rows](grids_validation.csv)

## Reproduce

Use the data cache and pinned HPEZ build from the [benchmark instructions](grids.md#reproduction).
The following commands reuse the downloaded files and write results to a
fresh directory. The HPEZ command is only needed to repeat the competitor run.

```sh
cache="$HOME/.cache/neve/grids"
out=$(mktemp -d)
uv run --extra encode python exp/hier2_ablation.py "$cache" "$out/original.csv" --workers 5
uv run --extra encode python exp/hier2_ablation.py "$cache" "$out/validation.csv" --workers 5 --validation
uv run --extra encode --extra fast python exp/grid_bench.py "$cache" "$out/rivals.csv" \
    --data validation --qoz "$work/build/test/qoz"
```

To recalculate the tables from checked-in measurements without downloading data, run

```sh
uv run --extra encode python - <<'PY'
from exp.hier2_ablation import summarize
summarize("results/hier2_ablation.csv", "results/grids.csv")
summarize("results/hier2_validation.csv", "results/grids_validation.csv")
PY
```
