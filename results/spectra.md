# Transfer to imaging spectroscopy

The original `auto` policy selected a stack in all nine tests. That layout
was the smallest of the five fixed hier2 layouts in every test. Hier2 used
**8.5% fewer bytes** in aggregate than choosing the smallest passing
competitor separately for each case. It lost all three comparisons at a
one-unit tolerance and won all six at 16 and 128 units.

These are three small scenes with repeated tolerances. The comparison
above covers the general-purpose and integer controls below. In a
[separate specialist comparison](ccsds.md), CCSDS 123 with hybrid
entropy coding beat hier2 on all nine cases.

## Sizes at equal pointwise bounds

| Absolute bound | hier2 auto bytes | Best competing bytes | Change | Smaller cases |
|---|---:|---:|---:|---:|
| 1 | 4,329,311 | 4,178,324 | +3.6% | 0/3 |
| 16 | 1,482,777 | 2,073,449 | −28.5% | 3/3 |
| 128 | 428,618 | 568,549 | −24.6% | 3/3 |
| Combined | 6,240,706 | 6,820,322 | −8.5% | 6/9 |

The [measurements](spectra.csv) include seven hier2 policies and fourteen
competing configurations. We applied the [grid controls](grids.md) and
[integer image controls](imaging.md) first. After inspecting the results
we added two stronger integer controls and reran the full comparison.
This changed the win count from nine to six. Both controls round each
integer to the nearest multiple of 2e + 1 and losslessly code quantised
indices with JPEG-LS. One codes each band directly. The other keeps the
first band and codes successive differences of the quantised indices,
adding 32,768 to each difference for unsigned storage. With e ≥ 1 the
largest possible absolute difference is 21,845. The decoder reverses
the transform and clips the resulting intensities to the source range.
The second control was smallest at one unit in all three scenes. Hier2's
RMSE was about 0.58 at this tolerance, against about 0.82 for the
difference control. Equal maximum errors can give different average errors.

All reported sizes count compressed payloads, including the complete NVA1
container for hier2. The integer controls assume the decoder knows the
shape, signedness and bound. JPEG-LS sizes sum the band codestreams.
For signed Salinas A, unsigned integer controls add 32,768 before coding
and subtract it after decoding. All other codecs see the unshifted values.
Integer intensities are exactly representable in float32.

Plane-wise HPEZ failed at bound 1 on all three scenes, once with SIGTRAP
and twice with SIGSEGV. We retain the failures and exclude those outputs.
The remaining 186 runs passed their pointwise checks. All six comparisons
where every configuration completed favour hier2 auto. Across two runs,
successful plane-wise HPEZ sizes varied by up to 212 bytes, without changing
the winner. The other repeated sizes agreed.

## What transferred

The [component results](spectra_ablation.csv) fix the selected layout.
Disabling continuity in both the predictor and the roughness estimate
increased bytes by 25.9% in aggregate, from 6,240,706 to 7,858,895.
Disabling it only in the predictor increased bytes by 19.8%. Equal weights
cost 13.2%. Dropping roughness classes while keeping level and axis cost
2.4%, with bit-identical reconstructed values. These measurements use the
same [controls as the ocean study](hier2_ablation.md).

| Scene | Bytes added by removing both uses of continuity | Mean angle at 1 | At 16 | At 128 |
|---|---:|---:|---:|---:|
| Indian Pines | 17.6% | 0.011° | 0.167° | 1.139° |
| Salinas A | 21.2% | 0.021° | 0.312° | 2.065° |
| Pavia University | 44.2% | 0.024° | 0.390° | 2.699° |

The spectral angle at a pixel is the arccosine of the normalised dot
product between source and reconstructed band vectors. We compute it
in float64, clipping the cosine to [−1, 1]. The table uses hier2 auto.
All spectra had nonzero norms for these outputs. The CSV includes the
sample counts and 95th percentiles. At bound 128 the 95th percentile
reached 4.90° on Pavia University. A pointwise tolerance alone does
not prescribe an angular tolerance or downstream classification accuracy.

A [follow-up experiment](spectral_angles.md) derives a shared per-pixel
map from an explicit maximum angle and tests it on the same three cubes.

## Where the faster selector failed

The [balanced selector](layout.md) samples two adjacent central planes
on large arrays. At bound 128 its slice choices cost 51.4% extra on
Indian Pines and 101.5% on Salinas A compared with a stack. It matched
auto in the other seven cases. Across these scenes, balanced used
6,417,394 bytes. This is why the faster option remains explicit.
For these spectral cubes, use the default or force a stack when storage
matters. The sampling policy was frozen before loading these scenes.

## Sources and reproduction

The [University of the Basque Country collection](https://www.ehu.eus/ccwintco/index.php/Hyperspectral_Remote_Sensing_Scenes)
documents the scenes and attribution. The AVIRIS data cover
[Indian Pines](https://engineering.purdue.edu/~biehl/MultiSpec/hyperspectral.html)
in Indiana and a subset of the Salinas Valley scene in California.
The ROSIS Pavia University data are credited to Paolo Gamba, University of
Pavia. We read pinned copies of [Indian Pines](https://huggingface.co/datasets/danaroth/indian_pines/tree/b96c10a26b7e5a51228aabe5ce03ecb24c24321b),
[Salinas A](https://huggingface.co/datasets/danaroth/salinas/tree/fc368ffdddd47bed4a3266218f5d315fafd49cb3)
and [Pavia University](https://huggingface.co/datasets/danaroth/pavia/tree/8582000f3769db8e19720efabd0692ad2edfde41).
The three files total 42.3 MB and are checked by SHA-256. Only metrics
and hashes are stored in the repository.

The [runner](../exp/spectral_bench.py) puts bands first, keeps every
supplied band and uses at most 128 central rows and columns. Resulting
shapes are 200 × 128 × 128, 204 × 83 × 86 and 103 × 128 × 128 respectively.
Each cube uses the same three absolute bounds as the earlier imaging tests.
No labels, per-band normalisation or learned weights are used. Use the
[imaging environment](imaging.md#data-and-reproduction) with SciPy 1.18.1
and the [same HPEZ build](grids.md#reproduction).

```sh
cache="$HOME/.cache/neve/grids"
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python exp/spectral_bench.py \
    "$cache" spectra.csv --qoz "$work/build/test/qoz"
python exp/spectral_bench.py "$cache" spectra_ablation.csv --ablate
```
