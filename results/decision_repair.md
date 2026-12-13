# Preserving two fixed classifiers by restoring selected bands

A one-degree limit alone allowed [classification changes](spectral_labels.md).
We tested whether the encoder could correct those changes without
restoring every affected spectrum. Starting from the conservative hier2
map, **20,670 additional bytes (2.09%)** preserved both frozen models'
original predictions on all 39,906 pixels. After correction the map
still saved 39.5% against the corrected uniform control.

This is a research experiment on integer imagery. It requires the
target models at encoding time. Correcting their decisions preserves
their mistakes too. New models and different preprocessing can still
produce different answers.

## Cost of preserving both models

Each row sums complete base streams and three correction files.
The last row uses the smaller passing CCSDS base stream per scene from
the [one-degree search](ccsds.md#one-degree-and-at-most-128-units-per-band).
We verified every final spectrum against the original, including pixels
without reference labels. No absolute error increased, the maximum angle
remained below one degree and all protected predictions matched.

| Base coding | Base bytes | Restored band values | Added bytes | Increase | Total bytes |
|---|---:|---:|---:|---:|---:|
| hier2 conservative uniform | 1,660,638 | 3,843 | 10,272 | 0.62% | 1,670,910 |
| hier2 conservative map | 990,725 | 7,692 | 20,670 | 2.09% | 1,011,395 |
| hier2 checked map | 791,991 | 14,411 | 37,525 | 4.74% | 829,516 |
| CCSDS checked hybrid | 724,851 | 13,297 | 36,106 | 4.98% | 760,957 |

## Which decisions are protected?

We froze **one pair of models per scene** using the training set of
fold zero from the [classification protocol](spectral_labels.md#protocol-and-limits).
The models are linear discriminant analysis (LDA) and nearest mean
direction (cosine). We targeted agreement on the entire scene with
those models, including training and unlabelled pixels. Of 4,117
labelled test pixels held out in this fold, 127 changed LDA decisions
on the conservative map before correction. The earlier five-fold
accuracy study used a different model for each fold.

| Conservative map | Added bytes | LDA disagreements | Cosine disagreements |
|---|---:|---:|---:|
| Base | 0 | 1,458 | 454 |
| Restore whole spectra at LDA disagreements | 294,825 | 0 | 424 |
| Restore selected bands for LDA | 16,738 | 0 | 456 |
| Restore selected bands for both | 20,670 | 0 | 0 |

Targeting only LDA with individual bands fixed six cosine disagreements
and introduced eight new ones. Explicitly protecting both cost 3,932
more bytes. Preserving a model's winning class leaves its scores free
to change. The [45 rows](decision_repair.csv) include both CCSDS modes
separately and the counts of new cosine disagreements.

## How the correction works

1. Evaluate the frozen models on original and decoded spectra. For
   cosine, the positive input norm cancels when ranking unit centroids.
   Both decisions therefore rank linear scores with optional biases.
2. At a disagreeing pixel, let j be the original winner and k the
   current winner. Restoring band i changes their score difference by
   (xᵢ − yᵢ)(wᵢⱼ − wᵢₖ). Restore the unused band with the largest such
   change. Prioritise LDA when both disagree.
3. Recompute decisions and repeat. A new band returns to its original
   value at each step for every remaining disagreement. Even if the
   leading rival changes, restoring all bands recovers the original
   input. This greedy rule has no minimum-byte guarantee.
4. Store sorted, delta-coded pixel-major sample indices as little-endian
   uint32 and corrections relative to rounded decoded values as int16.
   Compress both arrays together with zlib level 9. A five-byte header
   stores the mode and count. Whole-spectrum controls store pixel indices
   and all band corrections. The decoder only needs the matching base
   reconstruction and correction file.
5. Apply the file, convert to float32, then check the predictions,
   angle and every absolute error. Correcting individual coordinates
   can change the angle in either direction, so checked streams must
   be verified again.

The files are paired in memory with known reconstructions. The
[prototype](../exp/decision_repair.py) assumes trusted input and does
not add production framing, base identification or model storage.
The model is an encoder input. The reported cost excludes training,
encoder computation and distribution of any model to end users.
We used zlib 1.2.12 and the [classification environment](spectral_labels.md).
No changes to the hier2 bitstream or decoder are required.

```sh
python exp/decision_repair.py "$HOME/.cache/neve/grids" decision_repair.csv
python -m pytest -q tests/test_decision_repair.py
```
