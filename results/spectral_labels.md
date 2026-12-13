# How much do decoded spectra change classification?

The conservative [16-level map](spectral_angles.md) saved 40.3% over a
uniform one-degree bound. With a fixed linear discriminant classifier
(LDA), pooled accuracy went from 79.76% on the originals to 79.51%.
That small net change hides **838 changed predictions** among 21,626
labelled pixels. Of those, 325 became incorrect, 271 became correct and
242 switched between incorrect classes. The conservative uniform bound
changed 470 decisions.

## Paired predictions

Each row counts bytes over three whole crops and predictions over their
labelled subsets. Accuracy is the percentage correct across all test
pixels. A flip is a disagreement with the same model on the original.
The cosine classifier picks the class with the nearest mean direction.

| Input | Bytes | LDA accuracy | LDA flips | Cosine accuracy | Cosine flips |
|---|---:|---:|---:|---:|---:|
| Original 16-bit samples | 12,841,008 | 79.76% | 0 | 63.74% | 0 |
| hier2 uniform 1° | 1,660,638 | 79.44% | 470 | 63.67% | 175 |
| hier2 map 1° | 990,725 | 79.51% | 838 | 63.69% | 271 |
| hier2 checked map 1° | 791,991 | 79.37% | 1,292 | 63.54% | 439 |
| CCSDS checked 1° | 724,851 | 78.83% | 1,300 | 63.30% | 606 |
| hier2 auto 16 units | 1,482,777 | 79.59% | 244 | 63.69% | 115 |
| hier2 auto 128 units | 428,618 | 77.15% | 2,668 | 63.23% | 1,088 |
| CCSDS hybrid 128 units | 322,624 | 75.18% | 3,306 | 62.50% | 1,457 |

Checked rows use the smallest streams passing the [angular search](ccsds.md#one-degree-and-at-most-128-units-per-band)
on each crop, independently of classification. CCSDS uses relative limits
on Indian Pines and Pavia University and a uniform limit on Salinas A.
These are comparisons at common constraints. The methods differ in size
and realised distortion. The [full results](spectral_labels.csv) also
report per-scene mean class recall, which gives rare classes equal weight.

| Scene | Labelled | Classes | Original LDA | Conservative map LDA | LDA flips |
|---|---:|---:|---:|---:|---:|
| Indian Pines | 9,054 | 16 | 63.85% | 63.42% | 741 |
| Salinas A | 5,348 | 6 | 98.47% | 98.43% | 6 |
| Pavia University | 7,224 | 8 | 85.85% | 85.67% | 91 |

Most of the storage saving came from Pavia University. Most changed
predictions came from Indian Pines. A single angle threshold does not set
a common risk of disagreement across scenes.

A [follow-up experiment](decision_repair.md) used selected original
band values to preserve decisions for two frozen classifiers.

## A check on the cosine decisions

For a fixed class direction, changing the input direction by at most
one degree can change the angle to the class by at most one degree,
by the angular triangle inequality. If the original runner-up trails
the winner by more than two degrees, the winner cannot change. Of
21,626 labelled pixels, 5,319 had this margin. None changed in any
stream meeting the one-degree target. This argument applies to the
cosine classifier. LDA uses both direction and intensity.

## Protocol and limits

We used the [same three pinned scenes](spectra.md#sources-and-reproduction)
and matching ground-truth files from those revisions. We cropped both
using the same indices. Each scene has five spatial folds. Zero-based
pixel (i, j) is assigned to (floor(i/8) + 2 floor(j/8)) modulo 5.
Each model trains on original labelled pixels outside its test blocks
and their one-pixel halo. We exclude label zero. All positive labels
are scored once, including 28 Indian Pines test pixels with classes
absent from that fold's training set. Compression sees the whole cube
without labels. Training pixels and test pixels remain spatially
correlated, and these results cover only two simple models on three
crops. They measure sensitivity to compression within these scenes.

Cosine training averages unit spectra per class and normalises each mean.
LDA uses raw intensities, equal priors and pooled within-class covariance
shrunk 10% toward a scaled identity with the same trace. We freeze each
model for all reconstructions. The [runner](../exp/spectral_labels.py)
checks original stream sizes for hier2, both stream and reconstruction
hashes for CCSDS and the maximum angle across all pixels using the
half-chord formula. Only metrics and checksums are committed.

Use the [CCSDS environment](ccsds.md#reproduction), the local Rust
extension and the checked-in comparison CSVs.

```sh
python exp/spectral_labels.py "$HOME/.cache/neve/grids" spectral_labels.csv
python -m pytest -q tests/test_spectral_labels.py
```
