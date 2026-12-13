# Limiting angular error with a spatial precision map

A single absolute tolerance can spend too many bytes on bright spectra
when the weakest spectrum determines precision. We tested a different
criterion on the [three spectral cubes](spectra.md). Each pixel's
reconstructed spectrum must remain within **one degree** of its original
direction, and each band must remain within **128 intensity units**.
We chose these targets for the experiment. They are not application
standards.

A 16-level map saved **40.3%** overall compared with the uniform
conservative limit for each scene. No decoded pixel exceeded 0.645°.
Most of the savings came from Pavia University.

| Scene | Uniform limit | Uniform bytes | Mapped bytes | Saving | Max angle with map |
|---|---:|---:|---:|---:|---:|
| Indian Pines | 34.45 | 554,197 | 443,973 | 19.9% | 0.641° |
| Salinas A | 20.24 | 181,362 | 149,852 | 17.4% | 0.625° |
| Pavia University | 2.81 | 925,079 | 396,900 | 57.1% | 0.644° |
| Combined | | 1,660,638 | 990,725 | 40.3% | |

The table rounds limits for display. The runner uses unrounded values.
Both strategies use a single hier2 stack, including headers, checksum
and any map. Four levels required 1,193,824 bytes, sixteen 990,725 and
sixty-four 975,608. The map payloads themselves took 2,480, 8,566 and
19,420 bytes respectively. A larger map can pay for itself by rounding
down each pixel's tolerance less aggressively.

## Why this works

Let a nonzero spectrum x have B bands, with desired angle θ strictly
between 0° and 90°. The per-band tolerance is

$$
e(x) = \min\left(e_{\max},\; \frac{\lVert x\rVert_2}{\sqrt{B}}\sin\theta\right).
$$

If every component error is at most e(x), the Euclidean error is at
most √B e(x), hence at most ‖x‖ sin θ. This radius is smaller than
‖x‖, so the reconstruction y is nonzero and x · y is positive. The
distance from x to the line through y and the origin is ‖x‖ sin(angle(x,y)).
It is at most the distance from x to y. Since the angle is acute or zero,
the requested angular bound follows in exact arithmetic.

The [helper](../src/neve/precision.py) evaluates the RMS with scaling,
uses a small numerical margin and rounds each limit down to the nearest
allowed logarithmic level. It requires finite, nonzero spectra and returns
one 2-D map shared by all bands. The encoder checks the delivered
pointwise errors. The decoder needs no new metadata. The experiment additionally
decodes each stream and measures every angle in float64. Extremely tight
bounds can be unrepresentable with float32 output. The metric applies in
the supplied units and may change after offsets or per-band calibration.

## Checking the uniform comparison

The uniform baseline uses the minimum conservative limit in each image.
That is sufficient and can be stricter than necessary. To compare both
methods with the same opportunity to relax precision, we also tried
multipliers 1, 1.25, 1.5, 1.75, 2, 2.5 and 3 on each scene. We capped
every tolerance at 128 and rounded the mapped choices down to 16 levels.
We retained the shortest stream in each family whose actual reconstruction
passed both checks at every pixel.

| Scene | Best tested uniform bytes | Best tested map bytes | Saving |
|---|---:|---:|---:|
| Indian Pines | 407,983 | 353,108 | 13.5% |
| Salinas A | 140,013 | 114,338 | 18.3% |
| Pavia University | 801,758 | 324,545 | 59.5% |
| Combined | 1,349,754 | 791,991 | 41.3% |

This is a finite search on the same inputs. The winning relaxed settings
have no advance angular guarantee. Of 42 attempts, 23 failed the angular
check, even though every intensity bound held. The public helper only
uses the conservative construction. Equal maximum limits can still give
different average errors. On Pavia the conservative map increased mean
angle from 0.069° to 0.505°. A [specialist comparison](ccsds.md)
found that capped relative coding also worked well on Pavia, while
uniform CCSDS limits worked better on Salinas A.

The [classification test](spectral_labels.md) found 838 changed linear
discriminant predictions for the conservative map and 470 for the
conservative uniform control on 21,626 labelled pixels.

## Reproduction

Use the [spectroscopy environment and data](spectra.md#sources-and-reproduction)
and this branch's Rust decoder. The [runner](../exp/angle_bench.py)
uses the reference encoder for mapped inputs. The [48 rows](spectral_angles.csv)
include the seven settings for both main strategies plus the conservative
4- and 64-level maps for each of the three scenes. A zero in the passed
column records a rejected trial.

```sh
python exp/angle_bench.py "$HOME/.cache/neve/grids" spectral_angles.csv
```
