"""Restore selected integer samples to preserve a frozen linear decision."""
import argparse
import csv
from pathlib import Path
import struct
import zlib

import numpy as np

from spectral_bench import SCENES, angles, scenes
from spectral_labels import fit, labels, splits, variants

# Experiment-only sidecar, paired with a known decoded cube. Indices refer
# to a pixel-major matrix, in raster order, with bands contiguous.
HEADER = struct.Struct("<BI")


def pack(x, decoded, mask, whole):
    if whole:
        index = np.flatnonzero(mask.any(axis=1))
        delta = x[index]-np.rint(decoded[index])
    else:
        index = np.flatnonzero(mask)
        delta = x[mask]-np.rint(decoded[mask])
    if np.any(index >= 2**32) or not np.array_equal(delta, delta.astype("<i2")):
        raise ValueError("correction out of range")
    steps = np.diff(index, prepend=0).astype("<u4")
    return HEADER.pack(whole, len(index))+zlib.compress(steps.tobytes()+delta.astype("<i2").tobytes(), 9)


def apply(decoded, data):
    """Apply a trusted experiment sidecar without the original or classifier."""
    whole, n = HEADER.unpack_from(data)
    raw = zlib.decompress(data[HEADER.size:])
    if whole not in (0, 1) or len(raw) != n*(4+2*(decoded.shape[1] if whole else 1)):
        raise ValueError("bad correction length")
    ix = np.cumsum(np.frombuffer(raw, "<u4", n))
    out = decoded.copy(order="C")
    target = out if whole else out.reshape(-1)
    if n and (ix[-1] >= len(target) or np.any(ix[1:] <= ix[:-1])):
        raise ValueError("bad correction index")
    delta = np.frombuffer(raw, "<i2", offset=4*n).reshape(target[ix].shape)
    target[ix] = np.rint(target[ix])+delta
    return out


def select(x, decoded, w, b, centroids=None):
    """Restore the band most helpful against each current leading rival."""
    models = [(w, b)]
    if centroids is not None:
        models.append((centroids.T, 0.))
    targets = [(x @ weights + bias).argmax(axis=1) for weights, bias in models]
    y = decoded.copy()
    mask = np.zeros(x.shape, dtype=bool)
    # Re-evaluate all scores, including ties, with the same matrix shape.
    # Each step restores a new band per remaining disagreement.
    for _ in range(x.shape[1]+1):
        # Prefer LDA on a pixel when both models disagree. A restored
        # sample cannot be selected twice, even if the leading rival changes.
        pending = np.ones(len(x), dtype=bool)
        for (weights, bias), wanted in zip(models, targets, strict=True):
            current = (y @ weights + bias).argmax(axis=1)
            ix = np.flatnonzero(pending & (current != wanted))
            if not len(ix):
                continue
            pending[ix] = False
            residual = x[ix]-y[ix]
            benefit = residual*(weights[:, wanted[ix]]-weights[:, current[ix]]).T
            benefit[residual == 0] = -np.inf
            bands = benefit.argmax(axis=1)
            mask[ix, bands] = True
            y[ix, bands] = x[ix, bands]
        if pending.all():
            return mask
    raise ValueError("decision mismatch after restoring all bands")


def measure(source, decoded, w, b, held, centroids):
    # Models and deltas use float64 calculations on exactly represented samples.
    x, y = [a.reshape(len(a), -1).T.astype(float, order="C") for a in (source, decoded)]
    if not np.array_equal(x, np.rint(x)) or not np.all(np.abs(x-y) <= 128):
        raise ValueError("expected integer input and 128-unit absolute limit")
    original = (x @ w + b).argmax(axis=1)
    changed = (y @ w + b).argmax(axis=1) != original
    # Dividing by the common positive spectrum norm leaves argmax unchanged.
    cosine = (x @ centroids.T).argmax(axis=1)
    other = (y @ centroids.T).argmax(axis=1) != cosine
    single = select(x, y, w, b)
    joint = select(x, y, w, b, centroids)
    if (not np.array_equal(changed, single.any(axis=1))
            or not np.array_equal(changed | other, joint.any(axis=1))):
        raise ValueError("corrections outside changed pixels")
    for strategy, mask in (("pixel", single), ("band", single), ("both", joint)):
        whole = strategy == "pixel"
        data = pack(x, y, mask, whole)
        restored = apply(y, data)
        expected = np.where(changed[:, None] if whole else mask, x, y)
        if not np.array_equal(restored, expected):
            raise ValueError("incorrect restored samples")
        # Recheck on float32 output, including every unlabelled pixel.
        cube = restored.T.reshape(source.shape).astype("f")
        z = cube.reshape(len(cube), -1).T.astype(float, order="C")
        flips = np.count_nonzero((z @ w + b).argmax(axis=1) != original)
        other_after = (z @ centroids.T).argmax(axis=1) != cosine
        theta = angles(source, cube)
        if (flips or (strategy == "both" and other_after.any()) or theta.size != len(x) or theta.max() > 1
                or not np.all(np.abs(z-x) <= np.abs(y-x))):
            raise ValueError("repaired stream failed verification")
        yield dict(repair=strategy, pixels=len(x), flips=changed.sum(),
                   held=held.sum(), held_flips=changed[held].sum(), remaining=flips,
                   cosine_before=other.sum(), cosine_after=other_after.sum(),
                   cosine_new=(~other & other_after).sum(),
                   samples=changed.sum()*x.shape[1] if whole else mask.sum(),
                   side_bytes=len(data), max_deg=theta.max(), max_error=np.abs(z-x).max())


def run(cache, output):
    cache.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="") as f:
        writer = None
        for scene, (field, x, signed) in zip(SCENES, scenes(cache), strict=True):
            truth = labels(cache, scene)
            train, test = next(splits(truth))
            labelled = truth > 0
            held = np.zeros(truth.shape, dtype=bool)
            held[labelled] = test
            _, centroids, w, b = fit(x[:, labelled].T.astype(float)[train], truth[labelled][train])
            for mode, size, decoded in variants(field, x, signed):
                if mode not in ("uniform", "map", "map-checked", "hybrid-uniform-checked",
                                "hybrid-relative-checked"):
                    continue
                print(field, mode, flush=True)
                for stats in measure(x, decoded, w, b, held.ravel(), centroids):
                    row = dict(field=field, mode=mode, base_bytes=size, **stats,
                               total_bytes=size+stats["side_bytes"])
                    if writer is None:
                        writer = csv.DictWriter(f, fieldnames=list(row), lineterminator="\n")
                        writer.writeheader()
                    writer.writerow(row)
                    f.flush()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.cache, args.output)
