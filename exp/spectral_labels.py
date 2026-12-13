"""Measure the effect of compression on frozen spectra-only classifiers."""
import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np
from scipy.io import loadmat
from scipy.ndimage import maximum_filter

import angle_bench
import ccsds_bench
import grid_bench
from spectral_bench import SCENES, center, scenes
from neve import array, precision

RESULTS = Path(__file__).resolve().parents[1]/"results"


def labels(cache, scene):
    repo, sha, basename, field, shape = scene
    name = basename.removesuffix("_corrected")+"_gt.mat"
    url = f"https://huggingface.co/datasets/danaroth/{repo}/resolve/{sha}/{name}"
    y = loadmat(grid_bench.fetch(cache, name, url))[field.removesuffix("_corrected")+"_gt"]
    if y.shape != shape[:2] or y.dtype.kind not in "ui" or y.min() < 0:
        raise ValueError("unexpected label map")
    return center(y)


def splits(y):
    i, j = np.indices(y.shape)
    fold = (i//8 + 2*(j//8)) % 5
    for k in range(5):
        held = fold == k
        # Exclude the entire test block and a one-pixel halo even for
        # unlabelled pixels. Flatten in the order of the labelled subset.
        train = ~maximum_filter(held, size=3)
        yield train[y > 0], held[y > 0]


def unit(x):
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    if not np.all(np.isfinite(norms) & (norms > 0)):
        raise ValueError("invalid spectrum or centroid")
    return x/norms


def fit(x, y):
    classes, ix = np.unique(y, return_inverse=True)
    directions = unit(x)
    centroids = unit(np.stack([directions[y == c].mean(0) for c in classes]))
    means = np.stack([x[y == c].mean(0) for c in classes])
    centered = x-means[ix]
    cov = centered.T @ centered / (len(x)-len(classes))
    cov = .9*cov + .1*np.eye(x.shape[1])*(np.trace(cov)/x.shape[1])
    w = np.linalg.solve(cov, means.T)
    b = -.5*np.sum(means*w.T, axis=1)
    return classes, centroids, w, b


def predict(x, folds):
    cosine = np.zeros(len(x), dtype=int)
    lda = np.zeros_like(cosine)
    gap = np.zeros(len(x))
    for test, (classes, centroids, w, b) in folds:
        scores = unit(x[test]) @ centroids.T
        cosine[test] = classes[scores.argmax(axis=1)]
        lda[test] = classes[(x[test] @ w + b).argmax(axis=1)]
        # A movement of <=1 degree changes each competing angle by <=1.
        top = np.sort(scores, axis=1)[:, -2:]
        theta = np.degrees(np.arccos(np.clip(top, -1, 1)))
        gap[test] = theta[:, 0]-theta[:, 1]
    return {"cosine": cosine, "lda": lda}, gap


def metrics(y, before, after, gap, max_deg):
    was, now = before == y, after == y
    changed = before != after
    recalls = [now[y == c].mean() for c in np.unique(y)]
    row = dict(correct=now.sum(), accuracy=now.mean(), macro_recall=np.mean(recalls),
               flips=changed.sum(), lost=(was & ~now).sum(), gained=(~was & now).sum(),
               gap_gt2="", flips_gt2="")
    if gap is not None:
        stable = gap > 2
        row.update(gap_gt2=stable.sum(), flips_gt2=changed[stable].sum())
        if max_deg <= 1 and row["flips_gt2"]:
            raise ValueError("angle margin violated")
    return row


def records(field, filename):
    with (RESULTS/filename).open() as f:
        return [r for r in csv.DictReader(f) if r["field"] == field]


def smallest(rows):
    return min(rows, key=lambda r: int(r["nbytes"]))


def variants(field, x, signed):
    yield "original", 2*x.size, x
    for r in records(field, "spectra.csv"):
        if r["codec"] != "hier2-auto":
            continue
        bound = int(r["bound"])
        data = array.compress_array(x, bound, layout="auto", encoder="rust")
        y = array.decompress_array(data, backend="rust")
        if len(data) != int(r["nbytes"]) or not np.all(np.abs(x.astype(float)-y) <= bound):
            raise ValueError("hier2 absolute trial mismatch")
        yield f"auto-{bound}", len(data), y

    limits = precision._spectral_limits(x, 1., 128.)
    rows = records(field, "spectral_angles.csv")
    for levels, mode in ((1, "uniform"), (16, "map")):
        g = [r for r in rows if int(r["levels"]) == levels and int(r["passed"])]
        for suffix, r in (("", next(r for r in g if float(r["factor"]) == 1)),
                          ("-checked", smallest(g))):
            y, check = angle_bench.roundtrip(x, limits, 1., 128., levels, float(r["factor"]))
            if not check["passed"] or check["nbytes"] != int(r["nbytes"]):
                raise ValueError("hier2 angular trial mismatch")
            yield mode+suffix, check["nbytes"], y

    hybrid = [r for r in records(field, "ccsds.csv") if r["coder"] == "hybrid"
              and int(r["bands"]) == 3 and int(r["bits"]) == 16]
    selected = [r for r in hybrid if r["task"] == "absolute"]
    for task in ("uniform", "relative"):
        selected.append(smallest(r for r in hybrid if r["task"] == task and int(r["angle_ok"])))
    for r in selected:
        mode = "hybrid-"+(r["bound"] if r["task"] == "absolute" else r["task"]+"-checked")
        data, y = ccsds_bench.roundtrip(x, signed, int(r["bound"]), int(r["relative"]),
                                         16, 3, "hybrid")
        if (hashlib.sha256(data).hexdigest() != r["stream_sha256"]
                or hashlib.sha256(y.astype("<i4")).hexdigest() != r["decoded_sha256"]):
            raise ValueError("CCSDS trial mismatch")
        yield mode, len(data), y


def evaluate(field, x, signed, truth):
    mask = truth > 0
    y = truth[mask]
    orig = x[:, mask].T.astype(float)
    folds = [(test, fit(orig[train], y[train])) for train, test in splits(truth)]
    unseen = sum(np.count_nonzero(~np.isin(y[test], model[0])) for test, model in folds)
    reference, gap = predict(orig, folds)
    a = unit(x.reshape(len(x), -1).T.astype(float))
    for mode, size, decoded in variants(field, x, signed):
        print(field, mode, flush=True)
        # The half-chord formula gives exactly zero for identical spectra.
        b = unit(decoded.reshape(len(x), -1).T.astype(float))
        chord = np.linalg.norm(a-b, axis=1)
        angle = np.degrees(2*np.arcsin(np.minimum(1., chord/2)))
        if angle.size != truth.size or (mode.endswith("-checked") and angle.max() > 1):
            raise ValueError("invalid spectrum or angular trial")
        preds, _ = predict(decoded[:, mask].T.astype(float), folds)
        for name, pred in preds.items():
            stats = metrics(y, reference[name], pred, gap if name == "cosine" else None,
                            angle.max())
            yield dict(field=field, model=name, mode=mode, nbytes=size, max_deg=angle.max(),
                       samples=len(y), classes=len(np.unique(y)), unseen=unseen, **stats)


def run(cache, output):
    cache.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="") as f:
        writer = None
        for scene, (field, x, signed) in zip(SCENES, scenes(cache), strict=True):
            if field != scene[3]:
                raise ValueError("label source mismatch")
            for row in evaluate(field, x, signed, labels(cache, scene)):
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
