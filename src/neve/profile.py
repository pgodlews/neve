"""Data profiler for Névé: inspect a 2-D or 3-D grid and quantify compression,
adaptive-precision and HTTP Range retrieval trade-offs before archiving.

Usage (Python):
    from neve.profile import profile_array
    report = profile_array(arr, eb=0.01, bandwidth_mbps=100)
    print(report.format())

Usage (CLI):
    python -m neve.profile data.npy --eb 0.01 --bandwidth-mbps 100
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
import json
import math
import os
import time
from typing import Any

import numpy as np

from . import _relative, backend as _backend, cloudpack, pack as _e5pack, precision, safe
from . import wetdry as _wetdry

_DECODE_MB_S_ESTIMATE = 160.0  # conservative single-worker Rust range decode rate (decimal MB/s)
_EXACT_ZERO_MIN_FRACTION = 0.05  # exact zeros this common get an exact_zero recipe


@dataclass
class DataStats:
    shape: tuple[int, ...]
    rank: int
    dtype: str
    n_values: int
    raw_bytes: int
    nan_fraction: float
    zero_fraction: float
    finite_min: float
    p01: float
    p50: float
    p99: float
    finite_max: float
    span: float
    all_positive: bool
    adjacent_plane_corr: float | None


@dataclass
class RecipeResult:
    name: str
    description: str
    sample_bytes: int
    sample_raw_bytes: int
    bpv: float
    ratio: float
    est_full_bytes: int
    max_error: float
    rmse: float
    encode_ms: float
    notes: str = ""
    zeros_kept: float | None = None  # share of the sample's exact zeros that decode as exactly 0


@dataclass
class QueryCost:
    query: str
    chunks_touched: int
    total_chunks: int
    http_requests: int
    est_wire_bytes: int
    requested_raw_bytes: int
    est_seconds: float


@dataclass
class LayoutTradeoff:
    name: str
    chunks: tuple[int, ...]
    order: str
    n_chunks: int
    header_index_bytes: int
    opens_in_one_get: bool
    est_archive_bytes: int
    est_ratio: float
    queries: list[QueryCost]


@dataclass
class ProfileReport:
    stats: DataStats
    sample_shape: tuple[int, ...]
    eb: float | None
    rtol: float | None
    bandwidth_mbps: float
    rtt_ms: float
    warnings: list[str]
    recipes: list[RecipeResult]
    layouts: list[LayoutTradeoff]
    recommendations: dict[str, str]
    sample_chunks: int = 1  # chunks of `sample_shape` measured, spread over the array

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def format(self) -> str:
        s = self.stats
        lines = [
            "# Névé Compression & Network Retrieval Profile",
            "",
            "## 1. Data diagnostics",
            f"- **Shape:** `{s.shape}` ({s.rank}-D, `{s.dtype}`, {_fmt_bytes(s.raw_bytes)} raw float32)",
            f"- **Range:** `[{s.finite_min:.5g}, {s.finite_max:.5g}]` (span `{s.span:.5g}`, "
            f"p01 `{s.p01:.5g}`, median `{s.p50:.5g}`, p99 `{s.p99:.5g}`)",
            f"- **Missing (NaN):** `{s.nan_fraction * 100:.2f}%` | **Exact zeros:** `{s.zero_fraction * 100:.2f}%`",
        ]
        if s.adjacent_plane_corr is not None:
            lines.append(f"- **Adjacent-plane correlation (axis 0):** `{s.adjacent_plane_corr:.4f}`")
        sample_txt = (f"`{self.sample_shape}`" if self.sample_chunks <= 1 else
                      f"{self.sample_chunks} chunks of `{self.sample_shape}`, spread over the array")
        lines.append(f"- **Sample measured:** {sample_txt} | **Network model:** "
                     f"`{self.bandwidth_mbps:.0f} Mbps`, `{self.rtt_ms:.0f} ms` RTT")

        if self.warnings:
            lines.append("")
            lines.append("## Warnings & data traits")
            for w in self.warnings:
                lines.append(f"- {w}")

        lines.extend([
            "",
            "## 2. Precision & codec recipes (measured on sample)",
            "| Recipe | Ratio | Bits/val | Est. full size | Max error | RMSE | Notes |",
            "|---|---:|---:|---:|---:|---:|---|",
        ])
        for r in self.recipes:
            lines.append(
                f"| `{r.name}` | {r.ratio:.2f}× | {r.bpv:.2f} | {_fmt_bytes(r.est_full_bytes)} | "
                f"{r.max_error:.4g} | {r.rmse:.4g} | {r.notes or r.description} |"
            )

        lines.extend([
            "",
            f"## 3. Cloud-pack chunking & HTTP Range trade-offs ({self.bandwidth_mbps:.0f} Mbps, {self.rtt_ms:.0f} ms RTT)",
        ])
        for lay in self.layouts:
            head_tag = "1 GET" if lay.opens_in_one_get else "2 GETs"
            lines.append(
                f"\n### `{lay.name}` — chunks `{lay.chunks}`, order `{lay.order}` "
                f"({lay.n_chunks} chunk{'s' if lay.n_chunks != 1 else ''}, header+index {_fmt_bytes(lay.header_index_bytes)} [{head_tag}], "
                f"est. archive {_fmt_bytes(lay.est_archive_bytes)}, {lay.est_ratio:.2f}×)"
            )
            lines.append("| Query | Chunks | HTTP GETs | Wire bytes | Est. time |")
            lines.append("|---|---:|---:|---:|---:|")
            for q in lay.queries:
                lines.append(
                    f"| {q.query} | {q.chunks_touched}/{q.total_chunks} | {q.http_requests} | "
                    f"{_fmt_bytes(q.est_wire_bytes)} | {_fmt_time(q.est_seconds)} |"
                )

        if self.recommendations:
            lines.append("")
            lines.append("## 4. Suggested `neve.write_pack(...)` presets")
            for goal, snippet in self.recommendations.items():
                lines.append(f"- **{goal}:** `{snippet}`")
        return "\n".join(lines)


def _fmt_bytes(n: int) -> str:
    val = float(n)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if abs(val) < 1024.0 or unit == "TiB":
            return f"{val:.1f} {unit}" if unit != "B" else f"{int(val)} B"
        val /= 1024.0
    return f"{n} B"


def _fmt_time(sec: float) -> str:
    if sec < 1.0:
        return f"{sec * 1000:.0f} ms"
    return f"{sec:.2f} s"


def _take_sample(arr3: np.ndarray, rank: int, max_values: int = 131_072) -> np.ndarray:
    if arr3.size <= max_values:
        return np.ascontiguousarray(arr3)
    t, y, x = arr3.shape

    def mid(n: int, size: int) -> slice:
        if n <= size:
            return slice(0, n)
        start = (n - size) // 2
        return slice(start, start + size)

    if rank == 2 or t == 1:
        side = int(math.sqrt(max_values))
        return np.ascontiguousarray(arr3[:, mid(y, side), mid(x, side)])
    ct = min(t, 16)
    side = max(32, int(math.sqrt(max_values / ct)))
    return np.ascontiguousarray(arr3[mid(t, ct), mid(y, side), mid(x, side)])


def _morton2(ny: int, nx: int) -> list[tuple[int, int]]:
    return [(iy, ix) for _, iy, ix in cloudpack.chunk_coords_in_order((1, ny, nx), "morton")]


def _sample_chunks(
    arr3: np.ndarray, chunks3: tuple[int, int, int], max_values: int,
) -> tuple[list[np.ndarray], list[float]]:
    """Whole pack chunks spread over the array, and the weight each one stands for.

    Each chunk is encoded on its own, as `write_pack` encodes it, so the estimate measures
    the pack itself rather than a centre window. Slabs of chunks along axis 0 (heights,
    levels, time) are strata: when there are no more slabs than chunks to measure, every
    slab gets at least one chunk and the rest go where values vary most (Neyman
    allocation on each slab's standard deviation), so near-empty air above a canopy or a
    dense ground layer cannot dominate by chance. Within a slab, chunks are taken at
    regular steps along a Morton walk of the plane. A chunk's weight is the number of
    chunks it stands for; sizes are added up with these weights.
    """
    if arr3.size <= max_values:
        return [np.ascontiguousarray(arr3)], [1.0]
    t, y, x = arr3.shape
    gt, gy, gx = ((d + c - 1) // c for d, c in zip(arr3.shape, chunks3))
    plane = _morton2(gy, gx)
    n = min(gt * len(plane), max(4, max_values // max(1, math.prod(chunks3))))

    def take(it, iy, ix):
        t0, t1 = cloudpack._chunk_bounds(t, chunks3[0], it)
        y0, y1 = cloudpack._chunk_bounds(y, chunks3[1], iy)
        x0, x1 = cloudpack._chunk_bounds(x, chunks3[2], ix)
        return np.ascontiguousarray(arr3[t0:t1, y0:y1, x0:x1])

    if gt > n:
        # More slabs than chunks to measure: one chunk from each of n evenly spaced slabs,
        # walking the plane so successive picks sit in different places.
        picks = [(int((i + 0.5) * gt / n), plane[int((i + 0.5) * len(plane) / n)]) for i in range(n)]
        return [take(it, iy, ix) for it, (iy, ix) in picks], [gt * len(plane) / n] * n

    # Allocation across slabs: one each, the rest by size x spread of values.
    spread = []
    for it in range(gt):
        t0, t1 = cloudpack._chunk_bounds(t, chunks3[0], it)
        sub = arr3[t0:t1, ::4, ::4]
        fin = sub[np.isfinite(sub)]
        spread.append(float(fin.std()) if fin.size else 0.0)
    alloc = [1] * gt
    extra = n - gt
    total = sum(spread)
    if extra > 0:
        shares = [extra * (sp / total if total > 0 else 1.0 / gt) for sp in spread]
        add = [int(math.floor(v)) for v in shares]
        left = extra - sum(add)
        for i in sorted(range(gt), key=lambda i: shares[i] - add[i], reverse=True)[:left]:
            add[i] += 1
        alloc = [min(len(plane), a + b) for a, b in zip(alloc, add)]
    samples, weights = [], []
    for it, k in enumerate(alloc):
        for j in range(k):
            iy, ix = plane[int((j + 0.5) * len(plane) / k)]
            samples.append(take(it, iy, ix))
            weights.append(len(plane) / k)
    return samples, weights


def _compute_stats(arr: np.ndarray, arr3: np.ndarray) -> DataStats:
    nan_mask = np.isnan(arr3)
    nan_frac = float(nan_mask.mean())
    finite = arr3[~nan_mask & np.isfinite(arr3)]
    if finite.size:
        # Subsample quantiles on very large arrays for speed
        q_src = finite if finite.size <= 1_000_000 else finite[:: finite.size // 500_000]
        p01, p50, p99 = [float(v) for v in np.quantile(q_src.astype(np.float64), [0.01, 0.50, 0.99])]
        fmin, fmax = float(finite.min()), float(finite.max())
        zero_frac = float((finite == 0).mean())
        all_pos = bool(fmin > 0)
    else:
        p01 = p50 = p99 = fmin = fmax = 0.0
        zero_frac = 0.0
        all_pos = False

    corr = None
    if arr.ndim == 3 and arr3.shape[0] >= 2:
        samp = _take_sample(arr3, 3, max_values=65_536)
        a = samp[:-1].ravel()
        b = samp[1:].ravel()
        ok = np.isfinite(a) & np.isfinite(b)
        if ok.sum() > 8:
            av, bv = a[ok].astype(np.float64), b[ok].astype(np.float64)
            if av.std() > 0 and bv.std() > 0:
                corr = float(np.corrcoef(av, bv)[0, 1])

    return DataStats(
        shape=tuple(int(d) for d in arr.shape),
        rank=arr.ndim,
        dtype=str(arr.dtype),
        n_values=int(arr.size),
        raw_bytes=int(arr.size) * 4,
        nan_fraction=nan_frac,
        zero_fraction=zero_frac,
        finite_min=fmin,
        p01=p01,
        p50=p50,
        p99=p99,
        finite_max=fmax,
        span=fmax - fmin,
        all_positive=all_pos,
        adjacent_plane_corr=corr,
    )


def _measure_recipe(
    name: str,
    description: str,
    samples: list[np.ndarray],
    full_n: int,
    *,
    weights: list[float] | None = None,
    eb: float | None = None,
    rtol: float | None = None,
    ebmaps: list[np.ndarray] | None = None,
    slices_2d: bool = False,
    encode_fn,
    notes: str = "",
    threads: int = 1,
) -> RecipeResult:
    """Encode each sampled chunk on its own and add up bytes and errors (sizes weighted).
    With threads > 1 the chunks are encoded in parallel (worth it with the Rust encoder,
    which releases the GIL); the totals are added in chunk order, so they are the same."""
    t0 = time.perf_counter()

    def one(k: int):
        sample3 = samples[k]
        ebmap = None if ebmaps is None else ebmaps[k]
        nbytes = 0
        if rtol is not None:
            rtol_f, signed, offset = _relative.forward_params(sample3, rtol)
            log_s, log_eb = _relative.encode_log(sample3, rtol_f, signed, offset)
            blob, dec_log = encode_fn(log_s, log_eb, method="hier2", return_decoded=True)
            dec = _relative.decode_log(dec_log, signed, offset)
            _relative.verify_relative(sample3, dec, rtol_f)
            nbytes += len(blob)
        elif slices_2d and sample3.shape[0] > 1:
            decs = []
            for i in range(sample3.shape[0]):
                sub_map = None if ebmap is None else (ebmap[i] if ebmap.ndim == 3 else ebmap)
                b, d = encode_fn(sample3[i:i + 1], eb, method="hier2", ebmap=sub_map, return_decoded=True)
                nbytes += len(b) + 24
                decs.append(d)
            dec = np.concatenate(decs, axis=0)
        else:
            blob, dec = encode_fn(sample3, eb, method="hier2", ebmap=ebmap, return_decoded=True)
            nbytes += len(blob)
        valid = np.isfinite(sample3)
        c_max = c_sq = 0.0
        c_valid = 0
        if valid.any():
            err = dec[valid].astype(np.float64) - sample3[valid].astype(np.float64)
            c_max = float(np.max(np.abs(err)))
            c_sq = float(np.sum(err * err))
            c_valid = int(valid.sum())
        zero = valid & (sample3 == 0)
        return nbytes, c_max, c_sq, c_valid, int(zero.sum()), int((dec[zero] == 0).sum())

    if threads > 1 and len(samples) > 1:
        with ThreadPoolExecutor(min(threads, len(samples))) as ex:
            parts = list(ex.map(one, range(len(samples))))
    else:
        parts = [one(k) for k in range(len(samples))]

    nbytes = 0
    n_vals = 0
    w_bytes = 0.0
    w_vals = 0.0
    max_err = 0.0
    sq_err = 0.0
    n_valid = 0
    n_zero = 0
    n_zero_kept = 0
    for k, (c_bytes, c_max, c_sq, c_valid, c_zero, c_kept) in enumerate(parts):
        nbytes += c_bytes
        max_err = max(max_err, c_max)
        sq_err += c_sq
        n_valid += c_valid
        n_zero += c_zero
        n_zero_kept += c_kept
        n_vals += int(samples[k].size)
        w = 1.0 if weights is None else float(weights[k])
        w_bytes += w * c_bytes
        w_vals += w * samples[k].size
    dt_ms = (time.perf_counter() - t0) * 1000.0

    rmse = math.sqrt(sq_err / n_valid) if n_valid else 0.0
    zeros_kept = n_zero_kept / n_zero if n_zero else None
    sample_raw = n_vals * 4
    bpv = 8.0 * w_bytes / w_vals
    ratio = 32.0 / bpv if bpv else 0.0
    est_full = int(round(bpv * full_n / 8.0))
    return RecipeResult(
        name=name,
        description=description,
        sample_bytes=nbytes,
        sample_raw_bytes=sample_raw,
        bpv=bpv,
        ratio=ratio,
        est_full_bytes=est_full,
        max_error=max_err,
        rmse=rmse,
        encode_ms=dt_ms,
        notes=notes,
        zeros_kept=zeros_kept,
    )


def _simulate_layout(
    name: str,
    shape3: tuple[int, int, int],
    rank: int,
    chunks3: tuple[int, int, int],
    order: str,
    bpv: float,
    *,
    bandwidth_mbps: float,
    rtt_ms: float,
    max_concurrency: int = 16,
    nan_fraction: float = 0.0,
    empty_mask: np.ndarray | None = None,
) -> LayoutTradeoff:
    grid = tuple((d + c - 1) // c for d, c in zip(shape3, chunks3))
    n_chunks = math.prod(grid)
    header_index_bytes = cloudpack.PREAMBLE.size + 420 + n_chunks * cloudpack.INDEX_DTYPE.itemsize
    opens_in_one = header_index_bytes <= cloudpack.HEAD_READ

    # Estimate byte spans per chunk assuming uniform bpv + ~76-byte E5C1 blob header.
    # All-NaN chunks are stored sparsely in NVPK (0 payload bytes, 0 HTTP fetches).
    phys = cloudpack.chunk_coords_in_order(grid, order)
    offsets: dict[tuple[int, int, int], tuple[int, int]] = {}
    cursor = header_index_bytes
    for coord in phys:
        it, iy, ix = coord
        if empty_mask is not None and bool(empty_mask[it, iy, ix]):
            offsets[coord] = (cursor, cursor)
            continue
        t0, t1 = cloudpack._chunk_bounds(shape3[0], chunks3[0], it)
        y0, y1 = cloudpack._chunk_bounds(shape3[1], chunks3[1], iy)
        x0, x1 = cloudpack._chunk_bounds(shape3[2], chunks3[2], ix)
        nval = (t1 - t0) * (y1 - y0) * (x1 - x0)
        est_len = max(80, int(round(nval * bpv / 8.0)) + 76)
        offsets[coord] = (cursor, cursor + est_len)
        cursor += est_len

    est_archive = cursor
    raw_full = math.prod(shape3) * 4
    est_ratio = raw_full / est_archive if est_archive else 0.0

    t, y, x = shape3
    ym, xm, tm = y // 2, x // 2, t // 2
    dy = max(1, y // 4)
    dx = max(1, x // 4)
    dt = max(1, t // 4)
    if rank == 3:
        query_defs = [
            ("Point time-series (1 cell × all T)", (slice(0, t), slice(ym, ym + 1), slice(xm, xm + 1))),
            ("Regional sub-cube (25% × 25% × 25%)", (slice(0, dt), slice(ym, min(y, ym + dy)), slice(xm, min(x, xm + dx)))),
            ("Single 2-D slice (1 plane × full Y,X)", (slice(tm, tm + 1), slice(0, y), slice(0, x))),
            ("Full array scan", (slice(0, t), slice(0, y), slice(0, x))),
        ]
    else:
        query_defs = [
            ("Single point (1 cell)", (slice(0, 1), slice(ym, ym + 1), slice(xm, xm + 1))),
            ("Regional box (25% × 25%)", (slice(0, 1), slice(ym, min(y, ym + dy)), slice(xm, min(x, xm + dx)))),
            ("Full 2-D grid", (slice(0, 1), slice(0, y), slice(0, x))),
        ]

    bw_bytes_s = max(1e5, bandwidth_mbps * 1e6 / 8.0)
    rtt_s = max(0.0, rtt_ms / 1000.0)
    query_costs: list[QueryCost] = []
    for qname, slices3 in query_defs:
        ranges_c = []
        for s, c, g in zip(slices3, chunks3, grid):
            c0 = s.start // c
            c1 = min(g - 1, (s.stop - 1) // c)
            ranges_c.append(range(c0, c1 + 1))
        coords = [
            (it, iy, ix)
            for it in ranges_c[0] for iy in ranges_c[1] for ix in ranges_c[2]
            if offsets[(it, iy, ix)][1] > offsets[(it, iy, ix)][0]
        ]
        byte_ranges = [offsets[c] for c in coords]
        reqs = _e5pack.merge_ranges(byte_ranges) if byte_ranges else []
        wire_bytes = sum(b - a for a, b in reqs)
        req_vals = math.prod(s.stop - s.start for s in slices3)
        dec_vals = sum(
            (cloudpack._chunk_bounds(t, chunks3[0], it)[1] - cloudpack._chunk_bounds(t, chunks3[0], it)[0])
            * (cloudpack._chunk_bounds(y, chunks3[1], iy)[1] - cloudpack._chunk_bounds(y, chunks3[1], iy)[0])
            * (cloudpack._chunk_bounds(x, chunks3[2], ix)[1] - cloudpack._chunk_bounds(x, chunks3[2], ix)[0])
            for it, iy, ix in coords
        )
        # Model: batches of up to max_concurrency requests incur RTT + transfer + decode
        n_batches = math.ceil(len(reqs) / max_concurrency) if reqs else 0
        net_s = n_batches * rtt_s + wire_bytes / bw_bytes_s
        dec_s = (dec_vals * 4.0) / (_DECODE_MB_S_ESTIMATE * 1e6)
        query_costs.append(QueryCost(
            query=qname,
            chunks_touched=len(coords),
            total_chunks=n_chunks,
            http_requests=len(reqs),
            est_wire_bytes=wire_bytes,
            requested_raw_bytes=req_vals * 4,
            est_seconds=net_s + dec_s,
        ))

    logical_chunks = chunks3[1:] if rank == 2 else chunks3
    return LayoutTradeoff(
        name=name,
        chunks=logical_chunks,
        order=order,
        n_chunks=n_chunks,
        header_index_bytes=header_index_bytes,
        opens_in_one_get=opens_in_one,
        est_archive_bytes=est_archive,
        est_ratio=est_ratio,
        queries=query_costs,
    )


def profile_array(
    x,
    *,
    eb: float | None = None,
    rtol: float | None = None,
    adaptive_factor: float = 4.0,
    adaptive_quantile: float = 0.9,
    bandwidth_mbps: float = 100.0,
    rtt_ms: float = 40.0,
    max_sample_values: int = 4_194_304,
    encoder: str | None = None,
) -> ProfileReport:
    """Inspect a 2-D or 3-D scientific grid and evaluate compression + network trade-offs.

    If neither `eb` nor `rtol` is provided, defaults to `eb = 0.001 * span`
    (0.1% of the field's dynamic range).

    Sizes are measured on whole `chunks="auto"` pack chunks spread evenly over the array
    (about `max_sample_values` values in all), each encoded on its own as `write_pack`
    would; an array no larger than that is measured whole.
    """
    if np.ma.isMaskedArray(x):
        raise TypeError("fill masked values with NaN before profiling")
    arr = np.asarray(x)
    if arr.ndim not in (2, 3) or arr.dtype.kind not in "iuf":
        raise TypeError("expected a 2-D or 3-D numeric array")
    if min(arr.shape) == 0:
        raise ValueError(f"empty array {arr.shape}")
    if arr.dtype.kind in "iu" or arr.dtype.itemsize <= 4:
        arr_f = arr.astype(np.float32, copy=False)
    else:
        arr_f = arr.astype(np.float64, copy=False)
    arr3 = arr_f[None] if arr_f.ndim == 2 else arr_f
    stats = _compute_stats(arr_f, arr3)

    if eb is None and rtol is None:
        if stats.span <= 0:
            eb = 1e-3
        else:
            eb = 0.001 * stats.span

    warnings_list: list[str] = []
    if stats.nan_fraction > 0:
        warnings_list.append(
            f"Contains {stats.nan_fraction * 100:.1f}% NaNs — hier2 masks them natively without "
            f"artificial boundary fill artifacts."
        )
    if eb is not None and stats.all_positive and stats.p50 > 0 and eb >= 0.5 * stats.p50:
        warnings_list.append(
            f"Skewed positive field: uniform eb={eb:.4g} is >= 50% of the median ({stats.p50:.4g}), "
            f"which can collapse small values to 0 or flip sign. Strongly prefer `rtol` (relative mode)."
        )
    if eb is not None and stats.span > 0 and stats.span < 1e-4:
        warnings_list.append(
            f"Small numeric magnitude (span={stats.span:.3g}): hier2 initializes predictor weights at 1e-3; "
            f"rescaling units (e.g. kg/kg -> g/kg) can improve compression ratio."
        )

    auto_c = cloudpack._normalize_chunks(tuple(int(d) for d in arr3.shape), arr_f.ndim, "auto")
    samples, sample_weights = _sample_chunks(arr3, auto_c, max_sample_values)
    enc_name = _backend.measuring_encoder(encoder)
    if enc_name == "rust":
        from . import rust_encode
        encode_fn = rust_encode.compress
    else:
        encode_fn = safe.compress
    # Rust encodes release the GIL, so sampled chunks are encoded in parallel
    threads = (os.cpu_count() or 1) if enc_name == "rust" else 1

    recipes: list[RecipeResult] = []
    bpv_3d: float | None = None
    bpv_2d: float | None = None

    if eb is not None:
        if arr_f.ndim == 3 and samples[0].shape[0] > 1:
            r3 = _measure_recipe(
                "hier2-3d", "Uniform eb, 3-D joint chunks", samples, arr3.size, weights=sample_weights,
                eb=eb, encode_fn=encode_fn, threads=threads,
            )
            r2 = _measure_recipe(
                "hier2-2d-slices", "Uniform eb, independent 2-D planes (ct=1)", samples, arr3.size, weights=sample_weights,
                eb=eb, slices_2d=True, encode_fn=encode_fn, threads=threads,
            )
            diff_pct = (r2.bpv - r3.bpv) / max(r2.bpv, 1e-9) * 100.0
            if diff_pct > 2.0:
                r3.notes = f"3-D continuity saves {diff_pct:.1f}% vs 2-D slices"
                r2.notes = f"+{abs(diff_pct):.1f}% larger than 3-D, but single-plane random access"
            elif diff_pct < -2.0:
                r2.notes = f"2-D slices save {abs(diff_pct):.1f}% vs 3-D (weak cross-plane continuity!)"
                r3.notes = "Cross-plane prediction hurts on this field; prefer ct=1 slices"
                warnings_list.append(
                    f"2-D independent slices beat 3-D stacking by {abs(diff_pct):.1f}% on the sample "
                    f"(even if correlation={stats.adjacent_plane_corr:.3f}). Use `chunks=(1, cy, cx)`."
                    if stats.adjacent_plane_corr is not None
                    else f"2-D independent slices beat 3-D stacking by {abs(diff_pct):.1f}%. Use `chunks=(1, cy, cx)`."
                )
            else:
                r3.notes = "Near tie with 2-D slices"
                r2.notes = "Near tie with 3-D stack; better single-plane access"
            recipes.extend([r3, r2])
            bpv_3d, bpv_2d = r3.bpv, r2.bpv
        else:
            r2 = _measure_recipe(
                "hier2-2d", "Uniform eb, 2-D hier2", samples, arr3.size, weights=sample_weights,
                eb=eb, encode_fn=encode_fn, threads=threads, notes="Baseline 2-D grid",
            )
            recipes.append(r2)
            bpv_3d = bpv_2d = r2.bpv

        # Adaptive surface-aware varbound recipe (top 10% steep gradients at fine=eb, rest at coarse)
        if adaptive_factor > 1.0 and stats.span > 0:
            coarse_eb = eb * float(adaptive_factor)
            try:
                ebmaps = [
                    precision.surface_bounds(
                        s3[0] if arr_f.ndim == 2 else s3, coarse=coarse_eb, fine=eb, quantile=adaptive_quantile,
                    )
                    for s3 in samples
                ]
                protected_pct = (float(sum(int((m <= eb * 1.000001).sum()) for m in ebmaps))
                                 / max(1, sum(m.size for m in ebmaps)) * 100.0)
                r_adapt = _measure_recipe(
                    "adaptive-surface",
                    f"varbound: fine={eb:.3g} on top {(1 - adaptive_quantile) * 100:.0f}% gradients, "
                    f"coarse={coarse_eb:.3g} elsewhere",
                    samples, arr3.size, weights=sample_weights, eb=coarse_eb, ebmaps=ebmaps, encode_fn=encode_fn, threads=threads,
                    notes=f"{protected_pct:.1f}% cells at fine bound, rest at {adaptive_factor:g}× eb",
                )
                recipes.append(r_adapt)
            except Exception:
                pass

        # Coarser ML-friendly tier preview (e.g. 5x looser eb, motivated by NN training invariance)
        if stats.span > 0:
            r_ml = _measure_recipe(
                "hier2-5x-coarse", f"Coarser ML/exploration tier (eb={5 * eb:.3g})",
                samples, arr3.size, weights=sample_weights, eb=5.0 * eb, encode_fn=encode_fn, threads=threads,
                notes="5× looser bound (often lossless for downstream ML/exploration)",
            )
            recipes.append(r_ml)

        # Exact zeros (e.g. no vegetation, dry cells): a uniform bound returns most of them as
        # small non-zero values; exact_zero keeps them at 0.0 and usually takes fewer bytes.
        if stats.zero_fraction >= _EXACT_ZERO_MIN_FRACTION and stats.finite_min >= 0.0:
            def _ez_encode(s3, bound, method="hier2", ebmap=None, return_decoded=False, **_):
                return _wetdry.compress_v2(s3, bound, encode_fn=encode_fn, return_decoded=return_decoded)

            r_ez = _measure_recipe(
                "exact-zero", "Uniform eb, exact zeros kept at 0.0 (EWD2 wet/dry mask)",
                samples, arr3.size, weights=sample_weights, eb=eb, encode_fn=_ez_encode, threads=threads,
            )
            base = recipes[0]
            saving = (base.bpv - r_ez.bpv) / max(base.bpv, 1e-9) * 100.0
            r_ez.notes = (f"{saving:.1f}% smaller than `{base.name}`" if saving >= 0
                          else f"{-saving:.1f}% larger than `{base.name}`") + "; every zero stays 0.0"
            recipes.append(r_ez)
            kept = base.zeros_kept
            if kept is not None and kept < 0.99:
                base.notes = (base.notes + "; " if base.notes else "") + f"{kept * 100:.0f}% of zeros decode as 0"
                warnings_list.append(
                    f"{stats.zero_fraction * 100:.1f}% of values are exactly 0, but a uniform eb returns only "
                    f"{kept * 100:.0f}% of them as 0 (the rest become values within ±eb). "
                    f"`exact_zero=True` keeps every zero and measures {abs(saving):.1f}% "
                    f"{'fewer' if saving >= 0 else 'more'} bytes on the sample."
                )

    # Relative mode (always measured if requested, OR auto-added for skewed positive fields)
    try_rtol = rtol if rtol is not None else (0.001 if (stats.all_positive and stats.p50 > 0 and stats.span > 20 * stats.p50) else None)
    if try_rtol is not None:
        try:
            r_rel = _measure_recipe(
                f"hier2-rtol-{try_rtol:g}", f"Pointwise relative error <= {try_rtol * 100:.3g}%",
                samples, arr3.size, weights=sample_weights, rtol=try_rtol, encode_fn=encode_fn, threads=threads,
                notes="Preserves dynamic range & positivity across orders of magnitude",
            )
            recipes.append(r_rel)
            if bpv_3d is None:
                bpv_3d = bpv_2d = r_rel.bpv
        except ValueError as exc:
            warnings_list.append(f"Relative mode rtol={try_rtol:g} unavailable: {exc}")

    # Build cloud-pack chunking + ordering layout matrix
    shape3 = tuple(int(d) for d in arr3.shape)
    auto_c = cloudpack._normalize_chunks(shape3, arr_f.ndim, "auto")
    best_3d_bpv = bpv_3d if bpv_3d is not None else 4.0
    best_2d_bpv = bpv_2d if bpv_2d is not None else best_3d_bpv
    prefer_slices = arr_f.ndim == 3 and bpv_2d is not None and bpv_3d is not None and bpv_2d < bpv_3d * 0.99

    layouts: list[LayoutTradeoff] = []
    if arr_f.ndim == 3:
        ct_tiled = 1 if prefer_slices else auto_c[0]
        tiled_c = (ct_tiled, auto_c[1], auto_c[2])
        tiled_bpv = best_2d_bpv if ct_tiled == 1 else best_3d_bpv
        layouts.append(_simulate_layout(
            "monolithic", shape3, 3, shape3, "axis0-major", best_3d_bpv,
            bandwidth_mbps=bandwidth_mbps, rtt_ms=rtt_ms,
        ))
        layouts.append(_simulate_layout(
            "spatial-major-tiles", shape3, 3, tiled_c, "spatial-major", tiled_bpv,
            bandwidth_mbps=bandwidth_mbps, rtt_ms=rtt_ms,
        ))
        layouts.append(_simulate_layout(
            "morton-3d-subcubes", shape3, 3, tiled_c, "morton", tiled_bpv,
            bandwidth_mbps=bandwidth_mbps, rtt_ms=rtt_ms,
        ))
        layouts.append(_simulate_layout(
            "axis0-major-slabs", shape3, 3, tiled_c, "axis0-major", tiled_bpv,
            bandwidth_mbps=bandwidth_mbps, rtt_ms=rtt_ms,
        ))
        if ct_tiled > 1:
            slice_c = (1, auto_c[1], auto_c[2])
            layouts.append(_simulate_layout(
                "slices-spatial-major", shape3, 3, slice_c, "spatial-major", best_2d_bpv,
                bandwidth_mbps=bandwidth_mbps, rtt_ms=rtt_ms,
            ))
    else:
        layouts.append(_simulate_layout(
            "monolithic", shape3, 2, shape3, "axis0-major", best_2d_bpv,
            bandwidth_mbps=bandwidth_mbps, rtt_ms=rtt_ms,
        ))
        layouts.append(_simulate_layout(
            "tiled-2d", shape3, 2, auto_c, "axis0-major", best_2d_bpv,
            bandwidth_mbps=bandwidth_mbps, rtt_ms=rtt_ms,
        ))
        layouts.append(_simulate_layout(
            "morton-2d", shape3, 2, auto_c, "morton", best_2d_bpv,
            bandwidth_mbps=bandwidth_mbps, rtt_ms=rtt_ms,
        ))

    bound_arg = f"rtol={rtol:g}" if rtol is not None else (
        f"rtol={try_rtol:g}" if (try_rtol is not None and stats.all_positive and eb is not None and eb >= 0.5 * stats.p50)
        else f"eb={eb:g}"
    )
    recs: dict[str, str] = {}
    if arr_f.ndim == 3:
        rec_c = (1, auto_c[1], auto_c[2]) if prefer_slices else auto_c
        recs["Point / regional time-series over HTTP/S3"] = (
            f"neve.write_pack('out.nvpk', x, {bound_arg}, chunks={rec_c}, order='spatial-major')"
        )
        recs["Arbitrary 3-D sub-cube exploration"] = (
            f"neve.write_pack('out.nvpk', x, {bound_arg}, chunks={rec_c}, order='morton')"
        )
        recs["Full 2-D frame / slice streaming"] = (
            f"neve.write_pack('out.nvpk', x, {bound_arg}, chunks={rec_c}, order='axis0-major')"
        )
    else:
        recs["Tiled 2-D regional reads over HTTP/S3"] = (
            f"neve.write_pack('out.nvpk', x, {bound_arg}, chunks={auto_c[1:]}, order='morton')"
        )
    if any(r.name == "exact-zero" for r in recipes):
        ez_chunks = auto_c[1:] if arr_f.ndim == 2 else auto_c
        recs["Exact zeros kept (no vegetation, dry cells)"] = (
            f"neve.write_pack('out.nvpk', x, eb={eb:g}, exact_zero=True, chunks={ez_chunks}, order='morton')"
        )
    if any(r.name == "adaptive-surface" for r in recipes) and eb is not None:
        recs["Adaptive surface-preserving compression"] = (
            f"m = neve.precision.surface_bounds(x, coarse={eb * adaptive_factor:g}, fine={eb:g}); "
            f"neve.write_pack('out.nvpk', x, eb={eb * adaptive_factor:g}, ebmap=m, chunks={auto_c[1:] if arr_f.ndim == 2 else auto_c})"
        )

    return ProfileReport(
        stats=stats,
        sample_shape=tuple(int(d) for d in (samples[0].shape[1:] if arr_f.ndim == 2 else samples[0].shape)),
        sample_chunks=len(samples),
        eb=eb,
        rtol=rtol,
        bandwidth_mbps=float(bandwidth_mbps),
        rtt_ms=float(rtt_ms),
        warnings=warnings_list,
        recipes=recipes,
        layouts=layouts,
        recommendations=recs,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m neve.profile",
        description="Inspect a 2-D/3-D .npy or .npz grid and report compression & cloud-retrieval trade-offs.",
    )
    parser.add_argument("input", help="Path to a .npy or .npz file")
    parser.add_argument("--key", default=None, help="Array key when reading a .npz archive")
    parser.add_argument("--eb", type=float, default=None, help="Uniform absolute error bound")
    parser.add_argument("--rtol", type=float, default=None, help="Pointwise relative error bound (0 < rtol < 1)")
    parser.add_argument("--adaptive-factor", type=float, default=4.0,
                        help="Coarse/fine ratio for the adaptive surface recipe (default: 4.0)")
    parser.add_argument("--bandwidth-mbps", type=float, default=100.0,
                        help="Assumed network download bandwidth in Mbps (default: 100)")
    parser.add_argument("--rtt-ms", type=float, default=40.0,
                        help="Assumed per-request HTTP round-trip latency in ms (default: 40)")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Output JSON instead of Markdown")
    args = parser.parse_args(argv)

    loaded = np.load(args.input)
    if isinstance(loaded, np.lib.npyio.NpzFile):
        key = args.key or loaded.files[0]
        arr = loaded[key]
    else:
        arr = loaded

    report = profile_array(
        arr, eb=args.eb, rtol=args.rtol,
        adaptive_factor=args.adaptive_factor,
        bandwidth_mbps=args.bandwidth_mbps,
        rtt_ms=args.rtt_ms,
    )
    if args.as_json:
        print(json.dumps(report.to_dict(), indent=2))
    else:
        print(report.format())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
