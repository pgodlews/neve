"""Network-bound HTTP Range retrieval benchmark for Névé NVPK vs Zarr, SZ3 and ZFP.

Measures what actually dominates wall-clock time for a home / independent
researcher pulling scientific grids over residential broadband or cloud egress:
  * Total archive size (storage cost)
  * Wire bytes transferred per query
  * Coalesced HTTP Range GET count (rate-limit & RTT pressure)
  * End-to-end wall-clock latency over a real throttled local HTTP Range server
    (configurable bandwidth in Mbps + per-request RTT in ms)
  * Strict pointwise error-bound compliance on every decoded query

Usage:
    .venv/bin/python exp/cloud_retrieval_bench.py --bandwidth-mbps 100 --rtt-ms 40
    .venv/bin/python exp/cloud_retrieval_bench.py --synthetic --bandwidth-mbps 100
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
import struct
import tempfile
import threading
import time
import urllib.request

import numpy as np
import pyzstd
import zarr

import neve
from neve import cloudpack, codecs, pack as _e5pack, precision


# ---------------------------------------------------------------------------
# Throttled local HTTP Range server (realistic RTT + shared bandwidth cap)
# ---------------------------------------------------------------------------

class _RateLimiter:
    """Token-bucket rate limiter modeling a shared residential download link."""

    def __init__(self, bandwidth_mbps: float):
        self.bytes_per_sec = max(1e5, bandwidth_mbps * 1e6 / 8.0)
        self._lock = threading.Lock()
        self._next_free = time.perf_counter()

    def throttle(self, nbytes: int):
        duration = nbytes / self.bytes_per_sec
        with self._lock:
            now = time.perf_counter()
            start = max(now, self._next_free)
            self._next_free = start + duration
            wait = self._next_free - now
        if wait > 0:
            time.sleep(wait)


class ThrottledRangeServer:
    """In-memory HTTP/1.1 server supporting Range GETs with RTT + bandwidth throttling."""

    def __init__(self, files: dict[str, bytes], *, bandwidth_mbps: float = 100.0, rtt_ms: float = 40.0):
        self.files = files
        self.rtt_s = max(0.0, rtt_ms / 1000.0)
        self.limiter = _RateLimiter(bandwidth_mbps)
        self._lock = threading.Lock()
        self.requests = 0
        self.wire_bytes = 0
        outer = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def do_HEAD(self):
                data = outer.files.get(self.path)
                if data is None:
                    self.send_response(404)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                if outer.rtt_s > 0:
                    time.sleep(outer.rtt_s)
                self.send_response(200)
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()

            def do_GET(self):
                data = outer.files.get(self.path)
                if data is None:
                    self.send_response(404)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                rng = self.headers.get("Range")
                if rng and rng.startswith("bytes="):
                    a, b = rng[6:].split("-", 1)
                    start = int(a)
                    end = min(len(data) - 1, int(b)) if b else len(data) - 1
                    chunk = data[start:end + 1]
                    status = 206
                else:
                    start = 0
                    end = len(data) - 1
                    chunk = data
                    status = 200
                if outer.rtt_s > 0:
                    time.sleep(outer.rtt_s)
                outer.limiter.throttle(len(chunk))
                with outer._lock:
                    outer.requests += 1
                    outer.wire_bytes += len(chunk)
                self.send_response(status)
                self.send_header("Accept-Ranges", "bytes")
                if status == 206:
                    self.send_header("Content-Range", f"bytes {start}-{end}/{len(data)}")
                self.send_header("Content-Length", str(len(chunk)))
                self.end_headers()
                self.wfile.write(chunk)

            def log_message(self, format, *args):
                pass

        class _Server(ThreadingHTTPServer):
            request_queue_size = 256
            allow_reuse_address = True

        self._server = _Server(("127.0.0.1", 0), Handler)
        self.port = self._server.server_address[1]
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    def reset_stats(self):
        with self._lock:
            self.requests = 0
            self.wire_bytes = 0

    def stats(self) -> tuple[int, int]:
        with self._lock:
            return self.requests, self.wire_bytes

    def url(self, path: str) -> str:
        return f"http://127.0.0.1:{self.port}{path}"

    def close(self):
        self._server.shutdown()
        self._server.server_close()


def _http_get_range(url: str, start: int | None = None, end: int | None = None) -> bytes:
    req = urllib.request.Request(url)
    if start is not None and end is not None:
        req.add_header("Range", f"bytes={start}-{end - 1}")
    with urllib.request.urlopen(req) as resp:
        return resp.read()


# ---------------------------------------------------------------------------
# Fair single-file spatial-major HTTP Range wrapper for SZ3 and ZFP
# ---------------------------------------------------------------------------

def _encode_rival_pack(arr: np.ndarray, eb: float, chunks: tuple[int, int, int], codec_name: str, order="spatial-major"):
    """Pack SZ3 or ZFP chunks into the exact same spatial-major single-file HTTP Range
    layout as NVPK (plus zstd missing-value mask) for an apples-to-apples comparison."""
    codec = codecs.BY_NAME[codec_name]
    shape = arr.shape
    grid = tuple((d + c - 1) // c for d, c in zip(shape, chunks))
    phys = cloudpack.chunk_coords_in_order(grid, order)
    blobs: dict[tuple[int, int, int], bytes] = {}
    for it, iy, ix in phys:
        t0, t1 = cloudpack._chunk_bounds(shape[0], chunks[0], it)
        y0, y1 = cloudpack._chunk_bounds(shape[1], chunks[1], iy)
        x0, x1 = cloudpack._chunk_bounds(shape[2], chunks[2], ix)
        sub = np.ascontiguousarray(arr[t0:t1, y0:y1, x0:x1], dtype=np.float32)
        parts = [bytes(p) for p in codec.encode(sub, eb)]
        blobs[(it, iy, ix)] = struct.pack("<I", len(parts)) + b"".join(struct.pack("<I", len(p)) + p for p in parts)

    index = {}
    cursor = 0
    ordered_chunks = []
    for c in phys:
        b = blobs[c]
        index[f"{c[0]},{c[1]},{c[2]}"] = (cursor, len(b))
        ordered_chunks.append(b)
        cursor += len(b)
    hdr = json.dumps({"shape": list(shape), "chunks": list(chunks), "grid": list(grid), "index": index},
                     separators=(",", ":")).encode()
    data0 = 4 + len(hdr)
    raw_file = struct.pack("<I", len(hdr)) + hdr + b"".join(ordered_chunks)
    return raw_file, data0, index


def _read_rival_pack_http(url: str, shape: tuple[int, int, int], chunks: tuple[int, int, int],
                          eb: float, codec_name: str, data0: int, index: dict, slices: tuple[slice, slice, slice]):
    codec = codecs.BY_NAME[codec_name]
    grid = tuple((d + c - 1) // c for d, c in zip(shape, chunks))
    ranges_c = [range(s.start // c, min(g - 1, (s.stop - 1) // c) + 1) for s, c, g in zip(slices, chunks, grid)]
    coords = [(it, iy, ix) for it in ranges_c[0] for iy in ranges_c[1] for ix in ranges_c[2]]
    byte_ranges = []
    for c in coords:
        off, length = index[f"{c[0]},{c[1]},{c[2]}"]
        byte_ranges.append((data0 + off, data0 + off + length))
    reqs = _e5pack.merge_ranges(byte_ranges)
    if len(reqs) > 1:
        with ThreadPoolExecutor(max_workers=min(16, len(reqs))) as pool:
            got = list(pool.map(lambda r: _http_get_range(url, r[0], r[1]), reqs))
    else:
        got = [_http_get_range(url, reqs[0][0], reqs[0][1])]
    starts = [a for a, _ in reqs]
    import bisect
    out = np.empty(tuple(s.stop - s.start for s in slices), dtype=np.float32)
    st, sy, sx = slices
    for (it, iy, ix), (a, b) in zip(coords, byte_ranges):
        k = bisect.bisect_right(starts, a) - 1
        chunk_bytes = got[k][a - starts[k]:b - starts[k]]
        nparts = struct.unpack_from("<I", chunk_bytes, 0)[0]
        pos = 4
        parts = []
        for _ in range(nparts):
            plen = struct.unpack_from("<I", chunk_bytes, pos)[0]
            parts.append(chunk_bytes[pos + 4:pos + 4 + plen])
            pos += 4 + plen
        t0, t1 = cloudpack._chunk_bounds(shape[0], chunks[0], it)
        y0, y1 = cloudpack._chunk_bounds(shape[1], chunks[1], iy)
        x0, x1 = cloudpack._chunk_bounds(shape[2], chunks[2], ix)
        cshape = (t1 - t0, y1 - y0, x1 - x0)
        dec = np.asarray(codec.decode(parts, cshape, eb), dtype=np.float32).reshape(cshape).copy()
        if parts[-1]:
            dec[codecs.mask_decode(parts[-1], cshape).astype(bool)] = np.nan
        ot0, ot1 = max(t0, st.start), min(t1, st.stop)
        oy0, oy1 = max(y0, sy.start), min(y1, sy.stop)
        ox0, ox1 = max(x0, sx.start), min(x1, sx.stop)
        out[ot0 - st.start:ot1 - st.start, oy0 - sy.start:oy1 - sy.start, ox0 - sx.start:ox1 - sx.start] = \
            dec[ot0 - t0:ot1 - t0, oy0 - y0:oy1 - y0, ox0 - x0:ox1 - x0]
    return out


# ---------------------------------------------------------------------------
# Standard Zarr v3 (Blosc/Zstd per-chunk object store — real-world cloud baseline)
# ---------------------------------------------------------------------------

def _encode_zarr_objects(arr: np.ndarray, chunks: tuple[int, int, int], tmpdir: Path):
    store_dir = tmpdir / "zarr_store"
    z = zarr.open_array(str(store_dir), mode="w", shape=arr.shape, chunks=chunks, dtype="float32")
    z[:] = arr
    files: dict[str, bytes] = {}
    total = 0
    for p in store_dir.rglob("*"):
        if p.is_file():
            rel = "/zarr/" + p.relative_to(store_dir).as_posix()
            b = p.read_bytes()
            files[rel] = b
            total += len(b)
    return files, total


def _read_zarr_http(server: ThrottledRangeServer, shape: tuple[int, int, int],
                    chunks: tuple[int, int, int], slices: tuple[slice, slice, slice]):
    """Read only the touched Zarr v3 chunk objects over HTTP (1 GET per chunk object)."""
    grid = tuple((d + c - 1) // c for d, c in zip(shape, chunks))
    ranges_c = [range(s.start // c, min(g - 1, (s.stop - 1) // c) + 1) for s, c, g in zip(slices, chunks, grid)]
    coords = [(it, iy, ix) for it in ranges_c[0] for iy in ranges_c[1] for ix in ranges_c[2]]
    urls = [server.url(f"/zarr/c/{it}/{iy}/{ix}") for it, iy, ix in coords]
    with ThreadPoolExecutor(max_workers=min(16, len(urls))) as pool:
        raws = list(pool.map(_http_get_range, urls))
    from zarr.core.buffer import default_buffer_prototype
    buf_cls = default_buffer_prototype().buffer
    store_files = {"zarr.json": buf_cls.from_bytes(server.files["/zarr/zarr.json"])}
    for (it, iy, ix), b in zip(coords, raws):
        store_files[f"c/{it}/{iy}/{ix}"] = buf_cls.from_bytes(b)
    z = zarr.open_array(zarr.storage.MemoryStore(store_files), mode="r")
    return np.asarray(z[slices], dtype=np.float32)


# ---------------------------------------------------------------------------
# Datasets (real cached grids when present, plus realistic synthetic ocean grid)
# ---------------------------------------------------------------------------

def load_datasets(use_synthetic_only: bool = False):
    datasets: list[tuple[str, np.ndarray, float, tuple[int, int, int]]] = []

    # 1. Realistic masked ocean SST with Gulf Stream front (always included)
    rng = np.random.default_rng(42)
    t = np.linspace(0.0, 6.0, 64)[:, None, None]
    y = np.linspace(-1.0, 1.0, 128)[None, :, None]
    x = np.linspace(0.0, 2.0 * np.pi, 192)[None, None, :]
    front = 4.0 * np.tanh(12.0 * (y - 0.15 * np.sin(x + 0.1 * t)))
    sst = (285.0 + 10.0 * np.cos(y * 1.4) + front + 0.4 * np.sin(t) + 0.02 * rng.standard_normal((64, 128, 192))).astype(np.float32)
    sst[:, :28, :64] = np.nan
    datasets.append(("ocean_sst_masked", sst, 0.05, (16, 32, 32)))

    cache = Path.home() / ".cache" / "neve" / "grids"
    if not use_synthetic_only:
        air_p = cache / "air21.dods"
        if air_p.exists():
            _, raw = air_p.read_bytes().split(b"Data:\n", 1)
            v = np.frombuffer(raw, ">f4", offset=8, count=345 * 73 * 144).reshape(345, 73, 144)
            air = np.where(v < -1e30, np.nan, v).astype(np.float32)[:128]
            datasets.append(("ncep_air_2021", np.ascontiguousarray(air), 0.05, (16, 32, 32)))

        ath_p = cache / "athena18903.vtk"
        if ath_p.exists():
            raw = ath_p.read_bytes()
            tag = b"SCALARS dens float\nLOOKUP_TABLE default\n"
            start = raw.index(tag) + len(tag)
            dens = np.frombuffer(raw, ">f4", count=128**3, offset=start).reshape(128, 128, 128).astype(np.float32)
            eb = 0.001 * float(dens.max() - dens.min())
            datasets.append(("athena_3d_dens", np.ascontiguousarray(dens), eb, (16, 32, 32)))

    return datasets


def run_benchmark(*, bandwidth_mbps: float, rtt_ms: float, synthetic_only: bool, out_csv: Path | None):
    rows = []
    for ds_name, arr, eb, chunks in load_datasets(synthetic_only):
        raw_bytes = arr.size * 4
        t, y, x = arr.shape
        ym, xm, tm = y // 2, x // 2, t // 2
        queries = [
            ("point_timeseries", (slice(0, t), slice(ym, ym + 1), slice(xm, xm + 1))),
            ("regional_subcube", (slice(0, min(t, chunks[0])), slice(ym, min(y, ym + chunks[1])), slice(xm, min(x, xm + chunks[2])))),
            ("single_slice", (slice(tm, tm + 1), slice(0, y), slice(0, x))),
        ]
        zoom_slice = (slice(0, min(t, chunks[0])), slice(ym, min(y, ym + chunks[1])), slice(xm, min(x, xm + chunks[2])))

        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            files: dict[str, bytes] = {}
            archive_sizes: dict[str, int] = {}

            # 1. NVPK standard (spatial-major)
            p_std = td / "std.nvpk"
            m_std = neve.write_pack(p_std, arr, eb=eb, chunks=chunks, order="spatial-major", threads=4)
            files["/std.nvpk"] = p_std.read_bytes()
            archive_sizes["nvpk_hier2"] = m_std["total_bytes"]

            # 2. NVPK progressive (spatial-major, stride=4)
            p_prog = td / "prog.nvpk"
            m_prog = neve.write_pack(p_prog, arr, eb=eb, chunks=chunks, order="spatial-major", progressive=4)
            files["/prog.nvpk"] = p_prog.read_bytes()
            archive_sizes["nvpk_progressive"] = m_prog["total_bytes"]

            # 3. NVPK adaptive surface-aware (fine=eb on top 10% steep gradients, 4x eb elsewhere)
            ebmap = precision.surface_bounds(arr, coarse=eb * 4.0, fine=eb, quantile=0.9)
            p_adp = td / "adaptive.nvpk"
            m_adp = neve.write_pack(p_adp, arr, eb=eb * 4.0, ebmap=ebmap, chunks=chunks, order="spatial-major")
            files["/adaptive.nvpk"] = p_adp.read_bytes()
            archive_sizes["nvpk_adaptive"] = m_adp["total_bytes"]

            # 4. Zarr v3 (Blosc/Zstd lossless per-chunk objects)
            zarr_files, zarr_total = _encode_zarr_objects(arr, chunks, td)
            files.update(zarr_files)
            archive_sizes["zarr_zstd"] = zarr_total

            # 5. SZ3 & ZFP in identical spatial-major Range-indexed container
            sz3_raw, sz3_d0, sz3_idx = _encode_rival_pack(arr, eb, chunks, "sz3")
            files["/sz3.pack"] = sz3_raw
            archive_sizes["sz3_ranged"] = len(sz3_raw)

            zfp_raw, zfp_d0, zfp_idx = _encode_rival_pack(arr, eb, chunks, "zfp")
            files["/zfp.pack"] = zfp_raw
            archive_sizes["zfp_ranged"] = len(zfp_raw)

            server = ThrottledRangeServer(files, bandwidth_mbps=bandwidth_mbps, rtt_ms=rtt_ms)
            try:
                def check_err(got, ref, tol):
                    valid = np.isfinite(ref)
                    assert np.array_equal(valid, np.isfinite(got))
                    if valid.any():
                        err = float(np.max(np.abs(got[valid].astype(float) - ref[valid].astype(float))))
                        assert err <= tol * 1.0001, f"max err {err} > {tol}"
                        return err
                    return 0.0

                def record(method: str, query: str, dt_s: float, reqs: int, wire: int, max_err: float):
                    rows.append({
                        "dataset": ds_name,
                        "shape": "x".join(map(str, arr.shape)),
                        "raw_bytes": raw_bytes,
                        "method": method,
                        "archive_bytes": archive_sizes[method],
                        "ratio": round(raw_bytes / archive_sizes[method], 2),
                        "query": query,
                        "http_gets": reqs,
                        "wire_bytes": wire,
                        "seconds": round(dt_s, 4),
                        "max_err": round(max_err, 6),
                    })

                # Run standard 3 queries across all methods
                for qname, sl in queries:
                    ref = arr[sl]

                    # nvpk_hier2
                    with neve.open_pack(server.url("/std.nvpk")) as pk:
                        server.reset_stats()
                        t0 = time.perf_counter()
                        got = pk[sl]
                        dt = time.perf_counter() - t0
                        reqs, wire = server.stats()
                    record("nvpk_hier2", qname, dt, reqs, wire, check_err(got, ref, eb))

                    # nvpk_adaptive
                    with neve.open_pack(server.url("/adaptive.nvpk")) as pk:
                        server.reset_stats()
                        t0 = time.perf_counter()
                        got = pk[sl]
                        dt = time.perf_counter() - t0
                        reqs, wire = server.stats()
                    record("nvpk_adaptive", qname, dt, reqs, wire, check_err(got, ref, eb * 4.0))

                    # zarr_zstd
                    server.reset_stats()
                    t0 = time.perf_counter()
                    got = _read_zarr_http(server, arr.shape, chunks, sl)
                    dt = time.perf_counter() - t0
                    reqs, wire = server.stats()
                    record("zarr_zstd", qname, dt, reqs, wire, check_err(got, ref, 1e-7))

                    # sz3_ranged
                    server.reset_stats()
                    t0 = time.perf_counter()
                    got = _read_rival_pack_http(server.url("/sz3.pack"), arr.shape, chunks, eb, "sz3", sz3_d0, sz3_idx, sl)
                    dt = time.perf_counter() - t0
                    reqs, wire = server.stats()
                    record("sz3_ranged", qname, dt, reqs, wire, check_err(got, ref, eb))

                    # zfp_ranged
                    server.reset_stats()
                    t0 = time.perf_counter()
                    got = _read_rival_pack_http(server.url("/zfp.pack"), arr.shape, chunks, eb, "zfp", zfp_d0, zfp_idx, sl)
                    dt = time.perf_counter() - t0
                    reqs, wire = server.stats()
                    record("zfp_ranged", qname, dt, reqs, wire, check_err(got, ref, eb))

                # Workflow 4: Full-volume browse/preview + regional zoom!
                # Progressive NVPK downloads ONLY the coarse base band (1 GET) then ONLY detail bytes for the zoom box.
                # Non-progressive codecs must fetch the full archive to browse the entire volume before zooming.
                full_sl = (slice(0, t), slice(0, y), slice(0, x))
                with neve.open_pack(server.url("/prog.nvpk")) as pk:
                    server.reset_stats()
                    t0 = time.perf_counter()
                    prev = pk.read_preview()
                    zoom = pk[zoom_slice]
                    dt = time.perf_counter() - t0
                    reqs, wire = server.stats()
                err_p = max(check_err(prev, arr[::4, ::4, ::4], eb), check_err(zoom, arr[zoom_slice], eb))
                record("nvpk_progressive", "preview_then_zoom", dt, reqs, wire, err_p)

                with neve.open_pack(server.url("/std.nvpk")) as pk:
                    server.reset_stats()
                    t0 = time.perf_counter()
                    full = pk[full_sl]
                    dt = time.perf_counter() - t0
                    reqs, wire = server.stats()
                record("nvpk_hier2", "preview_then_zoom", dt, reqs, wire, check_err(full, arr, eb))

                server.reset_stats()
                t0 = time.perf_counter()
                full = _read_rival_pack_http(server.url("/sz3.pack"), arr.shape, chunks, eb, "sz3", sz3_d0, sz3_idx, full_sl)
                dt = time.perf_counter() - t0
                reqs, wire = server.stats()
                record("sz3_ranged", "preview_then_zoom", dt, reqs, wire, check_err(full, arr, eb))

                server.reset_stats()
                t0 = time.perf_counter()
                full = _read_zarr_http(server, arr.shape, chunks, full_sl)
                dt = time.perf_counter() - t0
                reqs, wire = server.stats()
                record("zarr_zstd", "preview_then_zoom", dt, reqs, wire, check_err(full, arr, 1e-7))
            finally:
                server.close()

    if out_csv is not None:
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        with out_csv.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    # Print crisp Markdown summary
    print(f"# Cloud HTTP Range Retrieval Benchmark ({bandwidth_mbps:.0f} Mbps, {rtt_ms:.0f} ms RTT)\n")
    for ds in dict.fromkeys(r["dataset"] for r in rows):
        sub = [r for r in rows if r["dataset"] == ds]
        print(f"## `{ds}` (`{sub[0]['shape']}`, {sub[0]['raw_bytes'] / 1048576:.1f} MiB raw float32)\n")
        print("| Method | Archive | Ratio | Query | HTTP GETs | Wire KiB | Wall time |")
        print("|---|---:|---:|---|---:|---:|---:|")
        for r in sub:
            print(
                f"| `{r['method']}` | {r['archive_bytes'] / 1024:.1f} KiB | {r['ratio']:.2f}× | "
                f"`{r['query']}` | {r['http_gets']} | {r['wire_bytes'] / 1024:.1f} | {r['seconds'] * 1000:.0f} ms |"
            )
        print()


def main():
    parser = argparse.ArgumentParser(description="HTTP Range retrieval benchmark for NVPK vs Zarr/SZ3/ZFP.")
    parser.add_argument("--bandwidth-mbps", type=float, default=100.0)
    parser.add_argument("--rtt-ms", type=float, default=40.0)
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--out-csv", type=Path, default=None)
    args = parser.parse_args()
    run_benchmark(
        bandwidth_mbps=args.bandwidth_mbps,
        rtt_ms=args.rtt_ms,
        synthetic_only=args.synthetic,
        out_csv=args.out_csv,
    )


if __name__ == "__main__":
    main()
