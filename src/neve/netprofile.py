"""Network profiler for Névé: what serving a pack from a given host costs, and how to
read and lay it out for that host.

`neve.profile_array` predicts how big an array becomes. This is its serving
counterpart. Given one real pack (an `.nvpk` cloud pack or an `.e5c` ERA5 month pack,
local or remote; only its header and index are read) and a monthly workload, it
computes for each host:

* the exact byte ranges each query touches (from the pack's own index) and the HTTP
  requests the reader would send for them, for several reader settings;
* what a CDN miss pulls from storage (Cloudflare fills 1 MiB blocks, Azure Front Door
  8 MiB plus the next block), and whether the pack is small enough to be cached at all;
* the monthly bill: storage, bytes delivered, requests, cache fills, fixed fees, and
  for Hugging Face the share of the `/resolve/` request quota used instead of dollars;
* a modelled time per query (round trips, bandwidth, the Hugging Face redirect);
* the reader settings to use on that host and the write-time advice (chunk size,
  pack size, alignment), each with the reason; and, for several hosts, one "portable"
  layout and what it costs each host compared with its own best layout.

With `measure=True` it also times real range reads of the pack at its own URL and
records cache, redirect and CORS headers.

Prices are list prices for North America / Europe, checked on the providers' pages on
2026-12-19 where `HOSTS[...].sources` says so; the others are taken from research
reports and marked unchecked. They are estimates, not quotes: re-check before relying
on them. Every price is per decimal GB (1e9 bytes).

Usage (Python):
    from neve.netprofile import profile_network
    rep = profile_network("hf://datasets/pgodlews/neve-era5-land/fine/t2m/t2m_2023-05.nvpk",
                          hosts=["hf", "cloudflare"], archive_bytes=3.1e12)
    print(rep.format())

Usage (CLI):
    python -m neve.netprofile PACK --hosts hf,cloudflare,aws,azure,oracle --archive-tb 6.9
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field, replace
import json
import math
import os
import statistics
import time
from typing import Any

import numpy as np

from . import pack as _e5pack

CHECKED = "2026-12-19"
GB = 1e9
KIB, MIB = 1 << 10, 1 << 20
DEFAULT_HOST = "hf"
WINDOWS_PER_MONTH = 30 * 24 * 12          # five-minute windows (Hugging Face quota unit)


# --------------------------------------------------------------------------- hosts

@dataclass(frozen=True)
class FlatPlan:
    """A bundle that replaces per-request and per-GB delivery charges (CloudFront)."""
    name: str
    fee: float                 # USD per month
    requests: float            # included client requests per month
    gb: float                  # included client GB per month


@dataclass(frozen=True)
class Host:
    """How one host bills and serves range reads. Prices in USD."""
    name: str
    label: str
    storage_gb_month: float = 0.0
    storage_free_gb: float = 0.0
    fixed_month: float = 0.0
    egress_free_gb: float = 0.0
    egress_tiers: tuple[tuple[float, float], ...] = ()   # (cumulative GB upper edge, USD/GB)
    request_price: float = 0.0          # per client request (edge, or storage if no CDN)
    request_free: float = 0.0
    request_round: float = 1.0          # billed in whole units of this many requests
    cdn: bool = False                   # an edge cache in front of storage
    origin_request_price: float = 0.0   # per storage request on a cache miss
    origin_request_free: float = 0.0
    origin_request_round: float = 1.0
    origin_gb_price: float = 0.0        # storage -> edge fill, per GB
    fill_block: int | None = None       # a miss fills aligned blocks of this size (None: exact range)
    fill_prefetch: int = 0              # extra blocks fetched after the last one on a miss
    max_cacheable: int | None = None    # packs larger than this are never cached
    redirect: bool = False              # each URL answers with a redirect to a CDN (Hugging Face)
    resolver_quota: tuple[tuple[str, int], ...] = ()     # requests per 5 minutes by plan
    flat_plans: tuple[FlatPlan, ...] = ()
    browser: str = ""
    notes: tuple[str, ...] = ()
    sources: tuple[tuple[str, str, bool], ...] = ()      # (what, URL, checked on CHECKED)

    def quota(self, plan: str) -> int | None:
        return dict(self.resolver_quota).get(plan)


INF = float("inf")

HOSTS: dict[str, Host] = {
    "hf": Host(
        name="hf", label="Hugging Face Hub (public dataset)",
        cdn=True, redirect=True,
        resolver_quota=(("anonymous", 3000), ("free", 5000), ("pro", 12000),
                        ("team", 20000), ("enterprise", 50000)),
        browser="Works (the globe viewer reads it); Safari range 403s on Xet were reported by users, untested here.",
        notes=("No charge per GB or per request; plans carry an egress allowance whose size is unpublished.",
               "Every URL with /resolve/ counts against the 5-minute quota; reusing the CDN URL "
               "it redirects to avoids most of them.",
               "Free public storage is best-effort; PRO includes up to 10 TB public."),
        sources=(("resolver quotas, separate egress allowance", "https://huggingface.co/docs/hub/rate-limits", True),
                 ("public storage limits", "https://huggingface.co/docs/hub/storage-limits", True)),
    ),
    "cloudflare": Host(
        name="cloudflare", label="Cloudflare R2 behind Cloudflare's CDN (custom domain)",
        storage_gb_month=0.0185, storage_free_gb=10,
        cdn=True, origin_request_price=0.36e-6, origin_request_free=10e6, origin_request_round=1e6,
        fill_block=MIB, max_cacheable=512 * 10**6,
        browser="Works with a CORS rule on the bucket.",
        notes=("Bytes are free; requests cost only when they miss the cache and reach R2 "
               "(likely, but not stated on any Cloudflare page).",
               "Turn on Origin Range Requests (1 MiB fills) and Tiered Cache.",
               "Non-Enterprise plans never cache files over 512 MB.",
               "$0.0185/GB-month is the 2027 rate (subscriptions before 2027 keep $0.015 until 2027-03-15)."),
        sources=(("R2 prices, rounding, 2027 change", "https://developers.cloudflare.com/r2/pricing/", True),
                 ("1 MiB origin range fills", "https://developers.cloudflare.com/cache/reference/range-requests/", True),
                 ("512 MB cacheable limit", "https://developers.cloudflare.com/cache/concepts/default-cache-behavior/", True),
                 ("large files need a paid service such as R2",
                  "https://www.cloudflare.com/service-specific-terms-application-services/", True)),
    ),
    "aws": Host(
        name="aws", label="AWS S3 behind CloudFront (pay-as-you-go or flat plan)",
        storage_gb_month=0.023,
        egress_free_gb=1000,
        egress_tiers=((10_000, 0.085), (50_000, 0.080), (150_000, 0.060), (INF, 0.040)),
        request_price=1.2e-6, request_free=10e6,
        cdn=True, origin_request_price=0.4e-6,
        max_cacheable=50 * 10**9,
        flat_plans=(FlatPlan("Free", 0, 1e6, 100), FlatPlan("Pro", 15, 10e6, 50_000),
                    FlatPlan("Business", 200, 125e6, 50_000), FlatPlan("Premium", 1000, 500e6, 50_000)),
        browser="Works with a CORS configuration on the bucket.",
        notes=("S3 accepts one range per request.",
               "On a miss CloudFront 'might request a larger range'; no size is published, so exact ranges are assumed.",
               "Flat plans: no overage charges, but accounts on the AWS Free Tier are not eligible.",
               "Origin Shield costs more per request than S3 itself; leave it off."),
        sources=(("flat plans", "https://docs.aws.amazon.com/AmazonCloudFront/latest/DeveloperGuide/flat-rate-pricing-plan.html", True),
                 ("PAYG delivery and request prices (Europe)", "https://aws.amazon.com/cloudfront/pricing/pay-as-you-go/", False),
                 ("S3 storage and GET prices", "https://aws.amazon.com/s3/pricing/", False)),
    ),
    "azure": Host(
        name="azure", label="Azure Blob (Hot) behind Front Door Standard",
        storage_gb_month=0.0184, fixed_month=35.0,
        egress_tiers=((10_000, 0.083), (50_000, 0.066), (150_000, 0.057), (INF, 0.057)),
        request_price=0.9e-6,
        cdn=True, origin_request_price=0.4e-6,
        fill_block=8 * MIB, fill_prefetch=1,
        browser="Works with CORS set on the storage account; HEAD is never cached.",
        notes=("Every miss fetches an 8 MB chunk and prefetches the next one.",
               "Validation uses Last-Modified only (no ETag); keep packs uncompressed at the HTTP level.",
               "Above 150 TB a month the price is a quote; the last published rate is used."),
        sources=(("8 MB chunks plus prefetch", "https://learn.microsoft.com/en-us/azure/frontdoor/front-door-caching", True),
                 ("Front Door prices", "https://azure.microsoft.com/en-us/pricing/details/frontdoor/", False),
                 ("Blob prices", "https://azure.microsoft.com/en-us/pricing/details/storage/blobs/", False)),
    ),
    "oracle": Host(
        name="oracle", label="Oracle Cloud Object Storage (direct, no CDN)",
        storage_gb_month=0.0255, storage_free_gb=10,
        egress_free_gb=10_000, egress_tiers=((INF, 0.0085),),
        request_price=0.34e-6, request_free=50_000,
        browser="CORS headers are fixed and cannot be configured; check that Content-Range is exposed "
                "before serving browsers (measure=True reports it).",
        notes=("First 10 TB a month of outbound transfer is free (North America / Europe rate after that).",
               "No first-party edge cache: every read goes to one region.",
               "One range per request."),
        sources=(("prices (Oracle price API, updated 2026-12-10)", "https://www.oracle.com/cloud/price-list/", True),
                 ("10 TB free egress, requests", "https://www.oracle.com/cloud/storage/object-storage/faq/", True)),
    ),
}


def get_host(h) -> Host:
    if isinstance(h, Host):
        return h
    try:
        return HOSTS[str(h).lower()]
    except KeyError:
        raise ValueError(f"unknown host {h!r}; known: {', '.join(HOSTS)}") from None


def host_of_url(src) -> str | None:
    """Preset name for the host a URL points at, or None if unknown or local."""
    s = str(src).lower()
    if s.startswith("hf://") or "huggingface.co" in s or ".hf.co" in s:
        return "hf"
    if "r2.cloudflarestorage.com" in s or ".r2.dev" in s:
        return "cloudflare"
    if "amazonaws.com" in s or "cloudfront.net" in s or s.startswith("s3://"):
        return "aws"
    if "blob.core.windows.net" in s or "azurefd.net" in s or s.startswith(("az://", "abfs://")):
        return "azure"
    if "oraclecloud.com" in s:
        return "oracle"
    return None


# --------------------------------------------------------------------------- pricing

def tiered_cost(gb: float, free_gb: float, tiers) -> float:
    """USD for `gb` delivered: the first `free_gb` free, then priced by cumulative tiers."""
    billable = max(0.0, gb - free_gb)
    cost, lo = 0.0, 0.0
    for upper, price in tiers:
        span = min(billable, upper - free_gb) - lo if upper != INF else billable - lo
        if span > 0:
            cost += span * price
            lo += span
        if lo >= billable:
            break
    return cost


def _billable(n: float, free: float, unit: float) -> float:
    over = max(0.0, n - free)
    return math.ceil(over / unit - 1e-9) * unit if unit > 1 else over


def optimal_chunk_bytes(s_be: float, d_bytes: float, dims: int) -> float:
    """Chunk size that minimises request + byte cost for a box read of `d_bytes` useful
    bytes spanning `dims` axes, with s_be = price per request / price per byte:
    C* = s_be^(d/(d+1)) * D^(1/(d+1)). (Expected chunks touched by a randomly placed box
    is (1 + (D/C)^(1/d))^d.)"""
    d = max(1, int(dims))
    return s_be ** (d / (d + 1)) * d_bytes ** (1 / (d + 1))


def _box_cost(c: float, p_req: float, p_byte: float, d_bytes: float, dims: int) -> float:
    n = (1 + (d_bytes / c) ** (1 / dims)) ** dims
    return n * (p_req + p_byte * c)


# --------------------------------------------------------------------------- layouts

class _Layout:
    """Byte geometry of one pack: shape (T, Y, X), chunk edges and chunk byte ranges."""
    kind: str
    src: str
    shape: tuple[int, int, int]
    chunk: tuple[int, int, int]
    head_bytes: int
    file_bytes: int
    n_chunks: int
    chunk_bytes_mean: float

    def ranges(self, t0, t1, y0, y1, x0, x1) -> list[tuple[int, int]]:
        raise NotImplementedError


class _NvpkLayout(_Layout):
    def __init__(self, p):
        from . import cloudpack
        self.kind, self.src = "nvpk", str(p.src)
        self.shape, self.chunk = tuple(p._shape3), tuple(p._chunks3)
        self._p, self._cp = p, cloudpack
        self.head_bytes = int(p.data0)
        idx = p.index
        if p.progressive_stride is None:
            ends = idx["offset"].astype(np.int64) + idx["length"].astype(np.int64)
            lens = idx["length"]
        else:
            ends = np.maximum(idx["base_offset"].astype(np.int64) + idx["base_length"].astype(np.int64),
                              idx["detail_offset"].astype(np.int64) + idx["detail_length"].astype(np.int64))
            lens = idx["base_length"].astype(np.int64) + idx["detail_length"].astype(np.int64)
        self.file_bytes = int(p.data0 + (ends.max() if ends.size else 0))
        stored = lens[lens > 0]
        self.n_chunks = int(idx.size)
        self.chunk_bytes_mean = float(stored.mean()) if stored.size else 0.0
        self.progressive = p.progressive_stride

    def ranges(self, t0, t1, y0, y1, x0, x1):
        p = self._p
        out = []
        for c in p._touched_chunks([slice(t0, t1), slice(y0, y1), slice(x0, x1)]):
            e = p.index[c]
            if p.progressive_stride is None:
                n = int(e["length"])
                if n:
                    a = p.data0 + int(e["offset"])
                    out.append((a, a + n))
            elif int(e["base_length"]):        # same rule as CloudPack.query_plan
                for o, n in (("base_offset", "base_length"), ("detail_offset", "detail_length")):
                    a = p.data0 + int(e[o])
                    out.append((a, a + int(e[n])))
        return out


class _E5cLayout(_Layout):
    def __init__(self, p):
        self.kind, self.src = "e5c", str(p.src)
        self._p = p
        self.H = int(p.H)
        nd = len(p.dates)
        self.shape = (nd * self.H, _e5pack.NY, _e5pack.NX)
        self.chunk = (self.H, round(_e5pack.NY / _e5pack.TY), round(_e5pack.NX / _e5pack.TX))
        self.head_bytes = int(p.data0)
        idx = p.index.reshape(-1, 3)
        self.file_bytes = int(p.data0 + (idx[:, 0] + idx[:, 1]).max())
        self.n_chunks = int(idx.shape[0])
        lens = idx[:, 1]
        self.chunk_bytes_mean = float(lens[lens > 0].mean()) if (lens > 0).any() else 0.0
        self.progressive = None

    def ranges(self, t0, t1, y0, y1, x0, x1):
        p = self._p
        days = range(t0 // self.H, (t1 - 1) // self.H + 1)
        tiles = _e5pack.touched_tiles(np.arange(y0, y1), np.arange(x0, x1))
        out = []
        for t in tiles:
            for d in days:
                off, n, _ = p.index[t, d]
                if n:
                    out.append((int(p.data0 + off), int(p.data0 + off + n)))
        return out


def open_layout(src) -> _Layout:
    """Read a pack's header and index (one range request) and return its byte layout."""
    from . import cloudpack
    if isinstance(src, cloudpack.CloudPack):
        return _NvpkLayout(src)
    if isinstance(src, _e5pack.Pack):
        return _E5cLayout(src)
    s = str(src)
    if s.endswith(".e5c"):
        return _E5cLayout(_e5pack.Pack(s))
    try:
        return _NvpkLayout(cloudpack.CloudPack(s))
    except ValueError as e:
        if "not an NVPK" not in str(e):
            raise
    return _E5cLayout(_e5pack.Pack(s))


# --------------------------------------------------------------------------- workload

@dataclass(frozen=True)
class Query:
    """A query kind: a box of `extent` = (t, y, x) values, placed at random inside the
    pack, run `per_month` times a month. A None in `extent` means the full axis."""
    name: str
    extent: tuple[int | None, int | None, int | None]
    per_month: float
    description: str = ""


def default_workload(shape) -> list[Query]:
    """Point series, a small area, one full map and whole-pack downloads, at the
    'growth' scale of the research brief (1 M lookups, 100 k area reads a month)."""
    T, Y, X = shape
    area = (min(T, 24), max(1, Y // 16), max(1, X // 16))
    return [
        Query("point", (None, 1, 1), 1_000_000, "one grid point, every time step in the pack"),
        Query("area", area, 100_000, f"{area[1]} x {area[2]} points over {area[0]} time steps"),
        Query("map", (1, None, None), 10_000, "one time step, the whole grid"),
        Query("bulk", (None, None, None), 20, "the whole pack, front to back"),
    ]


def _placements(layout: _Layout, q: Query, k: int, rng) -> list[tuple[int, ...]]:
    ext = [s if e is None else max(1, min(int(e), s)) for e, s in zip(q.extent, layout.shape)]
    free = [s - e for e, s in zip(ext, layout.shape)]
    n = 1 if all(f == 0 for f in free) else k
    out = []
    for _ in range(n):
        o = [int(rng.integers(0, f + 1)) if f else 0 for f in free]
        out.append((o[0], o[0] + ext[0], o[1], o[1] + ext[1], o[2], o[2] + ext[2]))
    return out


# --------------------------------------------------------------------------- model

@dataclass(frozen=True)
class Reader:
    merge_gap: int = _e5pack.MERGE_GAP
    max_request: int = _e5pack.MAX_REQUEST
    reuse_redirect: bool = False

    def label(self) -> str:
        r = f"merge_gap={_fmt_bytes(self.merge_gap)}, max_request={_fmt_bytes(self.max_request)}"
        return r + (", reuse CDN URL" if self.reuse_redirect else "")


CURRENT_READER = Reader()      # what neve's Python reader does today
MERGE_GAPS = (0, 4 * KIB, 32 * KIB, 128 * KIB, 512 * KIB, 2 * MIB)
MAX_REQUESTS = (4 * MIB, 16 * MIB, 64 * MIB)


@dataclass(frozen=True)
class Network:
    """Modelled network: bandwidth and round trips (to the edge on a hit, to storage
    on a miss or with no CDN, to huggingface.co for a redirect), cache hit ratio,
    parallel requests, whether each query first opens the pack (reads its head)."""
    bandwidth_mbps: float = 100.0
    edge_rtt_ms: float = 20.0
    origin_rtt_ms: float = 80.0
    hub_rtt_ms: float = 60.0
    hit: float = 0.8
    concurrency: int = 16
    open_per_query: bool = True


@dataclass
class QueryCost:
    query: str
    per_month: float
    placements: int
    chunk_ranges: float        # mean per query
    requests: float            # client requests (including the open)
    bytes: float               # client bytes
    useful_bytes: float
    origin_requests: float     # storage requests a full miss would cause
    origin_bytes: float
    resolver_calls: float      # Hugging Face /resolve/ requests
    seconds: float             # modelled


@dataclass
class HostReport:
    host: str
    label: str
    reader: dict[str, Any]
    reader_reason: str
    cacheable: bool
    monthly_usd: float
    cost_lines: dict[str, float]
    plan: str
    totals: dict[str, float]
    queries: list[QueryCost]
    current_reader: dict[str, Any]
    current_monthly_usd: float
    current_seconds: float
    seconds: float
    quota: dict[str, Any] | None
    advice: list[str]
    notes: list[str]
    browser: str
    sources: list[tuple[str, str, bool]]
    cheaper: dict[str, Any] | None = None
    candidates: list[dict[str, Any]] = field(default_factory=list)


def _query_cost(layout, host: Host, reader: Reader, net: Network, q: Query,
                boxes, cacheable: bool) -> QueryCost:
    # opening reads HEAD_READ bytes (header, index and whatever follows), plus the rest
    # of the header and index if they are longer
    opening = [(0, min(_e5pack.HEAD_READ, layout.file_bytes))]
    if layout.head_bytes > _e5pack.HEAD_READ:
        opening.append((_e5pack.HEAD_READ, layout.head_bytes))
    n_ranges = reqs_n = byts = useful = o_req = o_byt = res = secs = 0.0
    hit = net.hit if (host.cdn and cacheable) else 0.0
    rtt = (hit * net.edge_rtt_ms + (1 - hit) * net.origin_rtt_ms) / 1000.0
    hub = net.hub_rtt_ms / 1000.0
    bw = max(1e5, net.bandwidth_mbps * 1e6 / 8.0)
    for box in boxes:
        rng = layout.ranges(*box)
        reqs = _e5pack.merge_ranges(rng, gap=reader.merge_gap, max_request=reader.max_request) if rng else []
        if net.open_per_query:
            reqs = opening + reqs
        n_ranges += len(rng)
        reqs_n += len(reqs)
        b = sum(e - a for a, e in reqs)
        byts += b
        useful += sum(e - a for a, e in rng)
        # storage side of a miss
        if host.cdn and cacheable and host.fill_block:
            blocks = set()
            fb = host.fill_block
            last_block = (layout.file_bytes - 1) // fb
            for a, e in reqs:
                first, last = a // fb, (e - 1) // fb
                blocks.update(range(first, min(last_block, last + host.fill_prefetch) + 1))
            o_req += len(blocks)
            o_byt += sum(min(fb, layout.file_bytes - k * fb) for k in blocks)
        else:
            o_req += len(reqs)
            o_byt += b
        n_open = len(opening) if net.open_per_query else 0
        n_data = len(reqs) - n_open
        if host.redirect:
            res += (1 if (n_open or n_data) else 0) if reader.reuse_redirect else len(reqs)
        # the opening read(s) come first (the index says where the data is); data
        # requests then go out `concurrency` at a time
        batches = math.ceil(n_data / net.concurrency) if n_data else 0
        t = n_open * rtt + batches * rtt + b / bw
        if host.redirect:
            if reader.reuse_redirect:
                t += hub if (n_open or n_data) else 0.0
            else:
                t += (n_open + batches) * hub
        secs += t
    k = len(boxes)
    return QueryCost(q.name, q.per_month, k, n_ranges / k, reqs_n / k, byts / k, useful / k,
                     o_req / k, o_byt / k, res / k, secs / k)


def _monthly(host: Host, qcs: list[QueryCost], archive_bytes: float, net: Network,
             cacheable: bool) -> tuple[float, dict[str, float], str, dict[str, float]]:
    n_req = sum(q.requests * q.per_month for q in qcs)
    gb = sum(q.bytes * q.per_month for q in qcs) / GB
    o_req = sum(q.origin_requests * q.per_month for q in qcs)
    o_gb = sum(q.origin_bytes * q.per_month for q in qcs) / GB
    miss = (1 - net.hit) if (host.cdn and cacheable) else (1.0 if host.cdn else 0.0)
    lines = {
        "storage": max(0.0, archive_bytes / GB - host.storage_free_gb) * host.storage_gb_month,
        "fixed": host.fixed_month,
        "delivery": tiered_cost(gb, host.egress_free_gb, host.egress_tiers),
        "requests": _billable(n_req, host.request_free, host.request_round) * host.request_price,
        "cache fills": (_billable(miss * o_req, host.origin_request_free, host.origin_request_round)
                        * host.origin_request_price + miss * o_gb * host.origin_gb_price),
    }
    plan = "pay as you go"
    best = sum(lines.values())
    for fp in host.flat_plans:
        if n_req <= fp.requests and gb <= fp.gb:
            alt = dict(lines, fixed=fp.fee, delivery=0.0, requests=0.0)
            if sum(alt.values()) < best:
                best, lines, plan = sum(alt.values()), alt, f"flat {fp.name} (${fp.fee:g}/month)"
    totals = {"requests": n_req, "gb": gb, "origin_requests": miss * o_req, "origin_gb": miss * o_gb,
              "resolver_calls": sum(q.resolver_calls * q.per_month for q in qcs)}
    return best, lines, plan, totals


def _mean_seconds(qcs: list[QueryCost]) -> float:
    w = sum(q.per_month for q in qcs)
    return sum(q.seconds * q.per_month for q in qcs) / w if w else 0.0


def _evaluate(layout, host, reader, net, workload, boxes, archive_bytes, cacheable):
    qcs = [_query_cost(layout, host, reader, net, q, boxes[q.name], cacheable) for q in workload]
    usd, lines, plan, totals = _monthly(host, qcs, archive_bytes, net, cacheable)
    return qcs, usd, lines, plan, totals


def _quota(host: Host, totals, hf_plan: str, peak: float) -> dict[str, Any] | None:
    if not host.redirect:
        return None
    limit = host.quota(hf_plan)
    avg = totals["resolver_calls"] / WINDOWS_PER_MONTH
    return {"plan": hf_plan, "limit_per_5min": limit, "avg_per_5min": avg, "peak_per_5min": avg * peak,
            "peak_factor": peak, "peak_share": (avg * peak / limit) if limit else None}


def _price_per_request_and_byte(host: Host, net: Network, cacheable: bool, gb_month: float):
    """Marginal USD per client request and per client byte (for chunk-size advice)."""
    miss = (1 - net.hit) if (host.cdn and cacheable) else (1.0 if host.cdn else 0.0)
    p_req = host.request_price + miss * host.origin_request_price
    if host.fill_block and host.cdn and cacheable:
        p_req += miss * host.fill_block / GB * host.origin_gb_price
    p_gb = 0.0
    if host.egress_tiers and gb_month > host.egress_free_gb:
        # marginal tier at this month's volume (zero while inside the free allowance)
        for upper, price in host.egress_tiers:
            if gb_month <= upper:
                p_gb = price
                break
    if not (host.fill_block and host.cdn and cacheable):
        p_gb += miss * host.origin_gb_price
    return p_req, p_gb / GB


# --------------------------------------------------------------------------- report

@dataclass
class NetworkReport:
    src: str
    layout: dict[str, Any]
    archive_bytes: float
    network: dict[str, Any]
    workload: list[dict[str, Any]]
    hosts: list[HostReport]
    portable: dict[str, Any] | None
    measurements: list[dict[str, Any]] | None
    checked: str = CHECKED

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def format(self) -> str:
        L = self.layout
        lines = [
            "# Névé network profile",
            "",
            f"- **Pack:** `{self.src}` ({L['kind']}, shape {tuple(L['shape'])}, chunks {tuple(L['chunk'])}, "
            f"{L['n_chunks']:,} chunks, mean stored chunk {_fmt_bytes(L['chunk_bytes_mean'])})",
            f"- **Pack size:** {_fmt_bytes(L['file_bytes'])}; header and index {_fmt_bytes(L['head_bytes'])}"
            f"{'' if L['head_bytes'] <= _e5pack.HEAD_READ else ' (more than one opening read)'}",
            f"- **Archive size used for storage cost:** {_fmt_bytes(self.archive_bytes)}",
            f"- **Network model:** {self.network['bandwidth_mbps']:g} Mbps, round trip "
            f"{self.network['edge_rtt_ms']:g} ms to an edge / {self.network['origin_rtt_ms']:g} ms to storage / "
            f"{self.network['hub_rtt_ms']:g} ms to huggingface.co, cache hit ratio {self.network['hit']:.0%}, "
            f"{self.network['concurrency']} parallel requests"
            f"{', each query opens the pack' if self.network['open_per_query'] else ''}",
            "",
            "## Workload per month",
            "| Query | Per month | Box (t, y, x) | What |",
            "|---|---:|---|---|",
        ]
        for w in self.workload:
            lines.append(f"| {w['name']} | {w['per_month']:,.0f} | {tuple(w['extent'])} | {w['description']} |")
        lines += ["", "## Hosts", "| Host | Per month | Plan | Requests | Delivered | Mean time / query | Reader |",
                  "|---|---:|---|---:|---:|---:|---|"]
        for h in self.hosts:
            lines.append(f"| {h.host} | {_usd(h.monthly_usd)} | {h.plan} | {h.totals['requests']:,.0f} | "
                         f"{h.totals['gb']:,.1f} GB | {_fmt_time(h.seconds)} | {_reader_label(h.reader)} |")
        for h in self.hosts:
            lines += ["", f"### {h.host}: {h.label}", ""]
            cl = ", ".join(f"{k} {_usd(v)}" for k, v in h.cost_lines.items() if v)
            lines.append(f"- **Per month:** {_usd(h.monthly_usd)} ({cl or 'nothing billed'}); plan: {h.plan}")
            lines.append(f"- **Reader:** {_reader_label(h.reader)}. {h.reader_reason}")
            if h.cheaper:
                c = h.cheaper
                lines.append(f"- **Cheaper but slower:** {_reader_label(c['reader'])} costs {_usd(c['usd'])} per month "
                             f"({c['plan']}) with queries {c['slowdown']:.1f}x as long")
            if h.current_reader != h.reader:
                lines.append(f"- **Today's neve reader** ({_reader_label(h.current_reader)}): "
                             f"{_usd(h.current_monthly_usd)} per month, {_fmt_time(h.current_seconds)} per query")
            if h.quota:
                q = h.quota
                share = f"{q['peak_share']:.0%} of" if q["peak_share"] is not None else "against"
                lines.append(f"- **/resolve/ quota ({q['plan']}):** {q['avg_per_5min']:,.0f} calls per 5 minutes on "
                             f"average, {q['peak_per_5min']:,.0f} at {q['peak_factor']:g}x peak = {share} "
                             f"{q['limit_per_5min'] or 'unknown'}")
            if not h.cacheable:
                lines.append("- **Not cacheable:** the pack is larger than this CDN caches; every read goes to storage.")
            lines.append("")
            lines.append("| Query | Requests | Delivered | Useful | Storage reads on a miss | Time |")
            lines.append("|---|---:|---:|---:|---:|---:|")
            for q in h.queries:
                lines.append(f"| {q.query} | {q.requests:,.1f} | {_fmt_bytes(q.bytes)} | {_fmt_bytes(q.useful_bytes)} | "
                             f"{q.origin_requests:,.1f} ({_fmt_bytes(q.origin_bytes)}) | {_fmt_time(q.seconds)} |")
            if h.advice:
                lines.append("")
                lines += [f"- {a}" for a in h.advice]
            if h.notes:
                lines += [f"- {n}" for n in h.notes]
            if h.browser:
                lines.append(f"- Browsers: {h.browser}")
        if self.portable:
            p = self.portable
            lines += ["", f"## Portable layout for {', '.join(p['hosts'])}", ""]
            for k in ("chunk", "pack_size", "alignment"):
                lines.append(f"- **{k.replace('_', ' ').capitalize()}:** {p[k]['value']}. {p[k]['why']}")
            if p.get("regret"):
                lines.append("")
                lines.append("| Host | Own best chunk | Area-read cost at own best | at portable | Extra per month |")
                lines.append("|---|---:|---:|---:|---:|")
                for r in p["regret"]:
                    lines.append(f"| {r['host']} | {r['own']} | {_usd(r['own_usd'])} | {_usd(r['portable_usd'])} | "
                                 f"{_usd(r['extra_usd'])} |")
        if self.measurements:
            lines += ["", "## Measured (live range reads of this pack)",
                      "First run, then the median of the rest (warm connection and edge).", "",
                      "| Query | Reader | Requests | Bytes | First run | Median after | First byte (median) | Cache / edge | Redirects per run | CORS |",
                      "|---|---|---:|---:|---:|---:|---:|---|---:|---|"]
            groups: dict[tuple[str, str], list[dict]] = {}
            for m in self.measurements:
                groups.setdefault((m["query"], m.get("mode", "")), []).append(m)
            for (qn, mode), ms in groups.items():
                errs = [m for m in ms if "error" in m]
                if errs:
                    lines.append(f"| {qn} | {mode} | error: {errs[0]['error']} ||||||||")
                    continue
                first, rest = ms[0], ms[1:] or ms[:1]
                lines.append(f"| {qn} | {mode} | {first['requests']} | {_fmt_bytes(first['bytes'])} | "
                             f"{_fmt_time(first['wall'])} | {_fmt_time(statistics.median(m['wall'] for m in rest))} | "
                             f"{_fmt_time(statistics.median(m['ttfb_median'] for m in ms))} | "
                             f"{first['cache'] or '-'} | {first['redirects']} | {first['cors']} |")
        lines += ["", f"Prices: list prices for North America / Europe, checked {self.checked} where marked; "
                  "estimates, not quotes. Times are modelled unless measured."]
        return "\n".join(lines)


def _reader_label(r: dict) -> str:
    return Reader(**r).label()


def _usd(x: float) -> str:
    return f"${x:,.2f}" if x < 1000 else f"${x:,.0f}"


def _fmt_bytes(n: float) -> str:
    v = float(n)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if abs(v) < 1024 or unit == "TiB":
            return f"{v:.0f} {unit}" if unit == "B" else f"{v:.1f} {unit}"
        v /= 1024
    return f"{v:.1f} TiB"


def _mb(n: float) -> str:
    """Decimal megabytes or gigabytes, as providers state their limits."""
    return f"{n / 1e9:,.0f} GB" if n >= 1e9 else f"{n / 1e6:,.0f} MB"


def _fmt_time(s: float) -> str:
    return f"{s * 1000:.0f} ms" if s < 1 else f"{s:.2f} s"


# --------------------------------------------------------------------------- main entry

def profile_network(
    src,
    hosts=None,
    *,
    workload: list[Query] | None = None,
    archive_bytes: float | None = None,
    network: Network | None = None,
    hf_plan: str = "anonymous",
    peak_factor: float = 10.0,
    max_slowdown: float = 1.25,
    placements: int = 16,
    seed: int = 0,
    measure: bool = False,
    measure_samples: int = 3,
) -> NetworkReport:
    """Profile serving the pack `src` from each of `hosts` (preset names or Host
    objects; default: Hugging Face only). See the module docstring.

    archive_bytes: total size of the archive for the storage line (default: this pack).
    workload: list of Query (default: default_workload(pack shape)).
    hf_plan: Hugging Face plan whose /resolve/ quota applies ("anonymous", "free", "pro",
    "team", "enterprise"); peak_factor: busiest 5 minutes vs the monthly average.
    max_slowdown: the reader settings chosen are the cheapest whose mean query time is
    within this factor of the fastest (a cheaper, slower setting is reported beside it).
    measure: also time real range reads of `src` (one placement per query)."""
    hosts = [get_host(h) for h in (hosts or [DEFAULT_HOST])]
    net = network or Network()
    layout = open_layout(src)
    try:
        wl = workload or default_workload(layout.shape)
        rng = np.random.default_rng(seed)
        boxes = {q.name: _placements(layout, q, placements, rng) for q in wl}
        arch = float(archive_bytes if archive_bytes is not None else layout.file_bytes)
        reports = [_profile_host(layout, h, net, wl, boxes, arch, hf_plan, peak_factor, max_slowdown)
                   for h in hosts]
        portable = _portable(reports, hosts, layout, wl, net) if len(hosts) > 1 else None
        meas = measure_reads(src, layout, wl, boxes, samples=measure_samples,
                             concurrency=net.concurrency) if measure else None
    finally:
        _close(layout)
    return NetworkReport(
        src=str(src),
        layout={"kind": layout.kind, "shape": list(layout.shape), "chunk": list(layout.chunk),
                "n_chunks": layout.n_chunks, "chunk_bytes_mean": layout.chunk_bytes_mean,
                "file_bytes": layout.file_bytes, "head_bytes": layout.head_bytes,
                "progressive": layout.progressive},
        archive_bytes=arch, network=asdict(net),
        workload=[asdict(q) for q in wl], hosts=reports, portable=portable, measurements=meas)


def _close(layout):
    p = getattr(layout, "_p", None)
    f = getattr(p, "f", None)
    try:
        if hasattr(p, "close"):
            p.close()
        elif f is not None:
            f.close()
    except Exception:
        pass


def _profile_host(layout, host: Host, net: Network, wl, boxes, arch, hf_plan, peak,
                  max_slowdown: float = 1.25) -> HostReport:
    cacheable = host.max_cacheable is None or layout.file_bytes <= host.max_cacheable
    cands = []
    for gap in MERGE_GAPS:
        for mr in MAX_REQUESTS:
            for reuse in ((False, True) if host.redirect else (False,)):
                r = Reader(gap, mr, reuse)
                qcs, usd, lines, plan, totals = _evaluate(layout, host, r, net, wl, boxes, arch, cacheable)
                quota = _quota(host, totals, hf_plan, peak)
                over = bool(quota and quota["peak_share"] is not None and quota["peak_share"] > 1)
                cands.append(dict(reader=r, qcs=qcs, usd=usd, lines=lines, plan=plan, totals=totals,
                                  seconds=_mean_seconds(qcs), quota=quota, over_quota=over))
    ok = [c for c in cands if not c["over_quota"]] or cands

    def _key(c):
        r = c["reader"]
        changed = (r.merge_gap != CURRENT_READER.merge_gap) + (r.max_request != CURRENT_READER.max_request)
        # cost to the cent, then time to 0.1 ms, quota calls, fewest changes from today's reader
        return (round(c["usd"], 2), round(c["seconds"], 4), c["totals"]["resolver_calls"], changed)

    fastest = min(c["seconds"] for c in ok)
    quick = [c for c in ok if c["seconds"] <= fastest * max_slowdown]
    best = min(quick, key=_key)
    cheapest = min(ok, key=_key)
    cur = next(c for c in cands if c["reader"] == CURRENT_READER)

    reason = []
    if host.redirect:
        reason.append("Free to read, so the choice is about time and the /resolve/ quota"
                      + (": reusing the CDN URL saves a huggingface.co round trip and a quota call per request "
                         "(not yet in neve's Python reader; the globe viewer does it)."
                         if best["reader"].reuse_redirect else "."))
    elif best["usd"] == 0:
        reason.append("Nothing billed at this workload, so the fastest setting wins.")
    else:
        reason.append(f"Cheapest of the settings at most {max_slowdown - 1:.0%} slower than the fastest.")
    if best["reader"] == CURRENT_READER:
        reason.append("Same as today's reader.")
    if best["usd"] < cur["usd"] - 0.005:
        reason.append(f"Saves {_usd(cur['usd'] - best['usd'])} a month against today's reader.")
    if best["seconds"] < cur["seconds"] * 0.98:
        reason.append(f"About {(1 - best['seconds'] / cur['seconds']):.0%} less time per query than today's reader.")
    alt = None
    if cheapest is not best and cheapest["usd"] < best["usd"] - 0.5:
        alt = {"reader": asdict(cheapest["reader"]), "usd": cheapest["usd"], "seconds": cheapest["seconds"],
               "plan": cheapest["plan"], "slowdown": cheapest["seconds"] / best["seconds"]}

    advice = _advice(layout, host, net, best, cacheable)
    return HostReport(
        host=host.name, label=host.label, reader=asdict(best["reader"]), reader_reason=" ".join(reason),
        cacheable=cacheable, monthly_usd=best["usd"], cost_lines=best["lines"], plan=best["plan"],
        totals=best["totals"], queries=best["qcs"], current_reader=asdict(CURRENT_READER),
        current_monthly_usd=cur["usd"], current_seconds=cur["seconds"], seconds=best["seconds"],
        cheaper=alt,
        quota=best["quota"], advice=advice, notes=list(host.notes), browser=host.browser,
        sources=list(host.sources),
        candidates=[dict(reader=asdict(c["reader"]), usd=c["usd"], seconds=c["seconds"],
                         requests=c["totals"]["requests"], gb=c["totals"]["gb"],
                         resolver_calls=c["totals"]["resolver_calls"]) for c in cands],
    )


def _area_query(best) -> QueryCost | None:
    qcs = best["qcs"]
    named = [q for q in qcs if q.query == "area"]
    return named[0] if named else (min(qcs, key=lambda q: q.useful_bytes) if qcs else None)


def _box_dims(layout) -> int:
    return sum(1 for s in layout.shape if s > 1)


def _advice(layout, host: Host, net: Network, best, cacheable) -> list[str]:
    out = []
    if not cacheable:
        out.append(f"Pack is {_mb(layout.file_bytes)}, over this CDN's {_mb(host.max_cacheable)} "
                   f"cache limit: split packs below it (e.g. 500 MB) or every read goes to storage.")
    if host.fill_block and host.cdn and cacheable:
        qa = _area_query(best)
        if qa and qa.requests:
            blocks_per_req = qa.origin_requests / qa.requests
            out.append(f"A miss fills {_fmt_bytes(host.fill_block)} blocks"
                       f"{' plus the next one' if host.fill_prefetch else ''}: an area read pulls "
                       f"{_fmt_bytes(qa.origin_bytes)} from storage for {_fmt_bytes(qa.useful_bytes)} useful "
                       f"({blocks_per_req:.1f} blocks per request). Grouping neighbouring chunks into "
                       f"{_fmt_bytes(host.fill_block)}-aligned blocks cuts this (needs the optional alignment "
                       f"key in the pack format).")
    p_req, p_byte = _price_per_request_and_byte(host, net, cacheable, best["totals"]["gb"])
    qa = _area_query(best)
    if p_byte == 0 and p_req == 0:
        out.append("Chunk size: nothing is priced per request or per byte here, so pick it for compression and "
                   f"for the index: {_e5pack.HEAD_READ // 24:,} chunks fit the one 192 KiB opening read.")
    elif p_byte == 0:
        out.append("Chunk size: bytes are free, so fewer, larger requests are cheaper; the reader's merging does "
                   "this without changing the pack.")
    elif p_req == 0:
        out.append("Chunk size: requests are free and bytes are billed, so smaller chunks cut delivered bytes; "
                   "the limit is the index (24 bytes per chunk) and compression efficiency.")
    elif qa and qa.useful_bytes > 0:
        s_be = p_req / p_byte
        c = optimal_chunk_bytes(s_be, qa.useful_bytes, _box_dims(layout))
        out.append(f"Chunk size: a request costs as much as {_fmt_bytes(s_be)} of delivery here; for the area "
                   f"read ({_fmt_bytes(qa.useful_bytes)} useful) the cheapest chunk is about {_fmt_bytes(c)}, "
                   f"this pack's mean is {_fmt_bytes(layout.chunk_bytes_mean)}.")
    return out


def _portable(reports, hosts: list[Host], layout, wl, net) -> dict[str, Any]:
    names = [h.name for h in hosts]
    # chunk: the smallest finite per-host optimum (the reader can merge, not split)
    best_c, why_c, per_host = None, "", []
    area = next((q for q in wl if q.name == "area"), None)
    for h, r in zip(hosts, reports):
        qa = next((q for q in r.queries if q.query == "area"), None)
        p_req, p_byte = _price_per_request_and_byte(h, net, r.cacheable, r.totals["gb"])
        if qa is None or qa.useful_bytes <= 0 or p_req <= 0 or p_byte <= 0:
            per_host.append((h, None, p_req, p_byte, qa))
            continue
        c = optimal_chunk_bytes(p_req / p_byte, qa.useful_bytes, _box_dims(layout))
        per_host.append((h, c, p_req, p_byte, qa))
        if best_c is None or c < best_c:
            best_c, why_c = c, f"set by {h.name}, the host where bytes cost most relative to requests"
    if best_c is None:
        chunk = {"value": f"keep this pack's chunks (mean {_fmt_bytes(layout.chunk_bytes_mean)})",
                 "why": "No selected host prices both requests and bytes, so price does not set the chunk size."}
    else:
        chunk = {"value": f"about {_fmt_bytes(best_c)} stored per chunk",
                 "why": f"Smallest of the hosts' best sizes, {why_c}; the others get larger requests by merging."}
    caps = [(h.max_cacheable, h.name) for h in hosts if h.max_cacheable]
    if caps:
        cap, who = min(caps)
        pack_size = {"value": f"at most {_mb(cap * 0.95)}",
                     "why": f"{who} never caches files over {_mb(cap)}."
                            + ("" if layout.file_bytes <= cap else f" This pack ({_mb(layout.file_bytes)}) is over it.")}
    else:
        pack_size = {"value": "no limit from these hosts", "why": "None of them limits the cacheable file size."}
    blocks = sorted({h.fill_block for h in hosts if h.fill_block and h.cdn})
    if blocks:
        al = math.lcm(*blocks)
        who = ", ".join(f"{h.name} {_fmt_bytes(h.fill_block)}" for h in hosts if h.fill_block)
        alignment = {"value": f"{_fmt_bytes(al)} boundaries",
                     "why": f"Every selected CDN's fill block divides it ({who})."}
    else:
        alignment = {"value": "none needed", "why": "No selected host fills fixed-size blocks on a miss."}
    regret = []
    if best_c is not None and area is not None:
        dims = _box_dims(layout)
        for h, c, p_req, p_byte, qa in per_host:
            if c is None or qa is None:
                continue
            own = _box_cost(c, p_req, p_byte, qa.useful_bytes, dims) * area.per_month
            port = _box_cost(best_c, p_req, p_byte, qa.useful_bytes, dims) * area.per_month
            regret.append({"host": h.name, "own": _fmt_bytes(c), "own_usd": own, "portable_usd": port,
                           "extra_usd": port - own})
    return {"hosts": names, "chunk": chunk, "pack_size": pack_size, "alignment": alignment, "regret": regret,
            "regret_note": "Area-read request and delivery cost only, from the analytic box model."}


# --------------------------------------------------------------------------- live measurement

def _https_url(src) -> str:
    s = str(src)
    if s.startswith("hf://"):
        rest = s[len("hf://"):]
        parts = rest.split("/")
        kind = parts[0] if parts[0] in ("datasets", "spaces") else ""
        if kind:
            parts = parts[1:]
        repo = "/".join(parts[:2])
        rev = "main"
        if "@" in repo:
            repo, rev = repo.split("@", 1)
        path = "/".join(parts[2:])
        prefix = f"{kind}/" if kind else ""
        return f"https://huggingface.co/{prefix}{repo}/resolve/{rev}/{path}"
    return s


def _hf_token() -> str | None:
    try:
        from huggingface_hub import get_token
        return get_token()
    except Exception:
        return os.environ.get("HF_TOKEN")


def _get(url: str, a: int, b: int, origin: str = "https://example.org", follow: bool = True):
    """One range GET [a, b). Returns dict with timings, headers and the final URL. The
    Hugging Face token is sent only to huggingface.co, never to the CDN it redirects to."""
    import urllib.error
    import urllib.parse
    import urllib.request

    class _NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, *args, **kwargs):
            return None

    opener = urllib.request.build_opener(_NoRedirect)
    redirects, hub_s = 0, 0.0
    t0 = time.perf_counter()
    while True:
        host = urllib.parse.urlparse(url).hostname or ""
        hdr = {"Range": f"bytes={a}-{b - 1}", "User-Agent": "neve-netprofile", "Origin": origin}
        if host == "huggingface.co" or host.endswith(".huggingface.co"):
            tok = _hf_token()
            if tok:
                hdr["Authorization"] = f"Bearer {tok}"
        req = urllib.request.Request(url, headers=hdr)
        ts = time.perf_counter()
        try:
            resp = opener.open(req, timeout=60)
        except urllib.error.HTTPError as e:
            if e.code in (301, 302, 303, 307, 308) and follow and redirects < 5:
                loc = e.headers.get("Location")
                e.close()
                redirects += 1
                hub_s += time.perf_counter() - ts
                url = urllib.parse.urljoin(url, loc)
                continue
            raise
        ttfb = time.perf_counter() - ts
        body = resp.read()
        h = {k.lower(): v for k, v in resp.headers.items()}
        status = resp.status
        resp.close()
        break
    total = time.perf_counter() - t0
    cache = h.get("cf-cache-status") or h.get("x-cache") or h.get("x-cache-status") or ""
    pop = h.get("x-hf-cdn-pop") or h.get("cf-ray", "")[-3:] or h.get("x-amz-cf-pop") or h.get("x-azure-ref", "")[:0]
    if pop and not cache:
        cache = f"edge {pop}"
    acao = h.get("access-control-allow-origin")
    expose = (h.get("access-control-expose-headers") or "").lower()
    if not acao:
        cors = "no CORS header"
    elif "content-range" in expose or expose.strip() == "*":
        cors = "ok"
    else:
        cors = "Content-Range not exposed"
    return {"status": status, "bytes": len(body), "ttfb": ttfb, "total": total, "redirects": redirects,
            "hub_seconds": hub_s, "final_url": url, "cache": cache, "cors": cors}


def measure_reads(src, layout, workload, boxes, *, samples: int = 3, concurrency: int = 16,
                  reader: Reader = CURRENT_READER) -> list[dict[str, Any]]:
    """Time real range reads of `src` for the first placement of each query, `samples`
    times. On a URL that redirects (Hugging Face) it runs two modes: resolving every
    request (today's Python reader) and reusing the CDN URL from the first answer."""
    url = _https_url(src)
    if not url.startswith(("http://", "https://")):
        return [{"query": "-", "error": "measure needs an http(s):// or hf:// URL"}]
    out = []
    try:
        probe = _get(url, 0, 1)
    except Exception as e:
        return [{"query": "-", "error": f"{type(e).__name__}: {e}"}]
    modes = [("resolve each", url)]
    if probe["redirects"]:
        modes.append(("reuse CDN URL", probe["final_url"]))
    for q in workload:
        if q.name == "bulk":
            continue
        rng = layout.ranges(*boxes[q.name][0])
        reqs = _e5pack.merge_ranges(rng, gap=reader.merge_gap, max_request=reader.max_request) if rng else []
        if not reqs:
            continue
        for mode, u in modes:
            for s in range(samples):
                t0 = time.perf_counter()
                try:
                    with ThreadPoolExecutor(max(1, min(concurrency, len(reqs)))) as ex:
                        got = list(ex.map(lambda r: _get(u, r[0], r[1]), reqs))
                except Exception as e:
                    out.append({"query": q.name, "mode": mode, "error": f"{type(e).__name__}: {e}"})
                    break
                wall = time.perf_counter() - t0
                out.append({
                    "query": q.name, "mode": mode, "sample": s, "requests": len(reqs),
                    "bytes": sum(g["bytes"] for g in got), "wall": wall,
                    "ttfb_median": statistics.median(g["ttfb"] for g in got),
                    "cache": ",".join(sorted({g["cache"] for g in got if g["cache"]})),
                    "redirects": sum(g["redirects"] for g in got),
                    "cors": ",".join(sorted({g["cors"] for g in got})),
                    "status": sorted({g["status"] for g in got}),
                })
    return out


# --------------------------------------------------------------------------- CLI

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m neve.netprofile",
                                 description="What serving a Névé pack costs on each host, and how to read it there.")
    ap.add_argument("src", help="pack path or URL (.nvpk or .e5c; hf://, https://, s3://, local)")
    ap.add_argument("--hosts", default=DEFAULT_HOST, help=f"comma-separated: {','.join(HOSTS)} (default {DEFAULT_HOST})")
    ap.add_argument("--archive-tb", type=float, help="total archive size in TB for the storage line (default: this pack)")
    ap.add_argument("--hit", type=float, default=0.8, help="CDN cache hit ratio (default 0.8)")
    ap.add_argument("--bandwidth-mbps", type=float, default=100.0)
    ap.add_argument("--hf-plan", default="anonymous", help="anonymous, free, pro, team or enterprise")
    ap.add_argument("--scale", type=float, default=1.0, help="multiply the default workload (e.g. 20 for heavy)")
    ap.add_argument("--measure", action="store_true", help="also time real range reads of SRC")
    ap.add_argument("--warm", action="store_true",
                    help="the client keeps packs open between queries (a long-lived process), so queries skip the opening read")
    ap.add_argument("--max-slowdown", type=float, default=1.25,
                    help="choose the cheapest reader setting at most this much slower than the fastest (default 1.25)")
    ap.add_argument("--json", action="store_true", help="print JSON instead of Markdown")
    a = ap.parse_args(argv)
    wl = None
    if a.scale != 1.0:
        lay = open_layout(a.src)
        try:
            wl = [replace(q, per_month=q.per_month * a.scale) for q in default_workload(lay.shape)]
        finally:
            _close(lay)
    rep = profile_network(a.src, [h.strip() for h in a.hosts.split(",") if h.strip()], workload=wl,
                          archive_bytes=a.archive_tb * 1e12 if a.archive_tb else None,
                          network=Network(bandwidth_mbps=a.bandwidth_mbps, hit=a.hit, open_per_query=not a.warm),
                          max_slowdown=a.max_slowdown,
                          hf_plan=a.hf_plan, measure=a.measure)
    print(json.dumps(rep.to_dict(), indent=2, default=str) if a.json else rep.format())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
