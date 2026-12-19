# Network profiler

`neve.profile_array` predicts how big an array becomes once compressed. `neve.netprofile`
answers the next question: what does it cost to serve the packs from a given host, and how
should the reader and the layout be set up for that host?

It reads the header and index of one real pack (an `.nvpk` cloud pack or an `.e5c` ERA5
month pack, local or remote; nothing else is downloaded). From that it works out the exact
byte ranges a monthly workload touches and prices them for each host.

```bash
python -m neve.netprofile hf://datasets/pgodlews/neve-era5/tier2/t2m/2020/2020-07.e5c
python -m neve.netprofile PACK --hosts hf,cloudflare,aws,azure,oracle --archive-tb 6.9
python -m neve.netprofile PACK --hosts aws,azure --scale 20 --warm --json
python -m neve.netprofile hf://... --measure        # also time real range reads
```

```python
from neve.netprofile import profile_network, Query
rep = profile_network(src, hosts=["hf", "cloudflare"], archive_bytes=3.1e12)
print(rep.format())          # Markdown; rep.to_dict() for JSON
```

With no `--hosts`, the profile is for Hugging Face, where the datasets live today.

## Why one profile per host

No single layout is best everywhere, because the hosts charge for different things:

| Host | What costs money | What the layout must respect |
|---|---|---|
| `hf` Hugging Face | Nothing per byte or request. Every `/resolve/` URL counts against a 5-minute request quota: 3,000 anonymous, 5,000 free, 12,000 PRO, 20,000 Team, 50,000 Enterprise. | The quota and the redirect round trip. Reusing the CDN URL the Hub redirects to saves both. |
| `cloudflare` R2 + CDN | Storage only. Requests cost only on a cache miss ($0.36 per million after 10 million free); bytes are free. | Files over 512 MB are never cached on non-Enterprise plans. A miss fills 1 MiB blocks. |
| `aws` S3 + CloudFront | Bytes ($0.085/GB after 1 TB) and requests ($1.20 per million after 10 million), or a flat plan ($15 to $1,000 a month). | Request count decides which flat plan fits. |
| `azure` Blob + Front Door | $35 a month, bytes ($0.083/GB and down), requests ($0.90 per million). | A miss fills 8 MB and prefetches the next 8 MB. |
| `oracle` Object Storage | Storage ($0.0255/GB-month); bytes after 10 TB a month free; requests ($0.34 per million after 50,000). | No first-party CDN. CORS headers cannot be configured, so check browsers with `--measure`. |

Prices are list prices for North America / Europe, per decimal GB. The Hugging Face quotas,
Cloudflare, Oracle, the CloudFront flat plans and Azure's 8 MB fills were checked on the
providers' pages on 2026-12-19. The S3, CloudFront pay-as-you-go and Azure prices come from
research reports and are marked unchecked in `HOSTS[...].sources`. All of them are
estimates, not quotes.

## What it computes

For each host, and for each reader setting it tries (merge gap 0 to 2 MiB, largest request
4 to 64 MiB, and on Hugging Face whether the CDN URL is reused):

* **Requests and bytes per query.** The ranges come from the pack's own index and go
  through `pack.merge_ranges`, as the readers do. Each query first reads the pack's head
  (header and index); `--warm` assumes a long-lived client that keeps packs open.
* **Storage reads on a miss.** Cloudflare fills whole 1 MiB blocks, Azure 8 MiB blocks
  plus the next one, and the others fetch the exact range. A pack over the host's cache
  limit is never cached.
* **The monthly bill.** Storage (`--archive-tb` sets the archive size), fixed fees, bytes,
  requests and cache fills. For AWS it also checks whether a flat plan is cheaper. For
  Hugging Face it reports the share of the `/resolve/` quota used in the busiest 5
  minutes (10× the monthly average by default).
* **A modelled time per query.** Opening reads first, then batches of 16 parallel
  requests, each a round trip (20 ms to an edge, 80 ms to storage, mixed by the hit
  ratio), plus the Hugging Face redirect (60 ms) and bytes at 100 Mbps.

The reader setting it recommends is the cheapest one whose mean query time is within 25%
of the fastest (`--max-slowdown`). If a slower setting is cheaper, the report shows it
beside the choice, for example "costs $86.64 per month (flat Pro) with queries 4.5x as
long".

The default workload follows the research brief's "growth" case, all placed at random in
the pack (16 placements each, fixed seed):

| Query | Per month | What |
|---|---:|---|
| point | 1,000,000 | one grid point, every time step |
| area | 100,000 | 1/16 × 1/16 of the grid over 24 time steps |
| map | 10,000 | one time step, the whole grid |
| bulk | 20 | the whole pack |

Pass `workload=[Query(...)]` for your own, or `--scale` to multiply this one.

## Layout advice, and several hosts at once

Only the write-time settings need to suit every host at once: chunk size, pack size and
alignment. The reader's merge gap, request size and redirect reuse can be chosen per host
when reading. When several hosts are given, the report adds a **portable layout**:

* **Chunk:** the smallest of the hosts' best chunk sizes. The best size for a box read of
  D useful bytes is C* = S^(d/(d+1)) · D^(1/(d+1)), where S = price per request ÷ price per
  byte and d is the number of axes the box spans. Readers can merge small chunks into one
  request, but cannot split a large one.
* **Pack size:** under the smallest cache limit, which is Cloudflare's 512 MB.
* **Alignment:** a size every host's fill block divides (8 MiB covers Cloudflare's 1 MiB
  and Azure's 8 MB).
* **Regret:** what the portable chunk costs each host compared with its own best size.

The default (Hugging Face) needs none of this: today's layout is already its best, so the
published `neve-era5` and `neve-era5-land` stay as they are. Splitting packs under 512 MB
(1,114 ERA5-Land `fine/` packs are larger) and block alignment would need format changes:
a manifest or naming change for split packs, and an optional `align` header key that
`verify()` accepts. Neither is made yet; the profiler only reports when they would pay.

## Measuring

`--measure` (or `measure=True`) runs each query's ranges against the pack's real URL
three times and records wall time, median time to first byte, cache status
(`cf-cache-status`, `x-cache`), redirects and whether CORS exposes `Content-Range`. On
Hugging Face it compares resolving every request with reusing the CDN URL from the first
answer. The Hugging Face token (from `huggingface_hub` or `HF_TOKEN`) is sent only to
huggingface.co, never to the CDN it redirects to.

## Two real packs (2026-12-19)

ERA5 `tier2/t2m/2020/2020-07.e5c` (101 MiB), default workload, 3.8 TB archive:

| Host | Per month | Mean time per query |
|---|---:|---:|
| hf | $0 (43% of the anonymous quota at peak) | 174 ms reusing the CDN URL, 242 ms today |
| cloudflare | $70 | 114 ms |
| aws | $88 | 114 ms |
| oracle | $98 | 217 ms |
| azure | $163 | 114 ms |

Measured from Europe (`--measure`, Hub edge `aws-eu-west-3`, median of warm runs):

| Query | Requests | Resolve every request | Reuse the CDN URL |
|---|---:|---:|---:|
| point | 1 | 373 ms | 175 ms |
| area | 4 | 313 ms | 128 ms |
| map | 256 | 4.46 s | 1.74 s |

Today's Python reader resolves every request (`HfFileSystem` sends each range read to the
`/resolve/` URL), so it pays the redirect and a quota call every time.

ERA5-Land `fine/d2m/d2m_2023-05.nvpk` (662 MB, 1 MiB index) is over Cloudflare's 512 MB
cache limit, so every read goes to R2. On Azure an area read of 122 KiB pulls 37 MiB from
storage on a miss.

## Limits

* Times are modelled, not measured, unless `--measure` is used, and then only from where
  you run it.
* Cache hits are one ratio for all requests (`--hit`, default 0.8). Real hit ratios depend
  on how many users read the same packs.
* Hugging Face publishes no egress allowance per plan. The profiler reports the request
  quota, but not a byte limit.
* CloudFront may fetch a larger range than asked on a miss; AWS does not say how much, so
  exact ranges are assumed.
