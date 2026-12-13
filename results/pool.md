# Persistent workers and parallel hier2 encoding

We paired serial and parallel versions of the [conservative capped
writer](selection.md) on 180 cases. We also compared three ways to
decode the selected streams. This experiment uses the Rust test
harness for trusted finite fields. Rayon is a development dependency.
The public writer, reader and format are unchanged.

**Parallel encoding provided the largest gain.** On every CPU, the
parallel writer produced exactly the same compressed bytes as the
serial writer in all 180 cases. Every output matched the earlier search
and passed the pointwise error and storage checks. The original 8%
per-array cap remains in force.

### Writes

These measurements include the mandatory serial reference encoding.
The first pair measures encoding alone. The second includes the
verification read and error check. Rates are decimal MB/s.

| CPU | Serial encode | Pool encode | Speedup | Serial verified | Pool verified | Speedup |
|---|---:|---:|---:|---:|---:|---:|
| Apple M5 Max | 56.94 | 98.25 | 1.73× | 44.11 | 84.66 | 1.92× |
| Intel Core i9-11900K | 41.22 | 65.17 | 1.58× | 31.22 | 54.90 | 1.76× |
| AMD Ryzen 7 H 255 | 45.68 | 73.63 | 1.61× | 34.91 | 62.01 | 1.78× |

Verified writes took 43.12–47.90% less elapsed time. They were faster
in 175 of 180 cases on Apple, 173 on Intel and 175 on AMD. This measures
latency with up to eight workers. It does not establish a reduction in
total CPU time. The joint reference, sequential layout search and final
assembly limit how far adding workers can reduce latency.

### Reads

The baseline here already decodes the groups concurrently. The pooled
reader that assembles group vectors gained 8.16% on Intel, gained 0.97%
on AMD and lost 0.12% on Apple. Direct placement improved the aggregate
rate on all three. The last column gives the field bootstrap interval
for the direct reader's gain over scoped threads.

| CPU | Scoped MB/s | Pooled, joined MB/s | Pooled, direct MB/s | Direct gain | 95% interval |
|---|---:|---:|---:|---:|---:|
| Apple | 638.52 | 637.73 | 644.60 | 0.95% | 0.57–1.49% |
| Intel | 350.85 | 379.47 | 382.41 | 9.00% | 5.25–14.61% |
| AMD | 415.83 | 419.87 | 424.77 | 2.15% | 1.02–3.77% |

On Intel the direct gain was 13.08% on the 162 split arrays. For a
single read, starting a fresh pool may consume the benefit. Pooling
makes most sense when encoding and verification already use the workers.

### Memory trade-off

We measured one verified write of the 128³ TC18 engine crop at 0.01%
of range in each of six fresh processes per mode and host, alternating
order. The selected layout uses eight rANS groups. Median peak resident
memory includes input and prepared references, encoder scratch, thread
runtime, output and verification. This measurement includes pool startup.

| CPU | Serial peak MiB | Pool peak MiB |
|---|---:|---:|
| Apple | 65.67 | 78.03 |
| Intel | 43.71 | 62.11 |
| AMD | 43.90 | 62.48 |

The increase was 12–19 MiB on this field. The direct reader avoids a
separate output vector per group, but parallel encoding keeps more
scratch buffers live at once. These process peaks do not isolate
individual allocations or predict peaks for larger volumes.

## What ran in parallel

The [writer](../rust/neve-decode/src/hier/entropy/write/adaptive/selection/workers.rs)
still constructs the full joint range reference serially. Both writers
use the same spatial probe, conservative threshold and 8% per-array cap.
They consider candidate layouts in the same order. For a split layout
the parallel writer distributes prediction, residual coding and digest
generation over independent groups. After all lengths are known, it
checks the rANS size for the **whole array**. If necessary it replays
the captured events through range coders in parallel. The final envelope
and checksum are assembled in plane order.

The reader comparison uses exactly the same bytes in three modes.

* **Scoped** launches threads for each split array. The caller handles
  the first group. It joins the remaining results in plane order.
* **Pooled, joined** reuses eight Rayon workers. Each group returns a
  vector. The caller combines these in order as in the scoped reader.
* **Pooled, direct** allocates one output vector. Each worker writes
  into its own slice and verifies its reconstruction digest there.
  The last slice can be shorter than the others.

All readers check the envelope, group checksums and output digests.
The comparison includes allocations, task dispatch, table construction
and assembly. The 18 single-stack outputs use the same serial read in
every mode. A final stack can follow failed parallel write trials.
Of 162 split arrays, 63 have two groups, 21 have four, two have five,
one has six, 12 have seven and 63 have eight.

## Timing and checks

Use the same [three sets of 20 fields](selection.md#evaluation-protocol)
at 1%, 0.1% and 0.01% of range, totalling 804,546,720 uncompressed bytes.
All sets use the conservative screen here. Each selected stream must
match the earlier unscreened search by SHA-256. The paired writers
also check their bytes directly and compare candidate choices, pass
counts, trace replays and skipped targets. All reconstructions are
checked against the source values and the reference for that layout.

Each CPU runs one process per set and one eight-thread pool per process.
The pool is warmed before timing. Each write mode has one warm-up and
four alternating timed runs. The first timer covers the initial
reference, probe and all candidate encodings. The longer timer also
covers a verification decode and the pointwise error check. The serial
writer uses serial verification and the parallel writer uses direct
pooled verification. Thus the verified ratio includes two changes.
The three read modes have one warm-up and nine timed runs each, with
their order rotated on each repetition.

Throughput is raw bytes divided by the sum of per-case median durations.
The timing excludes fixture preparation, header selection, pool startup
and disk I/O. The machines were shared, with reduced priority on Linux.
The [build setup](entropy_scaling.md#reproduction-and-records) matches
the earlier serial experiments. A field-level bootstrap resamples 20
fields with replacement within each set, keeping all three tolerances
together. The 2.5th and 97.5th percentiles across 4,000 draws describe
sensitivity to the field mix. They do not capture machine-to-machine
or run-to-run variation.

## Records and reproduction

The [Apple](pool_m5.csv), [Intel](pool_i9.csv) and [AMD](pool_ryzen.csv)
records contain all timings, selected layouts and digests. The separate
[peak RSS measurements](pool_rss.csv) come from fresh processes.
Run `python exp/pool_trial.py` with Python 3.11 or newer for the
[offline checks and summary](../exp/pool_trial.py).

For new measurements, follow the [selection input preparation](selection.md#records-and-reproduction)
to populate `.venv/selection/{dev,transfer,confirm}` on each host.
Use a release test binary from this revision. Set `chip` to `m5`,
`i9` or `ryzen`. The memory probe requires the system time utility.

```sh
binary=$(cargo test --locked --release --lib --manifest-path rust/neve-decode/Cargo.toml --no-run --message-format=json | python -c '
import json, sys
print(next(r["executable"] for r in map(json.loads, sys.stdin)
           if r.get("executable") and r["target"]["name"] == "neve_decode"))
')
python exp/pool_trial.py --inputs .venv/selection --work .venv/pool --measure "$binary" --chip "$chip"
```

Bring the three host directories together under the work directory and
run `python exp/pool_trial.py --work .venv/pool --collect --results .venv/pool/reports`.
The timed runs used revision `776fa4c`. The subsequent peak probe
drops the temporary input byte buffer after loading the source values.
