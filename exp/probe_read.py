"""How fast can this machine read ARCO-ERA5? Three measurements:
  raw   - compressed chunk objects straight from GCS, N threads (network only)
  full  - one day of each of the 18 variables through build.Source (network + decompress)
  enc   - encode + verify one day of t2m at tier 2 (CPU only), per process
usage: python exp/probe_read.py raw|full|enc [threads...]"""
import sys, time, os, concurrent.futures as cf
sys.path.insert(0, "src")
import numpy as np

STORE = "gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3"


def raw(threads):
    import gcsfs
    fs = gcsfs.GCSFileSystem(token="anon")
    arr = f"{STORE}/2m_temperature"          # zarr v2 layout: one blosc-lz4 chunk per hour, key "<hour>.0.0"
    # hour index for 2000-01-01T00 counted from 1900-01-01T00
    t0 = int((np.datetime64("2000-01-01T00") - np.datetime64("1900-01-01T00")) / np.timedelta64(1, "h"))
    for n in threads:
        keys = [f"{arr}/{t0 + i}.0.0" for i in range(n * 8)]
        t = time.time()
        with cf.ThreadPoolExecutor(n) as ex:
            sizes = list(ex.map(lambda k: len(fs.cat(k)), keys))
        dt = time.time() - t
        print(f"raw  threads={n:3d}: {len(keys)} chunks, {sum(sizes)/1e6:.0f} MB in {dt:.1f}s "
              f"= {sum(sizes)/1e6/dt:.0f} MB/s compressed ({np.mean(sizes)/1e6:.1f} MB/chunk)", flush=True)
        t0 += len(keys)


def full(threads):
    from neve.build import Source, ARCO
    src = Source()
    for i, n in enumerate(threads):
        date = f"2001-0{i + 1}-15"
        t = time.time()
        with cf.ThreadPoolExecutor(n) as ex:
            arrs = list(ex.map(lambda v: src.day(v, date), ARCO))
        dt = time.time() - t
        mb = sum(a.nbytes for a in arrs) / 1e6
        print(f"full threads={n:3d}: 18 vars x 24 h = {mb:.0f} MB float32 in {dt:.1f}s = {mb/dt:.0f} MB/s "
              f"-> one month in {31*dt/60:.1f} min", flush=True)


def enc(_):
    from neve.build import Source, encode_day
    x = Source().day("t2m", "2001-01-15")
    t = time.time(); r = encode_day("t2m", x, (2,)); dt = time.time() - t
    print(f"enc  one day t2m tier 2 (256 tiles, encode+decode+verify): {dt:.1f}s on one core, "
          f"{r[2]['bytes']/1e6:.1f} MB -> 18 vars x 31 days = {18*31*dt/3600:.1f} core-hours/month", flush=True)


if __name__ == "__main__":
    mode = sys.argv[1]
    th = [int(a) for a in sys.argv[2:]] or [8, 32, 64]
    {"raw": raw, "full": full, "enc": enc}[mode](th)
