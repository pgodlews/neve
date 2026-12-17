"""ZFP on a field with missing values: does it keep the bound where values exist?

ZFP's documentation does not support NaN in its lossy modes. This reads one day of
ERA5-Land rain from ECMWF's ARCO store, cuts Iberia and the western Mediterranean out of
it (24 x 256 x 200 values, 63 % missing), and codes the piece with zfpy in fixed-accuracy
mode at the three bounds the dataset publishes for rain. Run it on two machines and
compare: with zfpy 1.0.1 it was within the bound on arm64 macOS and over it on x86-64
Linux, and the two files differ in size.

usage:
  python exp/zfp_missing_values.py [crop.npy]     # writes the crop if the file is absent
"""
import datetime as dt, pathlib, platform, sys
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))


def crop(path):
    from neve import era5land_ingest as ing
    x = ing.ECMWFArcoSource(dl_threads=16).load_hours("tp", dt.datetime(1996, 4, 16, tzinfo=dt.timezone.utc), 24)
    np.save(path, x[:, 400:656, 3400:3600])


def main():
    import zfpy
    path = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "zfp_crop.npy")
    if not path.exists():
        crop(path)
    a = np.load(path)
    m = np.isnan(a)
    print(f"{platform.machine()} {platform.system()}, {a.shape}, {100 * m.mean():.1f} % missing")
    for tol in (5e-4, 1e-4, 1e-5):
        blob = zfpy.compress_numpy(np.ascontiguousarray(a), tolerance=tol)
        e = np.abs(zfpy.decompress_numpy(blob)[~m].astype(np.float64) - a[~m])
        print(f"  tolerance {tol:g}: {len(blob):,} bytes, worst error {e.max() / tol:.4g} x tolerance, "
              f"{int((e > tol).sum())} of {e.size} values over")


if __name__ == "__main__":
    main()
