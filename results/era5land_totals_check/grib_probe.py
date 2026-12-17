"""Read-only: index the partly downloaded CDS ERA5-Land GRIB and extract one day of ro/sro/smlt
accumulations (valid 2023-05-01 01:00 .. 2023-05-02 00:00), de-accumulate as the pipeline does."""
import sys, pathlib, numpy as np, eccodes
from neve import era5land
path, outdir = sys.argv[1], sys.argv[2]
want = {"ro", "sro", "smlt", "sf", "tp"}
idx = {}
n = 0
with open(path, "rb") as f:
    while True:
        off = f.tell()
        try:
            gid = eccodes.codes_grib_new_from_file(f, headers_only=True)
        except Exception as e:
            print("stop at", off, repr(e)[:80]); break
        if gid is None: break
        try:
            sn = eccodes.codes_get(gid, "shortName"); vd = eccodes.codes_get(gid, "validityDate"); vt = eccodes.codes_get(gid, "validityTime"); st = eccodes.codes_get(gid, "step")
            ln = eccodes.codes_get(gid, "totalLength")
        finally:
            eccodes.codes_release(gid)
        n += 1
        idx.setdefault(sn, []).append((int(vd) * 10000 + int(vt), int(st), off, int(ln)))
size = pathlib.Path(path).stat().st_size
print("messages", n, {k: len(v) for k, v in idx.items()})
for sn in sorted(want & set(idx)):
    ent = sorted(e for e in idx[sn] if e[2] + e[3] <= size)
    print(sn, "first", ent[0][:2], "last", ent[-1][:2])
    sel = [e for e in ent if 202305010100 <= e[0] <= 202305020000]
    if len(sel) != 24: print("  not a whole day:", len(sel)); continue
    arr = np.empty((24, 1801, 3600), np.float32)
    with open(path, "rb") as f:
        for i, e in enumerate(sel):
            f.seek(e[2]); gid = eccodes.codes_grib_new_from_file(f)
            try:
                eccodes.codes_set(gid, "missingValue", 9999.0)
                v = eccodes.codes_get_values(gid).reshape(1801, 3600)
                if i == 0:
                    print("  bitsPerValue", eccodes.codes_get(gid, "bitsPerValue"), "binaryScale", eccodes.codes_get(gid, "binaryScaleFactor"), "decimalScale", eccodes.codes_get(gid, "decimalScaleFactor"), "packing", eccodes.codes_get(gid, "packingType"), "steps", [s[1] for s in sel[:3]], "..", sel[-1][1])
            finally:
                eccodes.codes_release(gid)
            v = np.where(v == 9999.0, np.nan, v)
            arr[i] = v
    spec = era5land.VARIABLES[sn]
    inc = era5land.deaccumulate_hourly(arr, start_hour=1, nonneg=True, clip_threshold=float(spec.get("dry_below", 0.0)))
    np.save(f"{outdir}/cds_{sn}_2023-05-01.npy", inc)
    w = inc[np.isfinite(inc) & (inc > 1e-8)].astype(np.float64)
    print("  saved", inc.shape, "valid frac", float(np.isfinite(inc).mean()), "wet frac of valid", w.size / np.isfinite(inc).sum(), "wet quantiles 1,10,50,90,99:", np.percentile(w, [1, 10, 50, 90, 99]))
