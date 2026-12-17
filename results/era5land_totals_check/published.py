"""Published ERA5-Land tp packs (built from ECMWF ARCO): one global day at fine/standard/compact.
Fetches the raw base+detail blobs, reads each chunk's EWD2 `c`, decodes the inner values too
(so cells set to c are known), and saves arrays for comparison."""
import sys, time, numpy as np
from concurrent.futures import ThreadPoolExecutor
from neve.cloudpack import CloudPack, _chunk_bounds
from neve import wetdry, progressive as prog
ym, day, outdir = sys.argv[1], int(sys.argv[2]), sys.argv[3]
var = sys.argv[4] if len(sys.argv) > 4 else "tp"
profs = sys.argv[5].split(",") if len(sys.argv) > 5 else ["fine", "standard", "compact"]
for prof in profs:
    t0 = time.time()
    pk = CloudPack(f"hf://datasets/pgodlews/neve-era5-land/{prof}/{var}/{var}_{ym}.nvpk", backend="numba")
    T, Y, X = pk.shape
    sl = [slice((day - 1) * 24, day * 24), slice(0, Y), slice(0, X)]
    coords = [c for c in pk._touched_chunks(sl) if int(pk.index[c]["base_length"]) > 0]
    ranges = []
    for c in coords:
        bo, bl = int(pk.index[c]["base_offset"]), int(pk.index[c]["base_length"])
        do, dl = int(pk.index[c]["detail_offset"]), int(pk.index[c]["detail_length"])
        ranges += [(pk.data0 + bo, pk.data0 + bo + bl), (pk.data0 + do, pk.data0 + do + dl)]
    blobs = [bytes(v) for v in pk._fetch(ranges)]
    nbytes = sum(map(len, blobs))
    dec = np.full((24, Y, X), np.nan, np.float32); inner = np.full((24, Y, X), np.nan, np.float32); cmap = np.full((24, Y, X), np.nan, np.float32)
    def one(i):
        c = coords[i]; bb, db = blobs[2 * i], blobs[2 * i + 1]
        _, _, _, _, ib = wetdry._parse_ewd2(bb)
        cc, dry_below, nm, nb, idt = wetdry._parse_ewd2(db)
        yi = prog.decode_full(ib, idt, check=True)
        yf = wetdry._apply_ewd2_post(yi, cc, nm, nb)
        it, iy, ix = c
        y0, y1 = _chunk_bounds(Y, 96, iy); x0, x1 = _chunk_bounds(X, 96, ix)
        dec[:, y0:y1, x0:x1] = yf; inner[:, y0:y1, x0:x1] = yi; cmap[:, y0:y1, x0:x1] = cc
    with ThreadPoolExecutor(8) as p:
        list(p.map(one, range(len(coords))))
    np.savez(f"{outdir}/pub_{var}_{prof}_{ym}-{day:02d}.npz", dec=dec, inner=inner, cmap=cmap)
    print(prof, "chunks", len(coords), "bytes", nbytes, "secs", round(time.time() - t0, 1), flush=True)
