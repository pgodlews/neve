"""Per-chunk totals of two or three profiles of the same variable/day.
Where mass correction worked in a profile, its chunk total equals the source's, so two such
profiles agree to float precision; a chunk total that stands apart is that profile's own error."""
import sys, numpy as np
def chunk_totals(dec):
    v = np.nan_to_num(dec.astype(np.float64), nan=0.0)
    Y, X = dec.shape[1:]
    ys = list(range(0, Y, 96)); xs = list(range(0, X, 96))
    return np.array([[v[:, y:y + 96, x:x + 96].sum() for x in xs] for y in ys]).ravel()
def analyse(tots, truth=None, tol=2e-6):
    names = list(tots); G = sum(tots[names[0]])
    print("   global totals:", {n: round(float(t.sum()), 4) for n, t in tots.items()}, "| pairwise % diff:",
          {f"{a}-{b}": round(100 * float(tots[a].sum() - tots[b].sum()) / G, 5) for i, a in enumerate(names) for b in names[i + 1:]})
    if truth is not None:
        for n in names:
            e = tots[n] - truth
            exact = np.abs(e) <= tol * np.maximum(truth, 1e-12) + 1e-9
            print(f"   [truth known] {n}: mass err {100 * e.sum() / truth.sum():+.5f}% ; chunks exact {int(exact.sum())}/{int((truth > 0).sum())} ; surplus chunks {int((~exact & (e > 0)).sum())} carry {100 * e[e > 0].sum() / truth.sum():+.5f}% ; deficit chunks {int((~exact & (e < 0)).sum())} carry {100 * e[e < 0].sum() / truth.sum():+.5f}%")
    if len(names) == 2:
        a, b = names; d = tots[a] - tots[b]
        agree = np.abs(d) <= tol * np.maximum(tots[b], 1e-12) + 1e-9
        act = (tots[a] > 0) | (tots[b] > 0)
        print(f"   chunks with rain {int(act.sum())}; agree to float precision {int((agree & act).sum())}; {a} higher in {int((~agree & (d > 0)).sum())} chunks by {100 * d[d > 0].sum() / G:+.5f}% of the global total; {b} higher in {int((~agree & (d < 0)).sum())} by {100 * -d[d < 0].sum() / G:+.5f}%")
    else:
        T = np.stack([tots[n] for n in names]); act = T.max(axis=0) > 0
        scale = tol * np.maximum(T.max(axis=0), 1e-12) + 1e-9
        ref = np.full(T.shape[1], np.nan)
        for i in range(3):
            for j in range(i + 1, 3):
                m = np.isnan(ref) & (np.abs(T[i] - T[j]) <= scale)
                ref[m] = 0.5 * (T[i] + T[j])[m]
        und = np.isnan(ref) & act
        print(f"   chunks with rain {int(act.sum())}; at least two profiles agree to float precision in {int((~np.isnan(ref) & act).sum())}; undetermined {int(und.sum())} (spread there {100 * (T.max(axis=0) - T.min(axis=0))[und].sum() / G:.5f}% of global total)")
        for k, n in enumerate(names):
            e = np.where(np.isnan(ref), 0, T[k] - ref); off = np.abs(e) > scale
            print(f"   {n}: stands apart in {int(off.sum())} chunks: surplus {100 * e[e > 0].sum() / G:+.5f}%  deficit {100 * e[e < 0].sum() / G:+.5f}% of the global total")
if __name__ == "__main__":
    D, var, tag = sys.argv[1:4]; profs = sys.argv[4].split(",")
    print(f"published {var} {tag}:")
    analyse({p: chunk_totals(np.load(f"{D}/pub_{var}_{p}_{tag}.npz")["dec"]) for p in profs})
    # largest single-chunk disagreements (relative to the chunk's own total)
    tots = {p: chunk_totals(np.load(f"{D}/pub_{var}_{p}_{tag}.npz")["dec"]) for p in profs}
    nx = len(range(0, 3600, 96))
    a, b = profs[0], profs[-1]
    d = tots[a] - tots[b]; G = tots[b].sum()
    big = tots[b] > 1e-4 * G          # chunks holding at least 0.01% of the global total
    rel = np.where(big, d / np.maximum(tots[b], 1e-30), 0)
    for i in np.argsort(-np.abs(rel))[:4]:
        print(f"   chunk lat {90 - 0.1 * 96 * (i // nx):.1f} lon {0.1 * 96 * (i % nx):.1f}: {a} total {tots[a][i]:.4f}, {b} total {tots[b][i]:.4f}, {a}-{b} = {100 * rel[i]:+.2f}% of the chunk")
    r2 = rel[big]
    print(f"   chunks with >=0.01% of the global total: {int(big.sum())}; |{a}-{b}| > 1% of the chunk in {int((np.abs(r2) > 0.01).sum())}, > 5% in {int((np.abs(r2) > 0.05).sum())}")
