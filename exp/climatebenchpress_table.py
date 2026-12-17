"""Markdown tables from a ClimateBenchPress run (metrics/all_results.csv, written by the
benchmark's concatenate_metrics script; see climatebenchpress_neve.py).

usage: python exp/climatebenchpress_table.py ALL_RESULTS_CSV DATASET [OUT_MD]
"""
import sys

import pandas as pd

RATIO = "Compression Ratio [raw B / enc B]"
BOUND = "Satisfies Bound (Passed)"
ENC, DEC = "Encode Throughput [raw B / s]", "Decode Throughput [raw B / s]"
OURS = ("neve", "neve-2d")


def table(d, value, fmt, variables):
    rows = []
    for c, g in d.groupby("Compressor", sort=False):
        g = g.set_index("Variable")
        rows.append([c] + [fmt(g.loc[v]) if v in g.index else "-" for v in variables])
    head = "| Compressor | " + " | ".join(variables) + " |\n|---|" + "---:|" * len(variables)
    return head + "\n" + "\n".join("| " + " | ".join(r) + " |" for r in rows)


def main(path, dataset, out=None):
    d = pd.read_csv(path)
    d = d[d.Dataset == dataset].copy()
    variables = sorted(d.Variable.unique())
    # A safeguarded compressor whose inner compressor already kept every bound stores the
    # same bytes plus a few: leave those rows out and say so.
    names, same = set(d.Compressor), []
    key = ["Error Bound", "Variable"]
    for c in sorted(n for n in names if n.startswith("safeguarded-")):
        for base in (c.removeprefix("safeguarded-") + suffix for suffix in ("", "-conservative-rel", "-conservative-abs")):
            a, b = d[d.Compressor == c].sort_values(key), d[d.Compressor == base].sort_values(key)
            if len(a) == len(b) > 0 and b[BOUND].astype(bool).all() and (
                    abs(a[RATIO].to_numpy() / b[RATIO].to_numpy() - 1) < 1e-3).all():
                same.append(c)
    d = d[~d.Compressor.isin(same)]
    lines = [f"# ClimateBenchPress: {dataset}", "",
             "Compression ratio = bytes of the input array / encoded bytes. A ratio in ~~strike-through~~ "
             "did not keep the pointwise bound at every point (share of points over the bound in brackets).", ""]
    if same:
        lines += ["Left out, same sizes as the compressor they wrap (which kept every bound): " + ", ".join(same) + ".", ""]
    for lvl in ("low", "mid", "high"):
        s = d[d["Error Bound Name"] == lvl]
        if s.empty:
            continue
        order = s.groupby("Compressor")[RATIO].apply(lambda r: r.prod() ** (1 / len(r))).sort_values(ascending=False)
        s = s.set_index("Compressor").loc[order.index].reset_index()

        def ratio(r):
            if bool(r[BOUND]):
                return f"{r[RATIO]:.2f}"
            return f"~~{r[RATIO]:.2f}~~ ({100 * r['Satisfies Bound (Value)']:.2g} %)"

        lines += [f"## {lvl} bound: {s['Error Bound'].iloc[0]}", "", table(s, RATIO, ratio, variables), ""]
        ok = s[s[BOUND].astype(bool) & ~s.Compressor.isin(OURS)]
        best = ok.loc[ok.groupby("Variable")[RATIO].idxmax()].set_index("Variable")
        for ours in OURS:
            o = s[s.Compressor == ours].set_index("Variable")
            if o.empty:
                continue
            lines.append(f"{ours} against the best other compressor that kept the bound: " + ", ".join(
                f"{v} {o.loc[v, RATIO] / best.loc[v, RATIO]:.2f}x ({best.loc[v, 'Compressor']})"
                for v in variables if v in best.index) + ".")
        lines.append("")
    mid = d[d["Error Bound Name"] == "mid"]
    if not mid.empty:
        t = mid.groupby("Compressor")[[ENC, DEC, "MAE", "PSNR", "DSSIM"]].mean()
        lines += ["## Speed and average error at the mid bound (mean over variables)", "",
                  "Throughput in MB of input per second, wall clock, one process; the baselines run as "
                  "WebAssembly builds (the benchmark's choice, slower than native), Névé as native code.", "",
                  "| Compressor | encode MB/s | decode MB/s | PSNR dB | DSSIM |", "|---|---:|---:|---:|---:|"]
        for c, r in t.sort_values(ENC, ascending=False).iterrows():
            lines.append(f"| {c} | {r[ENC] / 1e6:.0f} | {r[DEC] / 1e6:.0f} | {r['PSNR']:.1f} | {r['DSSIM']:.4f} |")
        lines.append("")
    text = "\n".join(lines)
    if out:
        open(out, "w").write(text)
    print(text)


if __name__ == "__main__":
    main(*sys.argv[1:4])
