"""Render the grouped-read figure from committed timings using the standard library."""
import csv
from pathlib import Path
from xml.sax.saxutils import escape

HERE = Path(__file__).resolve().parent
COLORS = ("#115B70", "#AE481C")
INK = "#162F39"


def series(rows, extra):
    def totals(layout, workers):
        subset = [r for r in rows if r["layout"] == layout and int(r["threads"]) == workers
                  and (r["source"] in ("roms", "f3")) == extra]
        if len(subset) != (4 if extra else 16):
            raise ValueError("incomplete split benchmark")
        return (sum(int(r["nbytes"]) for r in subset), sum(float(r["decode_ns"]) for r in subset))

    size, time = totals("auto", 8)
    for mode, n in (("split2", 2), ("split4", 4), ("split8", 8), ("slices", 8)):
        current, elapsed = totals(mode, n)
        yield time/elapsed, 100*(current/size-1)


def figure(rows):
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="450" viewBox="0 0 1000 450" '
           'role="img" aria-labelledby="title desc">',
           '<title id="title">Read throughput and storage cost by layout</title>',
           '<desc id="desc">Four groups increased read throughput about 3.6 times on both sets. '
           'Eight groups approached the speed of individual planes at lower storage cost.</desc>',
           '<rect width="1000" height="450" fill="white"/>',
           '<g font-family="Arial,Helvetica,sans-serif" font-size="17">']

    def label(x, y, text, color=INK, weight=400, size=17):
        svg.append(f'<text x="{x}" y="{y}" fill="{color}" font-weight="{weight}" '
                   f'font-size="{size}">{escape(text)}</text>')

    def bar(x, y, width, color):
        svg.append(f'<rect x="{x}" y="{y}" width="{width:.2f}" height="15" fill="{color}"/>')

    label(24, 35, "Parallel reads of a single volume", weight=700, size=26)
    for j, (x, name) in enumerate(((24, "16 fields from the independent study"), (437, "4 ROMS and F3 volumes"))):
        bar(x, 58, 20, COLORS[j])
        label(x+30, 72, name)
    label(24, 115, "Layout", weight=700)
    label(195, 115, "Read throughput relative to auto", weight=700)
    label(603, 115, "Additional bytes relative to auto", weight=700)
    data = [list(series(rows, extra)) for extra in (False, True)]
    for i, name in enumerate(("2 groups", "4 groups", "8 groups", "Individual planes")):
        y = 138 + i*67
        svg.append(f'<path d="M24 {y-12} H976" stroke="#D8E0E3"/>')
        label(24, y+24, name)
        for j, color in enumerate(COLORS):
            rate, overhead = data[j][i]
            for x, width, value in ((195, 47*rate, f"{rate:.2f}×"),
                                    (603, 5.8*overhead, f"{overhead:.2f}%")):
                bar(x, y+j*22, width, color)
                label(round(x+width)+9, y+j*22+14, value, color, 700)
    label(24, 425, "Apple M5 Max  ·  0.1% of range  ·  Up to one worker per group, eight for auto and individual planes",
          color="#405962", size=16)
    return "\n".join(svg+["</g>", "</svg>", ""])


if __name__ == "__main__":
    with (HERE.parent/"results"/"split.csv").open() as f:
        (HERE/"grouped-reads.svg").write_text(figure(list(csv.DictReader(f))), encoding="utf-8")
