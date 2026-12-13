"""Draw per-case storage tails alongside aggregate read speedups."""
from pathlib import Path
import sys


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from figure import COLORS, INK
sys.path.insert(0, str(HERE.parent/"exp"))
from adaptive_summary import CHIPS, JOINT, metrics, reports

POLICIES = (("fixed8", "Up to 8 groups, rANS", COLORS[1]),
            ("quick", "Sampled", "#705399"),
            ("bounded", "Capped at 8%", COLORS[0]))


def figure(data):
    rows = data["m5"]
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="480" '
           'viewBox="0 0 1000 480" role="img" aria-labelledby="title desc">',
           '<title id="title">Storage growth and decoding speed across 60 cases</title>',
           '<desc id="desc">The capped policy keeps every array within 8 percent growth. '
           'Fixed eight-group rANS reads fastest but exceeds 8 percent on 25 arrays.</desc>',
           '<rect width="1000" height="480" fill="white"/>',
           '<g font-family="Arial,Helvetica,sans-serif">']

    def text(x, y, label, color=INK, size=16, bold=400, anchor="start"):
        svg.append(f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" '
                   f'font-weight="{bold}" text-anchor="{anchor}">{label}</text>')

    def bar(x, y, width, color):
        svg.append(f'<rect x="{x}" y="{y}" width="{width:.1f}" height="13" fill="{color}"/>')

    text(25, 37, "Faster reads can cost much more on individual arrays", size=26, bold=700)
    for x, (_, name, color) in zip((26, 263, 421), POLICIES, strict=True):
        bar(x, 60, 19, color)
        text(x+28, 72, name)
    text(25, 114, "Storage growth per array", size=19, bold=700)
    text(528, 114, "Read speedup across the full set", size=19, bold=700)
    for pct in (0, 20, 40, 60, 80):
        y = 349-pct*2.6
        text(68, y+5, f"{pct}%", anchor="end")
        svg.append(f'<path d="M77 {y} H470" stroke="#d8e0e3"/>')
    for rank in (1, 15, 30, 45, 60):
        text(77+(rank-1)*6.66, 406, rank, anchor="middle")
    text(274, 426, "Cases ranked separately, largest growth first", size=15, anchor="middle")
    for profile, _, color in POLICIES:
        growth = sorted((100*(r["sizes"][r["chosen"][profile]]/r["sizes"][JOINT]-1)
                         for r in rows), reverse=True)
        points = " ".join(f"{77+i*6.66:.1f},{349-g*2.6:.1f}" for i, g in enumerate(growth))
        svg.append(f'<polyline points="{points}" stroke="{color}" stroke-width="3" fill="none"/>')
    svg.append(f'<path d="M77 328.2 H470" stroke="{INK}" stroke-dasharray="5 4"/>')
    text(470, 319, "8% cap", anchor="end")
    for j, chip in enumerate(CHIPS):
        y = 151+87*j
        text(528, y+31, ("M5 Max", "Core i9", "Ryzen 7")[j], bold=700)
        for i, (p, _, color) in enumerate(POLICIES):
            ratio = metrics(data[chip], p)["speed"]
            bar(613, y+21*i, 30*ratio, color)
            text(round(621+30*ratio), y+21*i+12, f"{ratio:.2f}×", color, bold=700)
    text(25, 460, "Relative to one range-coded stack  ·  20 fields at three tolerances  ·  Up to eight workers",
         color="#405962")
    return "\n".join(svg+["</g>", "</svg>", ""])


if __name__ == "__main__":
    (HERE/"adaptive.svg").write_text(figure(reports()), encoding="utf-8")
