"""Run the neve-mcp showcase examples end to end over MCP (stdio), against the live
Hugging Face dataset, and record what each call cost.

    python examples/run_mcp_examples.py [--only katrina,gulfstream] [--server neve-mcp]

Each example is a list of tool calls an assistant would make for the prompt. Results go
to examples/results.json; a few small pictures to examples/img/. Pictures and
animations of every call stay in NEVE_MCP_OUT (default ~/.cache/neve-mcp/out).
Climatology costs are measured cold: point NEVE_MCP_CACHE at an empty folder.
"""
import argparse
import asyncio
import base64
import json
import os
import pathlib
import shutil
import sys
import time

HERE = pathlib.Path(__file__).parent

EXAMPLES = {
    "katrina": {
        "prompt": "Show me how Hurricane Katrina evolved, 24-30 August 2005.",
        "calls": [
            ("list_coverage", {}),
            ("storm_track", {"start": "2005-08-24", "end": "2005-08-30", "bbox": [-98, 18, -72, 38]}),
            ("animate", {"var": "i10fg", "start": "2005-08-24", "end": "2005-08-30",
                         "bbox": [-98, 18, -72, 38], "step": "hourly"}),
        ],
        "keep": {1: ["katrina-pressure.png", "katrina-track.png"], 2: ["katrina-gust-strip.png"]},
    },
    "gulfstream": {
        "prompt": "Show the Gulf Stream off the US east coast: day by day through 2010, "
                  "and month by month over several years.",
        "calls": [
            ("animate", {"var": "sst", "start": "2010-01-01", "end": "2010-12-31",
                         "bbox": [-82, 25, -55, 45], "step": "daily", "hour": 12, "max_frames": 400}),
            ("animate", {"var": "sst", "start": "2008-01-01", "end": "2014-12-31",
                         "bbox": [-82, 25, -55, 45], "step": "monthly"}),
        ],
        "keep": {1: ["gulfstream-monthly-strip.png"]},
    },
    "heatwave2003": {
        "prompt": "How hot was the 2003 European heatwave in Paris, and how unusual was "
                  "August 2003 compared with 1979-2002?",
        "calls": [
            ("timeseries", {"var": "t2m", "lat": 48.86, "lon": 2.35, "start": "2003-07-25",
                            "end": "2003-08-20", "step": "hourly"}),
            ("anomaly", {"var": "t2m", "period_start": "2003-08-01", "period_end": "2003-08-31",
                         "reference_years": "1979-2002", "lat": 48.86, "lon": 2.35}),
            ("anomaly", {"var": "t2m", "period_start": "2003-08-01", "period_end": "2003-08-31",
                         "reference_years": "1979-2002", "bbox": [-10, 36, 25, 56]}),
            ("anomaly", {"var": "t2m", "period_start": "2003-08-01", "period_end": "2003-08-31",
                         "reference_years": "1979-2002", "bbox": [-10, 36, 25, 56]}),
        ],
        "keep": {2: ["europe-t2m-anomaly-aug2003.png"]},
        "notes": {3: "same call again: reference years from the local cache"},
    },
    "greatstorm1987": {
        "prompt": "Show the Great Storm of 15-16 October 1987 over southern England and the Channel.",
        "calls": [
            ("field_map", {"var": "msl", "time": "1987-10-16T03", "bbox": [-12, 43, 10, 58]}),
            ("animate", {"var": "i10fg", "start": "1987-10-15T12", "end": "1987-10-16T12",
                         "bbox": [-12, 43, 10, 58], "step": "hourly"}),
            ("storm_track", {"start": "1987-10-15T12", "end": "1987-10-16T18", "bbox": [-15, 40, 15, 62]}),
        ],
        "keep": {0: ["greatstorm-msl.png"]},
    },
    "atmospheric_river": {
        "prompt": "Show the atmospheric river that hit California around 7-10 February 2017.",
        "calls": [
            ("animate", {"var": "tcwv", "start": "2017-02-05", "end": "2017-02-11",
                         "bbox": [-175, 10, -110, 50], "step": "3h"}),
        ],
        "keep": {0: ["ar-tcwv-strip.png"]},
    },
    "northsea_energy": {
        "prompt": "Find a low-wind, low-sun winter week in the North Sea before 2017 "
                  "(wind at 100 m and solar radiation).",
        "calls": [
            ("timeseries", {"var": "ws100", "lat": 54.75, "lon": 2.0, "start": "2015-11-01",
                            "end": "2016-02-29", "step": "daily_mean"}),
            ("timeseries", {"var": "ssrd", "lat": 54.75, "lon": 2.0, "start": "2015-11-01",
                            "end": "2016-02-29", "step": "daily_mean"}),
            ("animate", {"var": "ws100", "start": "@calm_start", "end": "@calm_end",
                         "bbox": [-5, 50, 12, 62], "step": "daily_mean"}),
        ],
    },
    "tornado2011": {
        "prompt": "What did the atmosphere look like over the US Plains during the 27 April "
                  "2011 tornado outbreak?",
        "calls": [
            ("field_map", {"var": "cape", "time": "2011-04-27T21", "bbox": [-105, 25, -78, 45]}),
            ("animate", {"var": "cape", "start": "2011-04-27T06", "end": "2011-04-28T06",
                         "bbox": [-105, 25, -78, 45], "step": "hourly"}),
        ],
    },
    "elnino1997": {
        "prompt": "How strong was the 1997-98 El Niño in sea-surface temperature, against 1979-1996?",
        "calls": [
            ("anomaly", {"var": "sst", "period_start": "1997-12-01", "period_end": "1997-12-31",
                         "reference_years": "1979-1996", "bbox": [140, -20, -80, 20], "day_stride": 3}),
            ("anomaly", {"var": "sst", "period_start": "1997-12-01", "period_end": "1997-12-31",
                         "reference_years": "1979-1996", "bbox": [-170, -5, -120, 5], "day_stride": 3}),
        ],
        "keep": {0: ["elnino-sst-anomaly-dec1997.png"]},
    },
}


def dark_calm_week(wind, sun):
    """Among the 7-day windows whose mean sun is below the season's, the one with the lowest
    mean wind at 100 m: a low-wind AND low-sun week. Returns (start, end, wind mean, sun
    mean, season wind mean, season sun mean)."""
    w = [r["value"] for r in wind["values"]]
    s = [r["display"] for r in sun["values"]]
    t = [r["time"][:10] for r in wind["values"]]
    mw, ms = sum(w) / len(w), sum(s) / len(s)
    dark = [i for i in range(len(w) - 6) if sum(s[i:i + 7]) / 7 < ms]
    i = min(dark, key=lambda i: sum(w[i:i + 7]))
    return t[i], t[i + 6], sum(w[i:i + 7]) / 7, sum(s[i:i + 7]) / 7, mw, ms


async def run(names, server):
    import mcp
    params = mcp.StdioServerParameters(command=server[0], args=server[1:], env=dict(os.environ))
    out = {}
    (HERE / "img").mkdir(exist_ok=True)
    async with mcp.Client(params) as c:
        for name in names:
            ex = EXAMPLES[name]
            print(f"== {name}: {ex['prompt']}", flush=True)
            rec = {"prompt": ex["prompt"], "calls": []}
            ctx = {}
            for k, (tool, args) in enumerate(ex["calls"]):
                args = {a: ctx.get(v[1:], v) if isinstance(v, str) and v.startswith("@") else v
                        for a, v in args.items()}
                t0 = time.perf_counter()
                res = await c.call_tool(tool, args, read_timeout_seconds=3600)
                client_s = time.perf_counter() - t0
                if res.is_error:
                    text = res.content[0].text if res.content else "?"
                    print(f"  {tool}: ERROR {text[:300]}", flush=True)
                    rec["calls"].append({"tool": tool, "args": args, "error": text})
                    continue
                body = json.loads(res.content[0].text)
                images = [x for x in res.content[1:] if x.type == "image"]
                for fname, img in zip(ex.get("keep", {}).get(k, []), images):
                    (HERE / "img" / fname).write_bytes(base64.b64decode(img.data))
                if name == "northsea_energy" and k == 0:
                    ctx["wind"] = body
                if name == "northsea_energy" and k == 1:
                    a_, b_, w, sn, mw, ms = dark_calm_week(ctx["wind"], body)
                    ctx.update(calm_start=a_, calm_end=b_)
                    body["calm_week"] = {"start": a_, "end": b_, "mean_ws100_ms": round(w, 2),
                                         "season_mean_ws100_ms": round(mw, 2), "mean_ssrd_wm2": round(sn, 1),
                                         "season_mean_ssrd_wm2": round(ms, 1)}
                print(f"  {tool}: {body['summary'][:400]}\n    cost: {body['cost_text']} (client saw {client_s:.1f} s)",
                      flush=True)
                rec["calls"].append({"tool": tool, "args": args, "summary": body["summary"], "cost": body["cost"],
                                     "client_s": round(client_s, 2), "files": [pathlib.Path(f).name for f in body.get("files", [])],
                                     **({"note": ex["notes"][k]} if k in ex.get("notes", {}) else {}),
                                     **({"calm_week": body["calm_week"]} if "calm_week" in body else {})})
            out[name] = rec
    return out


def table(results):
    """Markdown table of the measured costs in results.json."""
    lines = ["| example | call | MB fetched | requests | tile-days | tool wall s | seen by client s |",
             "|---|---|--:|--:|--:|--:|--:|"]
    for name, rec in results.items():
        for c in rec["calls"]:
            if "error" in c:
                lines.append(f"| {name} | `{c['tool']}` | error | | | | |")
                continue
            k = c["cost"]
            a = c["args"]
            what = a.get("var", "") + (f" {a['step']}" if "step" in a else "")
            note = " (cached)" if k.get("cache_hit") else ""
            lines.append(f"| {name} | `{c['tool']}` {what}{note} | {k['mb_fetched']:.2f} | {k['requests']} | "
                         f"{k['blobs_decoded']} | {k['wall_s']:.1f} | {c['client_s']:.1f} |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", action="store_true", help="print the cost table of results.json and exit")
    ap.add_argument("--only", default=",".join(EXAMPLES))
    ap.add_argument("--server", default=shutil.which("neve-mcp") or f"{sys.executable} -m neve.mcp.server")
    a = ap.parse_args()
    if a.table:
        print(table(json.loads((HERE / "results.json").read_text())))
        return
    names = [n for n in a.only.split(",") if n]
    res = asyncio.run(run(names, a.server.split()))
    path = HERE / "results.json"
    old = json.loads(path.read_text()) if path.exists() else {}
    old.update(res)
    path.write_text(json.dumps(old, indent=1, default=str) + "\n")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
