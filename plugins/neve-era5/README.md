# Névé ERA5 plugin

Ask Claude about past weather and climate anywhere on Earth, hour by hour, from 1979 onward.
The plugin bundles the `neve-mcp` server and the `neve-era5` skill. Claude reads ERA5
reanalysis (ECMWF, 0.25°, about 28 km) from the open Névé dataset on Hugging Face
([`pgodlews/neve-era5`](https://huggingface.co/datasets/pgodlews/neve-era5)), downloading only
the tiles and days a question needs, and reports what each answer cost.

Examples:

- "Show how Hurricane Katrina evolved"
- "How warm was France in August 2003, and how unusual was it?"
- "Animate the Gulf Stream sea-surface temperature for a week"
- "Find a calm, dark winter week in the North Sea"

## Install

In Claude Code (2.1.275 or later):

```
/plugin install neve-era5 --marketplace pgodlews/neve
```

Or from a terminal:

```bash
claude plugin marketplace add pgodlews/neve
claude plugin install neve-era5@neve
```

## Tools

| Tool | What it does |
|---|---|
| `list_coverage` | Months, variables and profiles published, plus provisional ERA5T |
| `timeseries` | Hourly or reduced series at a point |
| `region_series` | Area-weighted series over a box |
| `field_map` | Map of one hour, or the mean, minimum or maximum of a period |
| `animate` | GIF or MP4 of a field over time |
| `storm_track` | Track a cyclone by its hourly pressure minimum |
| `climatology` | Mean over the same calendar window in each reference year |
| `anomaly` | How unusual a period was against the same window in reference years |

Every tool is read-only. Pictures and CSVs are written to `~/.cache/neve-mcp/out`
(change it with `NEVE_MCP_OUT`).

## Requirements

[`uv`](https://docs.astral.sh/uv/) on your `PATH` and Python 3.11 or newer. The server runs
from this plugin's `uv.lock` (packages `neve[mcp]` 0.5.0 from PyPI), so the first start
downloads its dependencies. No account or API key is needed; an optional `HF_TOKEN` raises
Hugging Face rate limits.

Works in Claude Code, and in Cowork when the session runs on your computer. The claude.ai web
chat cannot start local MCP servers, so there only the skill applies.

## Data and privacy

The server sends nothing about you anywhere. It makes anonymous read requests to Hugging Face
(`huggingface.co`, `*.hf.co`) for the dataset files a question needs, and writes outputs only
to your local cache folder. On first start `uv` downloads the locked packages from PyPI.

## Licence and links

Code: MIT ([LICENSE](LICENSE)). Data: ERA5 by ECMWF / Copernicus Climate Change Service,
Névé dataset CC BY 4.0.
Source and documentation: [github.com/pgodlews/neve](https://github.com/pgodlews/neve).
