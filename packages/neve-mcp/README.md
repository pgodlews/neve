<!-- mcp-name: io.github.pgodlews/neve-mcp -->

# neve-mcp

An [MCP](https://modelcontextprotocol.io) server (stdio) that lets AI assistants query, map,
animate, and analyse hourly 0.25° global ERA5 surface weather and climate reanalysis (1979
onward) straight from the [`pgodlews/neve-era5`](https://huggingface.co/datasets/pgodlews/neve-era5)
dataset on Hugging Face.

Only the 16×16-tile × day pieces a question needs are downloaded via HTTP range requests and
decoded with the multi-threaded Rust decoder (`neve-rs`). Every value carries a guaranteed
error bound against ERA5, and every tool reports its measured cost (bytes and requests to
Hugging Face, wall time, and decode time).

## Quickstart

Run directly with [`uvx`](https://docs.astral.sh/uv/) (recommended, no permanent install):

```bash
uvx neve-mcp
```

Or install with `pip`:

```bash
pip install neve-mcp
```

### Claude Code

```bash
claude mcp add neve-mcp -- uvx neve-mcp
```

### Claude Desktop / Cursor / VS Code / MCP clients

```json
{
  "mcpServers": {
    "neve-mcp": {
      "command": "uvx",
      "args": ["neve-mcp"],
      "env": {
        "NEVE_MCP_OUT": "/path/for/pictures"
      }
    }
  }
}
```

## Tools

| Tool | What it returns |
|---|---|
| `list_coverage` | Published months, variables per profile (`standard`, `fine`, `compact`), units, error bounds, and provisional ERA5T range |
| `timeseries` | Values at the nearest 0.25° grid point with ±error bound, chart PNG, and CSV |
| `region_series` | Area-weighted (cos latitude) mean, min, and max of a bounding box over time; chart PNG and CSV |
| `field_map` | PNG map of one hour, or with `end` and `reduce` (`mean`, `min`, `max`) a single reduced map of a period |
| `animate` | GIF (or MP4 with `ffmpeg`) plus a 6-frame strip that always keeps the global min/max frames |
| `storm_track` | Hourly `msl` minimum and nearby max 10 m gust (`i10fg`): CSV table, pressure/gust curve, and track map |
| `climatology` | Reference mean over the same calendar window across reference years (cached on disk) |
| `anomaly` | Period mean minus reference climatology (map for a box, rank/bars for a point; cached on disk) |

Pass `provisional=true` to `timeseries`, `region_series`, `field_map`, `animate`, `storm_track`,
or `anomaly` to read recent months available only as provisional ERA5T (`list_coverage` reports
the available range).

## Configuration (environment variables)

| Variable | Default | Purpose |
|---|---|---|
| `HF_TOKEN` | *(unset)* | Optional Hugging Face token for higher rate limits |
| `NEVE_MCP_OUT` | `~/.cache/neve-mcp/out` | Directory for generated PNGs, GIFs/MP4s, and CSVs |
| `NEVE_MCP_CACHE` | `~/.cache/neve-mcp` | Directory for cached reference-year climatologies |
| `NEVE_ROOT` | *(Hugging Face)* | Local Névé dataset directory (or fsspec URL) instead of Hugging Face |
| `NEVE_MCP_MAX_TILE_DAYS` | `50000` | Pre-read cap on tile-days per call |
| `NEVE_MCP_MAX_MB` | `1000` | Pre-read cap on estimated download size (MB) |
| `NEVE_MCP_MAX_MEMORY_MB` | `1024` | Pre-read cap on estimated memory usage (MB) |
| `NEVE_MCP_MAX_FRAMES` | `500` | Cap on animation frames |

Every tool validates inputs and checks its cost estimate against these caps before downloading
anything.

## Limits & attribution

* Values are ERA5 reanalysis (0.25°, hourly) within the stated error bound, not direct
  observations or forecasts. At 0.25°, hurricane cores are under-resolved and tornadoes /
  single thunderstorms are not resolved; ERA5 SST is a daily analysis.
* Data attribution: Névé ERA5 (CC BY 4.0). Contains modified Copernicus Climate Change Service
  information.

## Links

* Source code & documentation: [github.com/pgodlews/neve](https://github.com/pgodlews/neve)
* Dataset on Hugging Face: [huggingface.co/datasets/pgodlews/neve-era5](https://huggingface.co/datasets/pgodlews/neve-era5)
* Browser map (no install): [pgodlews.github.io/neve/map/](https://pgodlews.github.io/neve/map/)
* Worked examples with measured costs: [examples/README.md](https://github.com/pgodlews/neve/blob/main/examples/README.md)
* Agent skill: [skills/neve-era5/SKILL.md](https://github.com/pgodlews/neve/blob/main/skills/neve-era5/SKILL.md)
