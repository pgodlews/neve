# Névé globe

A WebGPU globe for replaying Névé weather data: a round Earth you can turn and zoom out
from until the Moon's orbit is in view, with the data draped over it, the Sun and the
Moon where they were at the replay time, and the measured cost of everything it reads.

It is a local tool. Nothing here is deployed; `web/map/` is untouched and still the
published 2D map.

## Run it

Online: <https://pgodlews.github.io/neve/globe/>, in a browser with WebGPU (current
Chrome, Edge or Safari; Firefox where WebGPU is enabled). Without WebGPU the page says
so and stops. Both datasets are public, so the page is static: it reads Hugging Face
directly (range requests to the Hub, then the CDN it redirects to) and needs no server
of its own. `.github/workflows/pages.yml` publishes it together with `web/map/`, from
which it imports two modules.

Locally, any static server over `web/` works, or the one in this folder:

```sh
python web/globe/serve.py            # from the repository root
```

then open the address it prints (`http://127.0.0.1:8765/globe/`). `serve.py` also
proxies read-only range requests to Hugging Face with the token stored on this machine
(`hf auth login`, needs `huggingface_hub`), which is what lets the page read a dataset
that is still private; a page cannot hold a token. The token goes to `huggingface.co`
only, is never logged and never reaches the browser; the server listens on 127.0.0.1,
answers GET only, for the two Névé datasets only, and refuses requests whose `Host` is
not its own local address. `python web/globe/serve.py --help` lists the options.

How the page reaches a dataset (`hf=` in the URL):

- `hf=auto` (default): it asks huggingface.co directly first; if the dataset answers
  without a token it is read directly. If not, and the page is served by `serve.py`, it
  goes through the proxy.
- `hf=proxy` / `hf=direct` force one of the two.

## What it shows

**Layout**: a panel on the left, a playback bar along the bottom (play, previous and
next day, the date and time, a time slider for the day whose lighter part shows what is
already in memory, and four speeds), the colour scale at the bottom right, and a short
status line at the top right. The panel has two modes, remembered between visits:

- **Simple** (the default): fifteen stories that set up a view in one click (six
  shown, the rest under "More stories"; listed under [Stories](#stories)), six variable
  buttons (temperature, rain, snow, soil water, sunlight, wind
  gusts: plain values, compact profile, switching dataset where the variable needs it),
  and a line saying what is shown.
- **All options**: every control, in six groups that fold away (Data, Time and playback,
  Compare, Colours and drawing, Sun and Moon, Tools and status). A folded group shows
  its current settings in one line. The sections below describe these controls.

**On a phone** (a window under 700 px wide, or under 500 px high when held sideways):
the panel starts folded into a button at the top left that names what is shown; it
opens over the globe and folds again when a story or a variable is picked, or when the
globe is touched. The playback bar takes two rows with one speed button that steps
through the four speeds, the colour scale shrinks to one strip (touch it for the error
bound), and the read-out of a touched place and the soil profile dock under the menu
button instead of floating. One finger turns the globe, two fingers pinch to zoom, a
tap reads a value. On larger screens the &times; in the panel's corner folds it the
same way.

**Sources** (Dataset, under Data):

- **ERA5-Land, 0.1°** (`pgodlews/neve-era5-land`, default): NVPK progressive month
  packs. Zoomed out, the globe shows the base band: a 0.4° lattice with a step every
  4 hours, the whole globe for a day in one range request (about 250 kB for 2 m
  temperature, compact). Zoomed in until 80 or fewer chunks with data are in view, it
  fetches the detail blobs of those chunks (one request per chunk-day, about 6 kB each
  for compact 2 m temperature) and decodes them on top of the base blobs already in
  memory: hourly values on the 0.1° grid. ERA5-Land has no values over sea.
- **ERA5, 0.25°** (`pgodlews/neve-era5`): the month packs `web/map/` reads, one range
  request per tile-day (16 x 16 tiles), hourly, global. There is no coarse band, so the
  tiles in view are always loaded.

**Profile**: compact (default), standard, fine. For ERA5 compact is tier 0 (tier 2 for
`tp`, `sst`, `sd`, `swh`), as in `src/neve/tiers.py`. If the profile asked for is not
published for a variable and month, the next finer one that is published is read and
the page says so next to the profile select. A month that is not published at all is
skipped with a message; a variable that is not published is not offered.

**Replay**: year, month and day selects (published months only), a time slider, play
and pause (space bar), speed in hours of data per second, arrow keys for one hour. All
times are UTC. "Blend steps" interpolates in time between stored steps (hourly, or
4-hourly in the preview); off, each step is held.

While playing, the page loads ahead: about four seconds of playback at the chosen speed,
up to eight days and never more than fits the in-memory cache for the view (the status
line says how many hours are buffered). Playback never runs past the data in memory. If
the data arrives more slowly than the chosen speed, the speed eases down to the rate it
arrives at, and the status line gives both speeds; it returns to the chosen speed when
the buffer has filled again.

**Show**: the values, or their change: from the same hour the day before (removes the
daily cycle) or from the previous hour. A change is drawn with a diverging colour map
centred on zero and a fixed range (editable), the legend says it is a difference, and
the earlier field is fetched like any other (it appears in the telemetry). In the
ERA5-Land preview the "previous hour" is the previous 4-hour step; the page says so.

"Difference from another date" compares the time shown with any other date and hour of
the same variable: pick the date under the Show menu. With "snap to days" on (the
default) the other time is the same hour of the chosen date, so the gap is a whole
number of days and the daily cycle cancels; off, the hour is free too. The gap then
stays fixed: playing, or changing the date, moves both times together, and playback
waits for both fields. "Swap" shows the other time and compares it with the first. The
other time may be later than the one shown. In the ERA5-Land preview a gap that is not
a multiple of 4 hours is rounded to the preview's steps; the legend says so.

**Upscaling** (off by default): how the data is drawn between grid points. Off, every
grid point's value fills its own cell with one flat colour, which is exactly what is
stored and looks blocky in close-up. The other choices draw the same values smoothly
between grid points, in the shader; nothing is fetched, decoded or stored differently,
and no detail is added: the 0.4° preview drawn smoothly is still 0.4° data.

- **bilinear**: linear between the four surrounding grid points.
- **bicubic**: Catmull-Rom over the 4 x 4 surrounding grid points, a cubic that passes
  through the grid values, limited so that it cannot overshoot (below).
- **auto**: one of the two by variable. Catmull-Rom for fields that vary smoothly:
  `t2m`, `d2m`, `skt`, `sst`, `msl`, `sp`, `tcwv`, the radiation and heat fluxes
  (`ssrd`, `ssr`, `strd`, `str`, `slhf`, `sshf`), soil temperatures (`stl1..4`) and
  the wind components (`u10`, `v10`, `u100`, `v100`). Bilinear for everything else:
  intermittent or zero-bounded fields (`tp`, `sf`, `ro`, `sro`, `smlt`, `e`, `cape`,
  `tcc`, `snowc`, `sd`, `sde`, `swh`, and the gust `i10fg`) and fields that follow
  sharp land properties (soil water `swvl1..4`, albedo `fal`). The status line says
  which one was chosen. (The page has no wind-speed variable; if one is added it
  should be computed from interpolated `u` and `v`, not interpolated itself.)

What it does and does not do to the picture:

- The values are interpolated and then coloured, never the colours.
- At a grid point the drawn value is the stored value, in both modes.
- No overshoot: the result always lies between the smallest and the largest of the
  four surrounding grid points. Catmull-Rom is applied along the rows (each row result
  kept between its two middle points) and then across them (kept between the two
  middle row results); where this limit acts the result depends slightly on that
  order.
- Dry and wet: where the four surrounding grid points are all exactly zero the result
  is exactly zero, and it is never negative for a field that is not. So rain is drawn
  only in grid squares with at least one wet corner: between a wet grid point and a
  dry neighbour the value falls to zero at the dry point, which is what linear
  blending between the two implies, and it goes no further than that in either mode
  (auto uses bilinear for precipitation). Compared with the flat cells, a wet area
  therefore reaches half a cell further out, fading to zero.
- No data stays no data: whether a place is drawn at all is decided by its nearest
  grid point alone, exactly as with upscaling off, so the coast of the ERA5-Land mask
  and the edge of what is loaded do not move, and nothing is filled in. Grid points
  without a value are left out of the interpolation and the weights of the others
  scaled up, so sea does not bleed into land. Next to such points Catmull-Rom gives
  way to linear gradually, without a step.
- Around the globe: columns wrap at 0/360°, and a row beyond a pole is the row on the
  other side of it. Chunks and tiles do not matter, since the interpolation runs on
  the whole grid.
- Preview and detail: a place is drawn from the hourly 0.1° data when its nearest
  0.1° grid point is loaded, else from the preview lattice. Each is interpolated on
  its own grid and they are not blended into each other, so the boundary between them
  is where it is with upscaling off.
- Time blending is done first, at each grid point, then the interpolation in space. A
  change (Show) is computed at the grid points and then interpolated like any value.
- Clicking still reads the stored value at the nearest grid point; the soil profile,
  the legend's range and "fit" use the stored values too. While upscaling is on, the
  legend and the status line say that the picture is interpolated for display.

**Click** a place for the stored value at the nearest grid point, its error bound, and
(when a change is shown) the earlier value and the difference.

**Soil profile** (ERA5-Land only): press "Soil profile under a point" (under Tools and status) or the "Soil under a point" story, then click a land point. The
panel shows the four model layers (0-7, 7-28, 28-100, 100-289 cm) drawn to their true
thickness: the profile at the replay hour and a depth-time section over the day or the
month with a cursor at the replay time, for soil water (`swvl1..4`) and soil
temperature (`stl1..4`). The click snaps to the nearest grid cell that has soil (within
0.5°, inside the same chunk); over sea it says there is no soil. These are four layer
values, not a continuous profile, and each is the decoded value, within its pack's
stated error bound of ERA5-Land. When a soil variable is on the globe, buttons next to
the variable select switch between the four layers.
For a day the eight packs are opened without their index: a 4 kB header, one 48-byte
index record, one base blob and one detail blob each (about 50-150 kB in all). For a
month each pack's whole index is read (about 1 MB per pack, 11 MB in all, 280
requests).

**Sun** (`sun=` in the URL):

- `indicator` (default): the Sun darkens nothing and the data colours are exactly the
  colour map's. The Sun is shown by a translucent beam standing on the subsolar point,
  a mark at that point, the terminator as a line, optionally the civil, nautical and
  astronomical twilight lines (Sun 6°, 12°, 18° below the horizon), and the track of
  the subsolar point over the UTC day with a dot per hour. The Moon gets a mark at the
  sublunar point and its track. With "eclipse shadows" on, the Moon's shadow is drawn
  in outline: the edge of the penumbra, the edge of the umbra and a dot on its axis.
- `lighting`: day and night shading with a soft terminator; the Moon's shadow darkens
  the Earth and the Earth's shadow darkens the Moon. "on data" sets how strongly the
  shading dims the data layer (0: not at all), so the night side stays readable.
- `both`: shading and the indicator overlays together.

**Moon**: a lit sphere at its computed position, with the phase that follows from the
Sun's direction. It is drawn at true size and distance by default; "Moon size" x5 or
x15 only enlarges the drawn sphere so it is easier to find (shadows always use the true
size). "Earth-Moon" steps back until the orbit fits; a label marks the Moon while it is
too small to see. "View: Moon" orbits the Moon instead of the Earth. "fixed to stars"
keeps the view's direction among the stars, so the Earth turns under it.

**Eclipse stories** (also `demo=` in the URL): the total solar eclipses of 2017-08-21 and 2024-04-08 over North America in
ERA5 2 m temperature (0.25°, standard profile, since the compact bound of 1 K is
coarser than the effect): the change from the previous hour, with the Moon's shadow
outlined, played from 15 to 21 UTC. "Same view from the other dataset" (under Data) switches to ERA5-Land (and back) at
the same time, view and display.

**Telemetry** (collapsed by default): every request with its time, kind (listing,
index, base band, detail band, tile, point series), file, byte range, bytes, status,
duration, route (local proxy, straight to the Hub, Hub then CDN, or CDN directly) and
the decode time of what it carried; totals, average and peak throughput, pieces served
from memory against pieces fetched. The log keeps the last 400 requests (totals keep
counting); "clear", "copy JSON" and "download JSON" act on it.

## Stories

Each story sets the dataset, variable, date, view, speed and colour range, and plays to
a stop. The events were looked up in the data before they were listed; the figures
below are what the compact profile returns, within its error bound, and are reanalysis
values on a grid, not station records.

| story | what it plays | checked in the data |
| --- | --- | --- |
| A day of temperature | ERA5-Land 2 m temperature, the date in view from midnight | |
| Rain as it falls | ERA5-Land hourly precipitation, the date in view from midnight | |
| Eclipse, 8 April 2024; Eclipse, 21 August 2017 | ERA5 2 m temperature, change from the previous hour, 15 to 21 UTC, with the Moon's shadow outlined | see "Eclipse stories" above |
| Hurricane Katrina, 2005 | ERA5 mean sea-level pressure over the Gulf of Mexico, 27 to 30 August | lowest grid value 935 hPa at 29.25°N 89.75°W, 29 August 12 UTC |
| El Niño against La Niña | ERA5 sea surface temperature, December 1997 minus the same hour a year later | Niño 3.4 December anomaly +2.8 °C in 1997, −2.0 °C in 1998 (against 1991 to 2020) |
| Soil under a point | ERA5-Land soil water; click land for the four layers | |
| Hurricane Milton's moisture, 2024 | ERA5 total column water vapour, 7 to 10 October | seen in the viewer only |
| Britain's 40 °C day, 2022 | ERA5-Land 2 m temperature over England, 19 July 04 to 15 UTC, full 0.1° detail | 37.5 °C in the grid cell at Coningsby at 15 UTC (the station record that day was 40.3 °C) |
| Heat dome, June 2021 | ERA5-Land 2 m temperature minus the same hour 365 days earlier, western Canada, 25 June to 1 July | +18 °C at the grid cell nearest Lytton on 28 June 16 UTC |
| Texas freeze, February 2021 | the same difference over the southern Plains, 10 to 18 February | −9 °C at Dallas already on 12 February 00 UTC |
| The Great Storm of 1987 | ERA5 10 m wind gusts over England, 15 October 15 UTC to 16 October 12 UTC | highest grid value 40.7 m/s at 50.5°N 0.5°W, 16 October 03 UTC |
| Atlantic storm waves, 2022 | ERA5 significant wave height, North Atlantic, 19 to 24 February | 16.0 m on 21 February 00 UTC and 16.3 m on 23 February 12 UTC |
| Tornado fuel, 27 April 2011 | ERA5 CAPE over the southern United States, 27 April 06 UTC to 28 April 06 UTC | up to 3,990 J/kg (28 April 00 UTC, 30.5°N 87°W) |
| Winter moves in | ERA5-Land snow depth over Eurasia, 1 October to 31 December 2025, three days a second | seen in the viewer only |

The 40.3 °C station record and the storms' names and dates are from general knowledge,
not from these datasets.

## URL parameters

The address bar follows the state, so a view can be bookmarked.

| parameter | values | default |
| --- | --- | --- |
| `source` | `era5-land`, `era5` | `era5-land` |
| `var` | a variable's short name | `t2m` |
| `profile` | `compact`, `standard`, `fine` | `compact` |
| `date`, `hour` | `YYYY-MM-DD`, hours UTC (may be fractional) | latest published month, 12 |
| `diff` | `day`, `hour`, `date` | off (values) |
| `cmp`, `snap` | with `diff=date` and `date`: the other time as `YYYY-MM-DDTHH`; `snap=0` frees its hour | the day before, snapping to whole days |
| `upscale` | `bilinear`, `bicubic`, `auto` | off (one flat colour per grid cell) |
| `sun` | `indicator`, `lighting`, `both` | `indicator` |
| `twilight` | `1` | off |
| `eclipses` | `0` to hide eclipse shadows | on |
| `shade`, `opacity`, `lines` | 0..1 | 0.4, 0.85, 0.6 |
| `play`, `speed` | `1`; hours of data per second (`0.2` is one hour in 5 seconds) | paused, 2 |
| `blend` | `0` to hold each step | on |
| `detail` | `off`, or the most chunks for which detail is loaded | 80 |
| `moon` | `1`, `5`, `15` (drawn size factor) | 1 |
| `orbit` | `0` to hide the Moon's orbit | on |
| `focus` | `earth`, `moon` | `earth` |
| `frame` | `earth`, `stars` | `earth` |
| `hf` | `auto`, `proxy`, `direct` | `auto` |
| `demo` | `eclipse2017`, `eclipse2024` | none |
| `ui` | `simple`, `all`: the panel's mode | the mode last used, else `simple` |
| `#lat/lon/height` | where the eye is, height in Earth radii above the surface | `#25/10/3.3` |

## How the Sun and the Moon are computed

`astro.js`, formulae from Meeus, *Astronomical Algorithms* (2nd ed.): the Sun's
position from chapter 25 (the low-accuracy series, with aberration), the Moon's from
chapter 47 (the full tables of periodic terms), sidereal time from chapter 12, the mean
obliquity; TT - UTC from the leap-second table. Positions are turned into the
Earth-fixed frame with Greenwich mean sidereal time. Not modelled: nutation, polar
motion, UT1 - UTC, the Earth's flattening (the Earth is a sphere here), terrain,
refraction, and the Moon's libration (the same face always points at the Earth's
centre).

Measured accuracy (`test/astro.mjs`, `test/compare_erfa.py`):

- against ERFA (`epv00`, `moon98`, with `c2t06a` for the Earth's rotation) at 288
  instants from 1979 to 2026: the Sun's direction within 37" (rms 14"), the Moon's
  within 10" (rms 6"), the Moon's distance the same to 0.1 km;
- Meeus' worked examples are reproduced (the Moon's to the printed digits, the Sun's
  longitude to 0.00001°);
- the axis of the Moon's shadow at the published instant of greatest eclipse falls 4 to
  41 km from the published point for six solar eclipses (2017 to 2026);
- the contacts of the Earth's umbra with the Moon for four lunar eclipses (2018 to
  2025) fall within 80 s of the published times, with the usual 1.28 % enlargement of
  the Earth's shadow.

  The published eclipse figures in `test/astro.mjs` were typed in from memory of the
  NASA eclipse pages, not fetched; check them there before relying on them.

At these accuracies the terminator and the eclipse shadows are right to a few
kilometres on the ground, which is below what the display resolves except in close-up.

## What is checked

- `node web/globe/test/astro.mjs` - the ephemeris, as above.
- `node web/globe/test/headless.mjs OUT [--source ...]` then
  `python web/globe/test/compare_python.py OUT [--pack FILE]` - the page's data path
  (the same modules and the same WebAssembly decoder, in Node) against the Python
  reader, bit for bit: the ERA5-Land preview of a day (`CloudPack.read_preview`) and a
  box at full resolution (`CloudPack[...]`), and an ERA5 box against
  `neve.pack.Pack.tile`.
- `node web/globe/test/point_series.mjs OUT` then
  `python web/globe/test/compare_point.py OUT` - the soil profile's data path: the
  hourly series of the eight soil variables at one cell, for a day (packs opened
  without their index) and a month, bit for bit against `CloudPack(...)[:, row, col]`.

- `node web/globe/test/upscale.mjs OUT [OUT ...]` (on the output of `headless.mjs`) -
  the upscaling arithmetic. `upscale.js` is the shader's interpolation in JavaScript,
  step for step in single precision; over decoded fields (a whole-globe preview
  lattice, boxes at full resolution with a coast, a precipitation field) it checks
  that every grid point is reproduced bit for bit, that a place has a value exactly
  when its nearest grid point has one, that the result never leaves the range of the
  surrounding grid points, that all-zero surroundings give exactly zero, that there
  is no step across cell edges (also where Catmull-Rom gives way to linear), and the
  wrap at 0/360° and the rows next to the poles.

The first of each pair reads through `serve.py`, which must be running.

## Files

| file | what it is |
| --- | --- |
| `index.html`, `style.css`, `app.js` | the page: state, controls, what to load for the time and view, telemetry panel |
| `renderer.js` | WebGPU renderer (WGSL): Earth, Moon, Sun, data layer, overlays, in one ray-cast pass |
| `camera.js` | orbit camera, picking |
| `astro.js` | Sun, Moon, sidereal time, eclipse geometry |
| `sources.js` | the two data sources: catalog, months, opening packs, loading previews and chunks or tiles |
| `nvpk.js` | NVPK v1 reader over range requests (header and index checks, byte ranges, merged requests) |
| `net.js` | range requests, listings, routes, telemetry |
| `pool.js`, `decoder-worker.js`, `decode-ops.js` | pool of WebAssembly decoder workers |
| `soil.js`, `soil-data.js` | soil profile panel and its point-series reads |
| `upscale.js` | the upscaling choices by variable, and the shader's interpolation in JavaScript for the check |
| `wasm/` | the decoder, built from `rust/neve-wasm` (`sh rust/neve-wasm/build.sh web/globe/wasm`) |
| `assets/` | Earth and Moon images, coastline and border lines |
| `serve.py` | local server and Hugging Face proxy |
| `test/` | the checks above |

It also imports `../map/neve.js` (the ERA5 month-pack reader) and
`../map/colormaps.js`.

## Data and image credits

- **ERA5-Land** and **ERA5**: Copernicus Climate Change Service (C3S) data, compressed
  with error bounds as the Névé datasets (CC BY 4.0). Contains modified Copernicus
  Climate Change Service information. Neither the European Commission nor ECMWF is
  responsible for any use that may be made of the Copernicus information or data it
  contains. ERA5-Land: Muñoz Sabater (2019); ERA5: Hersbach et al. (2020).
- **Earth** (`assets/earth.jpg`, 5400 x 2700): NASA Blue Marble Next Generation,
  topography and bathymetry, August 2004 (Reto Stöckli, NASA Earth Observatory).
  Public domain.
  <https://assets.science.nasa.gov/content/dam/science/esd/eo/images/bmng/bmng-topography-bathymetry/august/world.topo.bathy.200408.3x5400x2700.jpg>
- **Moon** (`assets/moon.jpg`, 1024 x 512): NASA Scientific Visualization Studio, CGI
  Moon Kit, colour map from Lunar Reconnaissance Orbiter Camera data. Public domain.
  <https://svs.gsfc.nasa.gov/4720>
- **Coastlines and borders** (`assets/lines.png`, 8192 x 4096; red = coastline, green =
  land boundaries): rasterised from Natural Earth 1:50m `ne_50m_coastline` and
  `ne_50m_admin_0_boundary_lines_land`. Public domain. <https://www.naturalearthdata.com/>
- **Colour maps** (from `web/map/colormaps.js`): Turbo (Google, Apache-2.0), viridis
  and magma (matplotlib, CC0), RdBu and Blues (ColorBrewer, Apache-2.0).
- The decoder's licences are in `wasm/LICENSE` and `wasm/LICENSE-THIRD-PARTY.txt`.

No map tiles or other online services are used; everything but the weather data is in
this folder.

## Known limits

- By default values are drawn at the nearest grid point, so cells are visible in
  close-up; "Upscaling" draws them smoothly but adds no detail. The preview is the
  0.4° / 4-hourly base band, not an average.
- With upscaling on, the coast of the ERA5-Land mask keeps its staircase (on purpose:
  no values are invented over sea), and Catmull-Rom reads 34 texels per pixel instead
  of 2.
- Detail for ERA5-Land loads only when 80 or fewer chunks with data are in view
  (`detail=` changes that); above it the preview stays. One chunk-day is 885 kB in
  memory, so the cache holds about 250 of them.
- A change "from the previous hour" needs hourly data; in the ERA5-Land preview it is
  the change over 4 hours.
- Through `serve.py` the browser opens at most six connections to the proxy, so many
  small requests (a zoomed-in view, a month of soil profile) queue; reading a public
  dataset directly uses HTTP/2 and does not have this limit.
- A soil profile over a month costs about 11 MB and 280 requests the first time, since
  the base band is stored day by day; a day costs about 0.1 MB.
- A pack opened for a soil profile of one day is read without its whole index, so the
  SHA-256 over header and index is not checked for it (each blob is still checked
  against the digest in its index record). Packs opened for the globe are checked in
  full.
- The Earth is a sphere, the Moon shows the same face without libration, and there is
  no terrain. Eclipse shadows are geometric (no atmosphere other than the fixed
  enlargement of the Earth's shadow and a fixed red tint in the umbra).
- Mouse and trackpad are supported; two-finger pinch on a touch screen is written but
  was not tested.
- The page needs WebGPU; there is no WebGL fallback.
