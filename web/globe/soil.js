// The soil profile panel: for a picked point, the four ERA5-Land soil layers drawn to
// their true thickness (0 to 289 cm): the profile at the replay hour and a depth-time
// section over the day or the month, for soil water and soil temperature.
import { lut } from "../map/colormaps.js";
import { SOIL_LAYERS, SOIL_QUANTITIES, soilLayer, cellOf, snapToLand, pointSeries } from "./soil-data.js";

export { SOIL_LAYERS, soilLayer };
const $ = (id) => document.getElementById(id);
const HOUR = 3600000, DEPTH = 289;
const fmtLat = (x) => `${Math.abs(x).toFixed(2)}°${x >= 0 ? "N" : "S"}`;
const fmtLon = (x) => { const l = ((x + 540) % 360) - 180; return `${Math.abs(l).toFixed(2)}°${l >= 0 ? "E" : "W"}`; };

export class SoilPanel {
  constructor({ getSource, getProfile, cached, onChange }) {
    Object.assign(this, { getSource, getProfile, cached, onChange });
    this.armed = false; this.point = null; this.t = null; this.gen = 0; this.data = null; this.span = "day";
    $("soil-close").onclick = () => this.close();
    $("soil-span").onchange = (e) => { this.span = e.target.value; this.load(); };
  }
  close() { this.point = null; this.data = null; this.gen++; $("soil").hidden = true; this.marker = null; this.onChange?.(); }
  setPoint(lat, lon) {
    this.point = { lat, lon }; this.cell = null;
    $("soil").hidden = false;
    this.load();
  }
  setTime(t) {
    const was = this.t;
    this.t = t;
    if (!this.point) return;
    const key = (x) => new Date(x).toISOString().slice(0, this.span === "day" ? 10 : 7);
    if (was == null || key(was) !== key(t)) this.load(); else this.draw();
  }
  async load() {
    if (!this.point || this.t == null) return;
    const my = ++this.gen, src = this.getSource(), profile = this.getProfile();
    const d = new Date(this.t), month = d.toISOString().slice(0, 7), day = d.getUTCDate() - 1;
    const msg = (m) => { if (my === this.gen) $("soil-msg").textContent = m; };
    if (!src) return msg("The soil profile needs the ERA5-Land source.");
    msg(`opening the soil packs of ${month} …`);
    $("soil-where").textContent = `${fmtLat(this.point.lat)} ${fmtLon(this.point.lon)}`;
    const vars = SOIL_QUANTITIES.flatMap((q) => SOIL_LAYERS.map((_, i) => `${q.stem}${i + 1}`));
    // a day needs one index record per pack, so the packs are opened without their index
    // (about 1 MB each); a month needs most of the index anyway
    const lazy = this.span === "day";
    const opened = await Promise.all(vars.map((v) => src.open(v, profile, month, { lazy }).then((h) => ({ v, h }), (e) => ({ v, error: e }))));
    if (my !== this.gen) return;
    const missing = opened.filter((o) => o.error);
    const first = opened.find((o) => o.h);
    if (!first) { this.data = null; this.draw(); return msg(`No soil layer is published for ${month} (${profile} profile): ${missing[0].error.message}`); }
    // the grid cell: the nearest one that has soil, looked up in the chunk of the click
    const held = new Map(); // chunk-days read here, so they are not fetched twice
    const cached = (h, d, u) => held.get(`${h.key}|${d}|${u.id}`) ?? this.cached(h, d, u);
    if (!this.cell) {
      const c = cellOf(src.grid, this.point.lat, this.point.lon), u = src.unitAt(c.row, c.col);
      let snap = null;
      try { await src.prepare(first.h, [day], u); } catch (e) { return msg(`Could not read the soil data here: ${e.message}`); }
      if (!src.unitEmpty(first.h, day, u)) {
        msg("finding the nearest land cell …");
        try {
          const chunk = this.cached(first.h, day, u) ?? (await src.loadUnitDays(first.h, [day], u, "point"))[0]?.values;
          if (my !== this.gen) return;
          if (chunk) held.set(`${first.h.key}|${day}|${u.id}`, chunk);
          if (chunk) snap = snapToLand(chunk, u, src.grid, c.row, c.col);
        } catch (e) { return msg(`Could not read the soil data here: ${e.message}`); }
      }
      if (!snap) { this.data = null; this.draw(); return msg("No soil here: this is sea (no land cell within 0.5° in this chunk)."); }
      this.cell = { ...snap, lat: 90 - snap.row * src.grid.d, lon: snap.col * src.grid.d, moved: snap.cells * src.grid.d };
    }
    const cell = this.cell;
    $("soil-where").textContent = `${fmtLat(cell.lat)} ${fmtLon(cell.lon)} (grid cell, ${cell.moved < 0.01 ? "at the click" : `${cell.moved.toFixed(2)}° from the click`})`;
    const nDays = first.h.nDays, days = this.span === "day" ? [day] : Array.from({ length: nDays }, (_, i) => i);
    msg(`reading ${days.length} day(s) of ${opened.length - missing.length} layers …` +
      (lazy ? "" : " (a month needs each pack's index, about 1 MB per layer and variable)"));
    const data = { month, days, t0: Date.parse(`${month}-01T00:00:00Z`) + days[0] * 24 * HOUR, hours: days.length * 24, layers: {}, profile, cell };
    let failed = null, fetched = 0;
    await Promise.all(opened.filter((o) => o.h).map(async ({ v, h }) => {
      try {
        const s = await pointSeries(src, h, days, cell.row, cell.col, cached);
        fetched += s.fetchedDays;
        data.layers[v] = { values: s.values.subarray(days[0] * 24, (days.at(-1) + 1) * 24), eb: h.eb, profile: h.profile };
      } catch (e) { failed = e; }
    }));
    if (my !== this.gen) return;
    this.data = data;
    const bounds = SOIL_QUANTITIES.map((q) => { const l = data.layers[`${q.stem}1`] ?? Object.entries(data.layers).find(([k]) => k.startsWith(q.stem))?.[1]; return l ? `±${l.eb} ${q.stem === "stl" ? "K" : q.unit}` : null; }).filter(Boolean);
    const used = [...new Set(Object.values(data.layers).map((l) => l.profile))];
    msg(`Four model layers, not a continuous profile. Decoded values, within ${bounds.join(" and ")} of ERA5-Land (${used.join(", ")} profile).` +
      (missing.length ? ` Not published for ${month} in ${profile}: ${missing.map((o) => o.v).join(", ")}.` : "") +
      (failed ? ` Some layers failed to load: ${failed.message}` : ""));
    this.draw();
    this.onChange?.();
  }
  draw() {
    const cv = $("soil-canvas"), g = cv.getContext("2d"), W = cv.width, D = this.data;
    g.clearRect(0, 0, W, cv.height);
    if (!D) return;
    g.font = "20px system-ui, sans-serif"; g.textBaseline = "middle"; g.lineWidth = 1;
    const cursor = Math.min(D.hours - 1e-6, Math.max(0, (this.t - D.t0) / HOUR)), hourIdx = Math.floor(cursor);
    const PX0 = 86, PW = 190, SX0 = 330, SW = W - SX0 - 14, PH = 196;
    SOIL_QUANTITIES.forEach((q, r) => {
      const y0 = 44 + r * 280, L = lut(q.cmap);
      const layers = SOIL_LAYERS.map((_, i) => D.layers[`${q.stem}${i + 1}`]);
      let lo = Infinity, hi = -Infinity;
      for (const l of layers) if (l) for (const v of l.values) if (v === v) { lo = Math.min(lo, v); hi = Math.max(hi, v); }
      if (!(hi > lo)) { hi = (isFinite(hi) ? hi : 1) + 0.5; lo = hi - 1; }
      const pad = (hi - lo) * 0.06; lo -= pad; hi += pad;
      const colour = (v) => { const i = 4 * Math.round(255 * Math.min(1, Math.max(0, (v - lo) / (hi - lo)))); return `rgb(${L[i]},${L[i + 1]},${L[i + 2]})`; };
      const yOf = (cm) => y0 + (cm / DEPTH) * PH, show = (v) => (v + q.offset).toFixed(q.digits);
      g.fillStyle = "#e8eaee"; g.textAlign = "left";
      g.fillText(`${q.name} [${q.unit}]`, PX0, y0 - 24);
      g.fillStyle = "#9aa3b2"; g.textAlign = "right";
      g.fillText(`${show(lo)} … ${show(hi)}`, W - 14, y0 - 24);
      // depth axis, to scale, with the layer boundaries
      for (const cm of [0, 7, 28, 100, 289]) {
        g.fillStyle = "#9aa3b2"; g.textAlign = "right";
        g.fillText(cm === 289 ? "289 cm" : String(cm), PX0 - 8, yOf(cm) + (cm === 7 ? 8 : cm === 0 ? -4 : 0));
        g.strokeStyle = "#3a4454"; g.beginPath(); g.moveTo(PX0, yOf(cm)); g.lineTo(PX0 + PW, yOf(cm)); g.moveTo(SX0, yOf(cm)); g.lineTo(SX0 + SW, yOf(cm)); g.stroke();
      }
      // profile at the replay hour: one value per layer, drawn across the layer's thickness
      g.strokeStyle = "#556"; g.strokeRect(PX0, y0, PW, PH);
      const xOf = (v) => PX0 + ((v - lo) / (hi - lo)) * PW;
      g.beginPath();
      let started = false;
      SOIL_LAYERS.forEach((layer, i) => {
        const v = layers[i]?.values[hourIdx];
        if (v === undefined || v !== v) return;
        g.fillStyle = colour(v);
        g.fillRect(PX0, yOf(layer.top), xOf(v) - PX0, yOf(layer.bottom) - yOf(layer.top));
        started ? g.lineTo(xOf(v), yOf(layer.top)) : g.moveTo(xOf(v), yOf(layer.top));
        g.lineTo(xOf(v), yOf(layer.bottom));
        started = true;
        g.fillStyle = "#e8eaee"; g.textAlign = "left";
        const ty = [y0 + 8, y0 + 30, yOf(64), yOf(195)][i];
        g.fillText(show(v), PX0 + PW + 6, ty);
      });
      g.strokeStyle = "#fff"; g.lineWidth = 2; g.stroke(); g.lineWidth = 1;
      // depth-time section: four bands, colour = value
      const cw = SW / D.hours;
      SOIL_LAYERS.forEach((layer, i) => {
        const l = layers[i], ya = yOf(layer.top), yb = yOf(layer.bottom);
        if (!l) { g.fillStyle = "#222a36"; g.fillRect(SX0, ya, SW, yb - ya); return; }
        for (let t = 0; t < D.hours; t++) {
          const v = l.values[t];
          g.fillStyle = v === v ? colour(v) : "#222a36";
          g.fillRect(SX0 + t * cw, ya, Math.ceil(cw + 0.5), yb - ya);
        }
      });
      g.strokeStyle = "#556"; g.strokeRect(SX0, y0, SW, PH);
      const cx = SX0 + cursor * cw;
      g.strokeStyle = "#fff"; g.lineWidth = 2; g.beginPath(); g.moveTo(cx, y0 - 6); g.lineTo(cx, y0 + PH + 6); g.stroke(); g.lineWidth = 1;
      // time axis
      g.fillStyle = "#9aa3b2"; g.textAlign = "center";
      if (D.days.length === 1) for (const hh of [0, 6, 12, 18, 24]) g.fillText(`${hh}h`, SX0 + (hh / 24) * SW, y0 + PH + 18);
      else for (let dd = 0; dd < D.days.length; dd += 5) g.fillText(String(D.days[dd] + 1), SX0 + ((dd + 0.5) / D.days.length) * SW, y0 + PH + 18);
    });
    g.fillStyle = "#9aa3b2"; g.textAlign = "left";
    g.fillText(D.days.length === 1 ? `${D.month}-${String(D.days[0] + 1).padStart(2, "0")}, hours UTC` : `${D.month}, days`, SX0, cv.height - 12);
    g.fillText("at the replay hour", PX0, cv.height - 12);
  }
}
