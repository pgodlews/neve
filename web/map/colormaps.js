// Colour maps as 256-entry RGBA tables (Uint8Array, 1024 bytes), shared by the WebGL
// overlay (LUT texture) and the legend.

// Turbo (Google, Apache-2.0), polynomial approximation.
function turbo(t) {
  const r = 0.13572138 + t * (4.6153926 + t * (-42.66032258 + t * (132.13108234 + t * (-152.94239396 + t * 59.28637943))));
  const g = 0.09140261 + t * (2.19418839 + t * (4.84296658 + t * (-14.18503333 + t * (4.27729857 + t * 2.82956604))));
  const b = 0.1066733 + t * (12.64194608 + t * (-60.58204836 + t * (110.36276771 + t * (-89.90310912 + t * 27.34824973))));
  return [r, g, b];
}

// Piecewise-linear maps from a few stops (viridis and magma sampled from matplotlib,
// CC0; RdBu and Blues from ColorBrewer, Apache-2.0).
const STOPS = {
  viridis: ["#440154", "#482878", "#3e4989", "#31688e", "#26828e", "#1f9e89", "#35b779", "#6ece58", "#b5de2b", "#fde725"],
  magma: ["#000004", "#180f3d", "#440f76", "#721f81", "#9e2f7f", "#cd4071", "#f1605d", "#fd9668", "#feca8d", "#fcfdbf"],
  rdbu: ["#053061", "#2166ac", "#4393c3", "#92c5de", "#d1e5f0", "#f7f7f7", "#fddbc7", "#f4a582", "#d6604d", "#b2182b", "#67001f"],
  blues: ["#f7fbff", "#deebf7", "#c6dbef", "#9ecae1", "#6baed6", "#4292c6", "#2171b5", "#08519c", "#08306b"],
  greys: ["#000000", "#404040", "#808080", "#c0c0c0", "#ffffff"],
};
const hex = (h) => [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16) / 255);

export const CMAPS = ["turbo", ...Object.keys(STOPS)];

export function lut(name) {
  const out = new Uint8Array(256 * 4);
  const stops = STOPS[name]?.map(hex);
  for (let i = 0; i < 256; i++) {
    const t = i / 255;
    let c;
    if (!stops) c = turbo(t);
    else {
      const x = t * (stops.length - 1), k = Math.min(stops.length - 2, Math.floor(x)), f = x - k;
      c = stops[k].map((a, j) => a + (stops[k + 1][j] - a) * f);
    }
    for (let j = 0; j < 3; j++) out[4 * i + j] = Math.round(255 * Math.min(1, Math.max(0, c[j])));
    out[4 * i + 3] = 255;
  }
  return out;
}
