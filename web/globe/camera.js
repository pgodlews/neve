// Orbit camera for the globe: always looks at the centre of its target (the Earth, or
// the Moon), north up; drag to turn, wheel or pinch to change the distance. Positions
// are Earth-fixed, lengths in Earth radii. No WebGPU here.
const RAD = Math.PI / 180;
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const norm = (a) => { const n = Math.hypot(a[0], a[1], a[2]) || 1; return [a[0] / n, a[1] / n, a[2] / n]; };
const clamp = (x, a, b) => Math.min(b, Math.max(a, x));
export const unitVector = (lat, lon) => [Math.cos(lat * RAD) * Math.cos(lon * RAD), Math.cos(lat * RAD) * Math.sin(lon * RAD), Math.sin(lat * RAD)];

export class Camera {
  constructor(canvas, onChange) {
    this.canvas = canvas; this.onChange = onChange;
    this.fovY = 32;
    this.focus = "earth";
    // angles of the eye as seen from the target's centre, and height above its surface;
    // `cur` eases towards `goal`
    this.goal = { lat: 25, lon: 10, alt: 3.3 };
    this.cur = { ...this.goal };
    this.moonGoal = { lat: 0, lon: 0, alt: 1.2 }; // relative to the Moon's own axes
    this.moonCur = { ...this.moonGoal };
    this.frame = null;
    this.#listen();
  }
  get active() { return this.focus === "moon" ? [this.moonGoal, this.moonCur] : [this.goal, this.cur]; }
  limits() { return this.focus === "moon" ? [0.05, 300] : [0.008, 500]; }
  #listen() {
    const c = this.canvas, pts = new Map();
    let pinch = 0, moved = 0;
    c.addEventListener("pointerdown", (e) => { c.setPointerCapture(e.pointerId); pts.set(e.pointerId, [e.clientX, e.clientY]); moved = 0; pinch = 0; });
    c.addEventListener("pointermove", (e) => {
      const p = pts.get(e.pointerId);
      if (!p) return;
      const dx = e.clientX - p[0], dy = e.clientY - p[1];
      pts.set(e.pointerId, [e.clientX, e.clientY]);
      moved += Math.abs(dx) + Math.abs(dy);
      const [g] = this.active;
      if (pts.size === 1) {
        // degrees per pixel: what one pixel covers on the surface below the eye
        const f = this.frame, k = clamp((f ? f.pixel * g.alt / f.radius : 0.002) / RAD, 1e-5, 0.3);
        g.lon -= dx * k;
        g.lat = clamp(g.lat + dy * k, -89.5, 89.5);
      } else if (pts.size === 2) {
        const [a, b] = [...pts.values()], d = Math.hypot(a[0] - b[0], a[1] - b[1]);
        if (pinch) { const [lo, hi] = this.limits(); g.alt = clamp(g.alt * (pinch / d), lo, hi); }
        pinch = d;
      }
      this.onChange();
    });
    const up = (e) => {
      pts.delete(e.pointerId); pinch = 0;
      // a finger is less steady than a mouse: allow it more travel and still call it a tap
      if (e.type === "pointerup" && pts.size === 0 && moved < (e.pointerType === "touch" ? 12 : 4)) this.onClick?.(e);
    };
    c.addEventListener("pointerup", up);
    c.addEventListener("pointercancel", up);
    c.addEventListener("wheel", (e) => {
      e.preventDefault();
      const [g] = this.active, [lo, hi] = this.limits();
      g.alt = clamp(g.alt * Math.exp(clamp(e.deltaY, -300, 300) * 0.0016), lo, hi);
      this.onChange();
    }, { passive: false });
  }
  /** Ease towards the goal and return the frame's camera; `eph` from astro.js,
   *  moonR the radius the Moon is drawn with. `moving` says whether it is still easing. */
  update(dt, eph, moonR) {
    const [g, c] = this.active;
    const k = 1 - Math.exp(-dt / 0.09);
    let dl = g.lon - c.lon;
    dl -= 360 * Math.round(dl / 360);
    c.lon += dl * k; g.lon = c.lon + dl * (1 - k);
    c.lat += (g.lat - c.lat) * k;
    c.alt *= Math.exp(Math.log(g.alt / c.alt) * k);
    const moving = Math.abs(dl) > 1e-4 || Math.abs(g.lat - c.lat) > 1e-4 || Math.abs(Math.log(g.alt / c.alt)) > 1e-4;
    let centre = [0, 0, 0], radius = 1, out, north = [0, 0, 1];
    if (this.focus === "moon") {
      const X = norm(eph.moon.map((x) => -x));
      const Z = norm(eph.eclPole.map((x, i) => x - dot(eph.eclPole, X) * X[i])), Y = cross(Z, X);
      const o = unitVector(c.lat, c.lon);
      out = [0, 1, 2].map((i) => o[0] * X[i] + o[1] * Y[i] + o[2] * Z[i]);
      centre = eph.moon; radius = moonR; north = Z;
    } else out = unitVector(c.lat, c.lon);
    const dist = radius + c.alt;
    const eye = centre.map((x, i) => x + out[i] * dist), fwd = out.map((x) => -x);
    const right = norm(cross(fwd, north)), up = cross(right, fwd);
    const w = this.canvas.clientWidth || 1, h = this.canvas.clientHeight || 1;
    const tanF = Math.tan((this.fovY * RAD) / 2);
    this.frame = { eye, fwd, right, up, tanF, aspect: w / h, w, h, pixel: (2 * tanF) / h, radius, alt: c.alt, moving };
    return this.frame;
  }
  /** Direction of the ray through a point of the canvas (CSS pixels). */
  ray(x, y) {
    const f = this.frame;
    const nx = (2 * x) / f.w - 1, ny = 1 - (2 * y) / f.h;
    return norm([0, 1, 2].map((i) => f.fwd[i] + nx * f.aspect * f.tanF * f.right[i] + ny * f.tanF * f.up[i]));
  }
  /** Where a canvas point meets the Earth: {lat, lon} in degrees, or null. */
  pick(x, y) {
    const f = this.frame, d = this.ray(x, y);
    const b = dot(f.eye, d), c = dot(f.eye, f.eye) - 1, disc = b * b - c;
    if (disc < 0 || -b - Math.sqrt(disc) < 0) return null;
    const t = -b - Math.sqrt(disc), p = f.eye.map((e, i) => e + t * d[i]);
    return { lat: Math.asin(clamp(p[2], -1, 1)) / RAD, lon: Math.atan2(p[1], p[0]) / RAD };
  }
  /** Canvas position (CSS pixels) of a point, or null when it is behind the eye. */
  project(p) {
    const f = this.frame, r = p.map((x, i) => x - f.eye[i]), z = dot(r, f.fwd);
    if (z <= 0) return null;
    return { x: (dot(r, f.right) / (z * f.aspect * f.tanF) + 1) * f.w / 2, y: (1 - dot(r, f.up) / (z * f.tanF)) * f.h / 2, z };
  }
  /** The part of the Earth that can be in view: a cap around `centre` (unit vector) of
   *  angular radius `radius` (radians). */
  cap() {
    const f = this.frame, d = Math.hypot(...f.eye), centre = f.eye.map((x) => x / d);
    let radius = Math.acos(Math.min(1, 1 / d));
    if (this.focus === "earth") {
      const th = Math.atan(f.tanF * Math.hypot(1, f.aspect)); // half the diagonal field of view
      if (d * Math.sin(th) < 1) radius = Math.asin(d * Math.sin(th)) - th;
    }
    return { centre, radius };
  }
}
