// WebGPU renderer of the globe. One full-screen pass casts a ray per pixel against the
// Earth (unit sphere at the origin) and the Moon, so both are exact spheres at every
// zoom and each pixel knows its latitude and longitude without a mesh. A second small
// pass draws the Moon's orbit as a line.
//
// Frame of reference: Earth-fixed (x through 0°N 0°E, y through 0°N 90°E, z through
// the north pole), lengths in Earth radii. The Sun and the Moon are given in that
// frame by astro.js for the replay time.
//
// Data textures (r32float, read with textureLoad, so the nearest grid point, no
// resampling): two "coarse" slots (the 0.4° preview lattice of ERA5-Land) and two
// "detail" slots (the full grid, written unit by unit as chunks or tiles arrive). The
// two slots of a kind hold consecutive time steps; the shader blends them.
// Values that are not numbers cannot go into a texture portably, so the page writes
// MISSING where the data has no value and NOTLOADED where nothing has been loaded.

export const MISSING = 3.0e38;
export const NOTLOADED = -3.0e38;
const SUN_R = 109.076; // Sun's radius in Earth radii (astro.js SUN_R)

const WGSL = /* wgsl */ `
struct U {
  eye: vec4f,     // xyz eye, w tan(half the vertical field of view)
  right: vec4f,   // xyz, w aspect (width / height)
  up: vec4f,      // xyz, w angle of one pixel at the centre (radians)
  fwd: vec4f,     // xyz, w sidereal angle (radians), for the stars
  sun: vec4f,     // xyz direction (unit), w distance
  moon: vec4f,    // xyz position, w radius as drawn
  moonX: vec4f,   // xyz the Moon's axis towards the Earth, w true radius
  moonZ: vec4f,   // xyz the Moon's north, w radius of the Earth as a shadow caster
  range: vec4f,   // colour range lo, hi (native units), opacity, lighting on data
  grid: vec4f,    // nx, ny, cells per degree, 1 when the detail slots are in use
  coarse: vec4f,  // nx, ny, cells per degree, 1 when the coarse slots are in use
  blend: vec4f,   // fraction coarse, fraction detail, coarse flip, detail flip
  valid: vec4f,   // coarse A, coarse B hold data; w: fade low values out
  opts: vec4f,    // lines opacity, night ambient, eclipse shadows on, show data
  marker: vec4f,  // xyz unit vector of the picked point, w 1 when there is one
  sunTrack: vec4f,  // subsolar point over the UTC day: lon at 0 h, degrees it moves west in 24 h, lat at 0 h, lat at 24 h
  moonTrack: vec4f, // the same for the sublunar point
  ind: vec4f,     // indicator overlays on, sunlight shading on, beam radius, beam length
  now: vec4f,     // hour of the UTC day, twilight lines on, upscaling (0 off, 1 bilinear, 2 Catmull-Rom), unused
};
@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var samp: sampler;
@group(0) @binding(2) var earthTex: texture_2d<f32>;
@group(0) @binding(3) var linesTex: texture_2d<f32>;
@group(0) @binding(4) var moonTex: texture_2d<f32>;
@group(0) @binding(5) var lutTex: texture_2d<f32>;
@group(0) @binding(6) var coarse0: texture_2d<f32>;
@group(0) @binding(7) var coarse1: texture_2d<f32>;
@group(0) @binding(8) var detail0: texture_2d<f32>;
@group(0) @binding(9) var detail1: texture_2d<f32>;

const PI = 3.141592653589793;
const TAU = 6.283185307179586;
const SUN_R = ${SUN_R};

struct VOut { @builtin(position) pos: vec4f, @location(0) ndc: vec2f };

@vertex fn vs(@builtin(vertex_index) i: u32) -> VOut {
  let p = vec2f(f32((i << 1u) & 2u), f32(i & 2u)) * 2.0 - 1.0;
  return VOut(vec4f(p, 0.0, 1.0), p);
}

struct Hit { t: f32, cov: f32, h: f32, tca: f32 };

// Ray (o, d) against a sphere. cov is the share of the pixel inside the silhouette
// (anti-aliased edge); h the distance of the ray from the centre.
fn sphere(o: vec3f, d: vec3f, c: vec3f, r: f32) -> Hit {
  let oc = o - c;
  let tca = -dot(oc, d);
  let h = length(cross(oc, d));
  let px = max(tca, 0.0) * u.up.w;
  var cov = clamp((r - h) / max(px, 1e-12) + 0.5, 0.0, 1.0);
  if (tca <= 0.0) { cov = 0.0; }
  let hc = min(h, r);
  return Hit(tca - sqrt(max(r * r - hc * hc, 0.0)), cov, h, tca);
}

// Overlap of two discs (radii a, b; centres d apart) as a share of the first disc.
fn discOverlap(a: f32, b: f32, d: f32) -> f32 {
  if (d >= a + b) { return 0.0; }
  if (d <= abs(a - b)) { if (b >= a) { return 1.0; } return (b * b) / (a * a); }
  let x = (d * d + a * a - b * b) / (2.0 * d);
  let y = (d * d + b * b - a * a) / (2.0 * d);
  let hh = sqrt(max(a * a - x * x, 0.0));
  let area = a * a * acos(clamp(x / a, -1.0, 1.0)) + b * b * acos(clamp(y / b, -1.0, 1.0)) - d * hh;
  return area / (PI * a * a);
}
// Share of the Sun's disc hidden by a sphere (centre c, radius r), seen from p.
fn sunHidden(p: vec3f, c: vec3f, r: f32) -> f32 {
  let ts = u.sun.xyz * u.sun.w - p;
  let tc = c - p;
  if (dot(ts, tc) <= 0.0) { return 0.0; }
  let ds = length(ts);
  let dc = length(tc);
  let sep = length(cross(ts / ds, tc / dc));
  return discOverlap(SUN_R / ds, r / dc, sep);
}

// The Moon's shadow as outlines, for a place p on the Earth: how far it is (on the ground,
// radians, negative inside) from the edge of the penumbra (x) and of the umbra or
// antumbra (y), and from the shadow's axis (z). w is 0 where the Moon is not sunward.
fn moonShadow(p: vec3f) -> vec4f {
  let ts = u.sun.xyz * u.sun.w - p;
  let tc = u.moon.xyz - p;
  if (dot(ts, tc) <= 0.0) { return vec4f(0.0); }
  let ds = length(ts);
  let dc = length(tc);
  let sep = length(cross(ts / ds, tc / dc));
  let rs = SUN_R / ds;
  let rm = u.moonX.w / dc;
  return vec4f((sep - (rs + rm)) * dc, (sep - abs(rm - rs)) * dc, sep * dc, 1.0);
}

fn hash(p: vec2f) -> f32 {
  let q = fract(vec3f(p.xyx) * vec3f(0.1031, 0.1030, 0.0973));
  let r = q + dot(q, q.yzx + 33.33);
  return fract((r.x + r.y) * r.z);
}

fn background(dir: vec3f) -> vec3f {
  // stars: fixed against the sky, so they turn in the Earth-fixed frame
  let c = cos(u.fwd.w); let s = sin(u.fwd.w);
  let q = vec3f(dir.x * c - dir.y * s, dir.x * s + dir.y * c, dir.z);
  let g = vec2f(atan2(q.y, q.x), asin(clamp(q.z, -1.0, 1.0))) * (180.0 / PI) * 1.6;
  let cell = floor(g);
  let f = fract(g) - 0.5;
  let rnd = hash(cell);
  var col = vec3f(0.0);
  if (rnd > 0.93) {
    let off = vec2f(hash(cell + 7.3), hash(cell + 3.1)) * 0.7 - 0.35;
    let dd = length(f - off);
    let size = (u.up.w * (180.0 / PI) * 1.6) * 1.2;
    col = vec3f(0.9, 0.95, 1.0) * (rnd - 0.93) * 12.0 * smoothstep(size * 1.5, 0.0, dd) * min(1.0, size * 40.0);
  }
  // the Sun: its disc at true angular size and a glow around it
  let sd = normalize(u.sun.xyz * u.sun.w - u.eye.xyz);
  if (dot(dir, sd) > 0.0) {
    let ang = length(cross(dir, sd));
    let rs = SUN_R / u.sun.w;
    let disc = smoothstep(rs + u.up.w, rs - u.up.w, ang);
    col += vec3f(1.0, 0.96, 0.86) * (disc * 3.0 + 0.5 * exp(-ang / 0.02) + 0.12 * exp(-ang / 0.15));
  }
  return col;
}

// A line of constant width on screen: 1 within w pixels of it. dist and arc (the ground
// size of a pixel) in radians.
fn lineAt(dist: f32, arc: f32, w: f32) -> f32 {
  return smoothstep(w + 1.0, w, abs(dist) / arc);
}
// The track of a sub-point over the UTC day (tr as in U.sunTrack): x = how strongly this
// place is on the track (with a dot at every whole hour), y = 1 on the part still ahead.
fn track(latd: f32, lond: f32, tr: vec4f, arc: f32) -> vec2f {
  var dl = tr.x - lond;
  dl = dl - 360.0 * floor(dl / 360.0);
  if (dl > tr.y) { return vec2f(0.0); }
  let h = dl / tr.y * 24.0;
  let latT = mix(tr.z, tr.w, h / 24.0);
  let dlat = (latd - latT) * (PI / 180.0);
  let along = abs(fract(h + 0.5) - 0.5) * (tr.y / 24.0) * (PI / 180.0) * cos(latT * (PI / 180.0));
  let ahead = step(u.now.x, h);
  let a = lineAt(dlat, arc, 0.5) * mix(0.3, 0.85, ahead);
  let mark = smoothstep(3.6, 2.6, length(vec2f(along, dlat)) / arc) * mix(0.45, 1.0, ahead);
  return vec2f(max(a, mark), ahead);
}
// A disc of r pixels around unit vector m, with a dark rim: (inside, rim).
fn spot(n: vec3f, m: vec3f, arc: f32, r: f32) -> vec2f {
  if (dot(n, m) <= 0.0) { return vec2f(0.0); }
  let d = length(cross(n, m)) / arc;
  return vec2f(smoothstep(r + 0.5, r - 0.5, d), smoothstep(r + 2.5, r + 1.5, d));
}
// The Sun's beam: a translucent cylinder along the Sun's direction, standing on the
// subsolar point. Returns its opacity along the ray (o, d) up to distance tmax.
fn beam(o: vec3f, d: vec3f, tmax: f32) -> f32 {
  let s = u.sun.xyz; let rho = u.ind.z; let len = u.ind.w;
  let oa = dot(o, s); let da = dot(d, s);
  let od = o - oa * s; let dd = d - da * s;
  let A = dot(dd, dd); let B = dot(od, dd);
  let disc = B * B - A * (dot(od, od) - rho * rho);
  if (A < 1e-12 || disc <= 0.0) { return 0.0; }
  let sq = sqrt(disc);
  var t0 = (-B - sq) / A; var t1 = (-B + sq) / A;
  if (abs(da) > 1e-9) {
    let ta = (1.0 - oa) / da; let tb = (1.0 + len - oa) / da;
    t0 = max(t0, min(ta, tb)); t1 = min(t1, max(ta, tb));
  } else if (oa < 1.0 || oa > 1.0 + len) { return 0.0; }
  t0 = max(t0, 0.0); t1 = min(t1, tmax);
  if (t1 <= t0) { return 0.0; }
  let fade = 1.0 - (oa + da * 0.5 * (t0 + t1) - 1.0) / len;
  // looking along the beam it would cover the whole view: it fades out there
  let along = 1.0 - smoothstep(0.86, 0.985, abs(da));
  return clamp((t1 - t0) / (2.0 * rho), 0.0, 1.3) * fade * 0.6 * along;
}

// The data value at a place: (value, 1) or (0, 0) when there is none.
fn pick(a0: f32, a1: f32, flip: f32, frac: f32, okB: bool) -> vec3f {
  var a = a0; var b = a1;
  if (flip > 0.5) { a = a1; b = a0; }
  if (a < -1.0e38) { return vec3f(0.0, 0.0, 0.0); }      // not loaded
  if (a > 1.0e38) { return vec3f(0.0, 0.0, 1.0); }       // loaded, no value here
  if (okB && abs(b) < 1.0e38) { return vec3f(mix(a, b, frac), 1.0, 1.0); }
  return vec3f(a, 1.0, 1.0);
}
// --- upscaling: the data drawn smoothly between grid points (see upscale.js, which is
// the same arithmetic in JavaScript and is what test/upscale.mjs checks) -------------

// One grid point of a level (0: the full grid, 1: the coarse lattice): (value, 1, 1),
// (0, 0, 1) where the data has no value, (0, 0, 0) where nothing is loaded. Columns
// wrap around; a row beyond a pole is the row on the other side of it.
fn cellAt(level: i32, i: i32, j: i32) -> vec3f {
  var nx = i32(u.grid.x); var ny = i32(u.grid.y);
  if (level == 1) { nx = i32(u.coarse.x); ny = i32(u.coarse.y); }
  var ii = i; var jj = j;
  if (jj < 0) { jj = -jj; ii += nx / 2; }
  if (jj > ny - 1) { jj = 2 * (ny - 1) - jj; ii += nx / 2; }
  ii = ((ii % nx) + nx) % nx;
  let p = vec2i(ii, jj);
  if (level == 1) {
    return pick(textureLoad(coarse0, p, 0).r, textureLoad(coarse1, p, 0).r, u.blend.z, u.blend.x, u.valid.y > 0.5);
  }
  return pick(textureLoad(detail0, p, 0).r, textureLoad(detail1, p, 0).r, u.blend.w, u.blend.y, true);
}
// Catmull-Rom weights of the four points around t in 0..1 (at t = 0 they are 0, 1, 0, 0).
fn catmullRom(t: f32) -> vec4f {
  let t2 = t * t; let t3 = t2 * t;
  return vec4f(-0.5 * t3 + t2 - 0.5 * t, 1.5 * t3 - 2.5 * t2 + 1.0, -1.5 * t3 + 2.0 * t2 + 0.5 * t, 0.5 * t3 - 0.5 * t2);
}
// The value at grid coordinates (fx, fy) of a level, interpolated between grid points.
// - Whether there is a value at all is decided by the nearest grid point alone, so the
//   edge of the data (a coast, the edge of what is loaded) is where it is without
//   upscaling.
// - Bilinear: the four surrounding points; points without a value are left out and the
//   weights of the others scaled up.
// - Catmull-Rom: along each of the four rows around the place, then across the four row
//   results. A row with all four points uses Catmull-Rom, clamped to its two middle
//   points; a row with a point missing falls back to linear between its middle points.
//   Across the rows the Catmull-Rom result, clamped to the two middle row results, is
//   blended with the linear one by how complete the rows are (m below: 1 with all
//   sixteen points, 0 at a place whose row neighbours are missing), so the picture has
//   no step where the method changes next to missing points.
// - In both, the result stays between the smallest and largest of the (up to four)
//   surrounding points: no overshoot, and four zeros give exactly zero.
fn smoothAt(level: i32, fx: f32, fy: f32) -> vec3f {
  let near = cellAt(level, i32(round(fx)), i32(round(fy)));
  if (near.y < 0.5) { return near; }
  let x0 = floor(fx); let y0 = floor(fy);
  let tx = fx - x0; let ty = fy - y0;
  let i0 = i32(x0); let j0 = i32(y0);
  let cubic = u.now.z > 1.5;
  let cx = catmullRom(tx); let cy = catmullRom(ty);
  var first = 1; var last = 3;
  if (cubic) { first = 0; last = 4; }
  var lo = near.x; var hi = near.x;
  var r = array<f32, 4>(0.0, 0.0, 0.0, 0.0);    // row results
  var om = array<f32, 4>(0.0, 0.0, 0.0, 0.0);   // how much of each row's middle pair has a value, 0..1
  for (var b = first; b < last; b++) {
    var p = array<f32, 4>(0.0, 0.0, 0.0, 0.0);
    var ok = array<f32, 4>(0.0, 0.0, 0.0, 0.0);
    for (var a = first; a < last; a++) {
      let c = cellAt(level, i0 - 1 + a, j0 - 1 + b);
      p[a] = c.x; ok[a] = c.y;
    }
    let w1 = (1.0 - tx) * ok[1]; let w2 = tx * ok[2];
    var w = w1 + w2;
    var v = 0.0;
    if (w > 0.0) { v = (w1 * p[1] + w2 * p[2]) / w; }
    if (ok[1] > 0.5 && ok[2] > 0.5) {
      w = 1.0;
      if (cubic && ok[0] > 0.5 && ok[3] > 0.5) { v = cx[0] * p[0] + cx[1] * p[1] + cx[2] * p[2] + cx[3] * p[3]; }
      v = clamp(v, min(p[1], p[2]), max(p[1], p[2]));
    }
    r[b] = v; om[b] = w;
    if (b == 1 || b == 2) {
      if (ok[1] > 0.5) { lo = min(lo, p[1]); hi = max(hi, p[1]); }
      if (ok[2] > 0.5) { lo = min(lo, p[2]); hi = max(hi, p[2]); }
    }
  }
  let u1 = (1.0 - ty) * om[1]; let u2 = ty * om[2];
  var v = (u1 * r[1] + u2 * r[2]) / (u1 + u2);
  let m = om[0] * om[1] * om[2] * om[3];
  if (cubic && m > 0.0) {
    let c = clamp(cy[0] * r[0] + cy[1] * r[1] + cy[2] * r[2] + cy[3] * r[3], min(r[1], r[2]), max(r[1], r[2]));
    v = v + m * (c - v);
  }
  return vec3f(clamp(v, lo, hi), 1.0, 1.0);
}
fn dataSmooth(latd: f32, lond: f32) -> vec2f {
  if (u.grid.w > 0.5) {
    let r = smoothAt(0, lond * u.grid.z, (90.0 - latd) * u.grid.z);
    if (r.z > 0.5) { return r.xy; }
  }
  if (u.coarse.w > 0.5 && u.valid.x > 0.5) {
    return smoothAt(1, lond * u.coarse.z, (90.0 - latd) * u.coarse.z).xy;
  }
  return vec2f(0.0, 0.0);
}

fn dataAt(lat: f32, lon: f32) -> vec2f {
  let latd = lat * (180.0 / PI);
  var lond = lon * (180.0 / PI);
  if (lond < 0.0) { lond += 360.0; }
  if (u.now.z > 0.5) { return dataSmooth(latd, lond); }
  if (u.grid.w > 0.5) {
    let nx = i32(u.grid.x); let ny = i32(u.grid.y);
    let p = vec2i(i32(round(lond * u.grid.z)) % nx, clamp(i32(round((90.0 - latd) * u.grid.z)), 0, ny - 1));
    let r = pick(textureLoad(detail0, p, 0).r, textureLoad(detail1, p, 0).r, u.blend.w, u.blend.y, true);
    if (r.z > 0.5) { return r.xy; }
  }
  if (u.coarse.w > 0.5 && u.valid.x > 0.5) {
    let nx = i32(u.coarse.x); let ny = i32(u.coarse.y);
    let p = vec2i(i32(round(lond * u.coarse.z)) % nx, clamp(i32(round((90.0 - latd) * u.coarse.z)), 0, ny - 1));
    let r = pick(textureLoad(coarse0, p, 0).r, textureLoad(coarse1, p, 0).r, u.blend.z, u.blend.x, u.valid.y > 0.5);
    return r.xy;
  }
  return vec2f(0.0, 0.0);
}

fn lod(tex: texture_2d<f32>, arc: f32) -> f32 {
  return log2(max(arc * f32(textureDimensions(tex).x) / TAU, 1.0));
}

fn earth(p: vec3f, dir: vec3f, t: f32) -> vec3f {
  let n = p;
  let lat = asin(clamp(n.z, -1.0, 1.0));
  let lon = atan2(n.y, n.x);
  let uv = vec2f(lon / TAU + 0.5, 0.5 - lat / PI);
  let cosv = max(dot(n, -dir), 0.0);
  let arc = t * u.up.w / sqrt(max(cosv, 0.05)); // ground size of a pixel
  let base = textureSampleLevel(earthTex, samp, uv, lod(earthTex, arc)).rgb;

  // sunlight: day side, a soft terminator, and the Moon's shadow
  let sdir = normalize(u.sun.xyz * u.sun.w - p);
  let c = dot(n, sdir);
  let day = smoothstep(-0.09, 0.12, c);
  var ecl = 1.0;
  var light = 1.0;
  var col = base;
  if (u.ind.y > 0.5) {
    if (u.opts.z > 0.5 && c > -0.1) { ecl = 1.0 - sunHidden(p, u.moon.xyz, u.moonX.w); }
    let direct = day * (0.62 + 0.38 * clamp(c, 0.0, 1.0)) * ecl;
    let amb = u.opts.y;
    light = amb + (1.0 - amb) * direct;
    col = base * (amb * vec3f(0.75, 0.9, 1.25) + (1.0 - amb) * direct);
  }

  if (u.opts.w > 0.5) {
    let d = dataAt(lat, lon);
    if (d.y > 0.5) {
      let x = (d.x - u.range.x) / (u.range.y - u.range.x);
      let k = clamp(x, 0.0, 1.0);
      let dc = textureSampleLevel(lutTex, samp, vec2f((k * 255.0 + 0.5) / 256.0, 0.5), 0.0).rgb;
      var a = u.range.z;
      if (u.valid.w > 0.5) { a *= smoothstep(0.0, 0.08, x); }
      col = mix(col, dc * mix(1.0, light, u.range.w), a);
    }
  }
  // coastlines and borders (Natural Earth), dark on light and light on dark
  let ln = textureSampleLevel(linesTex, samp, uv, lod(linesTex, arc)).rg;
  let la = clamp(max(ln.r * 1.7, ln.g * 1.1), 0.0, 1.0) * u.opts.x;
  let lum = dot(col, vec3f(0.3, 0.6, 0.1));
  col = mix(col, select(vec3f(0.85), vec3f(0.04), lum > 0.3), la);
  // the Sun and the Moon as indicators: terminator (and twilight) lines, the tracks of
  // the subsolar and sublunar points over the UTC day, and a mark at each point
  if (u.ind.x > 0.5) {
    let latd = lat * (180.0 / PI);
    var lond = lon * (180.0 / PI);
    if (lond < 0.0) { lond += 360.0; }
    let elev = asin(clamp(dot(n, u.sun.xyz), -1.0, 1.0)); // the Sun's height above the horizon here
    var tl = lineAt(elev, arc, 0.8);
    col = mix(col, vec3f(0.05, 0.04, 0.0), lineAt(elev, arc, 2.0) * 0.5);
    col = mix(col, vec3f(1.0, 0.86, 0.3), tl);
    if (u.now.y > 0.5) {
      let tw = max(lineAt(elev + 0.10472, arc, 0.4) * 0.6, max(lineAt(elev + 0.20944, arc, 0.4) * 0.45, lineAt(elev + 0.314159, arc, 0.4) * 0.3));
      col = mix(col, vec3f(0.75, 0.8, 1.0), tw);
    }
    // the Moon's shadow in outline (nothing is darkened in this mode): the edge of the
    // penumbra, the edge of the umbra and a dot on the shadow's axis
    if (u.opts.z > 0.5 && elev > -0.02) {
      let ms = moonShadow(p);
      if (ms.w > 0.5) {
        col = mix(col, vec3f(0.95), lineAt(ms.x, arc, 1.6) * 0.55);
        col = mix(col, vec3f(0.03), lineAt(ms.x, arc, 0.6) * 0.9);
        col = mix(col, vec3f(0.03), max(lineAt(ms.y, arc, 0.8), smoothstep(3.5, 2.5, ms.z / arc)));
      }
    }
    let mt = track(latd, lond, u.moonTrack, arc);
    col = mix(col, vec3f(0.82, 0.88, 1.0), mt.x * 0.8);
    let st = track(latd, lond, u.sunTrack, arc);
    col = mix(col, vec3f(1.0, 0.72, 0.1), st.x);
    let ms = spot(n, normalize(u.moon.xyz), arc, 5.0);
    col = mix(mix(col, vec3f(0.05), ms.y), vec3f(0.86, 0.88, 0.92), ms.x);
    let ss = spot(n, u.sun.xyz, arc, 7.0);
    col = mix(mix(col, vec3f(0.25, 0.1, 0.0), ss.y), vec3f(1.0, 0.9, 0.25), ss.x);
  }
  // the picked point: a ring of constant size on screen
  if (u.marker.w > 0.5) {
    let r = length(cross(n, u.marker.xyz)) / max(t * u.up.w, 1e-12);
    if (dot(n, u.marker.xyz) > 0.0) {
      col = mix(col, vec3f(0.0), smoothstep(2.6, 1.6, abs(r - 8.0)) * 0.8);
      col = mix(col, vec3f(1.0), smoothstep(1.4, 0.6, abs(r - 8.0)));
    }
  }
  // a thin atmosphere on the limb
  let rim = pow(1.0 - cosv, 4.0);
  return col + vec3f(0.3, 0.5, 1.0) * rim * 0.55 * select(0.6, 0.08 + day * ecl, u.ind.y > 0.5);
}

fn moonColor(p: vec3f) -> vec3f {
  let n = (p - u.moon.xyz) / u.moon.w;
  let q = u.moon.xyz + n * u.moonX.w;   // the same point on the Moon at its true size
  let my = cross(u.moonZ.xyz, u.moonX.xyz);
  let lon = atan2(dot(n, my), dot(n, u.moonX.xyz));
  let lat = asin(clamp(dot(n, u.moonZ.xyz), -1.0, 1.0));
  let arc = length(p - u.eye.xyz) * u.up.w / u.moon.w;
  let alb = textureSampleLevel(moonTex, samp, vec2f(lon / TAU + 0.5, 0.5 - lat / PI), lod(moonTex, arc)).rgb;
  let sdir = normalize(u.sun.xyz * u.sun.w - q);
  let lam = pow(max(dot(n, sdir), 0.0), 0.75);
  // the Earth's shadow: none of the Sun visible is the umbra, lit only by the red
  // light the Earth's atmosphere bends into it
  var vis = 1.0;
  if (u.opts.z > 0.5) { vis = 1.0 - sunHidden(q, vec3f(0.0), u.moonZ.w); }
  let lit = mix(vec3f(0.42, 0.11, 0.05) * 0.35, vec3f(1.0), smoothstep(0.0, 1.0, vis));
  return alb * 1.7 * (lam * lit + 0.012);
}

@fragment fn fs(v: VOut) -> @location(0) vec4f {
  let dir = normalize(u.fwd.xyz + v.ndc.x * u.right.w * u.eye.w * u.right.xyz + v.ndc.y * u.eye.w * u.up.xyz);
  let eye = u.eye.xyz;
  var col = background(dir);
  let he = sphere(eye, dir, vec3f(0.0), 1.0);
  let hm = sphere(eye, dir, u.moon.xyz, u.moon.w);
  // glow of the atmosphere just outside the limb
  if (he.tca > 0.0 && he.h > 1.0) {
    let near = (eye + dir * he.tca) / he.h;
    let lit = select(0.5, smoothstep(-0.2, 0.2, dot(near, u.sun.xyz)), u.ind.y > 0.5);
    col += vec3f(0.3, 0.5, 1.0) * exp(-(he.h - 1.0) / 0.012) * 0.5 * (0.06 + lit);
  }
  let moonFirst = hm.cov > 0.0 && (he.cov <= 0.0 || hm.t < he.t);
  if (!moonFirst && hm.cov > 0.0) { col = mix(col, moonColor(eye + dir * hm.t), hm.cov); }
  if (he.cov > 0.0) { col = mix(col, earth(normalize(eye + dir * he.t), dir, he.t), he.cov); }
  if (moonFirst) { col = mix(col, moonColor(eye + dir * hm.t), hm.cov); }
  if (u.ind.x > 0.5) {
    var tmax = 1.0e9;
    if (he.cov > 0.5) { tmax = he.t; }
    col = mix(col, vec3f(1.0, 0.9, 0.45), beam(eye, dir, tmax));
  }
  return vec4f(col, 1.0);
}

// --- the Moon's orbit ---------------------------------------------------------------
struct LOut { @builtin(position) pos: vec4f, @location(0) world: vec3f };
@vertex fn lvs(@location(0) p: vec3f) -> LOut {
  let r = p - u.eye.xyz;
  let z = dot(r, u.fwd.xyz);
  return LOut(vec4f(dot(r, u.right.xyz) / (u.right.w * u.eye.w), dot(r, u.up.xyz) / u.eye.w, 0.5 * z, z), p);
}
@fragment fn lfs(v: LOut) -> @location(0) vec4f {
  // hidden where the Earth is in front of this point of the orbit
  let r = v.world - u.eye.xyz;
  let dist = length(r);
  let h = sphere(u.eye.xyz, r / dist, vec3f(0.0), 1.0);
  if (h.cov > 0.5 && h.t < dist) { discard; }
  return vec4f(0.55, 0.65, 0.8, 0.55);
}
`;

export class GlobeRenderer {
  /** Throws an Error with a message for the user when WebGPU cannot be used. */
  static async create(canvas) {
    if (!navigator.gpu) {
      throw new Error("This browser has no WebGPU (navigator.gpu is missing). Use a current Chrome, Edge or Safari, or enable WebGPU in Firefox.");
    }
    const adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
    if (!adapter) throw new Error("WebGPU is present but no graphics adapter is available (blocked GPU or driver, or disabled hardware acceleration).");
    const device = await adapter.requestDevice();
    const r = new GlobeRenderer(canvas, device, adapter);
    await r.#init();
    return r;
  }
  constructor(canvas, device, adapter) {
    this.canvas = canvas; this.device = device; this.adapter = adapter;
    this.ctx = canvas.getContext("webgpu");
    this.format = navigator.gpu.getPreferredCanvasFormat();
    this.ctx.configure({ device, format: this.format, alphaMode: "opaque" });
    this.u = new Float32Array(19 * 4);
    this.orbitN = 0;
    this.lost = null;
    device.lost.then((info) => { this.lost = info.message || "the GPU device was lost"; this.onlost?.(this.lost); });
  }
  async #init() {
    const d = this.device;
    const module = d.createShaderModule({ code: WGSL });
    const info = await module.getCompilationInfo();
    const errs = info.messages.filter((m) => m.type === "error");
    if (errs.length) throw new Error("Shader failed to compile: " + errs.map((m) => `${m.lineNum}:${m.linePos} ${m.message}`).join("; "));
    const tex = (sampleType) => ({ visibility: GPUShaderStage.FRAGMENT, texture: { sampleType } });
    this.layout = d.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.FRAGMENT | GPUShaderStage.VERTEX, buffer: {} },
        { binding: 1, visibility: GPUShaderStage.FRAGMENT, sampler: {} },
        ...[2, 3, 4, 5].map((b) => ({ binding: b, ...tex("float") })),
        ...[6, 7, 8, 9].map((b) => ({ binding: b, ...tex("unfilterable-float") })),
      ],
    });
    const layout = d.createPipelineLayout({ bindGroupLayouts: [this.layout] });
    this.pipeline = d.createRenderPipeline({
      layout, vertex: { module, entryPoint: "vs" },
      fragment: { module, entryPoint: "fs", targets: [{ format: this.format }] },
      primitive: { topology: "triangle-list" },
    });
    this.linePipeline = d.createRenderPipeline({
      layout,
      vertex: { module, entryPoint: "lvs", buffers: [{ arrayStride: 12, attributes: [{ shaderLocation: 0, offset: 0, format: "float32x3" }] }] },
      fragment: {
        module, entryPoint: "lfs",
        targets: [{ format: this.format, blend: { color: { srcFactor: "src-alpha", dstFactor: "one-minus-src-alpha" }, alpha: { srcFactor: "one", dstFactor: "one" } } }],
      },
      primitive: { topology: "line-strip" },
    });
    this.ubuf = d.createBuffer({ size: this.u.byteLength, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.orbitBuf = d.createBuffer({ size: 12 * 1024, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST });
    this.sampler = d.createSampler({ magFilter: "linear", minFilter: "linear", mipmapFilter: "linear", addressModeU: "repeat", addressModeV: "clamp-to-edge" });
    const [earth, lines, moon] = await Promise.all([
      this.#image("assets/earth.jpg"), this.#image("assets/lines.png"), this.#image("assets/moon.jpg"),
    ]);
    this.earthTex = earth; this.linesTex = lines; this.moonTex = moon;
    this.lutTex = d.createTexture({ size: [256, 1], format: "rgba8unorm", usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
    this.setSource({ nx: 4, ny: 2, d: 90 }, null);
  }
  /** An image as a texture with a full mip chain (resized by the browser). */
  async #image(url) {
    const d = this.device;
    const r = await fetch(new URL(url, import.meta.url));
    if (!r.ok) throw new Error(`${url}: HTTP ${r.status}`);
    let bmp = await createImageBitmap(await r.blob(), { colorSpaceConversion: "none" });
    const max = d.limits.maxTextureDimension2D;
    if (bmp.width > max) bmp = await createImageBitmap(bmp, { resizeWidth: max, resizeHeight: Math.round((bmp.height * max) / bmp.width), resizeQuality: "high" });
    const levels = Math.floor(Math.log2(Math.max(bmp.width, bmp.height))) + 1;
    const t = d.createTexture({
      size: [bmp.width, bmp.height], format: "rgba8unorm", mipLevelCount: levels,
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT,
    });
    let w = bmp.width, h = bmp.height, level = bmp;
    for (let i = 0; i < levels; i++) {
      d.queue.copyExternalImageToTexture({ source: level }, { texture: t, mipLevel: i }, [w, h]);
      w = Math.max(1, w >> 1); h = Math.max(1, h >> 1);
      if (i + 1 < levels) level = await createImageBitmap(level, { resizeWidth: w, resizeHeight: h, resizeQuality: "high" });
    }
    return t;
  }
  #dataTex(nx, ny, fill) {
    const t = this.device.createTexture({ size: [nx, ny], format: "r32float", usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
    this.device.queue.writeTexture({ texture: t }, new Float32Array(nx * ny).fill(fill), { bytesPerRow: nx * 4 }, [nx, ny]);
    return t;
  }
  /** (Re)create the data textures for a source's grid and optional coarse lattice. */
  setSource(grid, coarse) {
    for (const t of [...(this.coarseTex ?? []), ...(this.detailTex ?? [])]) t.destroy();
    this.grid = grid; this.coarseGrid = coarse;
    const c = coarse ?? { nx: 1, ny: 1 };
    this.coarseTex = [0, 1].map(() => this.#dataTex(c.nx, c.ny, MISSING));
    this.detailTex = [0, 1].map(() => this.#dataTex(grid.nx, grid.ny, NOTLOADED));
    this.scratch = new Float32Array(1);
    this.bind = this.device.createBindGroup({
      layout: this.layout,
      entries: [
        { binding: 0, resource: { buffer: this.ubuf } }, { binding: 1, resource: this.sampler },
        ...[this.earthTex, this.linesTex, this.moonTex, this.lutTex, ...this.coarseTex, ...this.detailTex]
          .map((t, i) => ({ binding: 2 + i, resource: t.createView() })),
      ],
    });
  }
  setLut(rgba) {
    this.device.queue.writeTexture({ texture: this.lutTex }, rgba, { bytesPerRow: 1024 }, [256, 1]);
  }
  /** Copy `n` values starting at `off` into a scratch buffer with NaN -> MISSING. */
  #clean(src, off, n) {
    if (this.scratch.length < n) this.scratch = new Float32Array(n);
    const s = this.scratch;
    for (let i = 0; i < n; i++) { const v = src[off + i]; s[i] = v === v ? v : MISSING; }
    return s;
  }
  /** One time step of the coarse lattice (values may hold NaN) into slot 0 or 1. */
  writeCoarse(slot, values, off = 0) {
    const { nx, ny } = this.coarseGrid;
    this.device.queue.writeTexture({ texture: this.coarseTex[slot] }, this.#clean(values, off, nx * ny), { bytesPerRow: nx * 4 }, [nx, ny]);
  }
  /** A block of the full grid (nx x ny values from `off`) into detail slot 0 or 1 at
   *  column x0, row y0; values === null marks the block as not loaded. */
  writeDetail(slot, x0, y0, nx, ny, values, off = 0) {
    let data;
    if (values) data = this.#clean(values, off, nx * ny);
    else {
      if (this.scratch.length < nx * ny) this.scratch = new Float32Array(nx * ny);
      data = this.scratch.fill(NOTLOADED, 0, nx * ny);
    }
    this.device.queue.writeTexture({ texture: this.detailTex[slot], origin: [x0, y0] }, data, { bytesPerRow: nx * 4 }, [nx, ny]);
  }
  /** Points of the Moon's orbit (Float32Array of xyz, Earth-fixed) or null. */
  setOrbit(points) {
    this.orbitN = points ? points.length / 3 : 0;
    if (points) this.device.queue.writeBuffer(this.orbitBuf, 0, points);
  }
  resize() {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.max(1, Math.round(this.canvas.clientWidth * dpr)), h = Math.max(1, Math.round(this.canvas.clientHeight * dpr));
    if (this.canvas.width !== w || this.canvas.height !== h) { this.canvas.width = w; this.canvas.height = h; }
    return [w, h];
  }
  /** Draw one frame. `f` holds the uniform values by name (see the shader's U). */
  render(f) {
    if (this.lost) return;
    const [, h] = this.resize();
    const u = this.u, set = (i, v, w) => { u[4 * i] = v[0]; u[4 * i + 1] = v[1]; u[4 * i + 2] = v[2]; u[4 * i + 3] = w; };
    const cam = f.camera;
    set(0, cam.eye, cam.tanF); set(1, cam.right, cam.aspect); set(2, cam.up, (2 * cam.tanF) / h); set(3, cam.fwd, f.sidereal);
    set(4, f.sunDir, f.sunDist); set(5, f.moon, f.moonDrawR); set(6, f.moonX, f.moonTrueR); set(7, f.moonZ, f.earthShadowR);
    u.set([f.lo, f.hi, f.opacity, f.shade], 32);
    u.set([this.grid.nx, this.grid.ny, 1 / this.grid.d, f.useDetail ? 1 : 0], 36);
    const c = this.coarseGrid;
    u.set(c ? [c.nx, c.ny, 1 / (this.grid.d * c.stride), f.useCoarse ? 1 : 0] : [1, 1, 1, 0], 40);
    u.set([f.fracCoarse, f.fracDetail, f.flipCoarse, f.flipDetail], 44);
    u.set([f.coarseA ? 1 : 0, f.coarseB ? 1 : 0, 0, f.fadeLow ? 1 : 0], 48);
    u.set([f.lines, f.ambient, f.eclipses ? 1 : 0, f.showData ? 1 : 0], 52);
    set(14, f.marker ?? [0, 0, 1], f.marker ? 1 : 0);
    u.set(f.sunTrack, 60); u.set(f.moonTrack, 64);
    u.set([f.indicator ? 1 : 0, f.lighting ? 1 : 0, f.beamRadius, f.beamLength], 68);
    u.set([f.hourNow, f.twilight ? 1 : 0, f.upscale || 0, 0], 72);
    this.device.queue.writeBuffer(this.ubuf, 0, u);
    const enc = this.device.createCommandEncoder();
    const pass = enc.beginRenderPass({
      colorAttachments: [{ view: this.ctx.getCurrentTexture().createView(), loadOp: "clear", storeOp: "store", clearValue: { r: 0, g: 0, b: 0, a: 1 } }],
    });
    pass.setBindGroup(0, this.bind);
    pass.setPipeline(this.pipeline);
    pass.draw(3);
    if (this.orbitN > 1 && f.showOrbit) {
      pass.setPipeline(this.linePipeline);
      pass.setVertexBuffer(0, this.orbitBuf);
      pass.draw(this.orbitN);
    }
    pass.end();
    this.device.queue.submit([enc.finish()]);
  }
}
