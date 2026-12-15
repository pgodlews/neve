// Checks of astro.js (Sun, Moon, shadows) that need nothing but Node:
//
//   node web/globe/test/astro.mjs [--json FILE]
//
// 1. Meeus' worked examples (the Moon of 1992 April 12, the Sun of 1992 October 13).
// 2. Solar eclipses: where the axis of the Moon's shadow meets the Earth at the published
//    instant of greatest eclipse, against the published point (NASA eclipse bulletins,
//    F. Espenak), and how much of the Sun is hidden there.
// 3. Lunar eclipses: the contact times U1..U4 found from the shadow function, against
//    the published ones.
// With --json it also writes positions for a list of dates, for compare_erfa.py.
import { writeFileSync } from "node:fs";
import * as A from "../astro.js";

const RAD = Math.PI / 180;
let bad = 0;
const check = (name, ok, text) => { if (!ok) bad++; console.log(`${ok ? "ok  " : "FAIL"} ${name}: ${text}`); };

// --- 1. worked examples --------------------------------------------------------------
{
  const T = (2448724.5 - 2451545) / 36525; // 1992 April 12, 0h TD (Meeus example 47.a)
  const m = A.moonEcliptic(T);
  const d = [m.lon - 133.162655, m.lat - -3.229126, m.dist - 368409.7];
  check("Moon 1992-04-12 (Meeus 47.a)", Math.abs(d[0]) < 2e-6 && Math.abs(d[1]) < 2e-6 && Math.abs(d[2]) < 0.1,
    `lon ${m.lon.toFixed(6)} (133.162655), lat ${m.lat.toFixed(6)} (-3.229126), dist ${m.dist.toFixed(1)} km (368409.7)`);
  const Ts = (2448908.5 - 2451545) / 36525; // 1992 October 13, 0h TD (Meeus example 25.a)
  const s = A.sunEcliptic(Ts);
  // true longitude 199.90988, R 0.99766; here aberration is already applied
  const lonTrue = s.lon + 0.00569 / s.dist;
  check("Sun 1992-10-13 (Meeus 25.a)", Math.abs(lonTrue - 199.90988) < 2e-5 && Math.abs(s.dist - 0.99766) < 1e-5,
    `true lon ${lonTrue.toFixed(5)} (199.90988), R ${s.dist.toFixed(5)} (0.99766)`);
  // Meeus example 12.a: 1987 April 10, 0h UT: mean sidereal time 13h10m46.3668s
  const g = A.gmst(Date.UTC(1987, 3, 10)), want = (13 + 10 / 60 + 46.3668 / 3600) * 15;
  check("GMST 1987-04-10 (Meeus 12.a)", Math.abs(g - want) < 1e-5, `${g.toFixed(6)} deg (${want.toFixed(6)})`);
}

// --- 2. solar eclipses ---------------------------------------------------------------
// instant of greatest eclipse (UTC) and its point (geodetic latitude, longitude east)
const SOLAR = [
  ["2017-08-21T18:25:32Z", 36.97, -87.67, "total"],
  ["2019-07-02T19:22:58Z", -17.39, -108.97, "total"],
  ["2020-06-21T06:40:05Z", 30.52, 79.67, "annular"],
  ["2023-10-14T17:59:32Z", 11.37, -83.10, "annular"],
  ["2024-04-08T18:17:20Z", 25.29, -104.14, "total"],
  ["2026-08-12T17:46:06Z", 65.23, -25.23, "total"],
];
const geocentric = (lat) => Math.atan(0.99330562 * Math.tan(lat * RAD)) / RAD;
const arcKm = (a, b) => {
  const p = (x) => [Math.cos(x.lat * RAD) * Math.cos(x.lon * RAD), Math.cos(x.lat * RAD) * Math.sin(x.lon * RAD), Math.sin(x.lat * RAD)];
  const u = p(a), v = p(b);
  return Math.acos(Math.min(1, u[0] * v[0] + u[1] * v[1] + u[2] * v[2])) * A.RE_KM;
};
for (const [iso, lat, lon, kind] of SOLAR) {
  const e = A.ephemeris(Date.parse(iso)), p = A.shadowAxisPoint(e);
  if (!p) { check(`solar eclipse ${iso}`, false, "the shadow axis misses the Earth"); continue; }
  const km = arcKm(p, { lat: geocentric(lat), lon });
  const q = [Math.cos(p.lat * RAD) * Math.cos(p.lon * RAD), Math.cos(p.lat * RAD) * Math.sin(p.lon * RAD), Math.sin(p.lat * RAD)];
  const hidden = A.sunHidden(q, e.sun, e.moon, A.MOON_R);
  check(`solar eclipse ${iso.slice(0, 16)} (${kind})`, km < 120 && (kind === "total" ? hidden > 0.999 : hidden > 0.85 && hidden < 0.999),
    `shadow axis at ${p.lat.toFixed(2)}, ${p.lon.toFixed(2)}; published ${lat}, ${lon}; ${km.toFixed(0)} km apart; Sun hidden there ${(100 * hidden).toFixed(1)} %`);
}

// --- 3. lunar eclipses ---------------------------------------------------------------
// published umbral contacts (UTC): U1 partial begins, U2 total begins, U3 total ends,
// U4 partial ends
const LUNAR = [
  ["2018-07-27", ["18:24:27", "19:30:15", "21:13:12", "22:19:00"]],
  ["2022-11-08", ["09:09:12", "10:16:39", "11:41:37", "12:49:03"]],
  ["2025-03-14", ["05:09:40", "06:26:06", "07:31:26", "08:47:52"]],
  ["2025-09-07", ["16:27:09", "17:30:48", "18:52:51", "19:56:31"]],
];
// Umbral contacts are defined by the centre of the Sun's limb geometry: the Moon's limb
// touches the umbra, i.e. the limb point nearest to (U1, U4) or farthest from (U2, U3)
// the shadow axis starts or stops seeing any of the Sun.
function limbLight(ms) {
  const e = A.ephemeris(ms);
  const axis = e.sunDir.map((x) => -x); // shadow axis direction (from the Earth, away from the Sun)
  const along = e.moon[0] * axis[0] + e.moon[1] * axis[1] + e.moon[2] * axis[2];
  const off = e.moon.map((x, i) => x - along * axis[i]);
  const n = Math.hypot(...off) || 1, u = off.map((x) => x / n);
  const pt = (k) => e.moon.map((x, i) => x + k * A.MOON_R * u[i]);
  const lit = (p) => 1 - A.sunHidden(p, e.sun, [0, 0, 0], A.EARTH_SHADOW_R);
  return { near: lit(pt(-1)), far: lit(pt(1)) };
}
function crossing(t0, t1, f) { // f changes sign once between t0 and t1
  let a = t0, b = t1, fa = f(a);
  for (let i = 0; i < 40; i++) {
    const m = (a + b) / 2, fm = f(m);
    if ((fm > 0) === (fa > 0)) { a = m; fa = fm; } else b = m;
  }
  return (a + b) / 2;
}
for (const [day, pub] of LUNAR) {
  const t = pub.map((h) => Date.parse(`${day}T${h}Z`)), mid = (t[1] + t[2]) / 2, H = 3600000;
  const eps = 1e-9;
  const got = [
    crossing(t[0] - H / 2, mid, (x) => limbLight(x).near - eps),
    crossing(t[0], mid, (x) => limbLight(x).far - eps),
    crossing(mid, t[3], (x) => eps - limbLight(x).far),
    crossing(mid, t[3] + H / 2, (x) => eps - limbLight(x).near),
  ];
  const d = got.map((g, i) => (g - t[i]) / 1000);
  check(`lunar eclipse ${day}`, d.every((x) => Math.abs(x) < 150),
    `U1..U4 computed minus published: ${d.map((x) => `${x >= 0 ? "+" : ""}${x.toFixed(0)} s`).join(", ")}`);
}

// --- positions for compare_erfa.py ---------------------------------------------------
const j = process.argv.indexOf("--json");
if (j >= 0) {
  const rows = [];
  for (let y = 1979; y <= 2026; y++) {
    for (let k = 0; k < 6; k++) {
      const ms = Date.UTC(y, 2 * k, 1 + ((y * 7 + k * 11) % 27), (y * 5 + k * 7) % 24, 17, 0);
      const e = A.ephemeris(ms);
      rows.push({ ms, sun: e.sun, moon: e.moon, deltaT: A.deltaT(ms) });
    }
  }
  writeFileSync(process.argv[j + 1], JSON.stringify(rows));
  console.log(`wrote ${rows.length} positions to ${process.argv[j + 1]}`);
}
console.log(bad ? `${bad} check(s) FAILED` : "all checks passed");
process.exit(bad ? 1 : 0);
