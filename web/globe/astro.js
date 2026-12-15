// Sun and Moon for the globe: where they are for a UTC time, in the Earth-fixed frame
// the globe is drawn in (x through 0°N 0°E, y through 0°N 90°E, z through the north
// pole; unit = Earth's equatorial radius), plus the shadow geometry used for eclipses.
// Plain ES module, no DOM: also used by the Node checks in test/.
//
// Formulae (Jean Meeus, "Astronomical Algorithms", 2nd ed.):
// * Sun: chapter 25, the low-accuracy method (mean elements + equation of the centre),
//   stated accuracy 0.01° in longitude. Aberration is applied, so this is where the Sun
//   is seen.
// * Moon: chapter 47, the full tables 47.A and 47.B (60 + 60 periodic terms from
//   ELP-2000/82), stated accuracy about 10" in longitude and 4" in latitude.
// * Sidereal time: chapter 12 (mean sidereal time at Greenwich, IAU 1982).
// Both bodies are kept in the mean ecliptic and equinox of date (no nutation: it would
// move the Sun, the Moon and the Earth's orientation together). UT1 is taken as UTC
// (they differ by less than 0.9 s). The Earth is a sphere here; see README.md for the
// measured accuracy.

export const RE_KM = 6378.137;             // Earth, equatorial radius
export const AU_RE = 149597870.7 / RE_KM;  // astronomical unit in Earth radii
export const SUN_R = 695700 / RE_KM;       // Sun's radius in Earth radii
export const MOON_R = 1737.4 / RE_KM;      // Moon's radius in Earth radii
export const SIDEREAL_MONTH_H = 27.321661 * 24;
// The Earth's shadow on the Moon is larger than the solid Earth's: the atmosphere is
// opaque to grazing sunlight. Eclipse predictions enlarge the shadow by about 2 %
// (Chauvenet 1/50; Danjon's rule is equivalent to within 0.5 %), which for the umbra is
// what this factor on the Earth's radius gives.
export const EARTH_SHADOW_R = 1.0128;

const RAD = Math.PI / 180;
const J2000 = 2451545.0;

// TAI - UTC in seconds, from the date given (IERS Bulletin C).
const LEAP = [
  ["1972-01-01", 10], ["1972-07-01", 11], ["1973-01-01", 12], ["1974-01-01", 13],
  ["1975-01-01", 14], ["1976-01-01", 15], ["1977-01-01", 16], ["1978-01-01", 17],
  ["1979-01-01", 18], ["1980-01-01", 19], ["1981-07-01", 20], ["1982-07-01", 21],
  ["1983-07-01", 22], ["1985-07-01", 23], ["1988-01-01", 24], ["1990-01-01", 25],
  ["1991-01-01", 26], ["1992-07-01", 27], ["1993-07-01", 28], ["1994-07-01", 29],
  ["1996-01-01", 30], ["1997-07-01", 31], ["1999-01-01", 32], ["2006-01-01", 33],
  ["2009-01-01", 34], ["2012-07-01", 35], ["2015-07-01", 36], ["2017-01-01", 37],
].map(([d, s]) => [Date.parse(d + "T00:00:00Z"), s]);

/** TT - UTC in seconds for a UTC time in ms since 1970. */
export function deltaT(ms) {
  let s = 10;
  for (const [t, v] of LEAP) if (ms >= t) s = v;
  return s + 32.184;
}
/** Julian date (UT) of a UTC time in ms since 1970. */
export const julianDate = (ms) => ms / 86400000 + 2440587.5;
/** Julian centuries of Terrestrial Time since J2000.0. */
export const centuriesTT = (ms) => (julianDate(ms) + deltaT(ms) / 86400 - J2000) / 36525;

const norm360 = (x) => ((x % 360) + 360) % 360;

/** Greenwich mean sidereal time, degrees (Meeus 12.4). */
export function gmst(ms) {
  const d = julianDate(ms) - J2000, T = d / 36525;
  return norm360(280.46061837 + 360.98564736629 * d + 0.000387933 * T * T - (T * T * T) / 38710000);
}
/** Mean obliquity of the ecliptic, degrees (Meeus 22.2). */
export const obliquity = (T) =>
  23 + 26 / 60 + (21.448 - 46.815 * T - 0.00059 * T * T + 0.001813 * T * T * T) / 3600;

/** The Sun: ecliptic longitude (degrees, mean equinox of date, aberration applied),
 *  latitude 0, distance in AU. T: Julian centuries TT. */
export function sunEcliptic(T) {
  const L0 = 280.46646 + 36000.76983 * T + 0.0003032 * T * T;
  const M = (357.52911 + 35999.05029 * T - 0.0001537 * T * T) * RAD;
  const e = 0.016708634 - 0.000042037 * T - 0.0000001267 * T * T;
  const C = (1.914602 - 0.004817 * T - 0.000014 * T * T) * Math.sin(M) +
    (0.019993 - 0.000101 * T) * Math.sin(2 * M) + 0.000289 * Math.sin(3 * M);
  const R = (1.000001018 * (1 - e * e)) / (1 + e * Math.cos(M + C * RAD));
  return { lon: norm360(L0 + C - 0.00569 / R), lat: 0, dist: R };
}

// Meeus table 47.A: multiples of D, M, M', F; coefficient of the sine (longitude,
// 1e-6 degree) and of the cosine (distance, 1e-3 km).
const LR = [
  0, 0, 1, 0, 6288774, -20905355, 2, 0, -1, 0, 1274027, -3699111, 2, 0, 0, 0, 658314, -2955968,
  0, 0, 2, 0, 213618, -569925, 0, 1, 0, 0, -185116, 48888, 0, 0, 0, 2, -114332, -3149,
  2, 0, -2, 0, 58793, 246158, 2, -1, -1, 0, 57066, -152138, 2, 0, 1, 0, 53322, -170733,
  2, -1, 0, 0, 45758, -204586, 0, 1, -1, 0, -40923, -129620, 1, 0, 0, 0, -34720, 108743,
  0, 1, 1, 0, -30383, 104755, 2, 0, 0, -2, 15327, 10321, 0, 0, 1, 2, -12528, 0,
  0, 0, 1, -2, 10980, 79661, 4, 0, -1, 0, 10675, -34782, 0, 0, 3, 0, 10034, -23210,
  4, 0, -2, 0, 8548, -21636, 2, 1, -1, 0, -7888, 24208, 2, 1, 0, 0, -6766, 30824,
  1, 0, -1, 0, -5163, -8379, 1, 1, 0, 0, 4987, -16675, 2, -1, 1, 0, 4036, -12831,
  2, 0, 2, 0, 3994, -10445, 4, 0, 0, 0, 3861, -11650, 2, 0, -3, 0, 3665, 14403,
  0, 1, -2, 0, -2689, -7003, 2, 0, -1, 2, -2602, 0, 2, -1, -2, 0, 2390, 10056,
  1, 0, 1, 0, -2348, 6322, 2, -2, 0, 0, 2236, -9884, 0, 1, 2, 0, -2120, 5751,
  0, 2, 0, 0, -2069, 0, 2, -2, -1, 0, 2048, -4950, 2, 0, 1, -2, -1773, 4130,
  2, 0, 0, 2, -1595, 0, 4, -1, -1, 0, 1215, -3958, 0, 0, 2, 2, -1110, 0,
  3, 0, -1, 0, -892, 3258, 2, 1, 1, 0, -810, 2616, 4, -1, -2, 0, 759, -1897,
  0, 2, -1, 0, -713, -2117, 2, 2, -1, 0, -700, 2354, 2, 1, -2, 0, 691, 0,
  2, -1, 0, -2, 596, 0, 4, 0, 1, 0, 549, -1423, 0, 0, 4, 0, 537, -1117,
  4, -1, 0, 0, 520, -1571, 1, 0, -2, 0, -487, -1739, 2, 1, 0, -2, -399, 0,
  0, 0, 2, -2, -381, -4421, 1, 1, 1, 0, 351, 0, 3, 0, -2, 0, -340, 0,
  4, 0, -3, 0, 330, 0, 2, -1, 2, 0, 327, 0, 0, 2, 1, 0, -323, 1165,
  1, 1, -1, 0, 299, 0, 2, 0, 3, 0, 294, 0, 2, 0, -1, -2, 0, 8752,
];
// Meeus table 47.B: multiples of D, M, M', F; coefficient of the sine (latitude,
// 1e-6 degree).
const B = [
  0, 0, 0, 1, 5128122, 0, 0, 1, 1, 280602, 0, 0, 1, -1, 277693, 2, 0, 0, -1, 173237,
  2, 0, -1, 1, 55413, 2, 0, -1, -1, 46271, 2, 0, 0, 1, 32573, 0, 0, 2, 1, 17198,
  2, 0, 1, -1, 9266, 0, 0, 2, -1, 8822, 2, -1, 0, -1, 8216, 2, 0, -2, -1, 4324,
  2, 0, 1, 1, 4200, 2, 1, 0, -1, -3359, 2, -1, -1, 1, 2463, 2, -1, 0, 1, 2211,
  2, -1, -1, -1, 2065, 0, 1, -1, -1, -1870, 4, 0, -1, -1, 1828, 0, 1, 0, 1, -1794,
  0, 0, 0, 3, -1749, 0, 1, -1, 1, -1565, 1, 0, 0, 1, -1491, 0, 1, 1, 1, -1475,
  0, 1, 1, -1, -1410, 0, 1, 0, -1, -1344, 1, 0, 0, -1, -1335, 0, 0, 3, 1, 1107,
  4, 0, 0, -1, 1021, 4, 0, -1, 1, 833, 0, 0, 1, -3, 777, 4, 0, -2, 1, 671,
  2, 0, 0, -3, 607, 2, 0, 2, -1, 596, 2, -1, 1, -1, 491, 2, 0, -2, 1, -451,
  0, 0, 3, -1, 439, 2, 0, 2, 1, 422, 2, 0, -3, -1, 421, 2, 1, -1, 1, -366,
  2, 1, 0, 1, -351, 4, 0, 0, 1, 331, 2, -1, 1, 1, 315, 2, -2, 0, -1, 302,
  0, 0, 1, 3, -283, 2, 1, 1, -1, -229, 1, 1, 0, -1, 223, 1, 1, 0, 1, 223,
  0, 1, -2, -1, -220, 2, 1, -1, -1, -220, 1, 0, 1, 1, -185, 2, -1, -2, -1, 181,
  0, 1, 2, 1, -177, 4, 0, -2, -1, 176, 4, -1, -1, -1, 166, 1, 0, 1, -1, -164,
  4, 0, 1, -1, 132, 1, 0, -1, -1, -119, 4, -1, 0, -1, 115, 2, -2, 0, 1, 107,
];

/** The Moon: geocentric ecliptic longitude and latitude (degrees, mean equinox of
 *  date) and distance in km. T: Julian centuries TT. */
export function moonEcliptic(T) {
  const T2 = T * T, T3 = T2 * T, T4 = T3 * T;
  const Lp = 218.3164477 + 481267.88123421 * T - 0.0015786 * T2 + T3 / 538841 - T4 / 65194000;
  const D = (297.8501921 + 445267.1114034 * T - 0.0018819 * T2 + T3 / 545868 - T4 / 113065000) * RAD;
  const M = (357.5291092 + 35999.0502909 * T - 0.0001536 * T2 + T3 / 24490000) * RAD;
  const Mp = (134.9633964 + 477198.8675055 * T + 0.0087414 * T2 + T3 / 69699 - T4 / 14712000) * RAD;
  const F = (93.272095 + 483202.0175233 * T - 0.0036539 * T2 - T3 / 3526000 + T4 / 863310000) * RAD;
  const A1 = (119.75 + 131.849 * T) * RAD, A2 = (53.09 + 479264.29 * T) * RAD, A3 = (313.45 + 481266.484 * T) * RAD;
  const E = 1 - 0.002516 * T - 0.0000074 * T2, E2 = E * E;
  const ecc = (m) => (m === 0 ? 1 : Math.abs(m) === 1 ? E : E2);
  let sl = 0, sr = 0, sb = 0;
  for (let i = 0; i < LR.length; i += 6) {
    const a = LR[i] * D + LR[i + 1] * M + LR[i + 2] * Mp + LR[i + 3] * F, k = ecc(LR[i + 1]);
    sl += LR[i + 4] * k * Math.sin(a);
    sr += LR[i + 5] * k * Math.cos(a);
  }
  for (let i = 0; i < B.length; i += 5) {
    sb += B[i + 4] * ecc(B[i + 1]) * Math.sin(B[i] * D + B[i + 1] * M + B[i + 2] * Mp + B[i + 3] * F);
  }
  const L = Lp * RAD;
  sl += 3958 * Math.sin(A1) + 1962 * Math.sin(L - F) + 318 * Math.sin(A2);
  sb += -2235 * Math.sin(L) + 382 * Math.sin(A3) + 175 * Math.sin(A1 - F) + 175 * Math.sin(A1 + F) +
    127 * Math.sin(L - Mp) - 115 * Math.sin(L + Mp);
  return { lon: norm360(Lp + sl / 1e6), lat: sb / 1e6, dist: 385000.56 + sr / 1000 };
}

/** Ecliptic (degrees) to a unit vector in the equator-of-date frame (x to the equinox). */
function eclToEq(lon, lat, eps) {
  const l = lon * RAD, b = lat * RAD, e = eps * RAD;
  const cb = Math.cos(b), sb = Math.sin(b), sl = Math.sin(l);
  return [cb * Math.cos(l), Math.cos(e) * cb * sl - Math.sin(e) * sb, Math.sin(e) * cb * sl + Math.cos(e) * sb];
}
/** Rotate an equator-of-date vector into the Earth-fixed frame (sidereal angle in degrees). */
export function eqToEarth([x, y, z], theta) {
  const c = Math.cos(theta * RAD), s = Math.sin(theta * RAD);
  return [x * c + y * s, -x * s + y * c, z];
}
const scale = (v, k) => [v[0] * k, v[1] * k, v[2] * k];
export const toLatLon = ([x, y, z]) => {
  const r = Math.hypot(x, y, z);
  return { lat: Math.asin(z / r) / RAD, lon: Math.atan2(y, x) / RAD };
};

/** The Moon in the equator-of-date frame (not rotating with the Earth), Earth radii. */
export function moonInertial(ms) {
  const T = centuriesTT(ms), m = moonEcliptic(T);
  return scale(eclToEq(m.lon, m.lat, obliquity(T)), m.dist / RE_KM);
}

/** Everything the renderer needs for one instant (UTC ms since 1970). Vectors are
 *  Earth-fixed, in Earth radii. */
export function ephemeris(ms) {
  const T = centuriesTT(ms), eps = obliquity(T), theta = gmst(ms);
  const s = sunEcliptic(T), m = moonEcliptic(T);
  const sunDir = eqToEarth(eclToEq(s.lon, 0, eps), theta);
  const sunDist = s.dist * AU_RE;
  const moonDist = m.dist / RE_KM;
  const moon = scale(eqToEarth(eclToEq(m.lon, m.lat, eps), theta), moonDist);
  // The Moon's north pole is within 1.6° of the ecliptic pole; librations are ignored,
  // so the Moon's 0° meridian is drawn facing the Earth's centre exactly.
  const eclPole = eqToEarth(eclToEq(0, 90, eps), theta);
  const sub = toLatLon(sunDir), subMoon = toLatLon(moon);
  // elongation and illuminated fraction of the Moon's disc, seen from the Earth's centre
  const cosE = (sunDir[0] * moon[0] + sunDir[1] * moon[1] + sunDir[2] * moon[2]) / moonDist;
  const elong = Math.acos(Math.max(-1, Math.min(1, cosE)));
  const phaseAngle = Math.atan2(sunDist * Math.sin(elong), moonDist - sunDist * cosE);
  return {
    ms, gmst: theta, obliquity: eps,
    sunDir, sunDist, sun: scale(sunDir, sunDist), subsolar: sub,
    moon, moonDist, moonDistKm: m.dist, sublunar: subMoon, eclPole,
    elongation: elong / RAD,
    moonLit: (1 + Math.cos(phaseAngle)) / 2,
    waxing: norm360(m.lon - s.lon) < 180,
  };
}

// --- shadows ------------------------------------------------------------------------

/** Area of the overlap of two discs of radii a and b whose centres are d apart,
 *  divided by the area of the first disc (0..1). The same function is in the shader. */
export function discOverlap(a, b, d) {
  if (d >= a + b) return 0;
  if (d <= Math.abs(a - b)) return b >= a ? 1 : (b * b) / (a * a);
  const x = (d * d + a * a - b * b) / (2 * d), y = (d * d + b * b - a * a) / (2 * d);
  const h = Math.sqrt(Math.max(0, a * a - x * x));
  const area = a * a * Math.acos(Math.max(-1, Math.min(1, x / a))) +
    b * b * Math.acos(Math.max(-1, Math.min(1, y / b))) - d * h;
  return area / (Math.PI * a * a);
}
const sub3 = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const len3 = (a) => Math.hypot(a[0], a[1], a[2]);
const cross3 = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const dot3 = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];

/** Fraction (0..1) of the Sun's disc hidden by a sphere (centre c, radius r) as seen
 *  from point p; sun is the Sun's position. Angles are small, so tangents stand in for
 *  them. 0 when the sphere is behind the viewer. */
export function sunHidden(p, sun, c, r) {
  const ts = sub3(sun, p), tc = sub3(c, p);
  const ds = len3(ts), dc = len3(tc);
  if (dot3(ts, tc) <= 0) return 0;
  const sep = len3(cross3(ts, tc)) / (ds * dc); // sine of the separation
  return discOverlap(SUN_R / ds, r / dc, sep);
}

/** Where the line from the Sun through the Moon's centre meets the Earth (the centre of
 *  the Moon's shadow), or null when it misses: {lat, lon} in degrees. */
export function shadowAxisPoint(eph) {
  const d = sub3(eph.moon, eph.sun), n = len3(d);
  const u = [d[0] / n, d[1] / n, d[2] / n];
  const b = dot3(eph.moon, u), c = dot3(eph.moon, eph.moon) - 1;
  const disc = b * b - c;
  if (disc < 0) return null;
  const t = -b - Math.sqrt(disc);
  if (t < 0) return null;
  return toLatLon([eph.moon[0] + t * u[0], eph.moon[1] + t * u[1], eph.moon[2] + t * u[2]]);
}

/** The Moon's path over one sidereal month centred on `ms`, as n + 1 points in the
 *  equator-of-date frame (Float64Array, xyz triples, Earth radii). Rotate with
 *  eqToEarth(p, gmst) to draw it on the Earth-fixed globe. */
export function moonOrbit(ms, n = 240) {
  const out = new Float64Array(3 * (n + 1));
  for (let i = 0; i <= n; i++) {
    out.set(moonInertial(ms + (i / n - 0.5) * SIDEREAL_MONTH_H * 3600000), 3 * i);
  }
  return out;
}
