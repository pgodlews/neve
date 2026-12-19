//! Coordinate conversions with no dependencies: the built-in engine of `neve.geo`.
//!
//! The arithmetic follows `neve.geo`'s NumPy code step by step (same series, same number of
//! Newton and latitude iterations), so the two agree to rounding.

use crate::{err, par, Result};

/// (semi-major axis in metres, flattening)
pub type Ellipsoid = (f64, f64);

pub const WGS84: Ellipsoid = (6378137.0, 1.0 / 298.257223563);
pub const GRS80: Ellipsoid = (6378137.0, 1.0 / 298.257222101);
pub const AIRY1830: Ellipsoid = (6377563.396, (6377563.396 - 6356256.909) / 6377563.396);
const ARCSEC: f64 = std::f64::consts::PI / (180.0 * 3600.0);
/// Ordnance Survey, "A guide to coordinate systems in Great Britain": WGS84 -> OSGB36,
/// position-vector convention (tx, ty, tz in m; rx, ry, rz in arc-seconds; s in ppm).
const HELMERT_WGS84_TO_OSGB36: [f64; 7] = [-446.448, 125.157, -542.060, -0.1502, -0.2470, -0.8421, 20.4894];
const R_WEB: f64 = 6378137.0;

/// A transverse Mercator projection by the Krüger series to sixth order in n (Karney 2011):
/// far below 1 mm within 3,900 km of the central meridian.
#[derive(Debug, Clone)]
pub struct TransverseMercator {
    e: f64,
    lon0: f64,
    k0: f64,
    e0: f64,
    n0: f64,
    a: f64,
    m0: f64,
    alpha: [f64; 6],
    beta: [f64; 6],
}

impl TransverseMercator {
    /// lat0, lon0 in degrees; k0 the scale on the central meridian; e0, n0 false easting
    /// and northing in metres.
    pub fn new(ellipsoid: Ellipsoid, lat0: f64, lon0: f64, k0: f64, e0: f64, n0: f64) -> Self {
        let (a, f) = ellipsoid;
        let n = f / (2.0 - f);
        let p = |k: i32| n.powi(k);
        let big_a = a / (1.0 + n) * (1.0 + p(2) / 4.0 + p(4) / 64.0 + p(6) / 256.0);
        let alpha = [
            n / 2.0 - 2.0 * p(2) / 3.0 + 5.0 * p(3) / 16.0 + 41.0 * p(4) / 180.0 - 127.0 * p(5) / 288.0
                + 7891.0 * p(6) / 37800.0,
            13.0 * p(2) / 48.0 - 3.0 * p(3) / 5.0 + 557.0 * p(4) / 1440.0 + 281.0 * p(5) / 630.0
                - 1983433.0 * p(6) / 1935360.0,
            61.0 * p(3) / 240.0 - 103.0 * p(4) / 140.0 + 15061.0 * p(5) / 26880.0 + 167603.0 * p(6) / 181440.0,
            49561.0 * p(4) / 161280.0 - 179.0 * p(5) / 168.0 + 6601661.0 * p(6) / 7257600.0,
            34729.0 * p(5) / 80640.0 - 3418889.0 * p(6) / 1995840.0,
            212378941.0 * p(6) / 319334400.0,
        ];
        let beta = [
            n / 2.0 - 2.0 * p(2) / 3.0 + 37.0 * p(3) / 96.0 - p(4) / 360.0 - 81.0 * p(5) / 512.0
                + 96199.0 * p(6) / 604800.0,
            p(2) / 48.0 + p(3) / 15.0 - 437.0 * p(4) / 1440.0 + 46.0 * p(5) / 105.0 - 1118711.0 * p(6) / 3870720.0,
            17.0 * p(3) / 480.0 - 37.0 * p(4) / 840.0 - 209.0 * p(5) / 4480.0 + 5569.0 * p(6) / 90720.0,
            4397.0 * p(4) / 161280.0 - 11.0 * p(5) / 504.0 - 830251.0 * p(6) / 7257600.0,
            4583.0 * p(5) / 161280.0 - 108847.0 * p(6) / 3991680.0,
            20648693.0 * p(6) / 638668800.0,
        ];
        let mut tm = TransverseMercator {
            e: (f * (2.0 - f)).sqrt(),
            lon0: lon0.to_radians(),
            k0,
            e0,
            n0,
            a: big_a,
            m0: 0.0,
            alpha,
            beta,
        };
        let xi0 = tm.tau_prime(lat0.to_radians().tan()).atan();
        let mut s = xi0;
        for (j, al) in alpha.iter().enumerate() {
            s += al * (2.0 * (j + 1) as f64 * xi0).sin();
        }
        tm.m0 = big_a * s;
        tm
    }

    /// The UTM zone of an EPSG code 32601-32660 (north) or 32701-32760 (south).
    pub fn utm(code: u32) -> Option<Self> {
        if (32601..=32660).contains(&code) || (32701..=32760).contains(&code) {
            let zone = (code % 100) as f64;
            let north = code < 32700;
            Some(Self::new(WGS84, 0.0, -183.0 + 6.0 * zone, 0.9996, 500000.0, if north { 0.0 } else { 10000000.0 }))
        } else {
            None
        }
    }

    pub fn bng() -> Self {
        Self::new(AIRY1830, 49.0, -2.0, 0.9996012717, 400000.0, -100000.0)
    }

    pub fn itm() -> Self {
        Self::new(GRS80, 53.5, -8.0, 0.99982, 600000.0, 750000.0)
    }

    #[inline]
    fn tau_prime(&self, tau: f64) -> f64 {
        let e = self.e;
        let r = (1.0 + tau * tau).sqrt();
        let sigma = (e * (e * tau / r).atanh()).sinh();
        tau * (1.0 + sigma * sigma).sqrt() - sigma * r
    }

    /// (easting, northing) in metres of a longitude/latitude in degrees on this ellipsoid.
    #[inline]
    pub fn forward(&self, lon: f64, lat: f64) -> (f64, f64) {
        let lam = lon.to_radians() - self.lon0;
        let taup = self.tau_prime(lat.to_radians().tan());
        let (sl, cl) = lam.sin_cos();
        let xip = taup.atan2(cl);
        let etap = (sl / (taup * taup + cl * cl).sqrt()).asinh();
        let (mut xi, mut eta) = (xip, etap);
        for (j, al) in self.alpha.iter().enumerate() {
            let k = 2.0 * (j + 1) as f64;
            let (s, c) = (k * xip).sin_cos();
            xi += al * s * (k * etap).cosh();
            eta += al * c * (k * etap).sinh();
        }
        (self.e0 + self.k0 * self.a * eta, self.n0 + self.k0 * (self.a * xi - self.m0))
    }

    /// (longitude, latitude) in degrees on this ellipsoid of an easting/northing.
    #[inline]
    pub fn inverse(&self, x: f64, y: f64) -> (f64, f64) {
        let xi = ((y - self.n0) / self.k0 + self.m0) / self.a;
        let eta = (x - self.e0) / (self.k0 * self.a);
        let (mut xip, mut etap) = (xi, eta);
        for (j, be) in self.beta.iter().enumerate() {
            let k = 2.0 * (j + 1) as f64;
            let (s, c) = (k * xi).sin_cos();
            xip -= be * s * (k * eta).cosh();
            etap -= be * c * (k * eta).sinh();
        }
        let she = etap.sinh();
        let (sx, cx) = xip.sin_cos();
        let taup = sx / (she * she + cx * cx).sqrt();
        let lam = she.atan2(cx);
        let e2 = self.e * self.e;
        let mut tau = taup;
        for _ in 0..6 {
            // Newton on tau'(tau) = taup; converges in 2-3 steps
            let ti = self.tau_prime(tau);
            tau += (taup - ti) / (1.0 + ti * ti).sqrt() * (1.0 + (1.0 - e2) * tau * tau)
                / ((1.0 - e2) * (1.0 + tau * tau).sqrt());
        }
        ((lam + self.lon0).to_degrees(), tau.atan().to_degrees())
    }
}

#[inline]
fn to_ecef(lon: f64, lat: f64, (a, f): Ellipsoid) -> [f64; 3] {
    let e2 = f * (2.0 - f);
    let (lam, phi) = (lon.to_radians(), lat.to_radians());
    let sp = phi.sin();
    let nu = a / (1.0 - e2 * sp * sp).sqrt();
    let cp = phi.cos();
    [nu * cp * lam.cos(), nu * cp * lam.sin(), nu * (1.0 - e2) * sp]
}

#[inline]
fn from_ecef([x, y, z]: [f64; 3], (a, f): Ellipsoid) -> (f64, f64) {
    let e2 = f * (2.0 - f);
    let p = x.hypot(y);
    let mut phi = z.atan2(p * (1.0 - e2));
    for _ in 0..8 {
        let sp = phi.sin();
        let nu = a / (1.0 - e2 * sp * sp).sqrt();
        phi = (z + e2 * nu * sp).atan2(p);
    }
    (y.atan2(x).to_degrees(), phi.to_degrees())
}

/// The 7-parameter Helmert shift between WGS84 and OSGB36 (a few metres out in places;
/// OSTN15 is the exact one).
#[derive(Debug, Clone)]
pub struct Helmert {
    m: [[f64; 3]; 3],
    inv: [[f64; 3]; 3],
    t: [f64; 3],
}

impl Helmert {
    fn wgs84_to_osgb36() -> Self {
        let [tx, ty, tz, rx, ry, rz, s] = HELMERT_WGS84_TO_OSGB36;
        let (rx, ry, rz, s) = (rx * ARCSEC, ry * ARCSEC, rz * ARCSEC, s * 1e-6);
        let k = 1.0 + s;
        let m = [[k, -rz * k, ry * k], [rz * k, k, -rx * k], [-ry * k, rx * k, k]];
        Helmert { m, inv: invert3(&m), t: [tx, ty, tz] }
    }

    #[inline]
    fn forward(&self, v: [f64; 3]) -> [f64; 3] {
        let m = &self.m;
        [
            m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2] + self.t[0],
            m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2] + self.t[1],
            m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2] + self.t[2],
        ]
    }

    #[inline]
    fn inverse(&self, v: [f64; 3]) -> [f64; 3] {
        let w = [v[0] - self.t[0], v[1] - self.t[1], v[2] - self.t[2]];
        let m = &self.inv;
        [
            m[0][0] * w[0] + m[0][1] * w[1] + m[0][2] * w[2],
            m[1][0] * w[0] + m[1][1] * w[1] + m[1][2] * w[2],
            m[2][0] * w[0] + m[2][1] * w[1] + m[2][2] * w[2],
        ]
    }
}

fn invert3(m: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let c = |r0: usize, c0: usize, r1: usize, c1: usize| m[r0][c0] * m[r1][c1] - m[r0][c1] * m[r1][c0];
    let det = m[0][0] * c(1, 1, 2, 2) - m[0][1] * c(1, 0, 2, 2) + m[0][2] * c(1, 0, 2, 1);
    [
        [c(1, 1, 2, 2) / det, -c(0, 1, 2, 2) / det, c(0, 1, 1, 2) / det],
        [-c(1, 0, 2, 2) / det, c(0, 0, 2, 2) / det, -c(0, 0, 1, 2) / det],
        [c(1, 0, 2, 1) / det, -c(0, 0, 2, 1) / det, c(0, 0, 1, 1) / det],
    ]
}

/// A coordinate reference system the built-in engine converts.
#[derive(Debug, Clone)]
pub enum Crs {
    /// EPSG:4326 or EPSG:4258 (ETRS89 is taken as WGS84: they differ by under 1 m in Europe)
    LonLat,
    /// EPSG:27700, through OSGB36 by the OS Helmert shift
    Bng(TransverseMercator, Helmert),
    /// EPSG:2157, Irish Transverse Mercator (GRS80)
    Itm(TransverseMercator),
    /// EPSG:326xx / 327xx
    Utm(TransverseMercator),
    /// EPSG:3857
    WebMercator,
}

impl Crs {
    pub fn from_epsg(code: u32) -> Result<Crs> {
        Ok(match code {
            4326 | 4258 => Crs::LonLat,
            27700 => Crs::Bng(TransverseMercator::bng(), Helmert::wgs84_to_osgb36()),
            2157 => Crs::Itm(TransverseMercator::itm()),
            3857 => Crs::WebMercator,
            _ => match TransverseMercator::utm(code) {
                Some(tm) => Crs::Utm(tm),
                None => return err(format!("EPSG:{code} is not built in; install pyproj for it")),
            },
        })
    }

    /// True if [`Crs::from_epsg`] accepts the code.
    pub fn supported(code: u32) -> bool {
        matches!(code, 4326 | 4258 | 27700 | 2157 | 3857) || TransverseMercator::utm(code).is_some()
    }

    /// WGS84 (longitude, latitude) of a point in this CRS.
    #[inline]
    pub fn to_lonlat(&self, x: f64, y: f64) -> (f64, f64) {
        match self {
            Crs::LonLat => (x, y),
            Crs::Bng(tm, h) => {
                let (lon, lat) = tm.inverse(x, y);
                from_ecef(h.inverse(to_ecef(lon, lat, AIRY1830)), WGS84)
            }
            Crs::Itm(tm) | Crs::Utm(tm) => tm.inverse(x, y),
            Crs::WebMercator => (
                (x / R_WEB).to_degrees(),
                (2.0 * (y / R_WEB).exp().atan() - std::f64::consts::FRAC_PI_2).to_degrees(),
            ),
        }
    }

    /// The point in this CRS of a WGS84 (longitude, latitude).
    #[inline]
    pub fn from_lonlat(&self, lon: f64, lat: f64) -> (f64, f64) {
        match self {
            Crs::LonLat => (lon, lat),
            Crs::Bng(tm, h) => {
                let (lo, la) = from_ecef(h.forward(to_ecef(lon, lat, WGS84)), AIRY1830);
                tm.forward(lo, la)
            }
            Crs::Itm(tm) | Crs::Utm(tm) => tm.forward(lon, lat),
            Crs::WebMercator => (
                R_WEB * lon.to_radians(),
                R_WEB * (std::f64::consts::FRAC_PI_4 + lat.to_radians() / 2.0).tan().ln(),
            ),
        }
    }
}

/// Convert points from one EPSG code to another, on `threads` threads (0: all cores).
/// Writes into `ox`, `oy`, which must be as long as `x` and `y`.
pub fn transform_into(x: &[f64], y: &[f64], src: u32, dst: u32, ox: &mut [f64], oy: &mut [f64], threads: usize) -> Result<()> {
    if x.len() != y.len() || ox.len() != x.len() || oy.len() != x.len() {
        return err("x and y must have the same length");
    }
    let (s, d) = (Crs::from_epsg(src)?, Crs::from_epsg(dst)?);
    par::for_chunks2(ox, oy, threads, |start, cx, cy| {
        for (k, (px, py)) in cx.iter_mut().zip(cy.iter_mut()).enumerate() {
            let i = start + k;
            let (lon, lat) = s.to_lonlat(x[i], y[i]);
            (*px, *py) = d.from_lonlat(lon, lat);
        }
    });
    Ok(())
}

/// [`transform_into`] returning new vectors.
pub fn transform(x: &[f64], y: &[f64], src: u32, dst: u32, threads: usize) -> Result<(Vec<f64>, Vec<f64>)> {
    let mut ox = vec![0.0; x.len()];
    let mut oy = vec![0.0; x.len()];
    transform_into(x, y, src, dst, &mut ox, &mut oy, threads)?;
    Ok((ox, oy))
}
