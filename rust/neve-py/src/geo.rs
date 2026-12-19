//! Bindings for `neve-geo`: the fast paths of `neve.geo`. Inputs are contiguous 1-D float64
//! (or int64) arrays; `neve.geo` prepares them. Every call releases the GIL and splits the
//! points over `threads` threads (default: all cores).

use neve_geo::{bng, crs, tiles::TileIndex};
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

fn verr(e: neve_geo::Error) -> PyErr {
    PyValueError::new_err(e.0)
}

fn slice<'a, T: numpy::Element>(a: &'a PyReadonlyArray1<'_, T>, what: &str) -> PyResult<&'a [T]> {
    a.as_slice().map_err(|_| PyValueError::new_err(format!("{what} must be a contiguous 1-D array")))
}

/// geo_transform(x, y, src, dst, threads=None) -> (x, y): convert points between two
/// EPSG codes the built-in engine knows (4326, 4258, 27700, 2157, 3857, UTM 326xx/327xx).
#[pyfunction]
#[pyo3(signature = (x, y, src, dst, threads=None))]
fn geo_transform<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    y: PyReadonlyArray1<'py, f64>,
    src: u32,
    dst: u32,
    threads: Option<usize>,
) -> PyResult<(Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>)> {
    let (xs, ys) = (slice(&x, "x")?, slice(&y, "y")?);
    let (ox, oy) = py.detach(|| crs::transform(xs, ys, src, dst, threads.unwrap_or(0))).map_err(verr)?;
    Ok((ox.into_pyarray(py), oy.into_pyarray(py)))
}

/// geo_supported(epsg) -> bool
#[pyfunction]
fn geo_supported(epsg: u32) -> bool {
    crs::Crs::supported(epsg)
}

/// geo_bng_refs(e, n, digits=10, sep=" ", threads=None) -> list[str]
#[pyfunction]
#[pyo3(signature = (e, n, digits=10, sep=" ", threads=None))]
fn geo_bng_refs<'py>(
    py: Python<'py>,
    e: PyReadonlyArray1<'py, f64>,
    n: PyReadonlyArray1<'py, f64>,
    digits: u32,
    sep: &str,
    threads: Option<usize>,
) -> PyResult<Vec<String>> {
    let (es, ns) = (slice(&e, "eastings")?, slice(&n, "northings")?);
    py.detach(|| bng::bng_refs(es, ns, digits, sep, threads.unwrap_or(0))).map_err(verr)
}

/// geo_bng_tiles(e, n, size=10000, threads=None) -> list[str]
#[pyfunction]
#[pyo3(signature = (e, n, size=10000, threads=None))]
fn geo_bng_tiles<'py>(
    py: Python<'py>,
    e: PyReadonlyArray1<'py, f64>,
    n: PyReadonlyArray1<'py, f64>,
    size: u32,
    threads: Option<usize>,
) -> PyResult<Vec<String>> {
    let (es, ns) = (slice(&e, "eastings")?, slice(&n, "northings")?);
    py.detach(|| bng::bng_tiles(es, ns, size, threads.unwrap_or(0))).map_err(verr)
}

/// geo_bng_parse(refs, threads=None) -> (eastings, northings, sizes)
#[pyfunction]
#[pyo3(signature = (refs, threads=None))]
#[allow(clippy::type_complexity)]
fn geo_bng_parse<'py>(
    py: Python<'py>,
    refs: Vec<String>,
    threads: Option<usize>,
) -> PyResult<(Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>)> {
    let (e, n, s) = py.detach(|| bng::bng_parse_many(&refs, threads.unwrap_or(0))).map_err(verr)?;
    Ok((e.into_pyarray(py), n.into_pyarray(py), s.into_pyarray(py)))
}

/// Which catalogue tile holds each point (`neve.geo.Catalog`); -1 for none.
#[pyclass(name = "GeoTileIndex", module = "neve_rs._neve_rs", frozen)]
pub struct GeoTileIndex {
    inner: TileIndex,
}

#[pymethods]
impl GeoTileIndex {
    /// Equal, aligned tiles of w x h with south-west corners (ox + kx*w, oy + ky*h).
    #[staticmethod]
    fn regular(ox: f64, oy: f64, w: f64, h: f64, kx: PyReadonlyArray1<'_, i64>, ky: PyReadonlyArray1<'_, i64>) -> PyResult<Self> {
        let inner = TileIndex::regular(ox, oy, w, h, slice(&kx, "kx")?, slice(&ky, "ky")?).map_err(verr)?;
        Ok(GeoTileIndex { inner })
    }

    /// Any tiles: an (n, 4) float64 array of (xmin, ymin, xmax, ymax) in catalogue order.
    #[staticmethod]
    fn irregular(bounds: PyReadonlyArray2<'_, f64>) -> PyResult<Self> {
        if bounds.shape()[1] != 4 {
            return Err(PyValueError::new_err("bounds must have shape (n, 4)"));
        }
        let a = bounds.as_array();
        let b: Vec<[f64; 4]> = a.rows().into_iter().map(|r| [r[0], r[1], r[2], r[3]]).collect();
        Ok(GeoTileIndex { inner: TileIndex::irregular(&b).map_err(verr)? })
    }

    /// lookup(x, y, threads=None) -> int64 array: the tile index of each point, -1 for none.
    #[pyo3(signature = (x, y, threads=None))]
    fn lookup<'py>(
        &self,
        py: Python<'py>,
        x: PyReadonlyArray1<'py, f64>,
        y: PyReadonlyArray1<'py, f64>,
        threads: Option<usize>,
    ) -> PyResult<Bound<'py, PyArray1<i64>>> {
        let (xs, ys) = (slice(&x, "x")?, slice(&y, "y")?);
        let out = py.detach(|| self.inner.lookup(xs, ys, threads.unwrap_or(0))).map_err(verr)?;
        Ok(out.into_pyarray(py))
    }

    fn __repr__(&self) -> String {
        match &self.inner {
            TileIndex::Regular { .. } => "<GeoTileIndex regular>".into(),
            TileIndex::Irregular { bounds, .. } => format!("<GeoTileIndex irregular, {} tiles>", bounds.len()),
        }
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(geo_transform, m)?)?;
    m.add_function(wrap_pyfunction!(geo_supported, m)?)?;
    m.add_function(wrap_pyfunction!(geo_bng_refs, m)?)?;
    m.add_function(wrap_pyfunction!(geo_bng_tiles, m)?)?;
    m.add_function(wrap_pyfunction!(geo_bng_parse, m)?)?;
    m.add_class::<GeoTileIndex>()?;
    m.add("HAS_GEO", true)?;
    Ok(())
}
