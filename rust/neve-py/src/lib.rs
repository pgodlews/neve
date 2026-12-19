//! Python bindings for `neve-decode` (module `neve_rs._neve_rs`).
//!
//! Every decode releases the GIL and runs on a pool of scoped threads, one job per
//! (tile, day) blob. Results are NumPy float32 arrays that take ownership of the
//! decoder's buffer (no copy), or are written straight into a caller's array
//! (`decode_into`), so a training batch can be filled without intermediate arrays.
//!
//! The decoding itself is `neve_decode::pack::Pack::tile`, unchanged: values are
//! bit-identical to the Python reference decoder.
//!
//! Encoding (`encode_safe`, `encode_wetdry`, `encode_day`) is `neve-encode`: blobs
//! byte-identical to the Python/numba encoder (`neve.safe.compress`,
//! `neve.wetdry.compress`, `neve.build.encode_day`). `neve.rust_encode` wraps these.
//!
//! The `geo_*` functions and `GeoTileIndex` are `neve-geo` (see `geo.rs`): coordinate
//! conversions, British National Grid references and catalogue tile lookup for `neve.geo`.

mod geo;

use std::borrow::Cow;
use std::path::PathBuf;
use std::sync::Arc;

use neve_decode::blob::{self, Options};
use neve_decode::cloudpack::CloudPack as RCloudPack;
use neve_decode::pack::{self, Pack as RPack, NTILES, NX, NY};
use neve_decode::progressive;
use neve_decode::Error;
use numpy::ndarray::{Array, IxDyn};
use numpy::{IntoPyArray, PyArrayDyn, PyReadonlyArray3, PyReadwriteArrayDyn, PyUntypedArrayMethods};
use pyo3::create_exception;
use pyo3::exceptions::{PyIOError, PyIndexError, PyNotImplementedError, PyRuntimeError, PyValueError};
use pyo3::types::PyDict;
use pyo3::prelude::*;
use pyo3::types::PyBytes;

create_exception!(
    _neve_rs,
    IntegrityError,
    PyValueError,
    "A checksum or digest does not match: corrupted data, or not the blob asked for."
);

fn err(e: Error) -> PyErr {
    match e {
        Error::Integrity(s) => IntegrityError::new_err(s),
        Error::Format(s) => PyValueError::new_err(s),
        Error::Io(e) => PyIOError::new_err(e.to_string()),
    }
}

fn fmt_err(s: String) -> Error {
    Error::Format(s)
}

fn nthreads(t: Option<usize>) -> usize {
    t.filter(|&t| t > 0).unwrap_or_else(pack::default_threads)
}

fn to_array<'py>(py: Python<'py>, v: Vec<f32>, shape: &[usize]) -> PyResult<Bound<'py, PyArrayDyn<f32>>> {
    let a = Array::from_shape_vec(IxDyn(shape), v)
        .map_err(|e| PyValueError::new_err(format!("shape {shape:?}: {e}")))?;
    Ok(a.into_pyarray(py)) // moves the Vec into the array: no copy
}

/// Raw pointer to the output buffer, shared by the worker threads. `decode_box`
/// checks before starting that every output element is written by at most one job
/// and that every write is in bounds, so the writes never overlap or overrun.
struct OutPtr(*mut f32, usize);
unsafe impl Send for OutPtr {}
unsafe impl Sync for OutPtr {}
impl OutPtr {
    /// Copy `src` to offset `at`. Caller guarantees at + src.len() <= len and that no
    /// other thread writes the same range.
    unsafe fn write(&self, at: usize, src: &[f32]) {
        debug_assert!(at + src.len() <= self.1);
        std::ptr::copy_nonoverlapping(src.as_ptr(), self.0.add(at), src.len());
    }
}

/// One (pack, day) to place in the output: hours h0..h1 of the day go to output times
/// t_off.. in channel ch.
#[derive(Clone, Copy)]
struct Item {
    pack: usize,
    day: usize,
    h0: usize,
    h1: usize,
    t_off: usize,
    ch: usize,
}

/// A tile that overlaps the requested rows and columns: rows r0..r1 (grid rows) and
/// runs of columns (output column, column within the tile, length).
struct TilePlan {
    t: usize,
    ty0: usize,
    ty: usize,
    tx: usize,
    r0: usize,
    r1: usize,
    runs: Vec<(usize, usize, usize)>,
}

fn plan_tiles(y0: usize, y1: usize, cols: &[usize]) -> Vec<TilePlan> {
    let mut plans = Vec::new();
    for (t, &((ty0, ty1), (tx0, tx1))) in pack::tiles().iter().enumerate() {
        let (r0, r1) = (y0.max(ty0), y1.min(ty1));
        if r0 >= r1 {
            continue;
        }
        let mut runs: Vec<(usize, usize, usize)> = Vec::new();
        for (j, &x) in cols.iter().enumerate() {
            if x < tx0 || x >= tx1 {
                continue;
            }
            let tj = x - tx0;
            if let Some(last) = runs.last_mut() {
                if last.0 + last.2 == j && last.1 + last.2 == tj {
                    last.2 += 1;
                    continue;
                }
            }
            runs.push((j, tj, 1));
        }
        if !runs.is_empty() {
            plans.push(TilePlan { t, ty0, ty: ty1 - ty0, tx: tx1 - tx0, r0, r1, runs });
        }
    }
    plans
}

/// Decode `items` for grid rows y0..y1 and the grid columns `cols` (any order, may
/// wrap) into `out`, a C-ordered (T, C, y1 - y0, len(cols)) float32 buffer. One job
/// per (item, tile); jobs run on `threads` threads and write their part directly.
fn decode_box(
    packs: &[Arc<RPack>],
    opts: &[Options],
    items: &[Item],
    (y0, y1): (usize, usize),
    cols: &[usize],
    shape: [usize; 4],
    out: &mut [f32],
    threads: usize,
) -> neve_decode::Result<()> {
    let [nt, nc, ny, nx] = shape;
    if !(y0 < y1 && y1 <= NY) {
        return Err(fmt_err(format!("rows {y0}..{y1} not within 0..{NY}")));
    }
    if cols.is_empty() || cols.iter().any(|&x| x >= NX) {
        return Err(fmt_err(format!("columns must be non-empty and below {NX}")));
    }
    let total = nt
        .checked_mul(nc)
        .and_then(|v| v.checked_mul(ny))
        .and_then(|v| v.checked_mul(nx));
    if ny != y1 - y0 || nx != cols.len() || total != Some(out.len()) {
        return Err(fmt_err(format!(
            "output shape {shape:?} does not match {} rows x {} columns",
            y1 - y0,
            cols.len()
        )));
    }
    let mut used = vec![false; nt * nc];
    for it in items {
        let p = packs
            .get(it.pack)
            .ok_or_else(|| fmt_err("bad pack index".into()))?;
        if it.day >= p.n_days() {
            return Err(fmt_err(format!(
                "{}: day {} out of range ({} days)",
                p.path.display(),
                it.day,
                p.n_days()
            )));
        }
        if !(it.h0 < it.h1 && it.h1 <= p.hours_per_day) {
            return Err(fmt_err(format!(
                "hours {}..{} not within 0..{}",
                it.h0, it.h1, p.hours_per_day
            )));
        }
        // checked: an offset near usize::MAX must not wrap round into the output
        if it.ch >= nc || it.t_off.checked_add(it.h1 - it.h0).is_none_or(|e| e > nt) {
            return Err(fmt_err(format!(
                "item (time {}+{}, channel {}) is outside the output {shape:?}",
                it.t_off,
                it.h1 - it.h0,
                it.ch
            )));
        }
        for k in 0..it.h1 - it.h0 {
            let u = &mut used[(it.t_off + k) * nc + it.ch];
            if *u {
                return Err(fmt_err(format!(
                    "two items write output time {} channel {}",
                    it.t_off + k,
                    it.ch
                )));
            }
            *u = true;
        }
    }
    let plans = plan_tiles(y0, y1, cols);
    let jobs: Vec<(usize, usize)> = (0..items.len())
        .flat_map(|i| (0..plans.len()).map(move |p| (i, p)))
        .collect();
    let dst = OutPtr(out.as_mut_ptr(), out.len());
    pack::par_map(
        jobs.len(),
        threads,
        |j| {
            let (i, pi) = jobs[j];
            let (it, pl) = (&items[i], &plans[pi]);
            let v = packs[it.pack].tile(pl.t, it.day, opts[it.pack])?;
            for h in it.h0..it.h1 {
                let to = it.t_off + h - it.h0;
                for r in pl.r0..pl.r1 {
                    let src = &v[(h * pl.ty + r - pl.ty0) * pl.tx..][..pl.tx];
                    let row = ((to * nc + it.ch) * ny + (r - y0)) * nx;
                    for &(oj, tj, n) in &pl.runs {
                        // in bounds: to < nt, ch < nc, r - y0 < ny, oj + n <= nx (checked
                        // above); exclusive: (to, ch) belongs to one item, (r, oj..) to
                        // one tile.
                        unsafe { dst.write(row + oj, &src[tj..tj + n]) };
                    }
                }
            }
            Ok(())
        },
        |_, ()| {},
    )
}

/// A month pack (.e5c) on the local file system.
#[pyclass(name = "Pack", module = "neve_rs._neve_rs", frozen, subclass)]
struct Pack {
    inner: Arc<RPack>,
    opt: Options,
}

impl Pack {
    fn tile_range(&self, t: usize) -> PyResult<((usize, usize), (usize, usize))> {
        if t >= NTILES {
            return Err(PyIndexError::new_err(format!("tile {t} out of range (0..{NTILES})")));
        }
        Ok(self.inner.tile_bounds(t))
    }

    fn run<'py>(
        &self,
        py: Python<'py>,
        items: Vec<Item>,
        rows: (usize, usize),
        cols: Vec<usize>,
        nt: usize,
        threads: Option<usize>,
    ) -> PyResult<Bound<'py, PyArrayDyn<f32>>> {
        let shape = [nt, 1, rows.1.saturating_sub(rows.0), cols.len()];
        let packs = [self.inner.clone()];
        let opts = [self.opt];
        let th = nthreads(threads);
        let v = py
            .detach(|| {
                let mut out = vec![f32::NAN; shape.iter().product()];
                decode_box(&packs, &opts, &items, rows, &cols, shape, &mut out, th).map(|_| out)
            })
            .map_err(err)?;
        to_array(py, v, &[nt, shape[2], shape[3]])
    }
}

#[pymethods]
impl Pack {
    /// Open a month pack. check_digest: compare every decoded blob with the digest of
    /// its values stored by the encoder (default; about 15 % of decode time).
    #[new]
    #[pyo3(signature = (path, check_digest=true))]
    fn new(py: Python<'_>, path: PathBuf, check_digest: bool) -> PyResult<Self> {
        let p = py.detach(|| RPack::open(&path)).map_err(err)?;
        Ok(Pack { inner: Arc::new(p), opt: Options { check_digest } })
    }

    #[getter]
    fn path(&self) -> String {
        self.inner.path.display().to_string()
    }

    #[getter]
    fn dates(&self) -> Vec<String> {
        self.inner.dates.clone()
    }

    /// Per day, "era5" (final) or "era5t" (provisional ERA5T); all "era5" when the
    /// header has no `products` key.
    #[getter]
    fn products(&self) -> Vec<String> {
        self.inner.products.clone()
    }

    #[getter]
    fn hours_per_day(&self) -> usize {
        self.inner.hours_per_day
    }

    #[getter]
    fn n_days(&self) -> usize {
        self.inner.n_days()
    }

    #[getter]
    fn check_digest(&self) -> bool {
        self.opt.check_digest
    }

    /// The pack header as a JSON string.
    #[getter]
    fn header_json(&self) -> String {
        self.inner.header.to_string()
    }

    /// Structure and index digests of every blob, without decoding; returns the blob count.
    fn verify(&self, py: Python<'_>) -> PyResult<usize> {
        py.detach(|| self.inner.verify()).map_err(err)
    }

    /// Tile t of day `day`: (hours, tile rows, tile columns).
    fn tile<'py>(&self, py: Python<'py>, t: usize, day: usize) -> PyResult<Bound<'py, PyArrayDyn<f32>>> {
        let ((y0, y1), (x0, x1)) = self.tile_range(t)?;
        if day >= self.inner.n_days() {
            return Err(PyIndexError::new_err(format!("day {day} out of range")));
        }
        let v = py.detach(|| self.inner.tile(t, day, self.opt)).map_err(err)?;
        to_array(py, v, &[self.inner.hours_per_day, y1 - y0, x1 - x0])
    }

    /// Tile t over the given day indexes, days decoded in parallel:
    /// (len(days) * hours, tile rows, tile columns).
    #[pyo3(signature = (t, days, threads=None))]
    fn tile_days<'py>(
        &self,
        py: Python<'py>,
        t: usize,
        days: Vec<usize>,
        threads: Option<usize>,
    ) -> PyResult<Bound<'py, PyArrayDyn<f32>>> {
        let ((y0, y1), (x0, x1)) = self.tile_range(t)?;
        let h = self.inner.hours_per_day;
        if days.is_empty() {
            return to_array(py, vec![], &[0, y1 - y0, x1 - x0]);
        }
        let items = days
            .iter()
            .enumerate()
            .map(|(k, &d)| Item { pack: 0, day: d, h0: 0, h1: h, t_off: k * h, ch: 0 })
            .collect();
        self.run(py, items, (y0, y1), (x0..x1).collect(), days.len() * h, threads)
    }

    /// Several tiles over the given day indexes, all (tile, day) blobs decoded in
    /// parallel: one (len(days) * hours, tile rows, tile columns) array per tile.
    #[pyo3(signature = (tiles, days=None, threads=None))]
    fn read_tiles<'py>(
        &self,
        py: Python<'py>,
        tiles: Vec<usize>,
        days: Option<Vec<usize>>,
        threads: Option<usize>,
    ) -> PyResult<Vec<Bound<'py, PyArrayDyn<f32>>>> {
        let h = self.inner.hours_per_day;
        let days = days.unwrap_or_else(|| (0..self.inner.n_days()).collect());
        let mut shapes = Vec::with_capacity(tiles.len());
        for &t in &tiles {
            let ((y0, y1), (x0, x1)) = self.tile_range(t)?;
            shapes.push([days.len() * h, y1 - y0, x1 - x0]);
        }
        if let Some(&d) = days.iter().find(|&&d| d >= self.inner.n_days()) {
            return Err(PyIndexError::new_err(format!("day {d} out of range")));
        }
        let th = nthreads(threads);
        let nd = days.len();
        let bufs = py
            .detach(|| {
                let mut bufs: Vec<Vec<f32>> = shapes.iter().map(|s| vec![0f32; s.iter().product()]).collect();
                pack::par_map(
                    tiles.len() * nd,
                    th,
                    |j| self.inner.tile(tiles[j / nd], days[j % nd], self.opt),
                    |j, v| {
                        let k = j % nd;
                        bufs[j / nd][k * v.len()..(k + 1) * v.len()].copy_from_slice(&v);
                    },
                )
                .map(|_| bufs)
            })
            .map_err(err)?;
        bufs.into_iter()
            .zip(shapes)
            .map(|(v, s)| to_array(py, v, &s))
            .collect()
    }

    /// Decode a box by grid indexes. days: day indexes in the month (default all), or
    /// hours: (start, end) month-hour indexes, end exclusive. rows: (y0, y1) grid rows,
    /// end exclusive (default all 721, 90 N first). cols: grid column indexes in
    /// output order, may wrap past 0 E (default all 1440). Returns (hours, rows, cols).
    #[pyo3(signature = (days=None, hours=None, rows=None, cols=None, threads=None))]
    fn read_index<'py>(
        &self,
        py: Python<'py>,
        days: Option<Vec<usize>>,
        hours: Option<(usize, usize)>,
        rows: Option<(usize, usize)>,
        cols: Option<Vec<usize>>,
        threads: Option<usize>,
    ) -> PyResult<Bound<'py, PyArrayDyn<f32>>> {
        let h = self.inner.hours_per_day;
        let nd = self.inner.n_days();
        let rows = rows.unwrap_or((0, NY));
        let cols = cols.unwrap_or_else(|| (0..NX).collect());
        let mut items = Vec::new();
        let nt;
        if let Some((a, b)) = hours {
            if days.is_some() {
                return Err(PyValueError::new_err("give days or hours, not both"));
            }
            if !(a < b && b <= nd * h) {
                return Err(PyValueError::new_err(format!(
                    "hours {a}..{b} not within 0..{}",
                    nd * h
                )));
            }
            for d in a / h..=(b - 1) / h {
                let (h0, h1) = (a.max(d * h) - d * h, b.min((d + 1) * h) - d * h);
                items.push(Item { pack: 0, day: d, h0, h1, t_off: d * h + h0 - a, ch: 0 });
            }
            nt = b - a;
        } else {
            let days = days.unwrap_or_else(|| (0..nd).collect());
            for (k, &d) in days.iter().enumerate() {
                items.push(Item { pack: 0, day: d, h0: 0, h1: h, t_off: k * h, ch: 0 });
            }
            nt = days.len() * h;
        }
        if nt == 0 {
            return to_array(py, vec![], &[0, rows.1.saturating_sub(rows.0), cols.len()]);
        }
        self.run(py, items, rows, cols, nt, threads)
    }

    fn __repr__(&self) -> String {
        format!(
            "neve_rs.Pack({:?}, {} days x {} hours)",
            self.inner.path.display().to_string(),
            self.inner.n_days(),
            self.inner.hours_per_day
        )
    }
}

/// Decode many (pack, day, hours) items into one C-contiguous float32 array
/// out[T, C, rows, cols], in parallel with the GIL released.
///
/// items: list of (pack, day, h0, h1, t, c): hours h0..h1 of `day` in `pack` go to
/// out[t : t + h1 - h0, c]. rows: (y0, y1) grid rows, end exclusive. cols: grid column
/// indexes in output order. No two items may write the same (t, c).
#[pyfunction]
#[pyo3(signature = (items, rows, cols, out, threads=None))]
fn decode_into(
    py: Python<'_>,
    items: Vec<(Bound<'_, Pack>, usize, usize, usize, usize, usize)>,
    rows: (usize, usize),
    cols: Vec<usize>,
    mut out: PyReadwriteArrayDyn<'_, f32>,
    threads: Option<usize>,
) -> PyResult<()> {
    let shp = out.shape().to_vec();
    if shp.len() != 4 {
        return Err(PyValueError::new_err(format!("out must be 4-D (T, C, Y, X), got {shp:?}")));
    }
    // a Fortran-ordered array is "contiguous" too, and as_slice_mut would hand out its
    // memory in Fortran order: the C-order offsets below would scatter the values
    if !out.is_c_contiguous() {
        return Err(PyValueError::new_err("out must be C-contiguous (numpy.ascontiguousarray)"));
    }
    let shape = [shp[0], shp[1], shp[2], shp[3]];
    let mut packs = Vec::with_capacity(items.len());
    let mut opts = Vec::with_capacity(items.len());
    let mut its = Vec::with_capacity(items.len());
    for (k, (p, day, h0, h1, t, c)) in items.iter().enumerate() {
        let p = p.get();
        packs.push(p.inner.clone());
        opts.push(p.opt);
        its.push(Item { pack: k, day: *day, h0: *h0, h1: *h1, t_off: *t, ch: *c });
    }
    let buf = out
        .as_slice_mut()
        .map_err(|_| PyValueError::new_err("out must be C-contiguous"))?;
    let th = nthreads(threads);
    py.detach(|| decode_box(&packs, &opts, &its, rows, &cols, shape, buf, th))
        .map_err(err)
}

/// Decode tile blobs (E5C1 or EWD1) held in one buffer: spans are (offset, length).
/// Returns one (T, Y, X) array per span. The caller checks pack index digests.
#[pyfunction]
#[pyo3(signature = (buf, spans, threads=None, check_digest=true))]
fn decode_blobs<'py>(
    py: Python<'py>,
    buf: Bound<'py, PyBytes>,
    spans: Vec<(usize, usize)>,
    threads: Option<usize>,
    check_digest: bool,
) -> PyResult<Vec<Bound<'py, PyArrayDyn<f32>>>> {
    let b: &[u8] = buf.as_bytes();
    for &(o, n) in &spans {
        if o.checked_add(n).is_none_or(|e| e > b.len()) {
            return Err(PyValueError::new_err(format!("span ({o}, {n}) outside the buffer")));
        }
    }
    let opt = Options { check_digest };
    let th = nthreads(threads);
    let res = py
        .detach(|| {
            let mut res: Vec<Option<(Vec<usize>, Vec<f32>)>> = (0..spans.len()).map(|_| None).collect();
            pack::par_map(
                spans.len(),
                th,
                |i| {
                    let (o, n) = spans[i];
                    blob::decode_any(&b[o..o + n], opt)
                },
                |i, (h, v)| res[i] = Some((vec![h.shape.0, h.shape.1, h.shape.2], v)),
            )
            .map(|_| res)
        })
        .map_err(err)?;
    res.into_iter()
        .map(|r| {
            let (s, v) = r.expect("every span decoded");
            to_array(py, v, &s)
        })
        .collect()
}

// ---------------------------------------------------------------- encoding

fn enc_err(e: neve_encode::Error) -> PyErr {
    match e {
        neve_encode::Error::Refused(s) => PyValueError::new_err(s),
        neve_encode::Error::Broken(s) => PyRuntimeError::new_err(s),
        e @ neve_encode::Error::Unsupported(_) => PyNotImplementedError::new_err(e.to_string()),
    }
}

type Shape3 = (usize, usize, usize);

/// The values of x in logical (C) order: borrowed when x is C-contiguous, else copied
/// (`as_slice` alone also accepts Fortran-ordered arrays and would return their memory
/// order, silently transposing the field).
fn input3<'a>(x: &'a PyReadonlyArray3<'_, f32>) -> PyResult<(Cow<'a, [f32]>, Shape3)> {
    let s = x.shape();
    let shape = (s[0], s[1], s[2]);
    if x.is_c_contiguous() {
        if let Ok(v) = x.as_slice() {
            return Ok((Cow::Borrowed(v), shape));
        }
    }
    Ok((Cow::Owned(x.as_array().iter().copied().collect()), shape))
}

/// `neve.safe.compress(x, eb, method, lo, hi, strict=, allow_const=, mask_coder=,
/// return_decoded=True)` for a float32 (T, Y, X) array without rules or a bound map.
/// Returns (blob, decoded float32 array). verify: decode the blob again (digest checked).
#[pyfunction]
#[pyo3(signature = (x, eb, method="hier2", lo=f64::NEG_INFINITY, hi=f64::INFINITY, strict=true,
                    allow_const=true, mask_coder="zstd", verify=true))]
#[allow(clippy::too_many_arguments)]
fn encode_safe<'py>(
    py: Python<'py>,
    x: PyReadonlyArray3<'py, f32>,
    eb: f64,
    method: &str,
    lo: f64,
    hi: f64,
    strict: bool,
    allow_const: bool,
    mask_coder: &str,
    verify: bool,
) -> PyResult<(Bound<'py, PyBytes>, Bound<'py, PyArrayDyn<f32>>)> {
    let o = neve_encode::safe::Options {
        method: neve_encode::safe::Method::parse(method).map_err(enc_err)?,
        lo,
        hi,
        strict,
        allow_const,
        mask_coder: neve_encode::safe::MaskCoder::parse(mask_coder).map_err(enc_err)?,
        verify,
    };
    let (v, shape) = input3(&x)?;
    let (b, y) = py.detach(|| neve_encode::safe::compress(&v, shape, eb, &o)).map_err(enc_err)?;
    Ok((PyBytes::new(py, &b), to_array(py, y, &[shape.0, shape.1, shape.2])?))
}

/// `neve.wetdry.compress(x, eb, method, dry_below, return_decoded=True, mask_coder)`.
#[pyfunction]
#[pyo3(signature = (x, eb, method="hier2", dry_below=0.0, mask_coder="ctx", verify=true))]
fn encode_wetdry<'py>(
    py: Python<'py>,
    x: PyReadonlyArray3<'py, f32>,
    eb: f64,
    method: &str,
    dry_below: f64,
    mask_coder: &str,
    verify: bool,
) -> PyResult<(Bound<'py, PyBytes>, Bound<'py, PyArrayDyn<f32>>)> {
    let o = neve_encode::wetdry::Options {
        method: neve_encode::safe::Method::parse(method).map_err(enc_err)?,
        dry_below,
        mask_coder: neve_encode::safe::MaskCoder::parse(mask_coder).map_err(enc_err)?,
        verify,
    };
    let (v, shape) = input3(&x)?;
    let (b, y) = py.detach(|| neve_encode::wetdry::compress(&v, shape, eb, &o)).map_err(enc_err)?;
    Ok((PyBytes::new(py, &b), to_array(py, y, &[shape.0, shape.1, shape.2])?))
}

/// `neve.build.encode_day` for one variable-day: x (T, 721, 1440) float32, tiers
/// [(tier, bound)]. Returns {tier: dict(blobs, encoded_sha256, decoded_sha256,
/// max_err_over_eb, bytes)}. threads: tiles encoded in parallel (default 1: the build
/// already runs one process per variable).
#[pyfunction]
#[pyo3(signature = (x, tiers, wetdry=false, lo=f64::NEG_INFINITY, hi=f64::INFINITY, method="hier2",
                    verify=true, threads=1, dry_below=0.0))]
#[allow(clippy::too_many_arguments)]
fn encode_day<'py>(
    py: Python<'py>,
    x: PyReadonlyArray3<'py, f32>,
    tiers: Vec<(usize, f64)>,
    wetdry: bool,
    lo: f64,
    hi: f64,
    method: &str,
    verify: bool,
    threads: Option<usize>,
    dry_below: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let (v, shape) = input3(&x)?;
    if (shape.1, shape.2) != (NY, NX) {
        return Err(PyValueError::new_err(format!("expected (T, {NY}, {NX}), got {shape:?}")));
    }
    let o = neve_encode::day::DayOptions {
        method: neve_encode::safe::Method::parse(method).map_err(enc_err)?,
        wetdry,
        dry_below,
        lo,
        hi,
        verify,
        threads: nthreads(threads),
    };
    let res = py
        .detach(|| neve_encode::day::encode_day(&v, shape.0, &tiers, &o))
        .map_err(enc_err)?;
    let out = PyDict::new(py);
    for r in res {
        let d = PyDict::new(py);
        let blobs: Vec<Bound<'py, PyBytes>> = r.blobs.iter().map(|b| PyBytes::new(py, b)).collect();
        d.set_item("blobs", blobs)?;
        d.set_item("encoded_sha256", r.encoded_sha256)?;
        d.set_item("decoded_sha256", r.decoded_sha256)?;
        d.set_item("max_err_over_eb", r.max_err_over_eb)?;
        d.set_item("bytes", r.bytes)?;
        out.set_item(r.tier, d)?;
    }
    Ok(out)
}

/// The libzstd the encoder links (byte identity needs the same as pyzstd's).
#[pyfunction]
fn zstd_version() -> String {
    neve_encode::zstd19::version()
}

/// zstd level 19 exactly as the encoder writes masks and exception lists. With
/// `zstd_version` this lets Python compare the encoder's zstd with pyzstd's by the
/// bytes they produce (`neve.backend`), not by a version string.
#[pyfunction]
fn zstd_compress19<'py>(py: Python<'py>, data: &[u8]) -> Bound<'py, PyBytes> {
    PyBytes::new(py, &neve_encode::zstd19::compress(data))
}

#[pyfunction]
fn default_threads() -> usize {
    pack::default_threads()
}

/// The 256 tiles, row-major: ((y0, y1), (x0, x1)).
#[pyfunction]
fn tiles() -> Vec<((usize, usize), (usize, usize))> {
    pack::tiles()
}

#[pyclass(name = "CloudPack", frozen)]
struct CloudPack {
    inner: Arc<RCloudPack>,
}

#[pymethods]
impl CloudPack {
    #[new]
    fn new(path: PathBuf) -> PyResult<Self> {
        Ok(Self {
            inner: Arc::new(RCloudPack::open(path).map_err(err)?),
        })
    }

    #[getter]
    fn rank(&self) -> usize {
        self.inner.rank
    }

    #[getter]
    fn shape(&self) -> Vec<usize> {
        if self.inner.rank == 2 {
            vec![self.inner.shape3.1, self.inner.shape3.2]
        } else {
            vec![self.inner.shape3.0, self.inner.shape3.1, self.inner.shape3.2]
        }
    }

    #[getter]
    fn progressive_stride(&self) -> Option<usize> {
        self.inner.progressive_stride()
    }

    fn verify(&self, py: Python<'_>) -> PyResult<usize> {
        let p = self.inner.clone();
        py.detach(move || p.verify()).map_err(err)
    }

    #[pyo3(signature = (t, y, x, threads=None))]
    fn read_slice<'py>(
        &self,
        py: Python<'py>,
        t: (usize, usize),
        y: (usize, usize),
        x: (usize, usize),
        threads: Option<usize>,
    ) -> PyResult<Bound<'py, PyArrayDyn<f32>>> {
        let p = self.inner.clone();
        let vals = py.detach(move || p.read_slice(t, y, x, threads)).map_err(err)?;
        to_array(py, vals, &[t.1 - t.0, y.1 - y.0, x.1 - x.0])
    }

    #[pyo3(signature = (threads=None))]
    fn read_preview<'py>(
        &self,
        py: Python<'py>,
        threads: Option<usize>,
    ) -> PyResult<Bound<'py, PyArrayDyn<f32>>> {
        let p = self.inner.clone();
        let rank = self.inner.rank;
        let ((ct, cy, cx), vals) = py.detach(move || p.read_preview(threads)).map_err(err)?;
        if rank == 2 {
            to_array(py, vals, &[cy, cx])
        } else {
            to_array(py, vals, &[ct, cy, cx])
        }
    }
}

#[pyfunction]
#[pyo3(signature = (blobs, threads=None))]
fn decode_progressive_bases<'py>(
    py: Python<'py>,
    blobs: Vec<Vec<u8>>,
    threads: Option<usize>,
) -> PyResult<Vec<Bound<'py, PyArrayDyn<f32>>>> {
    let n = blobs.len();
    let nw = nthreads(threads).min(n.max(1));
    let decoded: Vec<((usize, usize, usize), Vec<f32>)> = py
        .detach(move || -> neve_decode::Result<Vec<_>> {
            if nw <= 1 {
                return blobs
                    .iter()
                    .map(|b| {
                        let (h, v) = progressive::decode_base(b, Options::default())?;
                        Ok((h.coarse_shape(), v))
                    })
                    .collect();
            }
            let next = std::sync::atomic::AtomicUsize::new(0);
            let slots: Vec<std::sync::Mutex<Option<neve_decode::Result<_>>>> =
                (0..n).map(|_| std::sync::Mutex::new(None)).collect();
            std::thread::scope(|s| {
                for _ in 0..nw {
                    s.spawn(|| loop {
                        let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if i >= n {
                            break;
                        }
                        let res = progressive::decode_base(&blobs[i], Options::default())
                            .map(|(h, v)| (h.coarse_shape(), v));
                        *slots[i].lock().unwrap() = Some(res);
                    });
                }
            });
            slots.into_iter().map(|m| m.into_inner().unwrap().unwrap()).collect()
        })
        .map_err(err)?;
    decoded
        .into_iter()
        .map(|((ct, cy, cx), v)| to_array(py, v, &[ct, cy, cx]))
        .collect()
}

#[pyfunction]
#[pyo3(signature = (pairs, threads=None))]
fn decode_progressive_full<'py>(
    py: Python<'py>,
    pairs: Vec<(Vec<u8>, Vec<u8>)>,
    threads: Option<usize>,
) -> PyResult<Vec<Bound<'py, PyArrayDyn<f32>>>> {
    let n = pairs.len();
    let nw = nthreads(threads).min(n.max(1));
    let decoded: Vec<((usize, usize, usize), Vec<f32>)> = py
        .detach(move || -> neve_decode::Result<Vec<_>> {
            if nw <= 1 {
                return pairs
                    .iter()
                    .map(|(b, d)| {
                        let (h, v) = progressive::decode_full(b, d, Options::default())?;
                        Ok((h.shape, v))
                    })
                    .collect();
            }
            let next = std::sync::atomic::AtomicUsize::new(0);
            let slots: Vec<std::sync::Mutex<Option<neve_decode::Result<_>>>> =
                (0..n).map(|_| std::sync::Mutex::new(None)).collect();
            std::thread::scope(|s| {
                for _ in 0..nw {
                    s.spawn(|| loop {
                        let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if i >= n {
                            break;
                        }
                        let res = progressive::decode_full(&pairs[i].0, &pairs[i].1, Options::default())
                            .map(|(h, v)| (h.shape, v));
                        *slots[i].lock().unwrap() = Some(res);
                    });
                }
            });
            slots.into_iter().map(|m| m.into_inner().unwrap().unwrap()).collect()
        })
        .map_err(err)?;
    decoded
        .into_iter()
        .map(|((t, y, x), v)| to_array(py, v, &[t, y, x]))
        .collect()
}

#[pyfunction]
#[pyo3(signature = (x, eb, coarse_stride=4, lo=f64::NEG_INFINITY, hi=f64::INFINITY,
                    strict=true, allow_const=true, mask_coder="zstd", verify=true))]
#[allow(clippy::too_many_arguments)]
fn encode_progressive<'py>(
    py: Python<'py>,
    x: PyReadonlyArray3<'py, f32>,
    eb: f64,
    coarse_stride: usize,
    lo: f64,
    hi: f64,
    strict: bool,
    allow_const: bool,
    mask_coder: &str,
    verify: bool,
) -> PyResult<(
    Bound<'py, PyBytes>,
    Bound<'py, PyBytes>,
    Bound<'py, PyArrayDyn<f32>>,
    Bound<'py, PyArrayDyn<f32>>,
)> {
    let o = neve_encode::progressive::Options {
        coarse_stride,
        lo,
        hi,
        strict,
        allow_const,
        mask_coder: neve_encode::safe::MaskCoder::parse(mask_coder).map_err(enc_err)?,
        verify,
    };
    let (v, shape) = input3(&x)?;
    let (bb, db, yc, yf) = py
        .detach(|| neve_encode::progressive::compress_progressive(&v, shape, eb, &o))
        .map_err(enc_err)?;
    let cshape = [
        shape.0.div_ceil(coarse_stride),
        shape.1.div_ceil(coarse_stride),
        shape.2.div_ceil(coarse_stride),
    ];
    Ok((
        PyBytes::new(py, &bb),
        PyBytes::new(py, &db),
        to_array(py, yc, &cshape)?,
        to_array(py, yf, &[shape.0, shape.1, shape.2])?,
    ))
}

#[pymodule]
fn _neve_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Pack>()?;
    m.add_class::<CloudPack>()?;
    m.add_function(wrap_pyfunction!(decode_into, m)?)?;
    m.add_function(wrap_pyfunction!(decode_blobs, m)?)?;
    m.add_function(wrap_pyfunction!(decode_progressive_bases, m)?)?;
    m.add_function(wrap_pyfunction!(decode_progressive_full, m)?)?;
    m.add_function(wrap_pyfunction!(default_threads, m)?)?;
    m.add_function(wrap_pyfunction!(tiles, m)?)?;
    m.add_function(wrap_pyfunction!(encode_safe, m)?)?;
    m.add_function(wrap_pyfunction!(encode_progressive, m)?)?;
    m.add_function(wrap_pyfunction!(encode_wetdry, m)?)?;
    m.add_function(wrap_pyfunction!(encode_day, m)?)?;
    m.add_function(wrap_pyfunction!(zstd_version, m)?)?;
    m.add_function(wrap_pyfunction!(zstd_compress19, m)?)?;
    geo::register(m)?;
    m.add("IntegrityError", m.py().get_type::<IntegrityError>())?;
    m.add("HAS_VOXEL_BOUNDS", true)?;
    m.add("NY", NY)?;
    m.add("NX", NX)?;
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    Ok(())
}
