//! Python bindings for `neve-decode` (module `neve_rs._neve_rs`).
//!
//! Every decode releases the GIL and runs on a pool of scoped threads, one job per
//! (tile, day) blob. Results are NumPy float32 arrays that take ownership of the
//! decoder's buffer (no copy), or are written straight into a caller's array
//! (`decode_into`), so a training batch can be filled without intermediate arrays.
//!
//! The decoding itself is `neve_decode::pack::Pack::tile`, unchanged: values are
//! bit-identical to the Python reference decoder.

use std::path::PathBuf;
use std::sync::Arc;

use neve_decode::blob::{self, Options};
use neve_decode::pack::{self, Pack as RPack, NTILES, NX, NY};
use neve_decode::Error;
use numpy::ndarray::{Array, IxDyn};
use numpy::{IntoPyArray, PyArrayDyn, PyReadwriteArrayDyn, PyUntypedArrayMethods};
use pyo3::create_exception;
use pyo3::exceptions::{PyIOError, PyIndexError, PyValueError};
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
    if ny != y1 - y0 || nx != cols.len() || out.len() != nt * nc * ny * nx {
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
        if it.ch >= nc || it.t_off + (it.h1 - it.h0) > nt {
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

#[pyfunction]
fn default_threads() -> usize {
    pack::default_threads()
}

/// The 256 tiles, row-major: ((y0, y1), (x0, x1)).
#[pyfunction]
fn tiles() -> Vec<((usize, usize), (usize, usize))> {
    pack::tiles()
}

#[pymodule]
fn _neve_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Pack>()?;
    m.add_function(wrap_pyfunction!(decode_into, m)?)?;
    m.add_function(wrap_pyfunction!(decode_blobs, m)?)?;
    m.add_function(wrap_pyfunction!(default_threads, m)?)?;
    m.add_function(wrap_pyfunction!(tiles, m)?)?;
    m.add("IntegrityError", m.py().get_type::<IntegrityError>())?;
    m.add("NY", NY)?;
    m.add("NX", NX)?;
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    Ok(())
}
