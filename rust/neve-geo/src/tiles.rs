//! Which tile of a catalogue holds each point (`neve.geo.Catalog`). A point belongs to a
//! tile when xmin <= x < xmax and ymin <= y < ymax; where tiles overlap, the one listed
//! first wins; -1 means no tile (also for NaN coordinates).

use std::collections::HashMap;

use crate::{err, par, Result};

#[derive(Debug, Clone)]
pub enum Table {
    /// keys kx in kx0..kx0+nkx, ky in ky0..ky0+nky; -1 where no tile
    Dense { kx0: i64, ky0: i64, nkx: i64, nky: i64, cells: Vec<i64> },
    Sparse(HashMap<(i64, i64), i64>),
}

#[derive(Debug, Clone)]
pub enum TileIndex {
    /// Equal tiles aligned to one grid: a table lookup per point.
    Regular { ox: f64, oy: f64, w: f64, h: f64, table: Table },
    /// Any tiles: a bucket grid over their extent; each bucket lists, in catalogue order,
    /// the tiles that overlap it. Tiles spanning many buckets are checked for every point.
    Irregular {
        bounds: Vec<[f64; 4]>,
        ext: [f64; 4],
        bw: f64,
        bh: f64,
        gx: usize,
        gy: usize,
        buckets: Vec<Vec<u32>>,
        big: Vec<u32>,
    },
}

impl TileIndex {
    /// Tiles of `w` x `h` whose south-west corners are (ox + kx*w, oy + ky*h). Where two
    /// tiles share a key the later one wins (as the Python dict does).
    pub fn regular(ox: f64, oy: f64, w: f64, h: f64, kx: &[i64], ky: &[i64]) -> Result<Self> {
        if kx.len() != ky.len() {
            return err("kx and ky must have the same length");
        }
        if !(w > 0.0 && h > 0.0) {
            return err("tile width and height must be positive");
        }
        let table = if kx.is_empty() {
            Table::Sparse(HashMap::new())
        } else {
            let (kx0, kx1) = (*kx.iter().min().unwrap(), *kx.iter().max().unwrap());
            let (ky0, ky1) = (*ky.iter().min().unwrap(), *ky.iter().max().unwrap());
            let (nkx, nky) = (kx1 - kx0 + 1, ky1 - ky0 + 1);
            let cells_needed = (nkx as i128) * (nky as i128);
            if cells_needed <= 4 * kx.len() as i128 + 4096 {
                let mut cells = vec![-1i64; cells_needed as usize];
                for (i, (&a, &b)) in kx.iter().zip(ky).enumerate() {
                    cells[((b - ky0) * nkx + (a - kx0)) as usize] = i as i64;
                }
                Table::Dense { kx0, ky0, nkx, nky, cells }
            } else {
                Table::Sparse(kx.iter().zip(ky).enumerate().map(|(i, (&a, &b))| ((a, b), i as i64)).collect())
            }
        };
        Ok(TileIndex::Regular { ox, oy, w, h, table })
    }

    /// Any tiles, as (xmin, ymin, xmax, ymax), in catalogue order.
    pub fn irregular(bounds: &[[f64; 4]]) -> Result<Self> {
        if bounds.iter().any(|b| b.iter().any(|v| !v.is_finite())) {
            return err("tile bounds must be finite");
        }
        let n = bounds.len();
        let mut ext = [f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY];
        for b in bounds {
            ext[0] = ext[0].min(b[0]);
            ext[1] = ext[1].min(b[1]);
            ext[2] = ext[2].max(b[2]);
            ext[3] = ext[3].max(b[3]);
        }
        if n == 0 || ext[2] <= ext[0] || ext[3] <= ext[1] {
            return Ok(TileIndex::Irregular { bounds: bounds.to_vec(), ext, bw: 1.0, bh: 1.0, gx: 1, gy: 1, buckets: vec![(0..n as u32).collect()], big: vec![] });
        }
        // About one bucket per tile, shaped like the extent.
        let (ew, eh) = (ext[2] - ext[0], ext[3] - ext[1]);
        let aspect = ew / eh;
        let gx = ((n as f64 * aspect).sqrt().round() as usize).clamp(1, 4096);
        let gy = ((n as f64 / aspect).sqrt().round() as usize).clamp(1, 4096);
        let (bw, bh) = (ew / gx as f64, eh / gy as f64);
        let span = |lo: f64, hi: f64, o: f64, s: f64, g: usize| {
            let a = (((lo - o) / s).floor().max(0.0) as usize).min(g - 1);
            let b = (((hi - o) / s).floor().max(0.0) as usize).min(g - 1);
            (a, b)
        };
        let mut buckets: Vec<Vec<u32>> = vec![Vec::new(); gx * gy];
        let mut big = Vec::new();
        let limit = (gx * gy / 4).max(16);
        for (i, b) in bounds.iter().enumerate() {
            if b[2] <= b[0] || b[3] <= b[1] {
                continue; // an empty tile holds no point
            }
            let (x0, x1) = span(b[0], b[2], ext[0], bw, gx);
            let (y0, y1) = span(b[1], b[3], ext[1], bh, gy);
            if (x1 - x0 + 1) * (y1 - y0 + 1) > limit {
                big.push(i as u32);
                continue;
            }
            for yy in y0..=y1 {
                for xx in x0..=x1 {
                    buckets[yy * gx + xx].push(i as u32);
                }
            }
        }
        Ok(TileIndex::Irregular { bounds: bounds.to_vec(), ext, bw, bh, gx, gy, buckets, big })
    }

    /// The tile holding (x, y), or -1.
    #[inline]
    pub fn find(&self, x: f64, y: f64) -> i64 {
        match self {
            TileIndex::Regular { ox, oy, w, h, table } => {
                let fx = ((x - ox) / w).floor();
                let fy = ((y - oy) / h).floor();
                if !(fx.is_finite() && fy.is_finite()) || fx.abs() > 9.0e15 || fy.abs() > 9.0e15 {
                    return -1;
                }
                let (kx, ky) = (fx as i64, fy as i64);
                match table {
                    Table::Dense { kx0, ky0, nkx, nky, cells } => {
                        let (a, b) = (kx - kx0, ky - ky0);
                        if a < 0 || b < 0 || a >= *nkx || b >= *nky {
                            -1
                        } else {
                            cells[(b * nkx + a) as usize]
                        }
                    }
                    Table::Sparse(m) => *m.get(&(kx, ky)).unwrap_or(&-1),
                }
            }
            TileIndex::Irregular { bounds, ext, bw, bh, gx, gy, buckets, big } => {
                // NaN fails every comparison, so it is never inside
                if !(x >= ext[0] && x < ext[2] && y >= ext[1] && y < ext[3]) {
                    return -1;
                }
                let inside = |i: u32| {
                    let b = &bounds[i as usize];
                    x >= b[0] && x < b[2] && y >= b[1] && y < b[3]
                };
                let bx = (((x - ext[0]) / bw).floor() as usize).min(gx - 1);
                let by = (((y - ext[1]) / bh).floor() as usize).min(gy - 1);
                let a = buckets[by * gx + bx].iter().copied().find(|&i| inside(i));
                let b = big.iter().copied().find(|&i| inside(i));
                match (a, b) {
                    (Some(a), Some(b)) => a.min(b) as i64,
                    (Some(a), None) => a as i64,
                    (None, Some(b)) => b as i64,
                    (None, None) => -1,
                }
            }
        }
    }

    /// [`TileIndex::find`] for every point, on `threads` threads (0: all cores).
    pub fn lookup(&self, x: &[f64], y: &[f64], threads: usize) -> Result<Vec<i64>> {
        if x.len() != y.len() {
            return err("x and y must have the same length");
        }
        let mut out = vec![-1i64; x.len()];
        par::for_chunks(&mut out, threads, |start, chunk| {
            for (k, o) in chunk.iter_mut().enumerate() {
                *o = self.find(x[start + k], y[start + k]);
            }
        });
        Ok(out)
    }
}
