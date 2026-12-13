//! Fused pair differences and maxima for spatial precision maps.
use numpy::ndarray::{Array, IxDyn};
use numpy::{IntoPyArray, PyArrayDyn, PyReadonlyArray3, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

type Offset = (usize, i32, i32, f64);

fn scan(x: &[f32], shape: &[usize], offsets: &[Offset]) -> Vec<f64> {
    let (nz, ny, nx) = (shape[0], shape[1], shape[2]);
    let mut score = vec![0.0; x.len()];
    // Keep two adjacent planes hot. Each offset visits a pair just once.
    for z in 0..nz {
        for &(dz, dy, dx, distance) in offsets {
            if z + dz >= nz {
                continue;
            }
            let rows = ny - dy.unsigned_abs() as usize;
            let cols = nx - dx.unsigned_abs() as usize;
            let left = (z * ny + usize::from(dy < 0)) * nx + usize::from(dx < 0);
            let right = ((z + dz) * ny + usize::from(dy > 0)) * nx + usize::from(dx > 0);
            for y in 0..rows {
                let i = left + y * nx;
                let j = right + y * nx;
                let a = &x[i..i + cols];
                let b = &x[j..j + cols];
                assert!(i + cols <= score.len() && j + cols <= score.len());
                for col in 0..cols {
                    let u = a[col] as f64;
                    let v = b[col] as f64;
                    let d = if u.is_finite() && v.is_finite() {
                        (u - v).abs() / distance
                    } else {
                        0.0
                    };
                    score[i + col] = f64::max(score[i + col], d);
                    score[j + col] = f64::max(score[j + col], d);
                }
            }
        }
    }
    score
}

/// Python supplies the same physical distances as the NumPy implementation.
#[pyfunction]
pub fn _surface_change<'py>(
    py: Python<'py>,
    x: PyReadonlyArray3<'py, f32>,
    offsets: Vec<Offset>,
) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
    if x.shape().contains(&0) || !x.is_c_contiguous() {
        return Err(PyValueError::new_err("expected a nonempty C-order volume"));
    }
    for &(dz, dy, dx, distance) in &offsets {
        if dz > 1
            || dy.unsigned_abs() > 1
            || dx.unsigned_abs() > 1
            || distance.is_nan()
            || distance <= 0.0
        {
            return Err(PyValueError::new_err(
                "invalid neighbour offset or distance",
            ));
        }
    }
    let shape = x.shape().to_vec();
    let src = x.as_slice()?;
    let result = py.detach(|| scan(src, &shape, &offsets));
    let a = Array::from_shape_vec(IxDyn(&shape), result)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(a.into_pyarray(py))
}
