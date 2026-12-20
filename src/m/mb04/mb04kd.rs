//! MB04KD: QR factorization of the structured block matrix [R 0; A B] (SSS-MB04KD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::dger::dger;
use crate::la::dlarfg::dlarfg;
use crate::la::simd;
use crate::types::Part;
use faer::{Col, MatMut};

/// MB04KD: `Q^T [R 0; A B] = [Rbar C; 0 D]` with R (N-by-N, upper triangle
/// read) and A (P-by-N, full for `Part::Full`, upper trapezoidal for
/// `Part::Upper`, entries below its diagonal then not referenced), B P-by-M.
/// On exit `r` holds Rbar, `a` the reflector vectors, `b` holds D and `c`
/// (N-by-M) holds C. Returns `tau` (length N).
/// Purpose: combined measurement and time update of a square-root information filter.
/// Reference: Req: SSS-MB04KD, plans/20261218_173616_complete-slicot-port.md
pub fn mb04kd(
    uplo: Part,
    mut r: MatMut<'_, f64>,
    mut a: MatMut<'_, f64>,
    mut b: MatMut<'_, f64>,
    mut c: MatMut<'_, f64>,
) -> Result<Vec<f64>> {
    let n = r.nrows();
    let p = a.nrows();
    let m = b.ncols();
    if uplo == Part::Lower {
        return Err(Error::IllegalArgument("UPLO"));
    }
    if r.ncols() != n {
        return Err(Error::IllegalArgument("R"));
    }
    if a.ncols() != n {
        return Err(Error::IllegalArgument("A"));
    }
    if b.nrows() != p {
        return Err(Error::IllegalArgument("B"));
    }
    if c.nrows() != n || c.ncols() != m {
        return Err(Error::IllegalArgument("C"));
    }
    let mut tau = vec![0.0; n];
    if n.min(p) == 0 {
        return Ok(tau);
    }
    for i in 0..n {
        let im = if uplo == Part::Upper { (i + 1).min(p) } else { p };
        let mut alpha = r[(i, i)];
        let t = dlarfg(&mut alpha, a.as_mut().col_mut(i).subrows_mut(0, im));
        r[(i, i)] = alpha;
        tau[i] = t;
        if t == 0.0 {
            c.as_mut().row_mut(i).fill(0.0);
            continue;
        }
        let v: Col<f64> = a.as_ref().col(i).subrows(0, im).to_owned();
        let k = n - i - 1;
        // Reference: plans/20261219_184953_simd-vectorization.md
        let vs = simd::col_slice(v.as_ref());
        let mut w = Col::<f64>::zeros(k);
        for j in 0..k {
            let aj = simd::mat_col(a.as_ref(), i + 1 + j);
            w[j] = r[(i, i + 1 + j)] + simd::dot(&aj[..im], &vs);
        }
        for j in 0..m {
            let bj = simd::mat_col(b.as_ref(), j);
            c[(i, j)] = simd::dot(&bj[..im], &vs);
        }
        for j in 0..k {
            r[(i, i + 1 + j)] -= t * w[j];
        }
        dger(-t, v.as_ref(), w.as_ref(), a.as_mut().submatrix_mut(0, i + 1, im, k));
        for j in 0..m {
            c[(i, j)] *= -t;
        }
        let ci = c.as_ref().row(i).transpose().to_owned();
        dger(1.0, v.as_ref(), ci.as_ref(), b.as_mut().subrows_mut(0, im));
    }
    Ok(tau)
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::{mat, Mat};

    #[test]
    fn preserves_gram_matrix() {
        let r0 = mat![[2.0, 1.0, 0.5], [0.0, 3.0, 1.0], [0.0, 0.0, 1.5]];
        let a0 = mat![[1.0, 2.0, 0.0], [0.5, -1.0, 2.0]];
        let b0 = mat![[1.0, 0.0], [2.0, 1.0]];
        let (mut r, mut a, mut b) = (r0.clone(), a0.clone(), b0.clone());
        let mut c = Mat::<f64>::zeros(3, 2);
        mb04kd(Part::Full, r.as_mut(), a.as_mut(), b.as_mut(), c.as_mut()).unwrap();
        let big0 = Mat::from_fn(5, 5, |i, j| match (i < 3, j < 3) {
            (true, true) => if i <= j { r0[(i, j)] } else { 0.0 },
            (true, false) => 0.0,
            (false, true) => a0[(i - 3, j)],
            (false, false) => b0[(i - 3, j - 3)],
        });
        let big = Mat::from_fn(5, 5, |i, j| match (i < 3, j < 3) {
            (true, true) => if i <= j { r[(i, j)] } else { 0.0 },
            (true, false) => c[(i, j - 3)],
            (false, true) => 0.0,
            (false, false) => b[(i - 3, j - 3)],
        });
        let g: Mat<f64> = big.transpose() * &big - big0.transpose() * &big0;
        assert!(g.norm_max() < 1e-12);
    }
}
