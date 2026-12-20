//! MB04LD: LQ factorization of the structured block matrix [L A; 0 B] (SSS-MB04LD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::dger::dger;
use crate::la::dlarfg::dlarfg;
use crate::la::simd;
use crate::types::Part;
use faer::{Col, MatMut};

/// MB04LD: `[L A; 0 B] Q = [Lbar 0; C D]` with L (N-by-N, lower triangle
/// read) and A (N-by-M, full for `Part::Full`, lower trapezoidal for
/// `Part::Lower`, entries above its diagonal then not referenced), B P-by-M.
/// On exit `l` holds Lbar, `a` the reflector vectors, `b` holds D and `c`
/// (P-by-N) holds C. Returns `tau` (length N).
/// Purpose: combined measurement and time update of a square-root covariance filter.
/// Reference: Req: SSS-MB04LD, plans/20261218_173616_complete-slicot-port.md
pub fn mb04ld(
    uplo: Part,
    mut l: MatMut<'_, f64>,
    mut a: MatMut<'_, f64>,
    mut b: MatMut<'_, f64>,
    mut c: MatMut<'_, f64>,
) -> Result<Vec<f64>> {
    let n = l.nrows();
    let m = a.ncols();
    let p = b.nrows();
    if uplo == Part::Upper {
        return Err(Error::IllegalArgument("UPLO"));
    }
    if l.ncols() != n {
        return Err(Error::IllegalArgument("L"));
    }
    if a.nrows() != n {
        return Err(Error::IllegalArgument("A"));
    }
    if b.ncols() != m {
        return Err(Error::IllegalArgument("B"));
    }
    if c.nrows() != p || c.ncols() != n {
        return Err(Error::IllegalArgument("C"));
    }
    let mut tau = vec![0.0; n];
    if n.min(m) == 0 {
        return Ok(tau);
    }
    for i in 0..n {
        let im = if uplo == Part::Lower { (i + 1).min(m) } else { m };
        let mut alpha = l[(i, i)];
        let t = dlarfg(&mut alpha, a.as_mut().row_mut(i).subcols_mut(0, im).transpose_mut());
        l[(i, i)] = alpha;
        tau[i] = t;
        if t == 0.0 {
            c.as_mut().col_mut(i).fill(0.0);
            continue;
        }
        let v: Col<f64> = a.as_ref().row(i).subcols(0, im).transpose().to_owned();
        let k = n - i - 1;
        // Reference: plans/20261219_184953_simd-vectorization.md
        // Loop interchange: one axpy per reflector entry, same sum order per output.
        let mut w = Col::<f64>::from_fn(k, |j| l[(i + 1 + j, i)]);
        let mut cc = vec![0.0; p];
        for q in 0..im {
            let aq = simd::mat_col(a.as_ref(), q);
            simd::axpy(v[q], &aq[i + 1..i + 1 + k], w.as_mut().try_as_col_major_mut().unwrap().as_slice_mut());
            simd::axpy(v[q], &simd::mat_col(b.as_ref(), q), &mut cc);
        }
        for j in 0..p {
            c[(j, i)] = cc[j];
        }
        for j in 0..k {
            l[(i + 1 + j, i)] -= t * w[j];
        }
        dger(-t, w.as_ref(), v.as_ref(), a.as_mut().submatrix_mut(i + 1, 0, k, im));
        for j in 0..p {
            c[(j, i)] *= -t;
        }
        let ci = c.as_ref().col(i).to_owned();
        dger(1.0, ci.as_ref(), v.as_ref(), b.as_mut().subcols_mut(0, im));
    }
    Ok(tau)
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::{mat, Mat};

    #[test]
    fn preserves_outer_gram_matrix() {
        let l0 = mat![[2.0, 0.0, 0.0], [1.0, 3.0, 0.0], [0.5, 1.0, 1.5]];
        let a0 = mat![[1.0, 0.0], [2.0, -1.0], [0.0, 2.0]];
        let b0 = mat![[1.0, 2.0], [0.0, 1.0]];
        let (mut l, mut a, mut b) = (l0.clone(), a0.clone(), b0.clone());
        let mut c = Mat::<f64>::zeros(2, 3);
        mb04ld(Part::Lower, l.as_mut(), a.as_mut(), b.as_mut(), c.as_mut()).unwrap();
        let big0 = Mat::from_fn(5, 5, |i, j| match (i < 3, j < 3) {
            (true, true) => if i >= j { l0[(i, j)] } else { 0.0 },
            (true, false) => a0[(i, j - 3)],
            (false, true) => 0.0,
            (false, false) => b0[(i - 3, j - 3)],
        });
        let big = Mat::from_fn(5, 5, |i, j| match (i < 3, j < 3) {
            (true, true) => if i >= j { l[(i, j)] } else { 0.0 },
            (true, false) => 0.0,
            (false, true) => c[(i - 3, j)],
            (false, false) => b[(i - 3, j - 3)],
        });
        let g: Mat<f64> = &big * big.transpose() - &big0 * big0.transpose();
        assert!(g.norm_max() < 1e-12);
    }
}
