//! MB02VD: solve X * op(A) = B by LU factorization (SSS-MB02VD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::dgetrf::dgetrf;
use crate::m::ma02::ma02gd;
use crate::types::Trans;
use crate::la::simd;
use faer::{MatMut, MatRef};

/// MB02VD: overwrite `b` (m-by-n) with `X` solving `X op(A) = B`, and `a`
/// (n-by-n) with the `L`, `U` factors of `A = P L U`. Returns the 0-based
/// row interchanges. INFO = i (1-based) when `U(i,i)` is exactly zero; then
/// `a` holds the factors but `b` is unchanged.
pub fn mb02vd(trans: Trans, mut a: MatMut<'_, f64>, mut b: MatMut<'_, f64>) -> Result<Vec<usize>> {
    let n = a.nrows();
    if a.ncols() != n {
        return Err(Error::IllegalArgument("A"));
    }
    if b.ncols() != n {
        return Err(Error::IllegalArgument("B"));
    }
    let m = b.nrows();
    let (ipiv, info) = dgetrf(a.as_mut());
    if let Some(info) = info {
        return Err(Error::Computation { info: info as i32, reason: "A is singular" });
    }
    if n == 0 || m == 0 {
        return Ok(ipiv);
    }
    match trans {
        Trans::Yes => {
            ma02gd(b.as_mut(), 0, n - 1, &ipiv, 1)?;
            sweep(b.as_mut(), 0..n, |j| 0..j, |j, k| a[(j, k)], None);
            sweep(b.as_mut(), (0..n).rev(), |j| j + 1..n, |j, k| a[(j, k)], Some(a.as_ref()));
        }
        Trans::No => {
            sweep(b.as_mut(), 0..n, |j| 0..j, |j, k| a[(k, j)], Some(a.as_ref()));
            sweep(b.as_mut(), (0..n).rev(), |j| j + 1..n, |j, k| a[(k, j)], None);
            ma02gd(b.as_mut(), 0, n - 1, &ipiv, -1)?;
        }
    }
    Ok(ipiv)
}

/// For each column `j` of `b` in order `js`: `b[:,j] -= coef(j,k) * b[:,k]`
/// for `k` in `ks(j)` (ascending), then `b[:,j] /= d[j,j]` when `d` is given.
/// Column-oriented form of the per-row solves; per-element rounding is unchanged.
// Reference: plans/20261219_184953_simd-vectorization.md
fn sweep(
    mut b: MatMut<'_, f64>,
    js: impl Iterator<Item = usize>,
    ks: impl Fn(usize) -> std::ops::Range<usize>,
    coef: impl Fn(usize, usize) -> f64,
    d: Option<MatRef<'_, f64>>,
) {
    let mut t: Vec<f64> = vec![0.0; b.nrows()];
    for j in js {
        t.copy_from_slice(&simd::mat_col(b.as_ref(), j));
        for k in ks(j) {
            simd::axpy(-coef(j, k), &simd::mat_col(b.as_ref(), k), &mut t);
        }
        if let Some(d) = d {
            let djj = d[(j, j)];
            for v in t.iter_mut() {
                *v /= djj;
            }
        }
        simd::with_mat_col(b.as_mut(), j, |x| x.copy_from_slice(&t));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::{mat, Mat};

    #[test]
    fn both_modes() {
        let a0 = mat![[1.0, 2.0, 3.0], [4.0, -5.0, 6.0], [7.0, 8.0, 10.0]];
        let x = mat![[1.0, -2.0, 0.5], [0.0, 3.0, 1.0]];
        for t in [Trans::No, Trans::Yes] {
            let op = if t == Trans::No { a0.clone() } else { a0.transpose().to_owned() };
            let mut b: Mat<f64> = &x * &op;
            let mut a = a0.clone();
            mb02vd(t, a.as_mut(), b.as_mut()).unwrap();
            assert!((&b - &x).norm_max() < 1e-13, "{t:?}");
        }
        let mut s = mat![[1.0, 2.0], [2.0, 4.0]];
        let mut b = Mat::<f64>::zeros(1, 2);
        assert!(mb02vd(Trans::No, s.as_mut(), b.as_mut()).is_err());
    }
}
