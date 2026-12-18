//! DPOTRF: Cholesky factorization of a symmetric positive definite matrix.
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::types::Uplo;
use faer::MatMut;

/// DPOTRF: overwrite the `uplo` triangle of square `a` with `U` (`A = U'*U`)
/// or `L` (`A = L*L'`); the other triangle is not referenced. Returns INFO:
/// 0, or the 1-based order of the leading minor that is not positive definite.
pub fn dpotrf(uplo: Uplo, mut a: MatMut<'_, f64>) -> usize {
    let n = a.nrows();
    assert_eq!(a.ncols(), n);
    // Work on the upper triangle; read/write (i, j) or (j, i) for Lower.
    let up = uplo == Uplo::Upper;
    let idx = |i: usize, j: usize| if up { (i, j) } else { (j, i) };
    for j in 0..n {
        let mut d = a[idx(j, j)];
        for k in 0..j {
            d -= a[idx(k, j)] * a[idx(k, j)];
        }
        if d <= 0.0 || d.is_nan() {
            a[idx(j, j)] = d;
            return j + 1;
        }
        let d = d.sqrt();
        a[idx(j, j)] = d;
        for c in j + 1..n {
            let mut s = a[idx(j, c)];
            for k in 0..j {
                s -= a[idx(k, j)] * a[idx(k, c)];
            }
            a[idx(j, c)] = s / d;
        }
    }
    0
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::{Mat, mat};

    #[test]
    fn factors() {
        let a = mat![[4.0, 2.0, 0.0], [2.0, 5.0, 1.0], [0.0, 1.0, 3.0]];
        let mut u = a.clone();
        assert_eq!(dpotrf(Uplo::Upper, u.as_mut()), 0);
        let u = Mat::from_fn(3, 3, |i, j| if i <= j { u[(i, j)] } else { 0.0 });
        let mut l = a.clone();
        assert_eq!(dpotrf(Uplo::Lower, l.as_mut()), 0);
        let l = Mat::from_fn(3, 3, |i, j| if i >= j { l[(i, j)] } else { 0.0 });
        let (p, q) = (u.transpose() * &u, &l * l.transpose());
        for i in 0..3 {
            for j in 0..3 {
                assert!((p[(i, j)] - a[(i, j)]).abs() < 1e-14 && (q[(i, j)] - a[(i, j)]).abs() < 1e-14);
            }
        }
        let mut b = mat![[1.0, 2.0], [2.0, 1.0]];
        assert_eq!(dpotrf(Uplo::Upper, b.as_mut()), 2);
    }
}
