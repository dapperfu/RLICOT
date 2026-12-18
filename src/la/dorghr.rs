//! DORGHR: generate the orthogonal Q of a Hessenberg reduction (DGEHRD
//! layout). Reference: plans/20261218_173616_complete-slicot-port.md

use crate::la::dorgqr::dorgqr;
use faer::MatMut;

/// DORGHR: `ilo`, `ihi` are 1-based as in LAPACK (`1 <= ilo <= ihi <= n`,
/// or `ilo = 1, ihi = 0` for n = 0). On entry the reflector vectors for
/// columns `ilo..ihi-1` lie below the first subdiagonal of `a`, with scalars
/// `tau[ilo-1..ihi-1]`; on exit `a` holds the N-by-N orthogonal Q.
pub fn dorghr(ilo: usize, ihi: usize, mut a: MatMut<'_, f64>, tau: &[f64]) {
    let n = a.nrows();
    if n == 0 {
        return;
    }
    let (lo, hi) = (ilo - 1, ihi - 1); // 0-based
    let nh = ihi - ilo;
    // Shift the reflector vectors one column to the right.
    for j in (lo + 1..=hi).rev() {
        for i in 0..j {
            a[(i, j)] = 0.0;
        }
        for i in j + 1..=hi {
            a[(i, j)] = a[(i, j - 1)];
        }
        for i in hi + 1..n {
            a[(i, j)] = 0.0;
        }
    }
    for j in (0..=lo).chain(hi + 1..n) {
        for i in 0..n {
            a[(i, j)] = 0.0;
        }
        a[(j, j)] = 1.0;
    }
    if nh > 0 {
        dorgqr(a.submatrix_mut(lo + 1, lo + 1, nh, nh), faer::ColRef::from_slice(&tau[lo..lo + nh]));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::{mat, Mat};

    #[test]
    fn embeds_reflector() {
        // n = 3, ilo = 1, ihi = 3: one effective reflector v = (1, 0.5) in rows 2..3.
        let mut a = mat![[7.0, 7.0, 7.0], [7.0, 7.0, 7.0], [0.5, 7.0, 7.0]];
        let tau = [2.0 / 1.25, 0.0];
        dorghr(1, 3, a.as_mut(), &tau);
        let mut q = Mat::<f64>::identity(3, 3);
        let v = [0.0, 1.0, 0.5];
        for i in 0..3 {
            for j in 0..3 {
                q[(i, j)] -= tau[0] * v[i] * v[j];
            }
        }
        for i in 0..3 {
            for j in 0..3 {
                assert!((a[(i, j)] - q[(i, j)]).abs() < 1e-14);
            }
        }
    }
}
