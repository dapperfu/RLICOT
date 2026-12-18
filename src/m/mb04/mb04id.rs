//! MB04ID: QR factorization of a matrix with a lower-left zero triangle (SSS-MB04ID).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::dgeqr2::dgeqr2;
use crate::la::dlarf::dlarf;
use crate::la::dlarfg::dlarfg;
use crate::la::dorm2r::dorm2r;
use crate::types::{Side, Trans};
use faer::MatMut;

/// MB04ID: `A = Q * R` for the N-by-M `a` whose P-by-min(P,M) lower-left
/// triangle is zero (not referenced), and `b := Q^T * b` for the N-by-L `b`
/// (`b` is not referenced when L = 0, and may then have any row count).
/// On exit R is on and above the diagonal of `a` and the reflector vectors
/// below it; returns `tau` (length `min(N, M)`).
/// Purpose: structure-exploiting QR step of square-root Kalman filters.
/// Reference: Req: SSS-MB04ID, plans/20261218_173616_complete-slicot-port.md
pub fn mb04id(p: usize, mut a: MatMut<'_, f64>, mut b: MatMut<'_, f64>) -> Result<Vec<f64>> {
    let (n, m) = a.shape();
    let l = b.ncols();
    if l > 0 && b.nrows() != n {
        return Err(Error::IllegalArgument("B"));
    }
    let mut tau = vec![0.0; n.min(m)];
    if n.min(m) == 0 || n <= p + 1 {
        return Ok(tau);
    }
    let len = n - p;
    for i in 0..p.min(m) {
        let mut alpha = a[(i, i)];
        tau[i] = dlarfg(&mut alpha, a.as_mut().col_mut(i).subrows_mut(i + 1, len - 1));
        a[(i, i)] = alpha;
        if tau[i] != 0.0 {
            let mut v = a.as_ref().col(i).subrows(i, len).to_owned();
            v[0] = 1.0;
            if i + 1 < m {
                dlarf(Side::Left, v.as_ref(), tau[i], a.as_mut().submatrix_mut(i, i + 1, len, m - i - 1));
            }
            if l > 0 {
                dlarf(Side::Left, v.as_ref(), tau[i], b.as_mut().subrows_mut(i, len));
            }
        }
    }
    if m > p {
        dgeqr2(a.as_mut().submatrix_mut(p, p, n - p, m - p), &mut tau[p..]);
        if l > 0 {
            let k = n.min(m) - p;
            dorm2r(
                Side::Left,
                Trans::Yes,
                a.as_ref().submatrix(p, p, n - p, k),
                &tau[p..],
                b.as_mut().subrows_mut(p, n - p),
            );
        }
    }
    Ok(tau)
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::{mat, Mat};

    #[test]
    fn qt_a_matches_r() {
        let a0 = mat![[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 10.0], [0.0, 1.0, 2.0]];
        let mut a = a0.clone();
        // B = A so that Q^T B must equal R.
        let mut b = a0.clone();
        mb04id(1, a.as_mut(), b.as_mut()).unwrap();
        for i in 0..4 {
            for j in 0..3 {
                let e = if i <= j { a[(i, j)] } else { 0.0 };
                assert!((b[(i, j)] - e).abs() < 1e-12, "{i} {j}");
            }
        }
        let mut e = Mat::<f64>::zeros(0, 0);
        assert!(mb04id(0, a.as_mut(), e.as_mut()).is_ok());
    }
}
