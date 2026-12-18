//! MB04JD: LQ factorization of a matrix with an upper-right zero triangle (SSS-MB04JD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::dgelq2::dgelq2;
use crate::la::dlarf::dlarf;
use crate::la::dlarfg::dlarfg;
use crate::la::dorml2::dorml2;
use crate::types::{Side, Trans};
use faer::MatMut;

/// MB04JD: `A = L * Q` for the N-by-M `a` whose min(P,N)-by-P upper-right
/// triangle is zero (not referenced), and `b := b * Q^T` for the L-by-M `b`.
/// On exit L is on and below the diagonal of `a` and the reflector vectors
/// right of it; returns `tau` (length `min(N, M)`).
/// Purpose: structure-exploiting LQ step of square-root Kalman filters.
/// Reference: Req: SSS-MB04JD, plans/20261218_173616_complete-slicot-port.md
pub fn mb04jd(p: usize, mut a: MatMut<'_, f64>, mut b: MatMut<'_, f64>) -> Result<Vec<f64>> {
    let (n, m) = a.shape();
    let l = b.nrows();
    if l > 0 && b.ncols() != m {
        return Err(Error::IllegalArgument("B"));
    }
    let mut tau = vec![0.0; n.min(m)];
    if n.min(m) == 0 || m <= p + 1 {
        return Ok(tau);
    }
    let len = m - p;
    for i in 0..n.min(p) {
        let mut alpha = a[(i, i)];
        tau[i] = dlarfg(&mut alpha, a.as_mut().row_mut(i).subcols_mut(i + 1, len - 1).transpose_mut());
        a[(i, i)] = alpha;
        if tau[i] != 0.0 {
            let mut v = a.as_ref().row(i).subcols(i, len).transpose().to_owned();
            v[0] = 1.0;
            if i + 1 < n {
                dlarf(Side::Right, v.as_ref(), tau[i], a.as_mut().submatrix_mut(i + 1, i, n - i - 1, len));
            }
            if l > 0 {
                dlarf(Side::Right, v.as_ref(), tau[i], b.as_mut().subcols_mut(i, len));
            }
        }
    }
    if n > p {
        dgelq2(a.as_mut().submatrix_mut(p, p, n - p, m - p), &mut tau[p..]);
        if l > 0 {
            let k = n.min(m) - p;
            dorml2(
                Side::Right,
                Trans::Yes,
                a.as_ref().submatrix(p, p, k, m - p),
                &tau[p..],
                b.as_mut().subcols_mut(p, m - p),
            );
        }
    }
    Ok(tau)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn b_qt_matches_l() {
        let a0 = faer::mat![[1.0, 4.0, 7.0, 0.0], [2.0, 5.0, 8.0, 1.0], [3.0, 6.0, 10.0, 2.0]];
        let mut a = a0.clone();
        let mut b = a0.clone();
        mb04jd(1, a.as_mut(), b.as_mut()).unwrap();
        for i in 0..3 {
            for j in 0..4 {
                let e = if i >= j { a[(i, j)] } else { 0.0 };
                assert!((b[(i, j)] - e).abs() < 1e-12, "{i} {j}");
            }
        }
    }
}
