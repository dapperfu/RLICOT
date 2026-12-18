//! MB03VY: generate the orthogonal factors Q_1, ..., Q_p of a periodic
//! Hessenberg reduction computed by MB03VD (SSS-MB03VY).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::aux::dlaset;
use crate::la::dorghr::dorghr;
use crate::la::dorgqr::dorgqr;
use crate::types::Part;
use faer::{MatMut, MatRef};

/// Purpose: form `Q_j = H_j(ilo) ... H_j(ihi-1)` from MB03VD's reflectors.
/// Reference: Req: SSS-MB03VY, plans/20261218_173616_complete-slicot-port.md
///
/// `ilo`, `ihi` are 1-based as returned by MB03VD (`1 <= ilo <= max(1,n)`,
/// `min(ilo,n) <= ihi <= n`). Each `a[j]` is N-by-N; on entry its strictly
/// lower triangle holds the reflector vectors, on exit it holds `Q_j`.
/// Column j of `tau` (at least N-1 rows, P columns) holds the scalars.
pub fn mb03vy(ilo: usize, ihi: usize, a: &mut [MatMut<'_, f64>], tau: MatRef<'_, f64>) -> Result<()> {
    let p = a.len();
    if p < 1 {
        return Err(Error::IllegalArgument("P"));
    }
    let n = a[0].nrows();
    if ilo < 1 || ilo > n.max(1) {
        return Err(Error::IllegalArgument("ILO"));
    }
    if ihi < ilo.min(n) || ihi > n {
        return Err(Error::IllegalArgument("IHI"));
    }
    if a.iter().any(|m| m.nrows() != n || m.ncols() != n) {
        return Err(Error::IllegalArgument("A"));
    }
    if tau.nrows() < n.saturating_sub(1) || tau.ncols() < p {
        return Err(Error::IllegalArgument("TAU"));
    }
    if n == 0 {
        return Ok(());
    }
    let col = |j: usize| -> Vec<f64> { (0..n.saturating_sub(1)).map(|i| tau[(i, j)]).collect() };
    dorghr(ilo, ihi, a[0].as_mut(), &col(0));
    let lo = ilo - 1;
    let nh = ihi - ilo + 1;
    for (j, q) in a.iter_mut().enumerate().skip(1) {
        let t = col(j);
        dlaset(Part::Full, 0.0, 1.0, q.as_mut().submatrix_mut(0, 0, n, lo));
        dlaset(Part::Full, 0.0, 0.0, q.as_mut().submatrix_mut(0, lo, lo, nh));
        if nh > 1 {
            dorgqr(q.as_mut().submatrix_mut(lo, lo, nh, nh), faer::ColRef::from_slice(&t[lo..lo + nh - 1]));
        }
        if ihi < n {
            dlaset(Part::Full, 0.0, 0.0, q.as_mut().submatrix_mut(ihi, lo, n - ihi, nh));
            dlaset(Part::Full, 0.0, 0.0, q.as_mut().submatrix_mut(0, ihi, ihi, n - ihi));
            dlaset(Part::Full, 0.0, 1.0, q.as_mut().submatrix_mut(ihi, ihi, n - ihi, n - ihi));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::{mat, Mat};

    fn orthogonal(q: &Mat<f64>) {
        let i: Mat<f64> = q.transpose() * q;
        for r in 0..q.nrows() {
            for c in 0..q.ncols() {
                assert!((i[(r, c)] - if r == c { 1.0 } else { 0.0 }).abs() < 1e-14);
            }
        }
    }

    #[test]
    fn generates_factors() {
        let mut a1 = mat![[9.0, 9.0, 9.0, 9.0], [0.3, 9.0, 9.0, 9.0], [0.2, 9.0, 9.0, 9.0], [5.0, 5.0, 5.0, 9.0]];
        let mut a2 = mat![[9.0, 9.0, 9.0, 9.0], [5.0, 9.0, 9.0, 9.0], [5.0, -0.4, 9.0, 9.0], [5.0, 5.0, 5.0, 9.0]];
        // ilo = 2, ihi = 3: one reflector per factor.
        let t2 = 2.0 / 1.16;
        let tau = mat![[0.0, 0.0], [2.0, t2], [0.0, 0.0]];
        {
            let mut v = [a1.as_mut(), a2.as_mut()];
            mb03vy(2, 3, &mut v, tau.as_ref()).unwrap();
        }
        orthogonal(&a1);
        orthogonal(&a2);
        // Q_2 = diag(1, H, 1) with H = I - t2 [1; -0.4][1 -0.4]; Q_1 = diag(1, 1, -1, 1).
        assert!((a2[(1, 1)] - (1.0 - t2)).abs() < 1e-14);
        assert!((a2[(2, 1)] - 0.4 * t2).abs() < 1e-14);
        assert_eq!(a1[(2, 2)], -1.0);
        assert_eq!(a2[(0, 0)], 1.0);
        assert_eq!(a2[(3, 3)], 1.0);
        assert_eq!(a1[(3, 3)], 1.0);
        let mut v = [a1.as_mut()];
        assert!(mb03vy(3, 2, &mut v, tau.as_ref()).is_err());
    }
}
