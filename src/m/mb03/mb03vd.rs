//! MB03VD: periodic Hessenberg reduction of a product of matrices
//! (SSS-MB03VD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::dlarfg::dlarfg;
use crate::m::mb04::mb04py;
use crate::types::Side;
use faer::{Mat, MatMut};

/// Purpose: reduce `A_1 A_2 ... A_p` by orthogonal `Q_j` to
/// `Q_1' A_1 Q_2 = H_1` (upper Hessenberg) and `Q_j' A_j Q_(j+1) = H_j`
/// (upper triangular, j > 1, `Q_(p+1) = Q_1`).
/// Rationale: the Householder vectors are stored as LAPACK does, so MB03VY can
/// form the `Q_j`; the reflectors are generated with DLARFG.
/// Reference: Req: SSS-MB03VD, plans/20261218_173616_complete-slicot-port.md
///
/// `ilo`, `ihi` are 1-based (`1 <= ilo <= max(1,n)`, `min(ilo,n) <= ihi <= n`),
/// as for MB03VY. Each `a[j]` is N-by-N; on exit it holds `H_j` and, below
/// the first subdiagonal (j = 0) or the diagonal (j > 0), the reflector
/// vectors. Returns TAU (`max(1, n-1)`-by-P), column j holding the scalars of
/// `Q_(j+1)`.
pub fn mb03vd(ilo: usize, ihi: usize, a: &mut [MatMut<'_, f64>]) -> Result<Mat<f64>> {
    let p = a.len();
    if p < 1 {
        return Err(Error::IllegalArgument("P"));
    }
    let n = a[0].nrows();
    if a.iter().any(|m| m.nrows() != n || m.ncols() != n) {
        return Err(Error::IllegalArgument("A"));
    }
    if ilo < 1 || ilo > n.max(1) {
        return Err(Error::IllegalArgument("ILO"));
    }
    if ihi < ilo.min(n) || ihi > n {
        return Err(Error::IllegalArgument("IHI"));
    }
    let mut tau = Mat::<f64>::zeros(n.saturating_sub(1).max(1), p);
    if ihi < ilo + 1 {
        return Ok(tau);
    }
    // 0-based: reflector columns i in ilo-1 .. ihi-2, rows up to ihi-1.
    let (lo, hi) = (ilo - 1, ihi);
    for i in lo..hi - 1 {
        for j in (1..p).rev() {
            let mut alpha = a[j][(i, i)];
            let t = dlarfg(&mut alpha, a[j].as_mut().col_mut(i).subrows_mut(i + 1, hi - i - 1));
            a[j][(i, i)] = alpha;
            tau[(i, j)] = t;
            let v: Vec<f64> = (i + 1..hi).map(|r| a[j][(r, i)]).collect();
            mb04py(Side::Right, &v, t, a[j - 1].as_mut().submatrix_mut(0, i, hi, hi - i))?;
            mb04py(Side::Left, &v, t, a[j].as_mut().submatrix_mut(i, i + 1, hi - i, n - i - 1))?;
        }
        let mut alpha = a[0][(i + 1, i)];
        let t = dlarfg(&mut alpha, a[0].as_mut().col_mut(i).subrows_mut(i + 2, hi - i - 2));
        a[0][(i + 1, i)] = alpha;
        tau[(i, 0)] = t;
        let v: Vec<f64> = (i + 2..hi).map(|r| a[0][(r, i)]).collect();
        mb04py(Side::Right, &v, t, a[p - 1].as_mut().submatrix_mut(0, i + 1, hi, hi - i - 1))?;
        mb04py(Side::Left, &v, t, a[0].as_mut().submatrix_mut(i + 1, i + 1, hi - i - 1, n - i - 1))?;
    }
    Ok(tau)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::m::mb03::mb03vy;

    #[test]
    fn periodic_hessenberg_residual() {
        let n = 5;
        let a1 = Mat::from_fn(n, n, |i, j| ((i * 7 + j * 3) % 11) as f64 - 4.0);
        let a2 = Mat::from_fn(n, n, |i, j| ((i * 5 + j * 2) % 9) as f64 - 3.5);
        let a3 = Mat::from_fn(n, n, |i, j| (i as f64 - j as f64).sin() + 0.3);
        let orig = [a1.clone(), a2.clone(), a3.clone()];
        let (mut b1, mut b2, mut b3) = (a1, a2, a3);
        let tau = {
            let mut v = [b1.as_mut(), b2.as_mut(), b3.as_mut()];
            mb03vd(1, n, &mut v).unwrap()
        };
        let h: Vec<Mat<f64>> = [&b1, &b2, &b3]
            .iter()
            .enumerate()
            .map(|(k, m)| Mat::from_fn(n, n, |i, j| if i > j + usize::from(k == 0) { 0.0 } else { m[(i, j)] }))
            .collect();
        {
            let mut v = [b1.as_mut(), b2.as_mut(), b3.as_mut()];
            mb03vy(1, n, &mut v, tau.as_ref()).unwrap();
        }
        let q = [b1, b2, b3];
        for k in 0..3 {
            let r = q[k].transpose() * &orig[k] * &q[(k + 1) % 3] - &h[k];
            assert!(r.norm_max() < 1e-12, "k = {k}");
        }
    }

    #[test]
    fn argument_checks() {
        let mut m = Mat::<f64>::identity(3, 3);
        let mut v = [m.as_mut()];
        assert!(mb03vd(0, 3, &mut v).is_err());
        assert!(mb03vd(2, 1, &mut v).is_err());
        assert!(mb03vd(1, 1, &mut v).unwrap().norm_max() == 0.0);
    }
}
