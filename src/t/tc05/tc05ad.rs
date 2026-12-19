//! TC05AD: transfer matrix of a polynomial matrix fraction at a complex frequency (SSS-TC05AD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::dlamch::{dlamch, Mach};
use crate::la::zgecon::{zgecon, zlange_one};
use crate::la::zgetrf::zgetrf;
use crate::la::zgetrs::{zgetrs, ZTrans};
use crate::t::tc01::Leri;
use faer::{c64, Mat};

/// TC05AD: evaluate `T(sval) = inv(P(sval))*Q(sval)` (`Leri::Left`) or
/// `Q(sval)*inv(P(sval))` (`Leri::Right`). Arguments are as in `tc04ad`:
/// `index` gives the row (Left) or column (Right) degrees of P(s), and
/// `pcoeff[k]`, `qcoeff[k]` (p-by-m) are PCOEFF(.,.,k+1), QCOEFF(.,.,k+1).
/// Returns `(rcond, T)` with T p-by-m. `sval = (0, omega)` gives the
/// frequency response at omega.
/// Errors: `Computation { info: 1 }` when P(sval) is singular (rcond <= eps).
/// Reference: Req: SSS-TC05AD, plans/20261218_173616_complete-slicot-port.md
pub fn tc05ad(
    leri: Leri,
    m: usize,
    p: usize,
    sval: c64,
    index: &[usize],
    pcoeff: &[Mat<f64>],
    qcoeff: &[Mat<f64>],
) -> Result<(f64, Mat<c64>)> {
    let left = leri == Leri::Left;
    if m == 0 || p == 0 {
        return Ok((1.0, Mat::zeros(p, m)));
    }
    let (pwork, mwork) = if left { (p, m) } else { (m, p) };
    if index.len() < pwork {
        return Err(Error::IllegalArgument("INDEX"));
    }
    let index = &index[..pwork];
    let kpcoef = index.iter().copied().max().unwrap_or(0) + 1;
    if pcoeff.len() < kpcoef || pcoeff[..kpcoef].iter().any(|x| x.nrows() != pwork || x.ncols() != pwork) {
        return Err(Error::IllegalArgument("PCOEFF"));
    }
    if qcoeff.len() < kpcoef || qcoeff[..kpcoef].iter().any(|x| x.nrows() != p || x.ncols() != m) {
        return Err(Error::IllegalArgument("QCOEFF"));
    }
    // The right fraction is evaluated as its dual left one (TC01OD).
    let pel = |k: usize, i: usize, j: usize| if left { pcoeff[k][(i, j)] } else { pcoeff[k][(j, i)] };
    let qel = |k: usize, i: usize, j: usize| if left { qcoeff[k][(i, j)] } else { qcoeff[k][(j, i)] };
    // Horner evaluation, row i of degree index[i].
    let horner = |cols: usize, el: &dyn Fn(usize, usize, usize) -> f64| {
        Mat::from_fn(pwork, cols, |i, j| {
            let mut z = c64::new(el(0, i, j), 0.0);
            for k in 1..=index[i] {
                z = sval * z + c64::new(el(k, i, j), 0.0);
            }
            z
        })
    };
    let mut pz = horner(pwork, &pel);
    let cnorm = zlange_one(pz.as_ref());
    let (ipiv, info) = zgetrf(pz.as_mut());
    let rcond = if info.is_some() { 0.0 } else { zgecon(pz.as_ref(), cnorm) };
    if info.is_some() || rcond <= dlamch(Mach::Eps) {
        return Err(Error::Computation { info: 1, reason: "P(SVAL) is singular" });
    }
    let mut t = horner(mwork, &qel);
    zgetrs(ZTrans::No, pz.as_ref(), &ipiv, t.as_mut());
    if !left {
        t = t.transpose().to_owned();
    }
    Ok((rcond, t))
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::mat;

    #[test]
    fn scalar_and_errors() {
        // T(s) = (s + 2) / (s^2 + 1) at s = 1: 3/2.
        let pc = vec![mat![[1.0]], mat![[0.0]], mat![[1.0]]];
        let qc = vec![mat![[0.0]], mat![[1.0]], mat![[2.0]]];
        let s = c64::new(1.0, 0.0);
        for leri in [Leri::Left, Leri::Right] {
            let (r, t) = tc05ad(leri, 1, 1, s, &[2], &pc, &qc).unwrap();
            assert_eq!(r, 1.0);
            assert!((t[(0, 0)] - c64::new(1.5, 0.0)).norm() < 1e-15);
        }
        // s = i is a pole.
        assert!(tc05ad(Leri::Left, 1, 1, c64::new(0.0, 1.0), &[2], &pc, &qc).is_err());
        assert_eq!(tc05ad(Leri::Left, 0, 1, s, &[], &pc, &qc).unwrap().1.ncols(), 0);
    }

    #[test]
    fn right_is_transpose_of_left_dual() {
        let pc = vec![mat![[2.0, 4.0], [5.0, 3.0]], mat![[3.0, -1.0], [7.0, 2.0]]];
        let qc = vec![mat![[6.0, 1.0, 0.0], [1.0, 4.0, 2.0]], mat![[-1.0, 7.0, 1.0], [1.0, 1.0, 3.0]]];
        let pt: Vec<_> = pc.iter().map(|x| x.transpose().to_owned()).collect();
        let qt: Vec<_> = qc.iter().map(|x| x.transpose().to_owned()).collect();
        let s = c64::new(0.3, 0.7);
        let (_, l) = tc05ad(Leri::Left, 3, 2, s, &[1, 1], &pc, &qc).unwrap();
        let (_, r) = tc05ad(Leri::Right, 2, 3, s, &[1, 1], &pt, &qt).unwrap();
        assert_eq!(r, l.transpose().to_owned());
    }
}
