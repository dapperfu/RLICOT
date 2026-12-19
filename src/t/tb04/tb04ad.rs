//! TB04AD: transfer matrix of a state-space system by the Orthogonal Structure Theorem (SSS-TB04AD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::a::ab07::ab07md;
use crate::error::{Error, Result};
use crate::t::tb01::{tb01xd, JobD};
use crate::t::tb04::tb04ay;
use faer::{Mat, MatMut};

/// How T(s) is factored (Fortran ROWCOL).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Tb04adRowcol {
    /// 'R': `T(s) = inv(D(s)) U(s)`, rows over common denominators.
    Rows,
    /// 'C': `T(s) = U(s) inv(D(s))`, columns over common denominators.
    Columns,
}

/// Result of [`tb04ad`].
#[derive(Debug, Clone, PartialEq)]
pub struct Tb04ad {
    /// Order of the transformed (controllable or observable) representation.
    pub nr: usize,
    /// Degrees of the denominator polynomials (length p for Rows, m for Columns).
    pub index: Vec<usize>,
    /// `porm x (n+1)`: row `i` holds denominator `i`, leading coefficient first.
    pub dcoeff: Mat<f64>,
    /// `ucoeff[k]` (`p x m`, `k = 0..=n`) holds the coefficient of `s^(index-k)`
    /// of each numerator, as Fortran `UCOEFF(.,.,k+1)`.
    pub ucoeff: Vec<Mat<f64>>,
    /// Orders of the diagonal blocks of the transformed A (Fortran IWORK(1:N);
    /// the Fortran example prints its nonzero entries).
    pub nblk: Vec<usize>,
}

/// TB04AD: compute the transfer matrix `T(s)` of `(A, B, C, D)` (`a` n x n,
/// `b` n x m, `c` p x n, `d` p x m) as polynomial row (or column) vectors over
/// monic least common denominators. On exit the leading `nr` part of `a`, `b`,
/// `c` holds the transformed minimal representation; `d` is unchanged.
/// `tol1` goes to TB01ZD, `tol2` to TB01UD (`<= 0` selects their defaults).
///
/// Purpose: Port of SLICOT TB04AD.
/// Rationale: Same steps as the Fortran: AB07MD for ROWCOL = 'C', TB04AY on
/// the (dual) system, then TB01XD back to the original and a transpose of U(s).
/// Constraints: TB01XD's lower bandwidth is `NBLK(1) + NBLK(2) - 1` as in the
/// Fortran; a missing second block counts as 0 (the Fortran reads an
/// unassigned IWORK(2) there) and n = 0 uses 0.
/// Reference: Req: SSS-TB04AD, plans/20261218_173616_complete-slicot-port.md
#[allow(clippy::too_many_arguments)]
pub fn tb04ad(
    rowcol: Tb04adRowcol,
    mut a: MatMut<'_, f64>,
    mut b: MatMut<'_, f64>,
    mut c: MatMut<'_, f64>,
    mut d: MatMut<'_, f64>,
    tol1: f64,
    tol2: f64,
) -> Result<Tb04ad> {
    let n = a.nrows();
    let m = b.ncols();
    let p = c.nrows();
    if a.ncols() != n {
        return Err(Error::IllegalArgument("A"));
    }
    if b.nrows() != n {
        return Err(Error::IllegalArgument("B"));
    }
    if c.ncols() != n {
        return Err(Error::IllegalArgument("C"));
    }
    if d.nrows() != p || d.ncols() != m {
        return Err(Error::IllegalArgument("D"));
    }
    let porm = if rowcol == Tb04adRowcol::Rows { p } else { m };
    if m.max(p).max(n) == 0 {
        return Ok(Tb04ad {
            nr: 0,
            index: vec![0; porm],
            dcoeff: Mat::zeros(porm, 1),
            ucoeff: vec![Mat::zeros(p, m)],
            nblk: vec![],
        });
    }
    if rowcol == Tb04adRowcol::Rows {
        let r = tb04ay(a.as_mut(), b.as_mut(), c.as_mut(), d.as_ref(), tol1, tol2)?;
        return Ok(Tb04ad { nr: r.ncont, index: r.indexd, dcoeff: r.dcoeff, ucoeff: r.ucoeff, nblk: r.nblk });
    }

    // Columns: work on the dual (A', C', B', D') in max(m,p)-sized storage.
    let mx = m.max(p);
    let dual = ab07md(a.as_mut(), b.as_ref(), c.as_ref(), Some(d.as_ref()))?;
    let mut bw = Mat::<f64>::zeros(n, mx);
    let mut cw = Mat::<f64>::zeros(mx, n);
    let mut dw = Mat::<f64>::zeros(mx, mx);
    bw.as_mut().subcols_mut(0, p).copy_from(&dual.b);
    cw.as_mut().subrows_mut(0, m).copy_from(&dual.c);
    let dd = dual.d.expect("AB07MD returns D' when D is given");
    dw.as_mut().submatrix_mut(0, 0, m, p).copy_from(&dd);
    let r = tb04ay(
        a.as_mut(),
        bw.as_mut().subcols_mut(0, p),
        cw.as_mut().subrows_mut(0, m),
        dd.as_ref(),
        tol1,
        tol2,
    )?;
    let kl = if n == 0 { 0 } else { (r.nblk[0] + r.nblk.get(1).copied().unwrap_or(0)).saturating_sub(1) };
    tb01xd(JobD::WithD, p, m, kl, n.saturating_sub(1), a.as_mut(), bw.as_mut(), cw.as_mut(), dw.as_mut())?;
    b.copy_from(bw.as_ref().subcols(0, m));
    c.copy_from(cw.as_ref().subrows(0, p));
    d.copy_from(dw.as_ref().submatrix(0, 0, p, m));
    let ucoeff = r.ucoeff.iter().map(|u| u.transpose().to_owned()).collect();
    Ok(Tb04ad { nr: r.ncont, index: r.indexd, dcoeff: r.dcoeff, ucoeff, nblk: r.nblk })
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::mat;

    /// Evaluate T(s) at real s from the factored form.
    fn eval(rc: Tb04adRowcol, r: &Tb04ad, s: f64, p: usize, m: usize) -> Mat<f64> {
        let poly = |coef: &dyn Fn(usize) -> f64, deg: usize| (0..=deg).fold(0.0, |acc, k| acc * s + coef(k));
        Mat::from_fn(p, m, |i, j| {
            let q = if rc == Tb04adRowcol::Rows { i } else { j };
            let deg = r.index[q];
            poly(&|k| r.ucoeff[k][(i, j)], deg) / poly(&|k| r.dcoeff[(q, k)], deg)
        })
    }

    #[test]
    fn both_factorizations_match_state_space() {
        let a0 = mat![[-1.0, 0.0, 0.0], [0.0, -2.0, 0.0], [0.0, 0.0, -3.0]];
        let b0 = mat![[0.0, 1.0], [1.0, 1.0], [-1.0, 0.0]];
        let c0 = mat![[0.0, 1.0, 1.0], [1.0, 1.0, 1.0]];
        let d0 = mat![[1.0, 0.0], [0.0, 1.0]];
        for rc in [Tb04adRowcol::Rows, Tb04adRowcol::Columns] {
            let (mut a, mut b, mut c, mut d) = (a0.clone(), b0.clone(), c0.clone(), d0.clone());
            let r = tb04ad(rc, a.as_mut(), b.as_mut(), c.as_mut(), d.as_mut(), 0.0, 0.0).unwrap();
            for s in [0.5, 2.0] {
                // A0 is diagonal, so inv(sI - A0) is too.
                let si = Mat::<f64>::from_fn(3, 3, |i, j| if i == j { 1.0 / (s - a0[(i, i)]) } else { 0.0 });
                let t = &c0 * &si * &b0 + &d0;
                assert!((eval(rc, &r, s, 2, 2) - t).norm_max() < 1e-12, "{rc:?}");
            }
        }
    }
}
