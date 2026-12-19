//! TB03AD: left/right polynomial matrix representation of a state-space system (SSS-TB03AD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use super::tb03ay::tb03ay;
use crate::a::ab07::ab07md;
use crate::a::ag08::Equil;
use crate::error::{Error, Result};
use crate::la::dgeqrf::dgeqrf;
use crate::la::dgetrf::dgetrf;
use crate::la::dormqr::dormqr;
use crate::la::dtrsm::dtrsm;
use crate::la::level3::dgemm;
use crate::m::ma02::ma02gd;
use crate::t::tb01::{tb01id, tb01ud, tb01yd, BalanceJob, JobZ};
use crate::t::tc01::{tc01od, Leri};
use crate::types::{Diag, Side, Trans, Uplo};
use faer::{Mat, MatMut};

/// Result of [`tb03ad`].
#[derive(Debug, Clone, PartialEq)]
pub struct Tb03ad {
    /// Order of the minimal realization.
    pub nr: usize,
    /// Orders of the diagonal blocks of the staircase form of Ar (Fortran
    /// IWORK(1:INDBLK)); its length is the controllability (observability) index.
    pub nblk: Vec<usize>,
    /// Row degrees of the denominator P(s) (`Left`: length p) or column
    /// degrees (`Right`: length m). Fortran INDEX.
    pub index: Vec<usize>,
    /// `pcoeff[k]` is Fortran `PCOEFF(.,.,k+1)` (`porm x porm`), `k = 0..=kpcoef-1`,
    /// where `kpcoef = max(index) + 1`.
    pub pcoeff: Vec<Mat<f64>>,
    /// `qcoeff[k]` is Fortran `QCOEFF(.,.,k+1)`: `p x m` for both fractions.
    pub qcoeff: Vec<Mat<f64>>,
    /// `vcoeff[k]` is Fortran `VCOEFF(.,.,k+1)` (`porm x nr`).
    pub vcoeff: Vec<Mat<f64>>,
}

fn dual_into(n: usize, m: usize, p: usize, a: &mut MatMut<'_, f64>, b: &mut MatMut<'_, f64>, c: &mut MatMut<'_, f64>) -> Result<()> {
    let du = ab07md(
        a.as_mut().submatrix_mut(0, 0, n, n),
        b.as_ref().submatrix(0, 0, n, m),
        c.as_ref().submatrix(0, 0, p, n),
        None,
    )?;
    b.as_mut().submatrix_mut(0, 0, n, p).copy_from(&du.b);
    c.as_mut().submatrix_mut(0, 0, m, n).copy_from(&du.c);
    Ok(())
}

/// Purpose: Port of SLICOT TB03AD. Find a minimal realization `(Ar, Br, Cr)`
/// of `(A, B, C, D)` and a relatively prime left (`inv(P) Q`) or right
/// (`Q inv(P)`) polynomial matrix representation of its transfer matrix.
/// Rationale: Same steps as the Fortran: TB01UD twice with AB07MD duals,
/// QR triangularization of the superdiagonal blocks, TB03AY, then P(s) from C1.
/// Assumptions: Fortran storage shapes: `a` is `n x n`, `b` is `n x max(m,p)`,
/// `c` and `d` are `max(m,p) x n` and `max(m,p) x max(m,p)`. On exit the leading
/// `nr x nr`, `nr x m`, `p x nr` parts hold `Ar`, `Br`, `Cr`. For `Right`, `d`
/// returns `D'` (`m x p`), as the Fortran leaves it.
/// Constraints: `Computation{info:1}` when a superdiagonal block of Ar is singular,
/// `info:2` when the leading block of P(s) is singular. With one staircase block
/// the Fortran reads uninitialized NREFLC/NCOL; this port then skips the final
/// C update (NREFLC = 0).
/// Reference: Req: SSS-TB03AD, plans/20261218_173616_complete-slicot-port.md
#[allow(clippy::too_many_arguments)]
pub fn tb03ad(
    leri: Leri,
    equil: Equil,
    m: usize,
    p: usize,
    mut a: MatMut<'_, f64>,
    mut b: MatMut<'_, f64>,
    mut c: MatMut<'_, f64>,
    mut d: MatMut<'_, f64>,
    tol: f64,
) -> Result<Tb03ad> {
    let n = a.nrows();
    let mx = m.max(p);
    if a.ncols() != n {
        return Err(Error::IllegalArgument("A"));
    }
    if b.nrows() != n || b.ncols() < mx {
        return Err(Error::IllegalArgument("B"));
    }
    if c.ncols() != n || c.nrows() < mx {
        return Err(Error::IllegalArgument("C"));
    }
    if d.nrows() < mx || d.ncols() < mx {
        return Err(Error::IllegalArgument("D"));
    }
    let right = leri == Leri::Right;
    let (pwork, mwork) = if right { (m, p) } else { (p, m) };
    if n.max(m).max(p) == 0 {
        return Ok(Tb03ad { nr: 0, nblk: Vec::new(), index: Vec::new(), pcoeff: vec![Mat::zeros(0, 0)], qcoeff: vec![Mat::zeros(p, m)], vcoeff: vec![Mat::zeros(pwork, 0)] });
    }
    if right {
        dual_into(n, m, p, &mut a, &mut b, &mut c)?;
        let dt = d.as_ref().submatrix(0, 0, p, m).transpose().to_owned();
        d.as_mut().submatrix_mut(0, 0, m, p).copy_from(&dt);
    }
    if equil == Equil::Scale {
        tb01id(BalanceJob::All, 0.0, a.as_mut(), b.as_mut().subcols_mut(0, mwork), c.as_mut().subrows_mut(0, pwork))?;
    }
    let ncont = tb01ud(JobZ::None, a.as_mut(), b.as_mut().subcols_mut(0, mwork), c.as_mut().subrows_mut(0, pwork), tol)?.ncont;
    dual_into(ncont, mwork, pwork, &mut a, &mut b, &mut c)?;
    let r = tb01ud(
        JobZ::None,
        a.as_mut().submatrix_mut(0, 0, ncont, ncont),
        b.as_mut().submatrix_mut(0, 0, ncont, pwork),
        c.as_mut().submatrix_mut(0, 0, mwork, ncont),
        tol,
    )?;
    let nr = r.ncont;
    let indblk = r.indcon;
    let nblk: Vec<usize> = r.nblk[..indblk].to_vec();
    dual_into(nr, pwork, mwork, &mut a, &mut b, &mut c)?;
    let iw = |k: usize| if k >= 1 && k <= indblk { nblk[k - 1] } else { 0 };

    let inplus = indblk + 1;
    let mut pcoeff = vec![Mat::<f64>::zeros(pwork, pwork); inplus];
    let mut qcoeff = vec![Mat::<f64>::zeros(pwork, mwork); inplus];
    let mut vcoeff = vec![Mat::<f64>::zeros(pwork, nr); inplus];
    let mut index = vec![0usize; pwork];
    let mut istart = 1;
    let mut joff = nr;
    for k in 1..=indblk {
        let kwork = inplus - k;
        let istop = iw(kwork);
        joff -= istop;
        for i in istart..=istop {
            index[i - 1] = kwork;
            vcoeff[kwork][(i - 1, joff + i - 1)] = 1.0;
        }
        istart = istop + 1;
    }
    for i in istart..=pwork {
        index[i - 1] = 0;
        pcoeff[0][(i - 1, i - 1)] = 1.0;
    }

    if indblk >= 2 {
        let mut nrow = iw(indblk);
        let mut ioff = nr - nrow;
        let kmax = indblk - 1;
        let mut ifirst = if indblk > 2 { ioff - iw(kmax) } else { 0 };
        let mut ncol = 0;
        let mut qr = Mat::<f64>::zeros(0, 0);
        let mut tau = Vec::new();
        for k in 1..=kmax {
            let kwork = indblk - k;
            ncol = nrow;
            nrow = iw(kwork);
            joff = ioff;
            ioff -= nrow;
            if kwork >= 2 {
                ifirst -= iw(kwork - 1);
            }
            tau = dgeqrf(a.as_mut().submatrix_mut(ioff, joff, nrow, ncol));
            qr = a.as_ref().submatrix(ioff, joff, nrow, ncol).to_owned();
            dormqr(Side::Left, Trans::Yes, qr.as_ref(), &tau, a.as_mut().submatrix_mut(ioff, 0, nrow, joff));
            dormqr(Side::Left, Trans::Yes, qr.as_ref(), &tau, b.as_mut().submatrix_mut(ioff, 0, nrow, mwork));
            dormqr(Side::Right, Trans::No, qr.as_ref(), &tau, a.as_mut().submatrix_mut(ifirst, ioff, nr - ifirst, nrow));
            if k != kmax && nrow > 1 {
                zero_lower(a.as_mut().submatrix_mut(ioff, joff, nrow, ncol));
            }
        }
        dormqr(Side::Right, Trans::No, qr.as_ref(), &tau, c.as_mut().submatrix_mut(0, 0, pwork, nrow));
        if nrow > 1 {
            zero_lower(a.as_mut().submatrix_mut(ioff, joff, nrow, ncol));
        }
    }

    if tb03ay(a.as_ref().submatrix(0, 0, nr, nr), &nblk, &mut vcoeff, &mut pcoeff).is_err() {
        return Err(Error::Computation { info: 1, reason: "a superdiagonal block of the minimal A is singular" });
    }
    let singular = Error::Computation { info: 2, reason: "the leading block of P(s) is singular" };
    let irankc = iw(1);
    let mut c1 = c.as_ref().submatrix(0, 0, pwork, irankc).to_owned();
    if irankc < pwork {
        let tauc = dgeqrf(c1.as_mut());
        if (0..irankc).any(|i| c1[(i, i)] == 0.0) {
            return Err(singular);
        }
        let rr = c1.as_ref().submatrix(0, 0, irankc, irankc);
        let mut nrow = irankc;
        for k in 1..=inplus {
            dtrsm(Side::Right, Uplo::Upper, Trans::No, Diag::NonUnit, 1.0, rr, pcoeff[k - 1].as_mut().submatrix_mut(0, 0, nrow, irankc));
            nrow = iw(k);
        }
        let mut nrow = pwork;
        for k in 1..=inplus {
            dormqr(Side::Right, Trans::Yes, c1.as_ref(), &tauc, pcoeff[k - 1].as_mut().submatrix_mut(0, 0, nrow, pwork));
            nrow = iw(k);
        }
    } else {
        let (ipiv, info) = dgetrf(c1.as_mut());
        if info.is_some() {
            return Err(singular);
        }
        let mut nrow = irankc;
        for k in 1..=inplus {
            let mut pk = pcoeff[k - 1].as_mut().submatrix_mut(0, 0, nrow, pwork);
            dtrsm(Side::Right, Uplo::Upper, Trans::No, Diag::NonUnit, 1.0, c1.as_ref(), pk.as_mut());
            dtrsm(Side::Right, Uplo::Lower, Trans::No, Diag::Unit, 1.0, c1.as_ref(), pk.as_mut());
            if pwork > 0 {
                ma02gd(pk.as_mut(), 0, pwork - 1, &ipiv, -1)?;
            }
            nrow = iw(k);
        }
    }
    let mut nrow = pwork;
    for k in 1..=inplus {
        let mut q = qcoeff[k - 1].as_mut().submatrix_mut(0, 0, nrow, mwork);
        dgemm(Trans::No, Trans::No, 1.0, vcoeff[k - 1].as_ref().submatrix(0, 0, nrow, nr), b.as_ref().submatrix(0, 0, nr, mwork), 0.0, q.as_mut());
        dgemm(Trans::No, Trans::No, 1.0, pcoeff[k - 1].as_ref().submatrix(0, 0, nrow, pwork), d.as_ref().submatrix(0, 0, pwork, mwork), 1.0, q.as_mut());
        nrow = iw(k);
    }

    if right {
        dual_into(nr, mwork, pwork, &mut a, &mut b, &mut c)?;
        let kpcoef = index.iter().copied().max().unwrap_or(0) + 1;
        pcoeff.truncate(kpcoef);
        qcoeff.truncate(kpcoef);
        tc01od(Leri::Left, &mut pcoeff, &mut qcoeff)?;
    } else {
        tb01yd(a.as_mut().submatrix_mut(0, 0, nr, nr), b.as_mut().submatrix_mut(0, 0, nr, m), c.as_mut().submatrix_mut(0, 0, p, nr))?;
    }
    Ok(Tb03ad { nr, nblk, index, pcoeff, qcoeff, vcoeff })
}

/// DLASET('Lower', NROW-1, NCOL, 0, 0, A(IOFF+2,JOFF+1)): strictly lower part of the block.
fn zero_lower(mut blk: MatMut<'_, f64>) {
    for j in 0..blk.ncols() {
        for i in j + 1..blk.nrows() {
            blk[(i, j)] = 0.0;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn first_order_left() {
        // G(s) = 1 / (s + 2): P(s) = s + 2, Q(s) = 1 up to scaling.
        let mut a = faer::mat![[-2.0]];
        let mut b = faer::mat![[1.0]];
        let mut c = faer::mat![[1.0]];
        let mut d = faer::mat![[0.0]];
        let r = tb03ad(Leri::Left, Equil::NoScale, 1, 1, a.as_mut(), b.as_mut(), c.as_mut(), d.as_mut(), 0.0).unwrap();
        assert_eq!(r.nr, 1);
        assert_eq!(r.index, vec![1]);
        let ratio = r.pcoeff[1][(0, 0)] / r.pcoeff[0][(0, 0)];
        assert!((ratio - 2.0).abs() < 1e-12);
        assert!((r.qcoeff[1][(0, 0)] / r.pcoeff[0][(0, 0)] - 1.0).abs() < 1e-12);
    }

    #[test]
    fn bad_d() {
        let mut a = Mat::<f64>::zeros(2, 2);
        let mut b = Mat::<f64>::zeros(2, 2);
        let mut c = Mat::<f64>::zeros(2, 2);
        let mut d = Mat::<f64>::zeros(1, 2);
        let r = tb03ad(Leri::Left, Equil::NoScale, 2, 1, a.as_mut(), b.as_mut(), c.as_mut(), d.as_mut(), 0.0);
        assert_eq!(r, Err(Error::IllegalArgument("D")));
    }
}
