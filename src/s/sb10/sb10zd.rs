//! SB10ZD: positive feedback loop-shaping controller for a discrete-time system with D != 0 (SSS-SB10ZD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::aux::{dlascl, EPS};
use crate::la::dgecon::dgecon;
use crate::la::dgees::dgees;
use crate::la::dgetrf::dgetrf;
use crate::la::dgetrs::dgetrs;
use crate::la::dlange::{dlange, Norm};
use crate::la::dlansy::dlansy;
use crate::la::dlapy2::dlapy2;
use crate::la::dpotrf::dpotrf;
use crate::la::dpotrs::dpotrs;
use crate::la::dsycon_est::dsycon_est;
use crate::la::dsyev::dsyev;
use crate::la::dsytrf::dsytrf;
use crate::la::dsytrs::dsytrs;
use crate::la::dtrsm::dtrsm;
use crate::la::dtrtrs::dtrtrs;
use crate::la::level3::{dgemm, dsyrk};
use crate::m::mb01::mb01rx;
use crate::m::mb02::mb02vd;
use crate::s::sb02::{sb02od, Fact, Jobb, Sort};
use crate::s::sb10::sb10kd::{mul, spectral};
use crate::types::{Diag, Dico, Part, Side, Trans, Uplo};
use faer::{Mat, MatRef};

/// Controller `(AK, BK, CK, DK)` and reciprocal condition numbers from [`sb10zd`].
#[derive(Debug, Clone)]
pub struct Sb10zd {
    /// Controller state matrix AK (n-by-n).
    pub ak: Mat<f64>,
    /// Controller input matrix BK (n-by-np).
    pub bk: Mat<f64>,
    /// Controller output matrix CK (m-by-n).
    pub ck: Mat<f64>,
    /// Controller feedthrough DK (m-by-np).
    pub dk: Mat<f64>,
    /// RCOND(1..6): P-Riccati, Q-Riccati, `(gamma^2-1)I - PQ`,
    /// `Rx + Bx'X Bx`, `Ip + D Dk^`, `Im + Dk^ D`.
    pub rcond: [f64; 6],
}

/// SB10ZD: positive feedback controller `K = [AK BK; CK DK]` for the shaped
/// discrete-time plant `G = [A B; C D]` (McFarlane-Glover loop shaping), with
/// `factor >= 1` the suboptimality factor and `tol < 1` the singularity
/// tolerance (`tol <= 0`: `sqrt(eps)`).
/// Errors (Fortran INFO): 1 P-Riccati, 2 Q-Riccati failed; 3 eigenvalue or
/// Schur iteration failed; 4 `(gamma^2-1)I - PQ`, 5 `Rx + Bx'X Bx`,
/// 6 `Ip + D Dk^`, 7 `Im + Dk^ D`, 8 `Ip - D Dk`, 9 `Im - Dk D` singular;
/// 10 the closed loop is unstable.
///
/// Purpose: Port of SLICOT SB10ZD.
/// Rationale: Same sequence of BLAS/LAPACK steps and SB02OD calls as the
/// Fortran; DSYEV by [`dsyev`] (only `V f(D) V'` products are used).
/// Reference: Req: SSS-SB10ZD, plans/20261218_173616_complete-slicot-port.md
pub fn sb10zd(
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
    c: MatRef<'_, f64>,
    d: MatRef<'_, f64>,
    factor: f64,
    tol: f64,
) -> Result<Sb10zd> {
    let n = a.nrows();
    let (m, np) = (b.ncols(), c.nrows());
    if a.ncols() != n {
        return Err(Error::IllegalArgument("A"));
    }
    if b.nrows() != n {
        return Err(Error::IllegalArgument("B"));
    }
    if c.ncols() != n {
        return Err(Error::IllegalArgument("C"));
    }
    if d.nrows() != np || d.ncols() != m {
        return Err(Error::IllegalArgument("D"));
    }
    if !(factor >= 1.0) {
        return Err(Error::IllegalArgument("FACTOR"));
    }
    if tol >= 1.0 {
        return Err(Error::IllegalArgument("TOL"));
    }
    let mut out = Sb10zd {
        ak: Mat::zeros(n, n),
        bk: Mat::zeros(n, np),
        ck: Mat::zeros(m, n),
        dk: Mat::zeros(m, np),
        rcond: [1.0; 6],
    };
    if n == 0 || m == 0 || np == 0 {
        return Ok(out);
    }
    let toll = if tol <= 0.0 { EPS.sqrt() } else { tol };
    let (no, ye) = (Trans::No, Trans::Yes);
    let err = |info, reason| Error::Computation { info, reason };

    // R1 = Ip + D D', R = chol(R1); C' R^-1.
    let mut r1 = Mat::<f64>::identity(np, np);
    dsyrk(Uplo::Upper, no, 1.0, d, 1.0, r1.as_mut());
    let mut rch = r1.clone();
    let _ = dpotrf(Uplo::Upper, rch.as_mut()); // INFO ignored, as in the Fortran.
    let mut ctr = c.transpose().to_owned();
    dtrsm(Side::Right, Uplo::Upper, no, Diag::NonUnit, 1.0, rch.as_ref(), ctr.as_mut());
    // R2 = Im + D'D, U = chol(R2); U^-T B', U^-T D'C.
    let mut r2 = Mat::<f64>::identity(m, m);
    dsyrk(Uplo::Upper, ye, 1.0, d, 1.0, r2.as_mut());
    let mut uch = r2.clone();
    let _ = dpotrf(Uplo::Upper, uch.as_mut());
    let mut bt = b.transpose().to_owned();
    let _ = dtrtrs(Uplo::Upper, ye, Diag::NonUnit, uch.as_ref(), bt.as_mut());
    let mut dc = mul(ye, no, 1.0, d, c);
    let _ = dtrtrs(Uplo::Upper, ye, Diag::NonUnit, uch.as_ref(), dc.as_mut());
    let mut ar = a.to_owned();
    dgemm(ye, no, -1.0, bt.as_ref(), dc.as_ref(), 1.0, ar.as_mut());
    let mut cr = Mat::<f64>::zeros(n, n);
    dsyrk(Uplo::Upper, no, 1.0, ctr.as_ref(), 0.0, cr.as_mut());
    let mut dr = Mat::<f64>::zeros(n, n);
    dsyrk(Uplo::Upper, ye, 1.0, bt.as_ref(), 0.0, dr.as_mut());

    let dg = |aa: MatRef<'_, f64>, g: &Mat<f64>, q: &Mat<f64>| {
        sb02od(Dico::Discrete, Jobb::G, Fact::None, Uplo::Upper, Sort::Stable, aa, g.as_ref(), q.as_ref(), None, None, -1.0)
    };
    let rp = dg(ar.as_ref(), &dr, &cr).map_err(|_| err(1, "the P-Riccati equation could not be solved"))?;
    let p = rp.x;
    out.rcond[0] = rp.rcond;
    let art = ar.transpose().to_owned();
    let rq = dg(art.as_ref(), &cr, &dr).map_err(|_| err(2, "the Q-Riccati equation could not be solved"))?;
    let q = rq.x;
    out.rcond[1] = rq.rcond;

    let mut qp = mul(no, no, 1.0, q.as_ref(), p.as_ref());
    let mut vs = Mat::<f64>::zeros(n, n);
    let (mut wr, mut wi) = (vec![0.0; n], vec![0.0; n]);
    dgees(qp.as_mut(), vs.as_mut(), &mut wr, &mut wi).map_err(|_| err(3, "the Schur form of Q*P failed"))?;
    let gamma = factor * (1.0 + wr.iter().fold(0.0f64, |g, &w| g.max(w))).sqrt();
    let g2 = gamma * gamma;

    let eig_fail = || err(3, "the symmetric eigenvalue iteration failed");
    let (w, v) = dsyev(r1.as_ref()).map_err(|_| eig_fail())?;
    let r1mh = spectral(&v, &w, |x| 1.0 / x.sqrt());
    let (w, v) = dsyev(r2.as_ref()).map_err(|_| eig_fail())?;
    let r2mh = spectral(&v, &w, |x| 1.0 / x.sqrt());

    // R1 + C Q C' (upper triangle, in place of R1).
    let qct = mul(no, ye, 1.0, q.as_ref(), c);
    mb01rx(Side::Left, Uplo::Upper, no, 1.0, 1.0, r1.as_mut(), c, qct.as_ref())?;
    let (w, v) = dsyev(r1.as_ref()).map_err(|_| eig_fail())?;
    let inv = spectral(&v, &w, |x| 1.0 / x);
    let z2i = spectral(&v, &w, |x| x.sqrt());

    let mut t8 = mul(no, ye, 1.0, b, d);
    dgemm(no, no, 1.0, a, qct.as_ref(), 1.0, t8.as_mut());
    let h = mul(no, no, -1.0, t8.as_ref(), inv.as_ref());
    let r1d = mul(no, no, 1.0, r1mh.as_ref(), d);

    let k = np + m;
    let mut rx = Mat::<f64>::zeros(k, k);
    for j in 0..np {
        for i in 0..=j {
            rx[(i, j)] = r1[(i, j)];
        }
        rx[(j, j)] = r1[(j, j)] - g2;
    }
    dgemm(no, no, 1.0, z2i.as_ref(), r1d.as_ref(), 0.0, rx.as_mut().submatrix_mut(0, np, np, m));
    for j in np..k {
        rx[(j, j)] = 1.0;
    }
    let mut bx = Mat::<f64>::zeros(n, k);
    dgemm(no, no, -1.0, h.as_ref(), z2i.as_ref(), 0.0, bx.as_mut().submatrix_mut(0, 0, n, np));
    dgemm(no, no, 1.0, b, r2mh.as_ref(), 0.0, bx.as_mut().submatrix_mut(0, np, n, m));
    let mut sx = Mat::<f64>::zeros(n, k);
    dgemm(ye, no, 1.0, c, z2i.as_ref(), 0.0, sx.as_mut().submatrix_mut(0, 0, n, np));
    dgemm(ye, no, 1.0, c, r1d.as_ref(), 0.0, sx.as_mut().submatrix_mut(0, np, n, m));

    // X = ((gamma^2 - 1) In - P Q)^-1 gamma^2 P.
    let mut t14 = Mat::<f64>::identity(n, n) * (g2 - 1.0);
    dgemm(no, no, -1.0, p.as_ref(), q.as_ref(), 1.0, t14.as_mut());
    let mut x = p.clone();
    dlascl(Part::Full, 1.0, g2, x.as_mut())?;
    let anorm = dlange(Norm::One, t14.as_ref());
    let (ipiv, info) = dgetrf(t14.as_mut());
    let sing4 = || err(4, "(gamma^2-1)*In - P*Q is singular");
    if info.is_some() {
        return Err(sing4());
    }
    out.rcond[2] = dgecon(Norm::One, t14.as_ref(), anorm);
    if out.rcond[2] < toll {
        return Err(sing4());
    }
    dgetrs(no, t14.as_ref(), &ipiv, x.as_mut());

    let bxtx = mul(ye, no, 1.0, bx.as_ref(), x.as_ref());
    let mut rbx = rx.clone();
    mb01rx(Side::Left, Uplo::Upper, no, 1.0, 1.0, rbx.as_mut(), bxtx.as_ref(), bx.as_ref())?;
    let mut f = sx.transpose().to_owned();
    dgemm(no, no, -1.0, bxtx.as_ref(), a, -1.0, f.as_mut());
    let anorm = dlansy(Norm::One, Uplo::Upper, rbx.as_ref());
    let sing5 = || err(5, "Rx + Bx'*X*Bx is singular");
    let (ipiv, info) = dsytrf(Uplo::Upper, rbx.as_mut());
    if info.is_some() {
        return Err(sing5());
    }
    out.rcond[3] = dsycon_est(Uplo::Upper, rbx.as_ref(), &ipiv, anorm);
    if out.rcond[3] < toll {
        return Err(sing5());
    }
    dsytrs(Uplo::Upper, rbx.as_ref(), &ipiv, f.as_mut());

    let btx = mul(ye, no, 1.0, b, x.as_ref());
    let mut t20 = Mat::from_fn(m, np, |i, j| -d[(j, i)]);
    dgemm(no, no, 1.0, btx.as_ref(), h.as_ref(), 1.0, t20.as_mut());
    let mut t21 = c.to_owned();
    dgemm(no, no, 1.0, z2i.as_ref(), f.as_ref().submatrix(0, 0, np, n), 1.0, t21.as_mut());
    mb01rx(Side::Left, Uplo::Upper, no, 1.0, 1.0, r2.as_mut(), btx.as_ref(), b)?;
    let _ = dpotrf(Uplo::Upper, r2.as_mut());
    let mut dk = t20;
    dpotrs(Uplo::Upper, r2.as_ref(), dk.as_mut());
    let mut t23 = h.clone();
    dgemm(no, no, 1.0, b, dk.as_ref(), -1.0, t23.as_mut());
    let mut ck = mul(no, no, 1.0, r2mh.as_ref(), f.as_ref().submatrix(np, 0, m, n));
    dgemm(no, no, -1.0, dk.as_ref(), t21.as_ref(), 1.0, ck.as_mut());
    let mut ak = a.to_owned();
    dgemm(no, no, 1.0, h.as_ref(), c, 1.0, ak.as_mut());
    dgemm(no, no, 1.0, b, ck.as_ref(), 1.0, ak.as_mut());

    let mut t24 = Mat::<f64>::identity(np, np);
    dgemm(no, no, 1.0, d, dk.as_ref(), 1.0, t24.as_mut());
    let mut t25 = Mat::<f64>::identity(m, m);
    dgemm(no, no, 1.0, dk.as_ref(), d, 1.0, t25.as_mut());
    let anorm = dlange(Norm::One, t25.as_ref());
    let sing7 = || err(7, "Im + Dk*D is singular");
    let (ipiv, info) = dgetrf(t25.as_mut());
    if info.is_some() {
        return Err(sing7());
    }
    out.rcond[5] = dgecon(Norm::One, t25.as_ref(), anorm);
    if out.rcond[5] < toll {
        return Err(sing7());
    }
    dgetrs(no, t25.as_ref(), &ipiv, ck.as_mut());
    dgetrs(no, t25.as_ref(), &ipiv, dk.as_mut());
    let t26 = mul(no, no, 1.0, t23.as_ref(), d);
    dgemm(no, no, -1.0, t26.as_ref(), ck.as_ref(), 1.0, ak.as_mut());
    let anorm = dlange(Norm::One, t24.as_ref());
    let mut bk = t23;
    let sing6 = || err(6, "Ip + D*Dk is singular");
    mb02vd(no, t24.as_mut(), bk.as_mut()).map_err(|_| sing6())?;
    out.rcond[4] = dgecon(Norm::One, t24.as_ref(), anorm);
    if out.rcond[4] < toll {
        return Err(sing6());
    }

    // Closed-loop stability.
    let mut w1 = Mat::<f64>::identity(np, np);
    dgemm(no, no, -1.0, d, dk.as_ref(), 1.0, w1.as_mut());
    let mut t2 = bk.clone();
    mb02vd(no, w1.as_mut(), t2.as_mut()).map_err(|_| err(8, "Ip - D*Dk is singular"))?;
    let mut w3 = Mat::<f64>::identity(m, m);
    dgemm(no, no, -1.0, dk.as_ref(), d, 1.0, w3.as_mut());
    let mut t4 = b.to_owned();
    mb02vd(no, w3.as_mut(), t4.as_mut()).map_err(|_| err(9, "Im - Dk*D is singular"))?;
    let dck = mul(no, no, 1.0, d, ck.as_ref());
    let dkc = mul(no, no, 1.0, dk.as_ref(), c);
    let n2 = 2 * n;
    let mut acl = Mat::<f64>::zeros(n2, n2);
    acl.as_mut().submatrix_mut(0, 0, n, n).copy_from(a);
    dgemm(no, no, 1.0, t4.as_ref(), dkc.as_ref(), 1.0, acl.as_mut().submatrix_mut(0, 0, n, n));
    dgemm(no, no, 1.0, t4.as_ref(), ck.as_ref(), 0.0, acl.as_mut().submatrix_mut(0, n, n, n));
    dgemm(no, no, 1.0, t2.as_ref(), c, 0.0, acl.as_mut().submatrix_mut(n, 0, n, n));
    acl.as_mut().submatrix_mut(n, n, n, n).copy_from(&ak);
    dgemm(no, no, 1.0, t2.as_ref(), dck.as_ref(), 1.0, acl.as_mut().submatrix_mut(n, n, n, n));
    let mut vs = Mat::<f64>::zeros(n2, n2);
    let (mut wr, mut wi) = (vec![0.0; n2], vec![0.0; n2]);
    dgees(acl.as_mut(), vs.as_mut(), &mut wr, &mut wi).map_err(|_| err(3, "the Schur form of the closed loop failed"))?;
    if (0..n2).any(|i| dlapy2(wr[i], wi[i]) > 1.0) {
        return Err(err(10, "the closed-loop system is unstable"));
    }
    out.ak = ak;
    out.bk = bk;
    out.ck = ck;
    out.dk = dk;
    Ok(out)
}
