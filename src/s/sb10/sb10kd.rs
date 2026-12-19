//! SB10KD: positive feedback loop-shaping controller for a discrete-time system (SSS-SB10KD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::dgees::dgees;
use crate::la::dlange::Norm;
use crate::la::dlansy::dlansy;
use crate::la::dlapy2::dlapy2;
use crate::la::dpotrf::dpotrf;
use crate::la::dpotrs::dpotrs;
use crate::la::dsycon_est::dsycon_est;
use crate::la::dsyev::dsyev;
use crate::la::dsytrf::dsytrf;
use crate::la::dsytrs::dsytrs;
use crate::la::level3::{dgemm, dsyrk};
use crate::s::sb02::{sb02od, Fact, Jobb, Sort};
use crate::types::{Dico, Trans, Uplo};
use faer::{Mat, MatRef};

/// Controller `(AK, BK, CK, DK)` and reciprocal condition numbers from [`sb10kd`].
#[derive(Debug, Clone)]
pub struct Sb10kd {
    /// Controller state matrix AK (n-by-n).
    pub ak: Mat<f64>,
    /// Controller input matrix BK (n-by-np).
    pub bk: Mat<f64>,
    /// Controller output matrix CK (m-by-n).
    pub ck: Mat<f64>,
    /// Controller feedthrough DK (m-by-np).
    pub dk: Mat<f64>,
    /// RCOND(1..4): P-Riccati, Q-Riccati, X-Riccati, and `Rx + Bx'X Bx`.
    pub rcond: [f64; 4],
}

pub(crate) fn mul(ta: Trans, tb: Trans, alpha: f64, a: MatRef<'_, f64>, b: MatRef<'_, f64>) -> Mat<f64> {
    let r = if ta == Trans::Yes { a.ncols() } else { a.nrows() };
    let c = if tb == Trans::Yes { b.nrows() } else { b.ncols() };
    let mut z = Mat::<f64>::zeros(r, c);
    dgemm(ta, tb, alpha, a, b, 0.0, z.as_mut());
    z
}

/// `V f(w) V'` built as the Fortran does: `V * (diag(f(w)) V')`.
pub(crate) fn spectral(v: &Mat<f64>, w: &[f64], f: impl Fn(f64) -> f64) -> Mat<f64> {
    let k = w.len();
    let t = Mat::from_fn(k, k, |i, j| v[(j, i)] * f(w[i]));
    mul(Trans::No, Trans::No, 1.0, v.as_ref(), t.as_ref())
}

/// SB10KD: positive feedback controller `K = [AK BK; CK DK]` for the shaped
/// discrete-time plant `G = [A B; C 0]` (McFarlane-Glover loop shaping,
/// Gu's discrete-time formulas), with `factor >= 1` the suboptimality factor.
/// Errors (Fortran INFO): 1 P-Riccati, 2 Q-Riccati, 3 X-Riccati failed;
/// 4 eigenvalue/Schur iteration failed; 5 `Rx + Bx'X Bx` singular;
/// 6 the closed loop is unstable.
///
/// Purpose: Port of SLICOT SB10KD.
/// Rationale: Same sequence of BLAS/LAPACK steps and SB02OD calls as the
/// Fortran; DSYEV by [`dsyev`] (only `V f(D) V'` products are used).
/// Reference: Req: SSS-SB10KD, plans/20261218_173616_complete-slicot-port.md
pub fn sb10kd(a: MatRef<'_, f64>, b: MatRef<'_, f64>, c: MatRef<'_, f64>, factor: f64) -> Result<Sb10kd> {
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
    if !(factor >= 1.0) {
        return Err(Error::IllegalArgument("FACTOR"));
    }
    let mut out = Sb10kd {
        ak: Mat::zeros(n, n),
        bk: Mat::zeros(n, np),
        ck: Mat::zeros(m, n),
        dk: Mat::zeros(m, np),
        rcond: [1.0; 4],
    };
    if n == 0 || m == 0 || np == 0 {
        return Ok(out);
    }
    let (no, ye) = (Trans::No, Trans::Yes);
    let err = |info, reason| Error::Computation { info, reason };

    // Cr = C'C, Dr = BB' (upper triangles).
    let mut cr = Mat::<f64>::zeros(n, n);
    dsyrk(Uplo::Upper, ye, 1.0, c, 0.0, cr.as_mut());
    let mut dr = Mat::<f64>::zeros(n, n);
    dsyrk(Uplo::Upper, no, 1.0, b, 0.0, dr.as_mut());
    let dg = |aa: MatRef<'_, f64>, g: &Mat<f64>, q: &Mat<f64>| {
        sb02od(Dico::Discrete, Jobb::G, Fact::None, Uplo::Upper, Sort::Stable, aa, g.as_ref(), q.as_ref(), None, None, -1.0)
    };
    let rp = dg(a, &dr, &cr).map_err(|_| err(1, "the P-Riccati equation could not be solved"))?;
    let p = rp.x;
    out.rcond[0] = rp.rcond;
    let at = a.transpose().to_owned();
    let rq = dg(at.as_ref(), &cr, &dr).map_err(|_| err(2, "the Q-Riccati equation could not be solved"))?;
    let q = rq.x;
    out.rcond[1] = rq.rcond;

    // gamma = factor * sqrt(1 + max eig(Q P)).
    let mut qp = mul(no, no, 1.0, q.as_ref(), p.as_ref());
    let mut vs = Mat::<f64>::zeros(n, n);
    let (mut wr, mut wi) = (vec![0.0; n], vec![0.0; n]);
    dgees(qp.as_mut(), vs.as_mut(), &mut wr, &mut wi).map_err(|_| err(4, "the Schur form of Q*P failed"))?;
    let gamma = factor * (1.0 + wr.iter().fold(0.0f64, |g, &w| g.max(w))).sqrt();

    let qct = mul(no, ye, 1.0, q.as_ref(), c);
    let mut ipcqc = Mat::<f64>::identity(np, np);
    dgemm(no, no, 1.0, c, qct.as_ref(), 1.0, ipcqc.as_mut());
    let (w, v) = dsyev(ipcqc.as_ref()).map_err(|_| err(4, "the symmetric eigenvalue iteration failed"))?;
    let inv = spectral(&v, &w, |x| 1.0 / x);
    let z2 = spectral(&v, &w, |x| 1.0 / x.sqrt());
    let z2inv = spectral(&v, &w, |x| x.sqrt());
    let aqct = mul(no, no, 1.0, a, qct.as_ref());
    let h = mul(no, no, -1.0, aqct.as_ref(), inv.as_ref());

    let k = np + m;
    let mut rx = Mat::<f64>::identity(k, k);
    for j in 0..np {
        for i in 0..np {
            rx[(i, j)] = ipcqc[(i, j)];
        }
        rx[(j, j)] = ipcqc[(j, j)] - gamma * gamma;
    }
    let mut bx = Mat::<f64>::zeros(n, k);
    dgemm(no, no, -1.0, h.as_ref(), z2inv.as_ref(), 0.0, bx.as_mut().submatrix_mut(0, 0, n, np));
    bx.as_mut().submatrix_mut(0, np, n, m).copy_from(b);
    let mut sx = Mat::<f64>::zeros(n, k);
    dgemm(ye, no, 1.0, c, z2inv.as_ref(), 0.0, sx.as_mut().submatrix_mut(0, 0, n, np));
    let rx_ = sb02od(
        Dico::Discrete,
        Jobb::B,
        Fact::C,
        Uplo::Upper,
        Sort::Stable,
        a,
        bx.as_ref(),
        c,
        Some(rx.as_ref()),
        Some(sx.as_ref()),
        -1.0,
    )
    .map_err(|_| err(3, "the X-Riccati equation could not be solved"))?;
    let x = rx_.x;
    out.rcond[2] = rx_.rcond;

    let bxtx = mul(ye, no, 1.0, bx.as_ref(), x.as_ref());
    let mut rbx = rx.clone();
    dgemm(no, no, 1.0, bxtx.as_ref(), bx.as_ref(), 1.0, rbx.as_mut());
    let mut f = sx.transpose().to_owned();
    dgemm(no, no, -1.0, bxtx.as_ref(), a, -1.0, f.as_mut());
    let rnorm = dlansy(Norm::One, Uplo::Upper, rbx.as_ref());
    let (ipiv, info) = dsytrf(Uplo::Upper, rbx.as_mut());
    if info.is_some() {
        return Err(err(5, "Rx + Bx'*X*Bx is singular"));
    }
    out.rcond[3] = dsycon_est(Uplo::Upper, rbx.as_ref(), &ipiv, rnorm);
    dsytrs(Uplo::Upper, rbx.as_ref(), &ipiv, f.as_mut());

    let mut btx = mul(ye, no, 1.0, b, x.as_ref());
    let mut imbxb = Mat::<f64>::identity(m, m);
    dgemm(no, no, 1.0, btx.as_ref(), b, 1.0, imbxb.as_mut());
    // The Fortran ignores DPOTRF's INFO here.
    let _ = dpotrf(Uplo::Upper, imbxb.as_mut());
    dpotrs(Uplo::Upper, imbxb.as_ref(), btx.as_mut());
    let dk = mul(no, no, 1.0, btx.as_ref(), h.as_ref());
    let mut bk = h.clone();
    dgemm(no, no, 1.0, b, dk.as_ref(), -1.0, bk.as_mut());
    let dkz = mul(no, no, 1.0, dk.as_ref(), z2inv.as_ref());
    let mut f1 = f.as_ref().submatrix(0, 0, np, n).to_owned();
    dgemm(no, no, 1.0, z2.as_ref(), c, 1.0, f1.as_mut());
    let mut ck = f.as_ref().submatrix(np, 0, m, n).to_owned();
    dgemm(no, no, -1.0, dkz.as_ref(), f1.as_ref(), 1.0, ck.as_mut());
    let mut ak = a.to_owned();
    dgemm(no, no, 1.0, h.as_ref(), c, 1.0, ak.as_mut());
    dgemm(no, no, 1.0, b, ck.as_ref(), 1.0, ak.as_mut());

    // Closed-loop stability.
    let dkc = mul(no, no, 1.0, dk.as_ref(), c);
    let n2 = 2 * n;
    let mut acl = Mat::<f64>::zeros(n2, n2);
    acl.as_mut().submatrix_mut(0, 0, n, n).copy_from(a);
    dgemm(no, no, -1.0, b, dkc.as_ref(), 1.0, acl.as_mut().submatrix_mut(0, 0, n, n));
    dgemm(no, no, -1.0, bk.as_ref(), c, 0.0, acl.as_mut().submatrix_mut(n, 0, n, n));
    dgemm(no, no, 1.0, b, ck.as_ref(), 0.0, acl.as_mut().submatrix_mut(0, n, n, n));
    acl.as_mut().submatrix_mut(n, n, n, n).copy_from(&ak);
    let mut vs = Mat::<f64>::zeros(n2, n2);
    let (mut wr, mut wi) = (vec![0.0; n2], vec![0.0; n2]);
    dgees(acl.as_mut(), vs.as_mut(), &mut wr, &mut wi).map_err(|_| err(4, "the Schur form of the closed loop failed"))?;
    if (0..n2).any(|i| dlapy2(wr[i], wi[i]) > 1.0) {
        return Err(err(6, "the closed-loop system is unstable"));
    }
    out.ak = ak;
    out.bk = bk;
    out.ck = ck;
    out.dk = dk;
    Ok(out)
}
