//! SB10ID: positive feedback controller for loop shaping design, continuous-time (SSS-SB10ID).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::dgees::dgees;
use crate::la::dpotrf::dpotrf;
use crate::la::dpotrs::dpotrs;
use crate::la::dtrsm::dtrsm;
use crate::la::level3::{dgemm, dsyrk};
use crate::m::mb02::mb02vd;
use crate::s::sb02::{sb02rd, Hinv, Sb02qdFact, Sb02qdLyapun, Sb02rdJob, Scal, Sort};
use crate::s::sb10::{mul, sb10jd};
use crate::types::{Diag, Dico, Side, Trans, Uplo};
use faer::{Mat, MatRef};

/// Controller returned by [`sb10id`] (and [`super::sb10kd`]-style loop shaping routines).
#[derive(Debug, Clone)]
pub struct Sb10id {
    /// Controller state matrix AK (nk-by-nk).
    pub ak: Mat<f64>,
    /// Controller input matrix BK (nk-by-np).
    pub bk: Mat<f64>,
    /// Controller output matrix CK (m-by-nk).
    pub ck: Mat<f64>,
    /// Controller feedthrough DK (m-by-np).
    pub dk: Mat<f64>,
    /// RCOND(1..2): reciprocal condition numbers of the X- and Z-Riccati equations.
    pub rcond: [f64; 2],
}

/// Purpose: Port of SLICOT SB10ID: positive feedback controller `K = [AK BK; CK DK]`
/// for the shaped continuous-time plant `G = [A B; C D]` in the McFarlane/Glover
/// loop shaping design procedure.
/// Rationale: Same order of BLAS/LAPACK steps and SB02RD/SB10JD/MB02VD calls as the Fortran.
/// Assumptions: `a` n-by-n, `b` n-by-m, `c` np-by-n, `d` np-by-m; `factor >= 1`.
/// The DPOTRF calls on `Im + D'D` and `Ip + DD'` cannot fail and, as in the Fortran,
/// their status is not checked.
/// Constraints: Errors (Fortran INFO) 1 X-Riccati failed (including SB02RD INFO = 7,
/// reported as `perturbed`), 2 Z-Riccati failed, 3 eigenvalue or SB10JD failure,
/// 4 `Ip - D*Dk` singular, 5 `Im - Dk*D` singular, 6 closed loop unstable.
/// Quick return (empty controller, RCOND = 1) when n, m or np is zero.
/// Reference: Req: SSS-SB10ID, plans/20261218_173616_complete-slicot-port.md
pub fn sb10id(
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
    c: MatRef<'_, f64>,
    d: MatRef<'_, f64>,
    factor: f64,
) -> Result<Sb10id> {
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
    if n == 0 || m == 0 || np == 0 {
        return Ok(Sb10id {
            ak: Mat::zeros(0, 0),
            bk: Mat::zeros(0, np),
            ck: Mat::zeros(m, 0),
            dk: Mat::zeros(m, np),
            rcond: [1.0; 2],
        });
    }
    let err = |info, reason| Error::Computation { info, reason };
    let (no, ye) = (Trans::No, Trans::Yes);

    // F = D'*C; S = Im + D'*D = T'*T; F <- S^-1 D'*C.
    let mut f = mul(ye, no, 1.0, d, c);
    let mut s = Mat::<f64>::identity(m, m);
    dsyrk(Uplo::Upper, ye, 1.0, d, 1.0, s.as_mut());
    let _ = dpotrf(Uplo::Upper, s.as_mut());
    dpotrs(Uplo::Upper, s.as_ref(), f.as_mut());
    // BT = B*T^-1.
    let mut bt = b.to_owned();
    dtrsm(Side::Right, Uplo::Upper, no, Diag::NonUnit, 1.0, s.as_ref(), bt.as_mut());
    // R = Ip + D*D' = U'*U; UC = U^-T C.
    let mut r = Mat::<f64>::identity(np, np);
    dsyrk(Uplo::Upper, no, 1.0, d, 1.0, r.as_mut());
    let _ = dpotrf(Uplo::Upper, r.as_mut());
    let mut uc = c.to_owned();
    dtrsm(Side::Left, Uplo::Upper, ye, Diag::NonUnit, 1.0, r.as_ref(), uc.as_mut());
    // Ar = A - B*S^-1 D'*C.
    let mut ar = a.to_owned();
    dgemm(no, no, -1.0, b, f.as_ref(), 1.0, ar.as_mut());
    // Cr = C'*R^-1*C, Dr = B*S^-1*B' (upper triangles).
    let mut cr = Mat::<f64>::zeros(n, n);
    dsyrk(Uplo::Upper, ye, 1.0, uc.as_ref(), 0.0, cr.as_mut());
    let mut dr = Mat::<f64>::zeros(n, n);
    dsyrk(Uplo::Upper, no, 1.0, bt.as_ref(), 0.0, dr.as_mut());

    // Riccati equations Ar'X + X Ar + Cr - X Dr X = 0 and Ar Z + Z Ar' + Dr - Z Cr Z = 0.
    let (mut t, mut v) = (Mat::<f64>::zeros(n, n), Mat::<f64>::zeros(n, n));
    let mut x = Mat::<f64>::zeros(n, n);
    let mut z = Mat::<f64>::zeros(n, n);
    let mut rcond = [0.0; 2];
    let mut riccati = |trana, g: &mut Mat<f64>, q: &mut Mat<f64>, sol: &mut Mat<f64>| {
        sb02rd(
            Sb02rdJob::All,
            Dico::Continuous,
            Hinv::Direct,
            trana,
            Uplo::Upper,
            Scal::General,
            Sort::Stable,
            Sb02qdFact::NotFactored,
            Sb02qdLyapun::Original,
            ar.as_ref(),
            t.as_mut(),
            v.as_mut(),
            g.as_mut(),
            q.as_mut(),
            sol.as_mut(),
        )
        .ok()
        .filter(|o| !o.perturbed)
        .map(|o| o.rcond.unwrap_or(0.0))
    };
    rcond[0] = riccati(no, &mut dr, &mut cr, &mut x).ok_or(err(1, "the X-Riccati equation was not solved"))?;
    rcond[1] = riccati(ye, &mut cr, &mut dr, &mut z).ok_or(err(2, "the Z-Riccati equation was not solved"))?;

    // F1 = -(S^-1 D'*C + S^-1 B'*X).
    dtrsm(Side::Right, Uplo::Upper, ye, Diag::NonUnit, 1.0, s.as_ref(), bt.as_mut());
    dgemm(ye, no, -1.0, bt.as_ref(), x.as_ref(), -1.0, f.as_mut());
    // gamma from the eigenvalues of X*Z.
    let mut xz = mul(no, no, 1.0, x.as_ref(), z.as_ref());
    let mut vs = Mat::<f64>::zeros(n, n);
    let (mut wr, mut wi) = (vec![0.0; n], vec![0.0; n]);
    dgees(xz.as_mut(), vs.as_mut(), &mut wr, &mut wi).map_err(|_| err(3, "the Schur form of X*Z failed"))?;
    let gamma = factor * (1.0 + wr.iter().fold(0.0f64, |g, &w| g.max(w))).sqrt();
    let g2 = gamma * gamma;

    // Ac = A + B*F1; W1' = (1-gamma^2) In + Z*X; Bcp = gamma^2 Z*C'; C + D*F1.
    let mut ac = a.to_owned();
    dgemm(no, no, 1.0, b, f.as_ref(), 1.0, ac.as_mut());
    let mut w1 = Mat::<f64>::from_fn(n, n, |i, j| if i == j { 1.0 - g2 } else { 0.0 });
    dgemm(no, no, 1.0, z.as_ref(), x.as_ref(), 1.0, w1.as_mut());
    let mut bk = mul(no, ye, g2, z.as_ref(), c);
    let mut cdf = c.to_owned();
    dgemm(no, no, 1.0, d, f.as_ref(), 1.0, cdf.as_mut());
    // Acp = W1'*Ac + gamma^2 Z*C'*(C + D*F1); Ccp = B'*X; Dcp = -D'.
    let mut ak = mul(no, no, 1.0, w1.as_ref(), ac.as_ref());
    dgemm(no, no, 1.0, bk.as_ref(), cdf.as_ref(), 1.0, ak.as_mut());
    let mut ck = mul(ye, no, 1.0, b, x.as_ref());
    let mut dk = Mat::<f64>::from_fn(m, np, |i, j| -d[(j, i)]);

    // Descriptor system (W1', Acp, Bcp, Ccp, Dcp) to regular form.
    let nk = sb10jd(ak.as_mut(), bk.as_mut(), ck.as_mut(), dk.as_mut(), w1.as_ref())
        .map_err(|_| err(3, "the descriptor reduction failed"))?;
    let ak = ak.submatrix(0, 0, nk, nk).to_owned();
    let bk = bk.subrows(0, nk).to_owned();
    let ck = ck.subcols(0, nk).to_owned();

    // Bk*(Ip - D*Dk)^-1 and B*(Im - Dk*D)^-1.
    let mut ipd = Mat::<f64>::identity(np, np);
    dgemm(no, no, -1.0, d, dk.as_ref(), 1.0, ipd.as_mut());
    let mut bkh = bk.clone();
    mb02vd(no, ipd.as_mut(), bkh.as_mut()).map_err(|_| err(4, "Ip - D*Dk is singular"))?;
    let mut imd = Mat::<f64>::identity(m, m);
    dgemm(no, no, -1.0, dk.as_ref(), d, 1.0, imd.as_mut());
    let mut bh = b.to_owned();
    mb02vd(no, imd.as_mut(), bh.as_mut()).map_err(|_| err(5, "Im - Dk*D is singular"))?;
    let dck = mul(no, no, 1.0, d, ck.as_ref());
    let dkc = mul(no, no, 1.0, dk.as_ref(), c);

    // Closed-loop state matrix and its poles.
    let nc = n + nk;
    let mut acl = Mat::<f64>::zeros(nc, nc);
    acl.as_mut().submatrix_mut(0, 0, n, n).copy_from(a);
    dgemm(no, no, 1.0, bh.as_ref(), dkc.as_ref(), 1.0, acl.as_mut().submatrix_mut(0, 0, n, n));
    dgemm(no, no, 1.0, bkh.as_ref(), c, 0.0, acl.as_mut().submatrix_mut(n, 0, nk, n));
    dgemm(no, no, 1.0, bh.as_ref(), ck.as_ref(), 0.0, acl.as_mut().submatrix_mut(0, n, n, nk));
    acl.as_mut().submatrix_mut(n, n, nk, nk).copy_from(&ak);
    dgemm(no, no, 1.0, bkh.as_ref(), dck.as_ref(), 1.0, acl.as_mut().submatrix_mut(n, n, nk, nk));
    let mut vs = Mat::<f64>::zeros(nc, nc);
    let (mut wr, mut wi) = (vec![0.0; nc], vec![0.0; nc]);
    dgees(acl.as_mut(), vs.as_mut(), &mut wr, &mut wi).map_err(|_| err(3, "the Schur form of the closed loop failed"))?;
    if wr.iter().any(|&w| w >= 0.0) {
        return Err(err(6, "the closed-loop system is unstable"));
    }
    Ok(Sb10id { ak, bk, ck, dk, rcond })
}
