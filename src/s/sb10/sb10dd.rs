//! SB10DD: H-infinity (sub)optimal state controller for a discrete-time system (SSS-SB10DD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::aux::EPS;
use crate::la::dgecon::dgecon;
use crate::la::dgesvd::dgesvd_values;
use crate::la::dgetrf::dgetrf;
use crate::la::dgetrs::dgetrs;
use crate::la::dlange::{dlange, Norm};
use crate::la::dlansy::dlansy;
use crate::la::dpotrf::dpotrf;
use crate::la::dsytrf::dsytrf;
use crate::la::dsytrs::dsytrs;
use crate::la::dtrcon::{dpocon, dtrcon};
use crate::la::dtrsm::dtrsm;
use crate::la::level3::{dgemm, dsyrk};
use crate::m::mb01::{mb01ru, mb01rx};
use crate::s::sb02::{sb02od, sb02sd, Fact, Jobb, Sb02qdFact, Sb02qdJob, Sb02qdLyapun, Sort};
use crate::s::sb10::check_dims;
use crate::types::{Diag, Dico, Side, Trans, Uplo};
use faer::{Mat, MatRef};

/// Controller and Riccati solutions returned by [`sb10dd`].
#[derive(Debug, Clone)]
pub struct Sb10dd {
    /// Controller state matrix AK (n-by-n).
    pub ak: Mat<f64>,
    /// Controller input matrix BK (n-by-nmeas).
    pub bk: Mat<f64>,
    /// Controller output matrix CK (ncon-by-n).
    pub ck: Mat<f64>,
    /// Controller feedthrough DK (ncon-by-nmeas).
    pub dk: Mat<f64>,
    /// Solution X of the X-Riccati equation (n-by-n).
    pub x: Mat<f64>,
    /// Solution Z of the Z-Riccati equation (n-by-n).
    pub z: Mat<f64>,
    /// RCOND(1..8) as documented for the Fortran routine.
    pub rcond: [f64; 8],
}

/// Purpose: Port of SLICOT SB10DD: H-infinity (sub)optimal controller
/// `K = [AK BK; CK DK]` for the discrete-time plant `P = [A B; C D]` and a given `gamma > 0`.
/// Rationale: Same order of BLAS/LAPACK steps and SB02OD/SB02SD calls as the Fortran.
/// Assumptions: `a` n-by-n, `b` n-by-m, `c` np-by-n, `d` np-by-m, `m = m1 + ncon`,
/// `np = np1 + nmeas`; `tol <= 0` means `1000*eps`.
/// Constraints: Errors (Fortran INFO) 1-4 rank conditions, 5 controller not admissible,
/// 6 X-Riccati, 7 Z-Riccati failed, 8 `Im2 + DKHAT*D22` singular, 9 SVD failure.
/// The rank tests 1-4 compare the smallest singular value with the largest: the Fortran
/// reads one element past the singular values (the DGESVD optimal workspace size), so its
/// tests practically never fire; this port checks the intended ratio.
/// Reference: Req: SSS-SB10DD, plans/20261218_173616_complete-slicot-port.md
#[allow(clippy::too_many_arguments)]
pub fn sb10dd(
    ncon: usize,
    nmeas: usize,
    gamma: f64,
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
    c: MatRef<'_, f64>,
    d: MatRef<'_, f64>,
    tol: f64,
) -> Result<Sb10dd> {
    let n = a.nrows();
    let (m, np) = (b.ncols(), c.nrows());
    let (m1, m2, np1, np2) = check_dims(ncon, nmeas, m, np)?;
    if !(gamma > 0.0) {
        return Err(Error::IllegalArgument("GAMMA"));
    }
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
    let mut out = Sb10dd {
        ak: Mat::zeros(n, n),
        bk: Mat::zeros(n, np2),
        ck: Mat::zeros(m2, n),
        dk: Mat::zeros(m2, np2),
        x: Mat::zeros(n, n),
        z: Mat::zeros(n, n),
        rcond: [1.0; 8],
    };
    if n == 0 || m == 0 || np == 0 || m1 == 0 || m2 == 0 || np1 == 0 || np2 == 0 {
        return Ok(out);
    }
    let toll = if tol <= 0.0 { 1000.0 * EPS } else { tol };
    let (no, ye) = (Trans::No, Trans::Yes);
    let err = |info, reason| Error::Computation { info, reason };
    let g2 = gamma * gamma;
    let not_admissible = || err(5, "the controller is not admissible");

    // Rank conditions.
    let rank_ok = |mat: Mat<f64>| -> Result<bool> {
        let s = dgesvd_values(mat.as_ref()).ok_or(err(9, "the SVD algorithm did not converge"))?;
        Ok(!(s[s.len() - 1] / s[0] <= toll))
    };
    let block = |r: usize, cc: usize, tl: MatRef<'_, f64>, tr: MatRef<'_, f64>, bl: MatRef<'_, f64>, br: MatRef<'_, f64>| {
        let mut t = Mat::<f64>::zeros(r, cc);
        let (r0, c0) = (tl.nrows(), tl.ncols());
        t.as_mut().submatrix_mut(0, 0, r0, c0).copy_from(tl);
        t.as_mut().submatrix_mut(0, c0, r0, cc - c0).copy_from(tr);
        t.as_mut().submatrix_mut(r0, 0, r - r0, c0).copy_from(bl);
        t.as_mut().submatrix_mut(r0, c0, r - r0, cc - c0).copy_from(br);
        t
    };
    let (b1, b2) = (b.subcols(0, m1), b.subcols(m1, m2));
    let (c1, c2) = (c.subrows(0, np1), c.subrows(np1, np2));
    let (d12, d21) = (d.submatrix(0, m1, np1, m2), d.submatrix(np1, 0, np2, m1));
    let d22 = d.submatrix(np1, m1, np2, m2);
    if !rank_ok(block(n + np1, n + m2, a, b2, c1, d12))? {
        return Err(err(1, "[A-I B2; C1 D12] has not full column rank"));
    }
    if !rank_ok(block(n + np2, n + m1, a, b1, c2, d21))? {
        return Err(err(2, "[A-I B1; C2 D21] has not full row rank"));
    }
    if !rank_ok(d12.to_owned())? {
        return Err(err(3, "D12 has not full column rank"));
    }
    if !rank_ok(d21.to_owned())? {
        return Err(err(4, "D21 has not full row rank"));
    }

    let riccati_rcond = |aa: MatRef<'_, f64>, uplo, g: &Mat<f64>, q: &Mat<f64>, x: &Mat<f64>| {
        let (mut t, mut u) = (Mat::<f64>::zeros(n, n), Mat::<f64>::zeros(n, n));
        match sb02sd(
            Sb02qdJob::Rcond,
            Sb02qdFact::NotFactored,
            no,
            uplo,
            Sb02qdLyapun::Original,
            aa,
            t.as_mut(),
            u.as_mut(),
            g.as_ref(),
            q.as_ref(),
            x.as_ref(),
        ) {
            Ok(r) if !r.perturbed => r.rcond.unwrap_or(0.0),
            _ => 0.0, // Fortran INFO2 > 0 sets RCOND to zero.
        }
    };

    // X-Riccati: R = D1'D1 - gamma^2 diag(Im1, 0), Q = C1'C1, L = C1'D1.
    let d1 = d.subrows(0, np1);
    let mut r = Mat::<f64>::zeros(m, m);
    dsyrk(Uplo::Lower, ye, 1.0, d1, 0.0, r.as_mut());
    for j in 0..m1 {
        r[(j, j)] -= g2;
    }
    let mut q = Mat::<f64>::zeros(n, n);
    dsyrk(Uplo::Lower, ye, 1.0, c1, 0.0, q.as_mut());
    let mut l = Mat::<f64>::zeros(n, m);
    dgemm(ye, no, 1.0, c1, d1, 0.0, l.as_mut());
    let rx = sb02od(Dico::Discrete, Jobb::B, Fact::None, Uplo::Lower, Sort::Stable, a, b, q.as_ref(), Some(r.as_ref()), Some(l.as_ref()), toll)
        .map_err(|_| err(6, "the X-Riccati equation could not be solved"))?;
    let x = rx.x;

    // G = B inv(R) B' for the condition estimate of the X-Riccati equation.
    let mut s = r.clone();
    let (ipiv, info) = dsytrf(Uplo::Lower, s.as_mut());
    if info.is_some() {
        return Err(not_admissible());
    }
    let mut h = b.transpose().to_owned();
    dsytrs(Uplo::Lower, s.as_ref(), &ipiv, h.as_mut());
    let mut g = Mat::<f64>::zeros(n, n);
    mb01rx(Side::Left, Uplo::Lower, no, 0.0, 1.0, g.as_mut(), b, h.as_ref())?;
    out.rcond[6] = riccati_rcond(a, Uplo::Lower, &g, &q, &x);

    // R + B'XB = [R1 R2'; R2 R3]; factor R3 and R2'R2 - R1 (in place, lower).
    mb01ru(Uplo::Lower, ye, 1.0, 1.0, r.as_mut(), b, x.as_ref())?;
    {
        let mut r3 = r.as_mut().submatrix_mut(m1, m1, m2, m2);
        let anorm = dlansy(Norm::One, Uplo::Lower, r3.as_ref());
        dpotrf(Uplo::Lower, r3.as_mut()).map_err(|_| not_admissible())?;
        out.rcond[0] = dpocon(Uplo::Lower, r3.as_ref(), anorm);
        if out.rcond[0] < toll {
            return Err(not_admissible());
        }
        out.rcond[4] = dtrcon(Norm::One, Uplo::Lower, Diag::NonUnit, r3.as_ref());
        if out.rcond[4] < toll {
            return Err(not_admissible());
        }
    }
    let r3 = r.submatrix(m1, m1, m2, m2).to_owned();
    let mut r2 = r.submatrix(m1, 0, m2, m1).to_owned();
    dtrsm(Side::Left, Uplo::Lower, no, Diag::NonUnit, 1.0, r3.as_ref(), r2.as_mut());
    let mut r1 = r.submatrix(0, 0, m1, m1).to_owned();
    dsyrk(Uplo::Lower, ye, 1.0, r2.as_ref(), -1.0, r1.as_mut());
    let anorm = dlansy(Norm::One, Uplo::Lower, r1.as_ref());
    dpotrf(Uplo::Lower, r1.as_mut()).map_err(|_| not_admissible())?;
    out.rcond[1] = dpocon(Uplo::Lower, r1.as_ref(), anorm);
    if out.rcond[1] < toll {
        return Err(not_admissible());
    }
    out.rcond[2] = dtrcon(Norm::One, Uplo::Lower, Diag::NonUnit, r1.as_ref());
    if out.rcond[2] < toll {
        return Err(not_admissible());
    }

    // F = L' + B'XA, scaled by the factors of R.
    let xa = {
        let mut t = Mat::<f64>::zeros(n, n);
        dgemm(no, no, 1.0, x.as_ref(), a, 0.0, t.as_mut());
        t
    };
    let mut f = l.transpose().to_owned();
    dgemm(ye, no, 1.0, b, xa.as_ref(), 1.0, f.as_mut());
    dtrsm(Side::Left, Uplo::Lower, no, Diag::NonUnit, 1.0, r3.as_ref(), f.as_mut().subrows_mut(m1, m2));
    let f2 = f.subrows(m1, m2).to_owned();
    dgemm(ye, no, -1.0, r2.as_ref(), f2.as_ref(), 1.0, f.as_mut().subrows_mut(0, m1));
    dtrsm(Side::Left, Uplo::Lower, no, Diag::NonUnit, 1.0, r1.as_ref(), f.as_mut().subrows_mut(0, m1));
    let f1 = f.subrows(0, m1).to_owned();
    let mut bw = b1.to_owned();
    dtrsm(Side::Right, Uplo::Lower, ye, Diag::NonUnit, 1.0, r1.as_ref(), bw.as_mut());
    let mut ak = a.to_owned();
    dgemm(no, no, 1.0, bw.as_ref(), f1.as_ref(), 1.0, ak.as_mut());
    bw *= gamma;
    let mm = m2 + np2;
    let mut dw = Mat::<f64>::zeros(mm, m1);
    dw.as_mut().subrows_mut(0, m2).copy_from(&r2);
    dw.as_mut().subrows_mut(m2, np2).copy_from(d21);
    dtrsm(Side::Right, Uplo::Lower, ye, Diag::NonUnit, 1.0, r1.as_ref(), dw.as_mut());
    let mut cw = Mat::<f64>::zeros(mm, n);
    cw.as_mut().subrows_mut(0, m2).copy_from(&f2);
    cw.as_mut().subrows_mut(m2, np2).copy_from(c2);
    dgemm(no, no, 1.0, dw.as_ref(), f1.as_ref(), 1.0, cw.as_mut());
    dw *= gamma;

    // Z-Riccati on the transposed AK.
    let mut w = Mat::<f64>::zeros(mm, mm);
    dsyrk(Uplo::Upper, no, 1.0, dw.as_ref(), 0.0, w.as_mut());
    for j in 0..m2 {
        w[(j, j)] -= g2;
    }
    let mut q = Mat::<f64>::zeros(n, n);
    dsyrk(Uplo::Upper, no, 1.0, bw.as_ref(), 0.0, q.as_mut());
    let mut lz = Mat::<f64>::zeros(n, mm);
    dgemm(no, ye, 1.0, bw.as_ref(), dw.as_ref(), 0.0, lz.as_mut());
    let akt = ak.transpose().to_owned();
    let gz = cw.transpose().to_owned();
    let rz = sb02od(Dico::Discrete, Jobb::B, Fact::None, Uplo::Upper, Sort::Stable, akt.as_ref(), gz.as_ref(), q.as_ref(), Some(w.as_ref()), Some(lz.as_ref()), toll)
        .map_err(|_| err(7, "the Z-Riccati equation could not be solved"))?;
    let z = rz.x;
    let mut s = w.clone();
    let (ipiv, info) = dsytrf(Uplo::Upper, s.as_mut());
    if info.is_some() {
        return Err(not_admissible());
    }
    let mut h = cw.clone();
    dsytrs(Uplo::Upper, s.as_ref(), &ipiv, h.as_mut());
    let mut g = Mat::<f64>::zeros(n, n);
    mb01rx(Side::Left, Uplo::Upper, ye, 0.0, 1.0, g.as_mut(), cw.as_ref(), h.as_ref())?;
    out.rcond[7] = riccati_rcond(akt.as_ref(), Uplo::Upper, &g, &q, &z);

    // W + Cw Z Cw' = [S1 S2; S2' S3]; factor S3 and S2 S2' - S1 (upper).
    mb01ru(Uplo::Upper, no, 1.0, 1.0, w.as_mut(), cw.as_ref(), z.as_ref())?;
    let mut s3 = w.submatrix(m2, m2, np2, np2).to_owned();
    let anorm = dlansy(Norm::One, Uplo::Upper, s3.as_ref());
    dpotrf(Uplo::Upper, s3.as_mut()).map_err(|_| not_admissible())?;
    out.rcond[3] = dpocon(Uplo::Upper, s3.as_ref(), anorm);
    if out.rcond[3] < toll {
        return Err(not_admissible());
    }
    let mut s2 = w.submatrix(0, m2, m2, np2).to_owned();
    dtrsm(Side::Right, Uplo::Upper, no, Diag::NonUnit, 1.0, s3.as_ref(), s2.as_mut());
    let mut s1 = w.submatrix(0, 0, m2, m2).to_owned();
    dsyrk(Uplo::Upper, no, 1.0, s2.as_ref(), -1.0, s1.as_mut());
    dpotrf(Uplo::Upper, s1.as_mut()).map_err(|_| not_admissible())?;

    // Controller.
    let c2w = cw.subrows(m2, np2).to_owned();
    let mut t = Mat::<f64>::zeros(n, n);
    dgemm(no, no, 1.0, ak.as_ref(), z.as_ref(), 0.0, t.as_mut());
    let mut bk = lz.subcols(m2, np2).to_owned();
    dgemm(no, ye, 1.0, t.as_ref(), c2w.as_ref(), 1.0, bk.as_mut());
    dtrsm(Side::Right, Uplo::Upper, ye, Diag::NonUnit, 1.0, s3.as_ref(), s2.as_mut());
    let mut dk = s2.clone();
    dtrsm(Side::Left, Uplo::Lower, ye, Diag::NonUnit, -1.0, r3.as_ref(), dk.as_mut());
    let mut ck = cw.subrows(0, m2).to_owned();
    dgemm(no, no, -1.0, s2.as_ref(), c2w.as_ref(), 1.0, ck.as_mut());
    dtrsm(Side::Left, Uplo::Lower, ye, Diag::NonUnit, -1.0, r3.as_ref(), ck.as_mut());
    dtrsm(Side::Right, Uplo::Upper, no, Diag::NonUnit, 1.0, s3.as_ref(), bk.as_mut());
    dtrsm(Side::Right, Uplo::Upper, ye, Diag::NonUnit, 1.0, s3.as_ref(), bk.as_mut());
    dgemm(no, no, 1.0, b2, ck.as_ref(), 1.0, ak.as_mut());
    dgemm(no, no, -1.0, bk.as_ref(), c2w.as_ref(), 1.0, ak.as_mut());
    dgemm(no, no, 1.0, b2, dk.as_ref(), 1.0, bk.as_mut());

    // Im2 + DK*D22.
    let mut mt = Mat::<f64>::identity(m2, m2);
    dgemm(no, no, 1.0, dk.as_ref(), d22, 1.0, mt.as_mut());
    let anorm = dlange(Norm::One, mt.as_ref());
    let (ipiv, info) = dgetrf(mt.as_mut());
    if info.is_some() {
        return Err(err(8, "Im2 + DKHAT*D22 is singular"));
    }
    out.rcond[5] = dgecon(Norm::One, mt.as_ref(), anorm);
    if out.rcond[5] < toll {
        return Err(err(8, "Im2 + DKHAT*D22 is numerically singular"));
    }
    dgetrs(no, mt.as_ref(), &ipiv, ck.as_mut());
    dgetrs(no, mt.as_ref(), &ipiv, dk.as_mut());
    let mut bd = Mat::<f64>::zeros(n, m2);
    dgemm(no, no, 1.0, bk.as_ref(), d22, 0.0, bd.as_mut());
    dgemm(no, no, -1.0, bd.as_ref(), ck.as_ref(), 1.0, ak.as_mut());
    dgemm(no, no, -1.0, bd.as_ref(), dk.as_ref(), 1.0, bk.as_mut());
    out.ak = ak;
    out.bk = bk;
    out.ck = ck;
    out.dk = dk;
    out.x = x;
    out.z = z;
    Ok(out)
}
