//! SB10SD: H2 optimal controller for a normalized discrete-time system (SSS-SB10SD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::aux::EPS;
use crate::la::dlange::Norm;
use crate::la::dlansy::dlansy;
use crate::la::dpotrf::dpotrf;
use crate::la::dpotrs::dpotrs;
use crate::la::dtrcon::dpocon;
use crate::la::dtrsm::dtrsm;
use crate::la::level3::{dgemm, dsyrk};
use crate::m::mb01::mb01rx;
use crate::s::sb02::{sb02od, sb02sd, Fact, Jobb, Sb02qdFact, Sb02qdJob, Sb02qdLyapun, Sort};
use crate::s::sb10::check_dims;
use crate::types::{Diag, Dico, Side, Trans, Uplo};
use faer::{Mat, MatRef};

/// Controller and Riccati solutions returned by [`sb10sd`].
#[derive(Debug, Clone)]
pub struct Sb10sd {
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
    /// Solution Y of the Y-Riccati equation (n-by-n).
    pub y: Mat<f64>,
    /// RCOND(1..4): `Im2 + B2'XB2`, `Ip2 + C2YC2'`, X-Riccati, Y-Riccati.
    pub rcond: [f64; 4],
}

/// Purpose: Port of SLICOT SB10SD: H2 optimal controller `K = [AK BK; CK DK]` for
/// the normalized discrete-time system `P = [A B; C D]` (D12 = [0; I], D21 = [0 I]).
/// Rationale: Same order of BLAS/LAPACK steps and SB02OD/SB02SD calls as the Fortran.
/// Assumptions: `a` n-by-n, `b` n-by-m, `c` np-by-n, `d` np-by-m; `tol <= 0` means
/// sqrt(eps). The output X and Y hold only the triangle SB02OD returns (full matrix).
/// Constraints: Errors (Fortran INFO) 1 X-Riccati failed, 2 `Im2 + B2'XB2` not
/// positive definite or RCOND(1) < tol, 3 Y-Riccati failed, 4 `Ip2 + C2YC2'` likewise.
/// Quick return (all RCOND = 1, zero matrices) when any dimension is zero.
/// Reference: Req: SSS-SB10SD, plans/20261218_173616_complete-slicot-port.md
#[allow(clippy::too_many_arguments)]
pub fn sb10sd(
    ncon: usize,
    nmeas: usize,
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
    c: MatRef<'_, f64>,
    d: MatRef<'_, f64>,
    tol: f64,
) -> Result<Sb10sd> {
    let n = a.nrows();
    let (m, np) = (b.ncols(), c.nrows());
    let (m1, m2, np1, np2) = check_dims(ncon, nmeas, m, np)?;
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
    let mut out = Sb10sd {
        ak: Mat::zeros(n, n),
        bk: Mat::zeros(n, np2),
        ck: Mat::zeros(m2, n),
        dk: Mat::zeros(m2, np2),
        x: Mat::zeros(n, n),
        y: Mat::zeros(n, n),
        rcond: [1.0; 4],
    };
    if n == 0 || m == 0 || np == 0 || m1 == 0 || m2 == 0 || np1 == 0 || np2 == 0 {
        return Ok(out);
    }
    let nd1 = np1 - m2;
    let nd2 = m1 - np2;
    let toll = if tol <= 0.0 { EPS.sqrt() } else { tol };
    let (no, ye) = (Trans::No, Trans::Yes);
    let err = |info, reason| Error::Computation { info, reason };
    let b2 = b.subcols(m1, m2);
    let c2 = c.subrows(np1, np2);
    let b21 = b.subcols(nd2, np2);
    let c12 = c.subrows(nd1, m2);
    let riccati_rcond = |ak: &Mat<f64>, uplo, g: &Mat<f64>, q: &Mat<f64>, x: &Mat<f64>| {
        let (mut t, mut u) = (Mat::<f64>::zeros(n, n), Mat::<f64>::zeros(n, n));
        match sb02sd(
            Sb02qdJob::Rcond,
            Sb02qdFact::NotFactored,
            no,
            uplo,
            Sb02qdLyapun::Original,
            ak.as_ref(),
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

    // X-Riccati: Ax = A - B2 C12, Q = C11'C11, G = B2 B2'.
    let mut ak = a.to_owned();
    dgemm(no, no, -1.0, b2, c12, 1.0, ak.as_mut());
    let mut q = Mat::<f64>::zeros(n, n);
    if nd1 > 0 {
        dsyrk(Uplo::Lower, ye, 1.0, c.subrows(0, nd1), 0.0, q.as_mut());
    }
    let mut g = Mat::<f64>::zeros(n, n);
    dsyrk(Uplo::Lower, no, 1.0, b2, 0.0, g.as_mut());
    let rx = sb02od(Dico::Discrete, Jobb::G, Fact::None, Uplo::Lower, Sort::Stable, ak.as_ref(), g.as_ref(), q.as_ref(), None, None, toll)
        .map_err(|_| err(1, "the X-Riccati equation could not be solved"))?;
    let x = rx.x;
    out.rcond[2] = riccati_rcond(&ak, Uplo::Lower, &g, &q, &x);

    // Im2 + B2'XB2 and its Cholesky factor.
    let mut w = Mat::<f64>::zeros(m2, n);
    dgemm(ye, no, 1.0, b2, x.as_ref(), 0.0, w.as_mut());
    let mut f = Mat::<f64>::identity(m2, m2);
    mb01rx(Side::Left, Uplo::Lower, no, 1.0, 1.0, f.as_mut(), w.as_ref(), b2)?;
    let anorm = dlansy(Norm::Inf, Uplo::Lower, f.as_ref());
    dpotrf(Uplo::Lower, f.as_mut()).map_err(|_| err(2, "Im2 + B2'*X*B2 is not positive definite"))?;
    out.rcond[0] = dpocon(Uplo::Lower, f.as_ref(), anorm);
    if out.rcond[0] < toll {
        return Err(err(2, "Im2 + B2'*X*B2 is numerically singular"));
    }
    let mut ck = c12.to_owned();
    dgemm(no, no, -1.0, w.as_ref(), a, -1.0, ck.as_mut());
    dpotrs(Uplo::Lower, f.as_ref(), ck.as_mut());
    let mut t = d.submatrix(nd1, 0, m2, m1).to_owned();
    dgemm(no, no, -1.0, w.as_ref(), b.subcols(0, m1), -1.0, t.as_mut());
    dpotrs(Uplo::Lower, f.as_ref(), t.as_mut());
    let mut dk = t.subcols(nd2, np2).to_owned();

    // Y-Riccati: Ay = (A - B21 C2)', Q = B11 B11', G = C2'C2.
    let mut ay = a.to_owned();
    dgemm(no, no, -1.0, b21, c2, 1.0, ay.as_mut());
    let ak = ay.transpose().to_owned();
    let mut q = Mat::<f64>::zeros(n, n);
    if nd2 > 0 {
        dsyrk(Uplo::Upper, no, 1.0, b.subcols(0, nd2), 0.0, q.as_mut());
    }
    let mut g = Mat::<f64>::zeros(n, n);
    dsyrk(Uplo::Upper, ye, 1.0, c2, 0.0, g.as_mut());
    let ry = sb02od(Dico::Discrete, Jobb::G, Fact::None, Uplo::Upper, Sort::Stable, ak.as_ref(), g.as_ref(), q.as_ref(), None, None, toll)
        .map_err(|_| err(3, "the Y-Riccati equation could not be solved"))?;
    let y = ry.x;
    out.rcond[3] = riccati_rcond(&ak, Uplo::Upper, &g, &q, &y);

    // Ip2 + C2 Y C2' and its Cholesky factor.
    let mut w2 = Mat::<f64>::zeros(n, np2);
    dgemm(no, ye, 1.0, y.as_ref(), c2, 0.0, w2.as_mut());
    let mut f = Mat::<f64>::identity(np2, np2);
    mb01rx(Side::Left, Uplo::Upper, no, 1.0, 1.0, f.as_mut(), c2, w2.as_ref())?;
    let anorm = dlansy(Norm::Inf, Uplo::Upper, f.as_ref());
    dpotrf(Uplo::Upper, f.as_mut()).map_err(|_| err(4, "Ip2 + C2*Y*C2' is not positive definite"))?;
    out.rcond[1] = dpocon(Uplo::Upper, f.as_ref(), anorm);
    if out.rcond[1] < toll {
        return Err(err(4, "Ip2 + C2*Y*C2' is numerically singular"));
    }
    let mut bk = b21.to_owned();
    dgemm(no, no, 1.0, a, w2.as_ref(), 1.0, bk.as_mut());
    dtrsm(Side::Right, Uplo::Upper, no, Diag::NonUnit, -1.0, f.as_ref(), bk.as_mut());
    dtrsm(Side::Right, Uplo::Upper, ye, Diag::NonUnit, 1.0, f.as_ref(), bk.as_mut());
    dgemm(no, no, 1.0, ck.as_ref(), w2.as_ref(), 1.0, dk.as_mut());
    dtrsm(Side::Right, Uplo::Upper, no, Diag::NonUnit, 1.0, f.as_ref(), dk.as_mut());
    dtrsm(Side::Right, Uplo::Upper, ye, Diag::NonUnit, 1.0, f.as_ref(), dk.as_mut());
    dgemm(no, no, -1.0, dk.as_ref(), c2, 1.0, ck.as_mut());
    let mut akk = a.to_owned();
    dgemm(no, no, 1.0, b2, ck.as_ref(), 1.0, akk.as_mut());
    dgemm(no, no, 1.0, bk.as_ref(), c2, 1.0, akk.as_mut());
    dgemm(no, no, 1.0, b2, dk.as_ref(), -1.0, bk.as_mut());
    out.ak = akk;
    out.bk = bk;
    out.ck = ck;
    out.dk = dk;
    out.x = x;
    out.y = y;
    Ok(out)
}
