//! SB10QD: state feedback and output injection matrices for an H-infinity controller (SSS-SB10QD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::aux::EPS;
use crate::la::dlange::Norm;
use crate::la::dlansy::dlansy;
use crate::la::dsycon::dsycon;
use crate::la::dsytrf::dsytrf;
use crate::la::dsytri::dsytri;
use crate::la::level3::{dgemm, dsyrk};
use crate::m::ma02::ma02ed;
use crate::m::mb01::{mb01ru, mb01rx};
use crate::s::sb02::{sb02rd, Hinv, Sb02qdFact, Sb02qdLyapun, Sb02rdJob, Scal, Sort};
use crate::s::sb10::check_dims;
use crate::types::{Dico, Side, Trans, Uplo};
use faer::{Mat, MatMut, MatRef};

/// Output of [`sb10qd`].
#[derive(Debug, Clone)]
pub struct Sb10qd {
    /// State feedback matrix F (m-by-n).
    pub f: Mat<f64>,
    /// Output injection matrix H (n-by-np).
    pub h: Mat<f64>,
    /// Solution X of the X-Riccati equation (n-by-n).
    pub x: Mat<f64>,
    /// Solution Y of the Y-Riccati equation (n-by-n).
    pub y: Mat<f64>,
    /// XYCOND(1..2): reciprocal condition numbers of the X- and Y-Riccati equations.
    pub xycond: [f64; 2],
}

/// Full symmetric copy of the `uplo` triangle of `w` (the Fortran DSYMM operand).
fn sym(uplo: Uplo, w: MatRef<'_, f64>) -> Mat<f64> {
    let mut s = w.to_owned();
    let _ = ma02ed(uplo, s.as_mut());
    s
}

/// Solve one SB02RD Riccati equation as SB10QD calls it ('All', continuous, general
/// scaling, stable, not factored, original Lyapunov); `None` for any INFO > 0.
fn riccati(trana: Trans, uplo: Uplo, a: MatRef<'_, f64>, g: MatMut<'_, f64>, q: MatMut<'_, f64>, x: MatMut<'_, f64>) -> Option<f64> {
    let n = a.nrows();
    let (mut t, mut v) = (Mat::<f64>::zeros(n, n), Mat::<f64>::zeros(n, n));
    sb02rd(
        Sb02rdJob::All,
        Dico::Continuous,
        Hinv::Direct,
        trana,
        uplo,
        Scal::General,
        Sort::Stable,
        Sb02qdFact::NotFactored,
        Sb02qdLyapun::Original,
        a,
        t.as_mut(),
        v.as_mut(),
        g,
        q,
        x,
    )
    .ok()
    .filter(|o| !o.perturbed)
    .map(|o| o.rcond.unwrap_or(0.0))
}

/// Purpose: Port of SLICOT SB10QD: state feedback F and output injection H of an
/// H-infinity (sub)optimal state controller for the continuous-time system
/// `P = [A B; C D]` (D12 = [0; I], D21 = [0 I]) and a given `gamma`, together with the
/// X- and Y-Riccati solutions.
/// Rationale: Same order of BLAS/LAPACK steps and SB02RD calls as the Fortran; the
/// DSYMM products use the full symmetric matrix built from the stored triangle.
/// Assumptions: `a` n-by-n, `b` n-by-m, `c` np-by-n, `d` np-by-m, `m = m1 + ncon`,
/// `np = np1 + nmeas`, `gamma >= 0`.
/// Constraints: Errors (Fortran INFO) 1 a gamma-dependent matrix is singular or
/// RCOND < eps (controller not admissible), 2 X-Riccati failed, 3 Y-Riccati failed
/// (SB02RD INFO = 7, `perturbed`, counts as a failure, as INFO2 > 0 does in the Fortran).
/// Quick return (zero outputs, XYCOND = 1) when any dimension is zero.
/// Reference: Req: SSS-SB10QD, plans/20261218_173616_complete-slicot-port.md
#[allow(clippy::too_many_arguments)]
pub fn sb10qd(
    ncon: usize,
    nmeas: usize,
    gamma: f64,
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
    c: MatRef<'_, f64>,
    d: MatRef<'_, f64>,
) -> Result<Sb10qd> {
    let n = a.nrows();
    let (m, np) = (b.ncols(), c.nrows());
    let (m1, m2, np1, np2) = check_dims(ncon, nmeas, m, np)?;
    if !(gamma >= 0.0) {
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
    let mut out = Sb10qd {
        f: Mat::zeros(m, n),
        h: Mat::zeros(n, np),
        x: Mat::zeros(n, n),
        y: Mat::zeros(n, n),
        xycond: [1.0; 2],
    };
    if n == 0 || m == 0 || np == 0 || m1 == 0 || m2 == 0 || np1 == 0 || np2 == 0 {
        return Ok(out);
    }
    let err = |info, reason| Error::Computation { info, reason };
    let notadm = "the controller is not admissible (gamma too small)";
    let (no, ye) = (Trans::No, Trans::Yes);
    let (nd1, nd2) = (np1 - m2, m1 - np2);
    let g2 = gamma * gamma;

    // ---- X-Riccati part (lower storage, M-by-M work matrix W). ----
    let mut w = Mat::<f64>::zeros(m, m);
    for i in 0..m1 {
        w[(i, i)] = -g2;
    }
    if nd1 > 0 {
        dsyrk(Uplo::Lower, ye, 1.0, d.submatrix(0, 0, nd1, m1), 1.0, w.as_mut().submatrix_mut(0, 0, m1, m1));
    }
    let anorm = dlansy(Norm::Inf, Uplo::Lower, w.as_ref().submatrix(0, 0, m1, m1));
    let (ipiv, info) = dsytrf(Uplo::Lower, w.as_mut().submatrix_mut(0, 0, m1, m1));
    if info.is_some() {
        return Err(err(1, notadm));
    }
    if dsycon(Uplo::Lower, w.as_ref().submatrix(0, 0, m1, m1), &ipiv, anorm) < EPS {
        return Err(err(1, notadm));
    }
    let _ = dsytri(Uplo::Lower, w.as_mut().submatrix_mut(0, 0, m1, m1), &ipiv);
    let d21 = d.submatrix(nd1, 0, m2, m1);
    let r11 = sym(Uplo::Lower, w.as_ref().submatrix(0, 0, m1, m1));
    dgemm(no, no, -1.0, d21, r11.as_ref(), 0.0, w.as_mut().submatrix_mut(m1, 0, m2, m1));
    for i in 0..m2 {
        for j in 0..=i {
            w[(m1 + i, m1 + j)] = if i == j { 1.0 } else { 0.0 };
        }
    }
    {
        let w21 = w.as_ref().submatrix(m1, 0, m2, m1).to_owned();
        mb01rx(Side::Right, Uplo::Lower, ye, 1.0, -1.0, w.as_mut().submatrix_mut(m1, m1, m2, m2), d21, w21.as_ref())?;
    }
    // IW2 = [D11'*C1; D1D'*C1] (m-by-n); F = inv(R)*IW2.
    let mut iw2 = Mat::<f64>::zeros(m, n);
    dgemm(ye, no, 1.0, d.submatrix(0, 0, np1, m1), c.subrows(0, np1), 0.0, iw2.as_mut().subrows_mut(0, m1));
    iw2.as_mut().subrows_mut(m1, m2).copy_from(c.subrows(nd1, m2));
    let wsym = sym(Uplo::Lower, w.as_ref());
    let mut f = Mat::<f64>::zeros(m, n);
    dgemm(no, no, 1.0, wsym.as_ref(), iw2.as_ref(), 0.0, f.as_mut());
    // Ax = A - B*F; Cx = C1'*C1 - IW2'*F; Dx = B*inv(R)*B'.
    let mut ax = a.to_owned();
    dgemm(no, no, -1.0, b, f.as_ref(), 1.0, ax.as_mut());
    let mut qx = Mat::<f64>::zeros(n, n);
    if nd1 > 0 {
        dsyrk(Uplo::Lower, ye, 1.0, c.subrows(0, np1), 0.0, qx.as_mut());
        mb01rx(Side::Left, Uplo::Lower, ye, 1.0, -1.0, qx.as_mut(), iw2.as_ref(), f.as_ref())?;
    }
    let mut gx = Mat::<f64>::zeros(n, n);
    mb01ru(Uplo::Lower, no, 0.0, 1.0, gx.as_mut(), b, wsym.as_ref())?;
    out.xycond[0] = riccati(no, Uplo::Lower, ax.as_ref(), gx.as_mut(), qx.as_mut(), out.x.as_mut())
        .ok_or(err(2, "the X-Riccati equation was not solved"))?;
    // F = -inv(R)*(IW2 + B'*X).
    let btx = {
        let mut t = Mat::<f64>::zeros(m, n);
        dgemm(ye, no, 1.0, b, out.x.as_ref(), 0.0, t.as_mut());
        t
    };
    dgemm(no, no, -1.0, wsym.as_ref(), btx.as_ref(), -1.0, f.as_mut());
    out.f = f;

    // ---- Y-Riccati part (upper storage, NP-by-NP work matrix W). ----
    let mut w = Mat::<f64>::zeros(np, np);
    for i in 0..np1 {
        w[(i, i)] = -g2;
    }
    if nd2 > 0 {
        dsyrk(Uplo::Upper, no, 1.0, d.submatrix(0, 0, np1, nd2), 1.0, w.as_mut().submatrix_mut(0, 0, np1, np1));
    }
    let anorm = dlansy(Norm::Inf, Uplo::Upper, w.as_ref().submatrix(0, 0, np1, np1));
    let (ipiv, info) = dsytrf(Uplo::Upper, w.as_mut().submatrix_mut(0, 0, np1, np1));
    if info.is_some() {
        return Err(err(1, notadm));
    }
    if dsycon(Uplo::Upper, w.as_ref().submatrix(0, 0, np1, np1), &ipiv, anorm) < EPS {
        return Err(err(1, notadm));
    }
    let _ = dsytri(Uplo::Upper, w.as_mut().submatrix_mut(0, 0, np1, np1), &ipiv);
    let d12 = d.submatrix(0, nd2, np1, np2);
    let r11 = sym(Uplo::Upper, w.as_ref().submatrix(0, 0, np1, np1));
    dgemm(no, no, -1.0, r11.as_ref(), d12, 0.0, w.as_mut().submatrix_mut(0, np1, np1, np2));
    w.as_mut().submatrix_mut(np1, np1, np2, np2).copy_from(Mat::<f64>::identity(np2, np2));
    {
        let w12 = w.as_ref().submatrix(0, np1, np1, np2).to_owned();
        mb01rx(Side::Left, Uplo::Upper, ye, 1.0, -1.0, w.as_mut().submatrix_mut(np1, np1, np2, np2), d12, w12.as_ref())?;
    }
    // IW2 = [B1*D11', B1*DD1'] (n-by-np); H = IW2*inv(RT).
    let mut iw2 = Mat::<f64>::zeros(n, np);
    dgemm(no, ye, 1.0, b.subcols(0, m1), d.submatrix(0, 0, np1, m1), 0.0, iw2.as_mut().subcols_mut(0, np1));
    iw2.as_mut().subcols_mut(np1, np2).copy_from(b.subcols(nd2, np2));
    let wsym = sym(Uplo::Upper, w.as_ref());
    let mut h = Mat::<f64>::zeros(n, np);
    dgemm(no, no, 1.0, iw2.as_ref(), wsym.as_ref(), 0.0, h.as_mut());
    // Ay = A - H*C; Cy = B1*B1' - H*IW2'; Dy = C'*inv(RT)*C.
    let mut ay = a.to_owned();
    dgemm(no, no, -1.0, h.as_ref(), c, 1.0, ay.as_mut());
    let mut qy = Mat::<f64>::zeros(n, n);
    if nd2 > 0 {
        dsyrk(Uplo::Upper, no, 1.0, b.subcols(0, m1), 0.0, qy.as_mut());
        mb01rx(Side::Right, Uplo::Upper, ye, 1.0, -1.0, qy.as_mut(), h.as_ref(), iw2.as_ref())?;
    }
    let mut gy = Mat::<f64>::zeros(n, n);
    mb01ru(Uplo::Upper, ye, 0.0, 1.0, gy.as_mut(), c, wsym.as_ref())?;
    out.xycond[1] = riccati(ye, Uplo::Upper, ay.as_ref(), gy.as_mut(), qy.as_mut(), out.y.as_mut())
        .ok_or(err(3, "the Y-Riccati equation was not solved"))?;
    // H = -(IW2 + Y*C')*inv(RT).
    let mut yct = Mat::<f64>::zeros(n, np);
    dgemm(no, ye, 1.0, out.y.as_ref(), c, 0.0, yct.as_mut());
    dgemm(no, no, -1.0, yct.as_ref(), wsym.as_ref(), -1.0, h.as_mut());
    out.h = h;
    Ok(out)
}
