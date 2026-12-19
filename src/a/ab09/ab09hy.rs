//! AB09HY: Cholesky factors of the Grammians for stochastic balancing (SSS-AB09HY).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::aux::EPS;
use crate::la::dgerqf::dgerqf;
use crate::la::dlange::{dlange, Norm};
use crate::la::dormrq::dormrq;
use crate::la::dtrsm::dtrsm;
use crate::la::level3::{dgemm, dsyrk, dtrmm};
use crate::s::sb02::{sb02md, Hinv, Scal, Sort};
use crate::s::sb03::sb03ou;
use crate::types::{Diag, Dico, Side, Trans, Uplo};
use faer::{Mat, MatMut, MatRef};

/// Results of [`ab09hy`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Ab09hy {
    /// SCALEC: scaling factor of the controllability Grammian.
    pub scalec: f64,
    /// SCALEO: scaling factor of the observability Grammian.
    pub scaleo: f64,
    /// RCOND of U11 in `X = U21*inv(U11)` (Fortran DWORK(2)); 1 on quick return.
    pub rcond: f64,
}

/// AB09HY: compute the upper triangular Cholesky factors `Su` (in `s`) and
/// `Ru` (in `r`) of `P = Su*Su'` and `Q = Ru'*Ru` with
/// `A*P + P*A' + scalec^2*B*B' = 0` and `A'*Q + Q*A + scaleo^2*Cw'*Cw = 0`,
/// where `Cw = Hw - Bw'*X`, `Hw = inv(Dw)*C`, `Bw = (B*D' + P*C')*inv(Dw')`,
/// `D*D' = Dw*Dw'` and X stabilizes `Aw'X + XAw + Hw'Hw + XBwBw'X = 0`,
/// `Aw = A - Bw*Hw`. `a` (N-by-N) is stable in real Schur form, `b` N-by-M,
/// `c` P-by-N, `d` P-by-M of full row rank, `M >= P`. Only the upper
/// triangles of `s` and `r` are meaningful; when `min(N, M, P) = 0` they are
/// not set.
///
/// Errors (`Computation { info }`): 1 A unstable or not in Schur form,
/// 2 Hamiltonian Schur reduction failed, 3 reordering failed, 4 fewer than N
/// stable Hamiltonian eigenvalues, 5 U11 singular, 6 D not of full row rank.
///
/// Purpose: Grammian factors for the balanced stochastic truncation (AB09HD).
/// Rationale: Same steps as the Fortran: SB03OU, DGERQF of D, DTRSM/DTRMM,
/// Q2 from the RQ reflectors, SB02MD, SB03OU.
/// Assumptions: Q2, the last P rows of the RQ factor Q of D, is formed as
/// `[0 I]*Q` with DORMRQ instead of DORGRQ; the two agree within rounding.
/// Constraints: the Fortran ignores IERR of the second SB03OU; it cannot fail
/// once the first succeeded on the same A, and an error there is reported as INFO = 1.
/// Reference: Req: SSS-AB09HY, plans/20261218_173616_complete-slicot-port.md
pub fn ab09hy(
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
    c: MatRef<'_, f64>,
    d: MatRef<'_, f64>,
    mut s: MatMut<'_, f64>,
    mut r: MatMut<'_, f64>,
) -> Result<Ab09hy> {
    let n = a.nrows();
    let m = b.ncols();
    let p = c.nrows();
    if a.ncols() != n {
        return Err(Error::IllegalArgument("A"));
    }
    if b.nrows() != n {
        return Err(Error::IllegalArgument("B"));
    }
    if p > m {
        return Err(Error::IllegalArgument("P"));
    }
    if c.ncols() != n {
        return Err(Error::IllegalArgument("C"));
    }
    if d.nrows() != p || d.ncols() != m {
        return Err(Error::IllegalArgument("D"));
    }
    if s.nrows() != n || s.ncols() != n {
        return Err(Error::IllegalArgument("S"));
    }
    if r.nrows() != n || r.ncols() != n {
        return Err(Error::IllegalArgument("R"));
    }
    if n.min(m).min(p) == 0 {
        return Ok(Ab09hy { scalec: 1.0, scaleo: 1.0, rcond: 1.0 });
    }
    let unstable = Error::Computation { info: 1, reason: "A is not stable or not in real Schur form" };

    // Su from A*(Su*Su') + (Su*Su')*A' + scalec^2*B*B' = 0.
    let mut bu = b.to_owned();
    let lyc = sb03ou(false, true, a, bu.as_mut(), s.as_mut()).map_err(|_| unstable.clone())?;
    if lyc.perturbed {
        return Err(unstable);
    }
    let scalec = lyc.scale;

    // RQ decomposition of D: D = [0 Dw]*Q.
    let mut dq = d.to_owned();
    let tau = dgerqf(dq.as_mut());
    let rtol = m as f64 * EPS * dlange(Norm::One, d);
    for i in 0..p {
        if dq[(i, m - p + i)].abs() <= rtol {
            return Err(Error::Computation { info: 6, reason: "D has not full row rank" });
        }
    }
    let dw = dq.as_ref().submatrix(0, m - p, p, p).to_owned();

    // Hw = inv(Dw)*C.
    let mut hw = c.to_owned();
    dtrsm(Side::Left, Uplo::Upper, Trans::No, Diag::NonUnit, 1.0, dw.as_ref(), hw.as_mut());

    // Bw' = Hw*Su*Su' + Q2*B'.
    let mut bwt = hw.clone();
    dtrmm(Side::Right, Uplo::Upper, Trans::No, Diag::NonUnit, 1.0, s.as_ref(), bwt.as_mut());
    dtrmm(Side::Right, Uplo::Upper, Trans::Yes, Diag::NonUnit, 1.0, s.as_ref(), bwt.as_mut());
    let mut q2 = Mat::<f64>::from_fn(p, m, |i, j| if j == m - p + i { 1.0 } else { 0.0 });
    dormrq(Side::Right, Trans::No, dq.as_ref(), &tau, q2.as_mut());
    dgemm(Trans::No, Trans::Yes, 1.0, q2.as_ref(), b, 1.0, bwt.as_mut());

    // Aw = A - Bw*Hw, G = -Bw*Bw', Q = Hw'*Hw.
    let mut aw = a.to_owned();
    dgemm(Trans::Yes, Trans::No, -1.0, bwt.as_ref(), hw.as_ref(), 1.0, aw.as_mut());
    let mut g = Mat::<f64>::zeros(n, n);
    dsyrk(Uplo::Upper, Trans::Yes, -1.0, bwt.as_ref(), 0.0, g.as_mut());
    let mut q = Mat::<f64>::zeros(n, n);
    dsyrk(Uplo::Upper, Trans::Yes, 1.0, hw.as_ref(), 0.0, q.as_mut());

    // Aw'*X + X*Aw + Q - X*G*X = 0.
    let ric = sb02md(Dico::Continuous, Hinv::Direct, Uplo::Upper, Scal::General, Sort::Stable, aw.as_mut(), g.as_ref(), q.as_ref())?;

    // Cw = Hw - Bw'*X, then Ru from A'*(Ru'*Ru) + (Ru'*Ru)*A + scaleo^2*Cw'*Cw = 0.
    let mut cw = hw;
    dgemm(Trans::No, Trans::No, -1.0, bwt.as_ref(), ric.x.as_ref(), 1.0, cw.as_mut());
    let lyo = sb03ou(false, false, a, cw.as_mut(), r.as_mut()).map_err(|_| unstable)?;
    Ok(Ab09hy { scalec, scaleo: lyo.scale, rcond: ric.rcond })
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::mat;

    fn upper(u: &Mat<f64>) -> Mat<f64> {
        Mat::from_fn(u.nrows(), u.ncols(), |i, j| if i <= j { u[(i, j)] } else { 0.0 })
    }

    #[test]
    fn controllability_factor_solves_lyapunov() {
        let a = mat![[-1.0, 0.5, 0.2], [0.0, -2.0, 1.0], [0.0, 0.0, -3.0]];
        let b = mat![[1.0, 0.0], [0.5, 1.0], [0.0, 2.0]];
        let c = mat![[1.0, 1.0, 0.0]];
        let d = mat![[0.5, 1.0]];
        let (mut s, mut r) = (Mat::<f64>::zeros(3, 3), Mat::<f64>::zeros(3, 3));
        let res = ab09hy(a.as_ref(), b.as_ref(), c.as_ref(), d.as_ref(), s.as_mut(), r.as_mut()).unwrap();
        let su = upper(&s);
        let pg = &su * su.transpose();
        let k = res.scalec * res.scalec;
        let resid = &a * &pg + &pg * a.transpose() + &b * b.transpose() * k;
        assert!(resid.norm_max() < 1e-12);
        assert!((0..3).all(|j| r[(j, j)] >= 0.0));
        assert!(res.rcond > 0.0);
    }

    #[test]
    fn rank_deficient_d_is_info_6() {
        let a = mat![[-1.0]];
        let b = mat![[1.0, 1.0]];
        let c = mat![[1.0]];
        let d = mat![[0.0, 0.0]];
        let (mut s, mut r) = (Mat::<f64>::zeros(1, 1), Mat::<f64>::zeros(1, 1));
        let e = ab09hy(a.as_ref(), b.as_ref(), c.as_ref(), d.as_ref(), s.as_mut(), r.as_mut()).unwrap_err();
        assert!(matches!(e, Error::Computation { info: 6, .. }));
    }
}
