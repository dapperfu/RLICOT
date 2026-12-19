//! AB13BD: H2- or L2-norm of a state-space system (SSS-AB13BD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::dlange::{dlange, Norm};
use crate::la::dlapy2::dlapy2;
use crate::la::level3::dtrmm;
use crate::s::sb03::sb03ou;
use crate::s::sb08::sb08dd;
use crate::types::{Diag, Dico, Side, Trans, Uplo};
use faer::{Mat, MatMut};

/// Norm to compute (Fortran JOBN).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Ab13bdJobn {
    /// 'H': H2-norm (the system must be stable).
    H2,
    /// 'L': L2-norm.
    L2,
}

/// Output of [`ab13bd`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Ab13bd {
    /// The H2- or L2-norm (Fortran function value).
    pub norm: f64,
    /// Order NQ of the numerator factor Q.
    pub nq: usize,
    /// Number of stability-condition violations in SB08DD (Fortran IWARN).
    pub iwarn: usize,
}

/// Purpose: H2/L2-norm of `G = (A,B,C,D)` via a right coprime factorization
/// with inner denominator `G = Q*R^-1` and a Lyapunov equation for Q.
/// Rationale: Same SB08DD / SB03OU / DTRMM sequence as the Fortran.
/// Assumptions: `a` n x n, `b` n x m, `c` p x n, `d` p x m; on exit their
/// leading NQ parts hold Q (as SB08DD leaves them).
/// Constraints: Errors (`Computation`): 1 Schur failure, 2 reordering failure,
/// 3 controllable eigenvalue on the stability boundary, 4 singular Lyapunov
/// equation, 5 continuous-time with nonzero D, 6 H2-norm of an unstable system.
/// Reference: Req: SSS-AB13BD, plans/20261218_173616_complete-slicot-port.md
#[allow(clippy::too_many_arguments)]
pub fn ab13bd(
    dico: Dico,
    jobn: Ab13bdJobn,
    mut a: MatMut<'_, f64>,
    mut b: MatMut<'_, f64>,
    mut c: MatMut<'_, f64>,
    mut d: MatMut<'_, f64>,
    tol: f64,
) -> Result<Ab13bd> {
    let discr = dico == Dico::Discrete;
    let n = a.nrows();
    let (m, p) = (b.ncols(), c.nrows());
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
    let mut s2norm = dlange(Norm::Frobenius, d.as_ref());
    if !discr && s2norm != 0.0 {
        return Err(Error::Computation { info: 5, reason: "continuous-time system with nonzero D" });
    }
    if n.min(m).min(p) == 0 {
        return Ok(Ab13bd { norm: 0.0, nq: 0, iwarn: 0 });
    }
    let mut cr = Mat::<f64>::zeros(m, n);
    let mut dr = Mat::<f64>::zeros(m, m);
    let f = sb08dd(dico, a.as_mut(), b.as_mut(), c.as_mut(), d.as_mut(), cr.as_mut(), dr.as_mut(), tol)?;
    let (nq, nr) = (f.nq, f.nr);
    if jobn == Ab13bdJobn::H2 && nr > 0 {
        return Err(Error::Computation { info: 6, reason: "the system is unstable" });
    }
    if nq > 0 {
        let mut cw = c.as_ref().submatrix(0, 0, p, nq).to_owned();
        let mut u = Mat::<f64>::zeros(nq, nq);
        let o = sb03ou(discr, false, a.as_ref().submatrix(0, 0, nq, nq), cw.as_mut(), u.as_mut()).map_err(|e| match e {
            Error::Computation { info: 2, .. } => {
                Error::Computation { info: 3, reason: "controllable eigenvalue on the stability boundary" }
            }
            e => e,
        })?;
        if o.perturbed {
            return Err(Error::Computation { info: 4, reason: "the Lyapunov equation is singular" });
        }
        for j in 0..nq {
            for i in j + 1..nq {
                u[(i, j)] = 0.0;
            }
        }
        let mut bq = b.as_ref().submatrix(0, 0, nq, m).to_owned();
        dtrmm(Side::Left, Uplo::Upper, Trans::No, Diag::NonUnit, 1.0, u.as_ref(), bq.as_mut());
        if nr > 0 {
            s2norm = dlange(Norm::Frobenius, d.as_ref());
        }
        s2norm = dlapy2(s2norm, dlange(Norm::Frobenius, bq.as_ref()) / o.scale);
    }
    Ok(Ab13bd { norm: s2norm, nq, iwarn: f.iwarn })
}
