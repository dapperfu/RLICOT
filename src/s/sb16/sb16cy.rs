//! SB16CY: Cholesky factors of coprime-factor controller-reduction Grammians (SSS-SB16CY).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::level3::dgemm;
use crate::s::sb03::{sb03od, Sb03mdFact};
use crate::types::{Dico, Trans};
use faer::{Mat, MatMut, MatRef};

/// Coprime factorization of the state-feedback controller (JOBCF).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Sb16cyJobcf {
    /// 'L': left coprime factorization.
    Left,
    /// 'R': right coprime factorization.
    Right,
}

/// Results of [`sb16cy`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Sb16cy {
    /// SCALEC: scaling factor of the controllability Grammian.
    pub scalec: f64,
    /// SCALEO: scaling factor of the observability Grammian.
    pub scaleo: f64,
}

/// SB16CY: upper triangular Cholesky factors `Su` (`P = Su*Su'`, into `s`) and
/// `Ru` (`Q = Ru'*Ru`, into `r`) of the frequency-weighted Grammians of the
/// left (`Left`: free terms `B*B'`, `F'*F`) or right (`Right`: `G*G'`, `C'*C`)
/// coprime factors of the state-feedback controller `(A, B, C, F, G)`, from
/// Lyapunov (Stein) equations with `A+B*F` and `A+G*C`. `s`, `r` are N-by-N and
/// fully overwritten (zero strict lower part), except when `min(N, M, P) = 0`.
///
/// Errors (`Computation { info }`): 1 eigenvalue computation failed, 2 A+G*C
/// not stable, 3 A+B*F not stable, 4 / 5 observability / controllability
/// equation (nearly) singular.
///
/// Purpose: Grammian factors for coprime-factor controller reduction (SB16CD).
/// Rationale: Same steps as the Fortran: two SB03OD calls on A+G*C and A+B*F.
/// Constraints: SB03OD errors 3-5 cannot occur without a supplied Schur form;
/// the Fortran would return INFO = 0 for them, here they are reported as 1.
/// Reference: Req: SSS-SB16CY, plans/20261218_173616_complete-slicot-port.md
#[allow(clippy::too_many_arguments)]
pub fn sb16cy(
    dico: Dico,
    jobcf: Sb16cyJobcf,
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
    c: MatRef<'_, f64>,
    f: MatRef<'_, f64>,
    g: MatRef<'_, f64>,
    mut s: MatMut<'_, f64>,
    mut r: MatMut<'_, f64>,
) -> Result<Sb16cy> {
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
    if f.nrows() != m || f.ncols() != n {
        return Err(Error::IllegalArgument("F"));
    }
    if g.nrows() != n || g.ncols() != p {
        return Err(Error::IllegalArgument("G"));
    }
    if s.nrows() != n || s.ncols() != n {
        return Err(Error::IllegalArgument("S"));
    }
    if r.nrows() != n || r.ncols() != n {
        return Err(Error::IllegalArgument("R"));
    }
    let mut out = Sb16cy { scalec: 1.0, scaleo: 1.0 };
    if n.min(m).min(p) == 0 {
        return Ok(out);
    }
    let leftw = jobcf == Sb16cyJobcf::Left;
    let map = |e: Error, unstable: i32| match e {
        Error::Computation { info: 2, .. } => Error::Computation { info: unstable, reason: "closed-loop matrix not stable" },
        Error::Computation { .. } => Error::Computation { info: 1, reason: "eigenvalue computation failed" },
        e => e,
    };

    // (A+G*C)'*Q + Q*(A+G*C) + scaleo^2*H'*H = 0, H = F or C.
    let mut aw = a.to_owned();
    dgemm(Trans::No, Trans::No, 1.0, g, c, 1.0, aw.as_mut());
    let h = if leftw { f } else { c };
    let mut q = Mat::<f64>::zeros(n, n);
    let res = sb03od(dico, Sb03mdFact::NotFactored, Trans::No, aw.as_mut(), q.as_mut(), h).map_err(|e| map(e, 2))?;
    if res.perturbed {
        return Err(Error::Computation { info: 4, reason: "observability Lyapunov equation (nearly) singular" });
    }
    out.scaleo = res.scale;
    r.copy_from(&res.u);

    // (A+B*F)*P + P*(A+B*F)' + scalec^2*K*K' = 0, K = B or G.
    let mut aw = a.to_owned();
    dgemm(Trans::No, Trans::No, 1.0, b, f, 1.0, aw.as_mut());
    let k = if leftw { b } else { g };
    let res = sb03od(dico, Sb03mdFact::NotFactored, Trans::Yes, aw.as_mut(), q.as_mut(), k).map_err(|e| map(e, 3))?;
    if res.perturbed {
        return Err(Error::Computation { info: 5, reason: "controllability Lyapunov equation (nearly) singular" });
    }
    out.scalec = res.scale;
    s.copy_from(&res.u);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::mat;

    #[test]
    fn scalar_left() {
        let a = mat![[1.0]];
        let b = mat![[1.0]];
        let c = mat![[1.0]];
        let f = mat![[-3.0]];
        let g = mat![[-2.0]];
        let mut s = Mat::<f64>::zeros(1, 1);
        let mut r = Mat::<f64>::zeros(1, 1);
        let res = sb16cy(Dico::Continuous, Sb16cyJobcf::Left, a.as_ref(), b.as_ref(), c.as_ref(), f.as_ref(), g.as_ref(), s.as_mut(), r.as_mut()).unwrap();
        // A+B*F = -2: -4P + 1 = 0; A+G*C = -1: -2Q + 9 = 0.
        assert!((s[(0, 0)].powi(2) / res.scalec.powi(2) - 0.25).abs() < 1e-14);
        assert!((r[(0, 0)].powi(2) / res.scaleo.powi(2) - 4.5).abs() < 1e-14);
    }
}
