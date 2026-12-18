//! AB04MD: bilinear transformation between continuous- and discrete-time systems (SSS-AB04MD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::types::Dico;
use faer::linalg::solvers::{DenseSolveCore, SolveCore};
use faer::{Conj, MatMut};

/// AB04MD: transform `(a, b, c, d)` in place by the bilinear transformation
/// with parameters `alpha`, `beta` (both nonzero). `ty` is the type of the
/// given system: `Dico::Discrete` maps discrete to continuous time,
/// `Dico::Continuous` maps continuous to discrete time.
///
/// With `F = palpha*I + A`, where `(palpha, pbeta) = (alpha, beta)` for a
/// discrete system and `(-beta, -alpha)` for a continuous one, and
/// `s = sign(palpha)*sqrt(|2*palpha*pbeta|)`, the result is
/// `A <- pbeta*I - 2*palpha*pbeta*F^-1`, `B <- s*F^-1*B`, `C <- s*C*F^-1`,
/// `D <- D - C*F^-1*B`.
///
/// Errors: INFO = 1 (2) when `alpha*I + A` (`beta*I - A`) is exactly singular.
/// Purpose: Change the time domain of a state-space model.
/// Rationale: faer's partial-pivoting LU replaces DGETRF/DGETRS/DGETRI.
/// Reference: Req: SSS-AB04MD, plans/20261218_173616_complete-slicot-port.md
pub fn ab04md(
    ty: Dico,
    alpha: f64,
    beta: f64,
    mut a: MatMut<'_, f64>,
    mut b: MatMut<'_, f64>,
    mut c: MatMut<'_, f64>,
    mut d: MatMut<'_, f64>,
) -> Result<()> {
    let (n, m, p) = (a.nrows(), b.ncols(), c.nrows());
    if alpha == 0.0 {
        return Err(Error::IllegalArgument("ALPHA"));
    }
    if beta == 0.0 {
        return Err(Error::IllegalArgument("BETA"));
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
    if d.nrows() != p || d.ncols() != m {
        return Err(Error::IllegalArgument("D"));
    }
    if n.max(m).max(p) == 0 {
        return Ok(());
    }
    let (palpha, pbeta, info) = match ty {
        Dico::Discrete => (alpha, beta, 1),
        Dico::Continuous => (-beta, -alpha, 2),
    };
    let ab2 = 2.0 * palpha * pbeta;
    let sqrab2 = ab2.abs().sqrt().copysign(palpha);
    for i in 0..n {
        a[(i, i)] += palpha;
    }
    let lu = a.as_ref().partial_piv_lu();
    if (0..n).any(|i| lu.U()[(i, i)] == 0.0) {
        let reason = if info == 1 { "alpha*I + A is exactly singular" } else { "beta*I - A is exactly singular" };
        return Err(Error::Computation { info, reason });
    }
    lu.solve_in_place_with_conj(Conj::No, b.as_mut());
    faer::linalg::matmul::matmul(d.as_mut(), faer::Accum::Add, c.as_ref(), b.as_ref(), -1.0, faer::Par::Seq);
    b *= faer::Scale(sqrab2);
    // C*F^-1 = (F^-T * C^T)^T.
    lu.solve_transpose_in_place_with_conj(Conj::No, c.as_mut().transpose_mut());
    c *= faer::Scale(sqrab2);
    let inv = lu.inverse();
    for j in 0..n {
        for i in 0..n {
            a[(i, j)] = -ab2 * inv[(i, j)];
        }
        a[(j, j)] += pbeta;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::mat;

    #[test]
    fn round_trip_and_singular() {
        let a0 = mat![[-1.0, 0.5], [0.2, -2.0]];
        let b0 = mat![[1.0], [2.0]];
        let c0 = mat![[1.0, -1.0]];
        let d0 = mat![[0.5]];
        let (mut a, mut b, mut c, mut d) = (a0.clone(), b0.clone(), c0.clone(), d0.clone());
        ab04md(Dico::Continuous, 1.0, 1.0, a.as_mut(), b.as_mut(), c.as_mut(), d.as_mut()).unwrap();
        ab04md(Dico::Discrete, 1.0, 1.0, a.as_mut(), b.as_mut(), c.as_mut(), d.as_mut()).unwrap();
        assert!((&a - &a0).norm_max() < 1e-13);
        assert!((&b - &b0).norm_max() < 1e-13);
        assert!((&c - &c0).norm_max() < 1e-13);
        assert!((&d - &d0).norm_max() < 1e-13);
        let mut a = mat![[1.0, 0.0], [0.0, 2.0]];
        let r = ab04md(Dico::Continuous, 1.0, 1.0, a.as_mut(), b.as_mut(), c.as_mut(), d.as_mut());
        assert_eq!(r.unwrap_err(), Error::Computation { info: 2, reason: "beta*I - A is exactly singular" });
    }
}
