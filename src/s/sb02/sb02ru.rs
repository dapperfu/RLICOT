//! SB02RU: Hamiltonian or symplectic matrix of a linear-quadratic problem (SSS-SB02RU).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::m::mb02::{mb02pd, Equed, Fact};
use crate::types::{Dico, Trans, Uplo};
use faer::{Mat, MatRef};

/// Which discrete-time symplectic matrix is built (Fortran HINV).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Hinv {
    /// 'D': the matrix (2).
    Direct,
    /// 'I': the inverse matrix (3).
    Inverse,
}

/// Result of SB02RU.
#[derive(Debug, Clone)]
pub struct Sb02ru {
    /// The 2n-by-2n Hamiltonian or symplectic matrix S.
    pub s: Mat<f64>,
    /// Discrete time: reciprocal condition number of A (DWORK(1)).
    pub rcond: Option<f64>,
    /// Discrete time: reciprocal pivot growth factor (DWORK(2)).
    pub pivotg: Option<f64>,
}

fn full_sym(uplo: Uplo, m: MatRef<'_, f64>) -> Mat<f64> {
    let n = m.nrows();
    Mat::from_fn(n, n, |i, j| {
        let upper = i <= j;
        if (uplo == Uplo::Upper) == upper || i == j {
            m[(i, j)]
        } else {
            m[(j, i)]
        }
    })
}

/// Purpose: build S of (1) (continuous) or (2)/(3) (discrete) from `a`, and
/// the `uplo` triangles of the symmetric `g` and `q`.
/// Rationale: op(A) is factored once by MB02PD (no equilibration) and reused
/// with iterative refinement for every solve, as in the Fortran.
/// Constraints: `hinv` is not referenced for continuous time. For (3) the
/// (1,2) block is the documented `-G op(A)^-T`. Errors: `Computation { info: i }`
/// if U(i,i) of the LU factor of A is zero, `info = n+1` if A is singular to
/// working precision (discrete time only).
/// Reference: Req: SSS-SB02RU, plans/20261218_173616_complete-slicot-port.md
pub fn sb02ru(dico: Dico, hinv: Hinv, trana: Trans, uplo: Uplo, a: MatRef<'_, f64>, g: MatRef<'_, f64>, q: MatRef<'_, f64>) -> Result<Sb02ru> {
    let n = a.nrows();
    if a.ncols() != n {
        return Err(Error::IllegalArgument("A"));
    }
    if g.nrows() != n || g.ncols() != n {
        return Err(Error::IllegalArgument("G"));
    }
    if q.nrows() != n || q.ncols() != n {
        return Err(Error::IllegalArgument("Q"));
    }
    let notrna = trana == Trans::No;
    let opa: Mat<f64> = if notrna { a.to_owned() } else { a.transpose().to_owned() };
    let gf = full_sym(uplo, g);
    let qf = full_sym(uplo, q);
    let mut s = Mat::<f64>::zeros(2 * n, 2 * n);
    if dico == Dico::Continuous {
        for j in 0..n {
            for i in 0..n {
                s[(i, j)] = opa[(i, j)];
                s[(n + i, j)] = -qf[(i, j)];
                s[(i, n + j)] = -gf[(i, j)];
                s[(n + i, n + j)] = -opa[(j, i)];
            }
        }
        return Ok(Sb02ru { s, rcond: None, pivotg: None });
    }
    if n == 0 {
        return Ok(Sb02ru { s, rcond: Some(1.0), pivotg: Some(1.0) });
    }
    let tranat = if notrna { Trans::Yes } else { Trans::No };
    let mut ac = a.to_owned();
    let mut af = Mat::<f64>::zeros(n, n);
    let mut ipiv = vec![0usize; n];
    let mut eq = Equed::None;
    let (mut r, mut c) = (vec![1.0; n], vec![1.0; n]);
    // op(A)' X = Q.
    let first = mb02pd(Fact::NotFactored, tranat, ac.as_mut(), af.as_mut(), &mut ipiv, &mut eq, &mut r, &mut c, qf.clone().as_mut())?;
    let rcond = first.rcond.unwrap_or(1.0);
    let pivotg = first.rpvgrw.unwrap_or(1.0);
    if first.ill_conditioned {
        return Err(Error::Computation { info: n as i32 + 1, reason: "A is singular to working precision" });
    }
    let x = first.x; // op(A)^-T Q
    let mut solve = |t: Trans, b: Mat<f64>| -> Result<Mat<f64>> {
        let mut b = b;
        Ok(mb02pd(Fact::Factored, t, ac.as_mut(), af.as_mut(), &mut ipiv, &mut eq, &mut r, &mut c, b.as_mut())?.x)
    };
    let id = Mat::<f64>::identity(n, n);
    match hinv {
        Hinv::Direct => {
            let ainv = solve(trana, id)?;
            let ag = solve(trana, gf.clone())?;
            // Q op(A)^-1 = (op(A)^-T Q)'.
            let br = opa.transpose().to_owned() + &qf * &ag;
            for j in 0..n {
                for i in 0..n {
                    s[(i, j)] = ainv[(i, j)];
                    s[(i, n + j)] = ag[(i, j)];
                    s[(n + i, j)] = x[(j, i)];
                    s[(n + i, n + j)] = br[(i, j)];
                }
            }
        }
        Hinv::Inverse => {
            let ait = solve(tranat, id)?;
            let ag = solve(trana, gf.clone())?;
            let tl = &opa + &gf * &x;
            for j in 0..n {
                for i in 0..n {
                    s[(i, j)] = tl[(i, j)];
                    s[(i, n + j)] = -ag[(j, i)];
                    s[(n + i, j)] = -x[(i, j)];
                    s[(n + i, n + j)] = ait[(i, j)];
                }
            }
        }
    }
    Ok(Sb02ru { s, rcond: Some(rcond), pivotg: Some(pivotg) })
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::mat;

    fn close(a: MatRef<'_, f64>, b: MatRef<'_, f64>) {
        for i in 0..a.nrows() {
            for j in 0..a.ncols() {
                assert!((a[(i, j)] - b[(i, j)]).abs() < 1e-12, "({i},{j}) {} {}", a[(i, j)], b[(i, j)]);
            }
        }
    }

    #[test]
    fn continuous_hamiltonian() {
        let a = mat![[1.0, 2.0], [3.0, 4.0]];
        let g = mat![[1.0, 5.0], [99.0, 2.0]];
        let q = mat![[3.0, 6.0], [99.0, 4.0]];
        let r = sb02ru(Dico::Continuous, Hinv::Direct, Trans::Yes, Uplo::Upper, a.as_ref(), g.as_ref(), q.as_ref()).unwrap();
        let e = mat![[1.0, 3.0, -1.0, -5.0], [2.0, 4.0, -5.0, -2.0], [-3.0, -6.0, -1.0, -2.0], [-6.0, -4.0, -3.0, -4.0]];
        close(r.s.as_ref(), e.as_ref());
    }

    #[test]
    fn discrete_inverse_is_inverse_of_direct() {
        let a = mat![[2.0, 1.0, 0.0], [0.5, 3.0, 1.0], [0.0, -1.0, 1.5]];
        let g = mat![[1.0, 0.2, 0.1], [0.0, 2.0, 0.3], [0.0, 0.0, 1.0]];
        let q = mat![[2.0, 0.0, 0.0], [0.4, 1.0, 0.0], [0.1, 0.2, 3.0]];
        for t in [Trans::No, Trans::Yes] {
            let d = sb02ru(Dico::Discrete, Hinv::Direct, t, Uplo::Upper, a.as_ref(), g.as_ref(), q.transpose()).unwrap();
            let i = sb02ru(Dico::Discrete, Hinv::Inverse, t, Uplo::Lower, a.as_ref(), g.transpose(), q.as_ref()).unwrap();
            assert!(d.rcond.unwrap() > 0.0);
            close((&d.s * &i.s).as_ref(), Mat::<f64>::identity(6, 6).as_ref());
        }
    }

    #[test]
    fn singular_a() {
        let a = Mat::<f64>::zeros(2, 2);
        let z = Mat::<f64>::zeros(2, 2);
        assert!(matches!(sb02ru(Dico::Discrete, Hinv::Direct, Trans::No, Uplo::Upper, a.as_ref(), z.as_ref(), z.as_ref()), Err(Error::Computation { .. })));
    }
}
