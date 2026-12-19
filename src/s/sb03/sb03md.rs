//! SB03MD: solve the continuous- or discrete-time Lyapunov equation and/or
//! estimate its separation (SSS-SB03MD).
//! Reference: Req: SSS-SB03MD, plans/20261218_173616_complete-slicot-port.md

use super::sb03mx::sb03mx;
use super::sb03my::sb03my;
use crate::error::{Error, Result};
use crate::la::aux::PRECISION;
use crate::la::dgees::dgees;
use crate::la::dlacn2::dlacn2;
use crate::m::mb01::mb01rd;
use crate::types::{Dico, Trans, Uplo};
use faer::{Mat, MatMut};

/// Computation requested (Fortran JOB).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Sb03mdJob {
    /// 'X': the solution only.
    Solution,
    /// 'S': the separation only (`c` is not referenced).
    Separation,
    /// 'B': solution, separation and forward error bound.
    Both,
}

/// Whether the real Schur factorization of `A` is supplied (Fortran FACT).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Sb03mdFact {
    /// 'F': `a` holds the Schur form `S` and `u` the orthogonal factor.
    Factored,
    /// 'N': compute the factorization; `a`, `u` are overwritten with it.
    NotFactored,
}

/// Outputs of [`sb03md`] besides `X` (written over `c`).
#[derive(Debug, Clone, PartialEq)]
pub struct Sb03md {
    /// Scale factor `<= 1` (1 for JOB = 'S').
    pub scale: f64,
    /// Estimated separation (JOB = 'S' or 'B', N > 0).
    pub sep: Option<f64>,
    /// Estimated relative forward error bound (JOB = 'B').
    pub ferr: Option<f64>,
    /// Eigenvalues of `A`, real and imaginary parts (FACT = 'N' only, else empty).
    pub wr: Vec<f64>,
    pub wi: Vec<f64>,
    /// Fortran INFO = N+1: close (continuous) or reciprocal (discrete)
    /// eigenvalues; perturbed values were used.
    pub perturbed: bool,
}

/// Frobenius norm of the upper Hessenberg part (DLANHS 'F').
fn frob_hess(a: faer::MatRef<'_, f64>) -> f64 {
    let n = a.nrows();
    let mut s = 0.0;
    for j in 0..n {
        for i in 0..n.min(j + 2) {
            s += a[(i, j)] * a[(i, j)];
        }
    }
    s.sqrt()
}

/// SB03MD: solve `op(A)'*X + X*op(A) = scale*C` (`Dico::Continuous`) or
/// `op(A)'*X*op(A) - X = scale*C` (`Dico::Discrete`) for symmetric `X`, and/or
/// estimate the separation `sep(op(A), -op(A)')` or `sep(op(A), op(A)')`.
/// `C` is symmetric (full storage) and is overwritten by `X`; it is not
/// referenced for `Sb03mdJob::Separation`.
///
/// Errors: `Computation { info: i }` with `1 <= i <= N` when DGEES fails.
/// INFO = N+1 is reported as `perturbed` in the result.
///
/// Purpose: Bartels-Stewart Lyapunov solver with condition estimate.
/// Rationale: Same steps as the Fortran: DGEES, `U'CU` by MB01RD, SB03MY/SB03MX,
/// back-transform, and DLACON (here DLACN2 with a callback) for the separation.
/// Assumptions: For `Factored`, entries of `a` below the subdiagonal are not referenced.
/// Reference: Req: SSS-SB03MD, plans/20261218_173616_complete-slicot-port.md
pub fn sb03md(
    dico: Dico,
    job: Sb03mdJob,
    fact: Sb03mdFact,
    trana: Trans,
    mut a: MatMut<'_, f64>,
    mut u: MatMut<'_, f64>,
    mut c: MatMut<'_, f64>,
) -> Result<Sb03md> {
    let n = a.nrows();
    let cont = dico == Dico::Continuous;
    let wantsp = job == Sb03mdJob::Separation;
    if a.ncols() != n {
        return Err(Error::IllegalArgument("A"));
    }
    if u.nrows() != n || u.ncols() != n {
        return Err(Error::IllegalArgument("U"));
    }
    if !wantsp && (c.nrows() != n || c.ncols() != n) {
        return Err(Error::IllegalArgument("C"));
    }
    let mut res = Sb03md { scale: 1.0, sep: None, ferr: None, wr: vec![], wi: vec![], perturbed: false };
    if n == 0 {
        if job == Sb03mdJob::Both {
            res.ferr = Some(0.0);
        }
        return Ok(res);
    }
    if fact == Sb03mdFact::NotFactored {
        let mut wr = vec![0.0; n];
        let mut wi = vec![0.0; n];
        dgees(a.as_mut(), u.as_mut(), &mut wr, &mut wi)?;
        res.wr = wr;
        res.wi = wi;
    }
    let symmetrize = |c: &mut MatMut<'_, f64>| {
        for j in 1..n {
            for i in 0..j {
                c[(j, i)] = c[(i, j)];
            }
        }
    };
    if !wantsp {
        // C := U'*C*U (upper triangle), then symmetrize.
        let x = c.to_owned();
        mb01rd(Uplo::Upper, Trans::Yes, 0.0, 1.0, c.as_mut(), u.as_ref(), x.as_ref())?;
        symmetrize(&mut c);
        if cont {
            let (s, p) = sb03my(trana, a.as_ref(), c.as_mut())?;
            res.scale = s;
            res.perturbed = p;
        } else {
            let r = sb03mx(trana, a.as_ref(), c.as_mut())?;
            res.scale = r.scale;
            res.perturbed = r.perturbed;
        }
        // X := U*X*U'.
        let x = c.to_owned();
        mb01rd(Uplo::Upper, Trans::No, 0.0, 1.0, c.as_mut(), u.as_ref(), x.as_ref())?;
        symmetrize(&mut c);
    }
    if job != Sb03mdJob::Solution {
        let notra = if trana == Trans::No { Trans::Yes } else { Trans::No };
        let mut scalef = 1.0;
        let ar = a.as_ref();
        let est = dlacn2(n * n, |x, t| {
            let tr = if t { notra } else { trana };
            let w = MatMut::from_column_major_slice_mut(x, n, n);
            // IERR is ignored by the Fortran.
            scalef = if cont {
                sb03my(tr, ar, w).map(|r| r.0).unwrap_or(scalef)
            } else {
                sb03mx(tr, ar, w).map(|r| r.scale).unwrap_or(scalef)
            };
        });
        let sep = scalef / est;
        res.sep = Some(sep);
        if job == Sb03mdJob::Both {
            let an = frob_hess(a.as_ref());
            res.ferr = Some(if cont { PRECISION * an / sep } else { PRECISION * an * an / sep });
        }
    }
    Ok(res)
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::mat;

    #[test]
    fn residual_both_dicos() {
        let a0 = mat![[-2.0, 1.0, 0.3], [0.5, -3.0, 0.2], [0.1, 0.4, -1.5]];
        let c0 = mat![[1.0, 0.2, 0.1], [0.2, 2.0, 0.3], [0.1, 0.3, 3.0]];
        for dico in [Dico::Continuous, Dico::Discrete] {
            for tr in [Trans::No, Trans::Yes] {
                let a0 = if dico == Dico::Discrete { &a0 * 0.25 } else { a0.clone() };
                let mut a = a0.clone();
                let mut u = Mat::<f64>::zeros(3, 3);
                let mut c = c0.clone();
                let r = sb03md(dico, Sb03mdJob::Both, Sb03mdFact::NotFactored, tr, a.as_mut(), u.as_mut(), c.as_mut())
                    .unwrap();
                let op = if tr == Trans::Yes { a0.transpose().to_owned() } else { a0.clone() };
                let rr: Mat<f64> = if dico == Dico::Continuous {
                    op.transpose() * &c + &c * &op - &c0 * r.scale
                } else {
                    op.transpose() * &c * &op - &c - &c0 * r.scale
                };
                assert!(rr.norm_max() < 1e-12, "{dico:?} {tr:?}");
                assert!(r.sep.unwrap() > 0.0 && r.ferr.unwrap() > 0.0);
            }
        }
    }
}
