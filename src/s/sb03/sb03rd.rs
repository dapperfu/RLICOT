//! SB03RD: continuous-time Lyapunov equation `op(A)'*X + X*op(A) = scale*C`
//! and/or the separation of `op(A)` and `-op(A)'` (SSS-SB03RD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use super::sb03my::sb03my;
use crate::error::{Error, Result};
use crate::la::aux::PRECISION;
use crate::la::dgees::dgees;
use crate::la::dlacn2::dlacn2;
use crate::la::dlange::{norm_of, Norm};
use crate::m::mb01::mb01rd;
use crate::types::{Trans, Uplo};
use faer::{MatMut, MatRef};

/// What SB03RD computes (Fortran JOB).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Sb03rdJob {
    /// 'X': the solution only.
    Solution,
    /// 'S': the separation only.
    Separation,
    /// 'B': both, plus a forward error estimate.
    Both,
}

/// Whether the Schur factorization of `A` is supplied (Fortran FACT).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Sb03rdFact {
    /// 'F': `a` and `u` hold the Schur factors on entry.
    Factored,
    /// 'N': compute the Schur factorization into `a`, `u`, `wr`, `wi`.
    NotFactored,
}

/// Outputs of [`sb03rd`] besides `X` (in `c`) and the Schur factors.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Sb03rdResult {
    /// Scale factor `<= 1` of the solution (1 when no solution was computed).
    pub scale: f64,
    /// Estimated separation (JOB = 'S' or 'B', `n > 0`).
    pub sep: Option<f64>,
    /// Forward error bound `eps*||A||_F/sep` (JOB = 'B').
    pub ferr: Option<f64>,
    /// Fortran INFO = N+1: `A` and `-A'` have close eigenvalues; perturbed
    /// values were used in the solution.
    pub perturbed: bool,
}

/// `C := op(U) * C * op(U)'` from the upper triangle of `C`, then made symmetric.
fn congruence(trans: Trans, u: MatRef<'_, f64>, mut c: MatMut<'_, f64>) -> Result<()> {
    let x = c.to_owned();
    mb01rd(Uplo::Upper, trans, 0.0, 1.0, c.as_mut(), u, x.as_ref())?;
    let n = c.nrows();
    for i in 1..n {
        for j in 0..i {
            c[(i, j)] = c[(j, i)];
        }
    }
    Ok(())
}

/// SB03RD: solve `op(A)'*X + X*op(A) = scale*C` for symmetric `X` and/or
/// estimate `sep(op(A), -op(A)')`. With [`Sb03rdFact::NotFactored`] the real
/// Schur form of `a` is computed in place, its vectors in `u` and the
/// eigenvalues in `wr`/`wi` (length `n`); with `Factored`, `a` must be in
/// Schur form with orthogonal `u`, and `wr`/`wi` are not referenced.
/// `c` (N-by-N symmetric, upper triangle read) is overwritten by `X`; it is
/// not referenced for [`Sb03rdJob::Separation`].
///
/// Purpose: Bartels-Stewart Lyapunov solver with a separation estimate.
/// Rationale: Steps follow the Fortran (DGEES, MB01RD, SB03MY, DLACON as a
/// DLACN2 callback). The Fortran's later MB01RD call resets INFO, so it
/// never reports INFO = N+1; the port reports it as documented.
/// Assumptions: for `Factored`, `a` is in Schur canonical form.
/// Reference: plans/20261218_173616_complete-slicot-port.md
pub fn sb03rd(
    job: Sb03rdJob,
    fact: Sb03rdFact,
    trana: Trans,
    mut a: MatMut<'_, f64>,
    mut u: MatMut<'_, f64>,
    mut c: MatMut<'_, f64>,
    wr: &mut [f64],
    wi: &mut [f64],
) -> Result<Sb03rdResult> {
    let n = a.nrows();
    if a.ncols() != n {
        return Err(Error::IllegalArgument("A"));
    }
    if u.nrows() != n || u.ncols() != n {
        return Err(Error::IllegalArgument("U"));
    }
    if job != Sb03rdJob::Separation && (c.nrows() != n || c.ncols() != n) {
        return Err(Error::IllegalArgument("C"));
    }
    if fact == Sb03rdFact::NotFactored && (wr.len() < n || wi.len() < n) {
        return Err(Error::IllegalArgument("WR/WI"));
    }
    let mut res = Sb03rdResult { scale: 1.0, sep: None, ferr: None, perturbed: false };
    if n == 0 {
        if job == Sb03rdJob::Both {
            res.ferr = Some(0.0);
        }
        return Ok(res);
    }
    if fact == Sb03rdFact::NotFactored {
        dgees(a.as_mut(), u.as_mut(), wr, wi)?;
    }
    let a = a.as_ref();
    let u = u.as_ref();
    if job != Sb03rdJob::Separation {
        congruence(Trans::Yes, u, c.as_mut())?;
        let (scale, perturbed) = sb03my(trana, a, c.as_mut())?;
        res.scale = scale;
        res.perturbed = perturbed;
        congruence(Trans::No, u, c.as_mut())?;
    }
    if job != Sb03rdJob::Solution {
        let notra = if trana == Trans::No { Trans::Yes } else { Trans::No };
        let mut scalef = 1.0;
        let mut err: Option<Error> = None;
        let est = dlacn2(n * n, |x, kase2| {
            let w = MatMut::from_column_major_slice_mut(x, n, n);
            match sb03my(if kase2 { notra } else { trana }, a, w) {
                Ok((s, _)) => scalef = s,
                Err(e) => {
                    err.get_or_insert(e);
                }
            }
        });
        if let Some(e) = err {
            return Err(e);
        }
        let sep = scalef / est;
        res.sep = Some(sep);
        if job == Sb03rdJob::Both {
            let anorm = norm_of(Norm::Frobenius, a, |i, j| i <= j + 1, false);
            res.ferr = Some(PRECISION * anorm / sep);
        }
    }
    Ok(res)
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::{mat, Mat};

    #[test]
    fn solves_and_estimates() {
        let a0 = mat![[-2.0, 1.0, 0.5], [0.3, -1.0, 0.2], [0.0, 0.4, -3.0]];
        let c0 = mat![[1.0, 0.2, 0.1], [0.2, 2.0, 0.3], [0.1, 0.3, 1.5]];
        let (mut a, mut u, mut c) = (a0.clone(), Mat::<f64>::zeros(3, 3), c0.clone());
        let (mut wr, mut wi) = (vec![0.0; 3], vec![0.0; 3]);
        let r = sb03rd(Sb03rdJob::Both, Sb03rdFact::NotFactored, Trans::No, a.as_mut(), u.as_mut(), c.as_mut(), &mut wr, &mut wi)
            .unwrap();
        // A'X + XA = scale*C
        let res: Mat<f64> = a0.transpose() * &c + &c * &a0 - &c0 * r.scale;
        assert!(res.norm_max() < 1e-12);
        assert!(r.sep.unwrap() > 0.0 && r.ferr.unwrap() > 0.0);
    }
}
