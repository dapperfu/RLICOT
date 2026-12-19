//! SB02PD: continuous-time algebraic Riccati equation solved by the matrix
//! sign function method, with condition and error estimates (SSS-SB02PD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::aux::{dlascl, PRECISION};
use crate::la::dgees::dgees;
use crate::la::dgeqp3::dgeqp3;
use crate::la::dlange::Norm;
use crate::la::dlansy::dlansy;
use crate::la::dlaqge::Equed;
use crate::la::dormqr::dormqr;
use crate::la::dsytrf::dsytrf;
use crate::la::dsytri::dsytri;
use crate::la::level3::dgemm;
use crate::m::mb02::{mb02pd, Fact};
use crate::s::sb02::{sb02qd, sb02qd_sym, Sb02qdFact, Sb02qdJob, Sb02qdLyapun};
use crate::types::{Part, Side, Trans, Uplo};
use faer::{Mat, MatRef};

/// Computation requested from SB02PD (Fortran JOB).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Sb02pdJob {
    /// 'X': solution only.
    Solution,
    /// 'A': solution, reciprocal condition number and error bound.
    All,
}

/// Results of [`sb02pd`].
#[derive(Debug, Clone)]
pub struct Sb02pd {
    /// The symmetric solution X.
    pub x: Mat<f64>,
    /// `Sb02pdJob::All`: reciprocal condition number of the Riccati equation.
    pub rcond: Option<f64>,
    /// `Sb02pdJob::All`: forward error bound.
    pub ferr: Option<f64>,
    /// `Sb02pdJob::All`: real parts of the closed-loop poles (eigenvalues of Ac).
    pub wr: Vec<f64>,
    /// `Sb02pdJob::All`: imaginary parts of the closed-loop poles.
    pub wi: Vec<f64>,
    /// `Sb02pdJob::All`: real Schur form of Ac (DWORK(2:N*N+1)).
    pub t: Mat<f64>,
    /// `Sb02pdJob::All`: orthogonal Schur vectors of Ac (DWORK(N*N+2:2*N*N+1)).
    pub u: Mat<f64>,
    /// `false` for Fortran INFO = 2: the sign iteration did not converge in
    /// 50 steps; X (and the estimates) are approximate.
    pub converged: bool,
}

/// Purpose: SB02PD: solve `op(A)'X + X op(A) + Q - XGX = 0` (G, Q symmetric,
/// only their `uplo` triangles read) by the scaled Newton iteration for the
/// sign of the block-permuted Hamiltonian matrix; for `Sb02pdJob::All` also
/// the closed-loop Schur form and the SB02QD condition and error estimates.
///
/// Errors (`Computation { info }`): 1 the Hamiltonian matrix has eigenvalues
/// on the imaginary axis (DSYTRF found a zero pivot), 3 the system for X is
/// singular to working precision, 4 DGEES failed on Ac.
/// Rationale: same steps as the Fortran. The packed triangle storage of
/// the iterate and its inverse is replaced by full symmetric matrices that
/// are updated only in the `uplo` triangle, so the element operations and
/// the DSYTRF/DSYTRI calls see the same data.
/// Assumptions: the Hamiltonian matrix has N eigenvalues with negative real parts.
/// Constraints: no workspace arguments; Fortran INFO = 2 is `converged = false`.
/// Reference: plans/20261218_173616_complete-slicot-port.md
pub fn sb02pd(job: Sb02pdJob, trana: Trans, uplo: Uplo, a: MatRef<'_, f64>, g: MatRef<'_, f64>, q: MatRef<'_, f64>) -> Result<Sb02pd> {
    const MAXIT: usize = 50;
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
    let all = job == Sb02pdJob::All;
    let notrna = trana == Trans::No;
    let mut out = Sb02pd {
        x: Mat::zeros(n, n),
        rcond: None,
        ferr: None,
        wr: vec![],
        wi: vec![],
        t: Mat::zeros(n, n),
        u: Mat::zeros(n, n),
        converged: true,
    };
    if n == 0 {
        if all {
            out.rcond = Some(1.0);
            out.ferr = Some(0.0);
        }
        return Ok(out);
    }
    let tol = 10.0 * n as f64 * PRECISION;
    let qnorm2 = dlansy(Norm::One, uplo, q).sqrt();
    let gnorm2 = dlansy(Norm::One, uplo, g).sqrt();
    let n2 = 2 * n;
    let lower = uplo == Uplo::Lower;
    let intri = |i: usize, j: usize| if lower { i >= j } else { i <= j };
    let sym = |i: usize, j: usize| if intri(i, j) { (i, j) } else { (j, i) };
    let qs = sb02qd_sym(uplo, q)?;
    let gs = sb02qd_sym(uplo, g)?;
    let opa = |i: usize, j: usize| if notrna { a[(i, j)] } else { a[(j, i)] };
    // Block-permuted Hamiltonian [ -Q  -op(A)' ; -op(A)  G ] (uplo triangle used).
    let mut s = Mat::<f64>::from_fn(n2, n2, |i, j| match (i < n, j < n) {
        (true, true) => -qs[(i, j)],
        (false, true) => -opa(i - n, j),
        (true, false) => -opa(j - n, i),
        (false, false) => gs[(i - n, j - n)],
    });
    // Block scaling of the diagonal blocks (DLASCL on the uplo triangles).
    let iscl = qnorm2 > gnorm2 && gnorm2 > 0.0;
    if iscl {
        let p = if lower { Part::Lower } else { Part::Upper };
        dlascl(p, qnorm2, gnorm2, s.as_mut().submatrix_mut(0, 0, n, n))?;
        dlascl(p, gnorm2, qnorm2, s.as_mut().submatrix_mut(n, n, n, n))?;
    }
    let mut converged = false;
    for _ in 0..MAXIT {
        let old = s.clone();
        let hnorm = dlansy(Norm::Frobenius, uplo, s.as_ref());
        let (ipiv, info) = dsytrf(uplo, s.as_mut());
        if info.is_some() {
            return Err(Error::Computation { info: 1, reason: "Hamiltonian matrix has eigenvalues on the imaginary axis" });
        }
        dsytri(uplo, s.as_mut(), &ipiv);
        // Block permutation J inv(S) J = [ -W  R ; R'  -P ] of inv(S) = [ P R' ; R W ].
        let inv = Mat::<f64>::from_fn(n2, n2, |i, j| {
            let (r, c) = sym(i, j);
            s[(r, c)]
        });
        let y = Mat::<f64>::from_fn(n2, n2, |i, j| match (i < n, j < n) {
            (true, true) => -inv[(i + n, j + n)],
            (false, false) => -inv[(i - n, j - n)],
            (true, false) => inv[(n + i, j - n)],
            (false, true) => inv[(j + n, i - n)],
        });
        let hinnrm = dlansy(Norm::Frobenius, uplo, y.as_ref());
        let scale = (hinnrm / hnorm).sqrt();
        let mut diff = Mat::<f64>::zeros(n2, n2);
        for j in 0..n2 {
            for i in 0..n2 {
                if intri(i, j) {
                    let v = (y[(i, j)] / scale + old[(i, j)] * scale) / 2.0;
                    s[(i, j)] = v;
                    diff[(i, j)] = old[(i, j)] - v;
                }
            }
        }
        let conv = dlansy(Norm::Frobenius, uplo, diff.as_ref());
        if conv <= tol * hnorm {
            converged = true;
            break;
        }
    }
    out.converged = converged;
    // Z = -S/2 fully stored, back block-permuted [ -Z2 ; Z1 ], plus I/2.
    let z = Mat::<f64>::from_fn(n2, n2, |i, j| {
        let (r, c) = sym(i, j);
        -0.5 * s[(r, c)]
    });
    let mut p = Mat::<f64>::from_fn(n2, n2, |i, j| if i < n { -z[(i + n, j)] } else { z[(i - n, j)] });
    for i in 0..n2 {
        p[(i, i)] += 0.5;
    }
    let (_, tau) = dgeqp3(p.as_mut());
    let mut v = Mat::<f64>::identity(n2, n);
    dormqr(Side::Left, Trans::No, p.as_ref().subcols(0, n), &tau[..n], v.as_mut());
    // V11' X = V21'.
    let mut v11 = v.as_ref().submatrix(0, 0, n, n).to_owned();
    let mut b = v.as_ref().submatrix(n, 0, n, n).transpose().to_owned();
    let mut af = Mat::<f64>::zeros(n, n);
    let mut ip = vec![0usize; n];
    let mut equed = Equed::None;
    let (mut r, mut c) = (vec![0.0; n], vec![0.0; n]);
    let sing = || Error::Computation { info: 3, reason: "system for X is singular to working precision" };
    let res = mb02pd(Fact::Equilibrate, Trans::Yes, v11.as_mut(), af.as_mut(), &mut ip, &mut equed, &mut r, &mut c, b.as_mut())
        .map_err(|_| sing())?;
    if res.ill_conditioned {
        return Err(sing());
    }
    let mut x = res.x;
    for i in 0..n {
        for j in i + 1..n {
            let t = (x[(i, j)] + x[(j, i)]) / 2.0;
            x[(i, j)] = t;
            x[(j, i)] = t;
        }
    }
    if iscl {
        dlascl(Part::Full, gnorm2, qnorm2, x.as_mut())?;
    }
    if all {
        let mut t = a.to_owned();
        if notrna {
            dgemm(Trans::No, Trans::No, -1.0, gs.as_ref(), x.as_ref(), 1.0, t.as_mut());
        } else {
            dgemm(Trans::No, Trans::No, -1.0, x.as_ref(), gs.as_ref(), 1.0, t.as_mut());
        }
        let mut u = Mat::<f64>::zeros(n, n);
        let (mut wr, mut wi) = (vec![0.0; n], vec![0.0; n]);
        dgees(t.as_mut(), u.as_mut(), &mut wr, &mut wi)
            .map_err(|_| Error::Computation { info: 4, reason: "Ac cannot be reduced to Schur form" })?;
        let mut tt = t.clone();
        let mut uu = u.clone();
        let est = sb02qd(Sb02qdJob::Both, Sb02qdFact::Factored, trana, uplo, Sb02qdLyapun::Original, a, tt.as_mut(), uu.as_mut(), g, q, x.as_ref())?;
        out.rcond = est.rcond;
        out.ferr = est.ferr;
        out.wr = wr;
        out.wi = wi;
        out.t = t;
        out.u = u;
    }
    out.x = x;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::mat;

    #[test]
    fn residual_small() {
        let a = mat![[0.0, 1.0], [0.0, 0.0]];
        let q = mat![[1.0, 0.0], [0.0, 2.0]];
        let g = mat![[0.0, 0.0], [0.0, 1.0]];
        for uplo in [Uplo::Upper, Uplo::Lower] {
            let r = sb02pd(Sb02pdJob::All, Trans::No, uplo, a.as_ref(), g.as_ref(), q.as_ref()).unwrap();
            let e = mat![[2.0, 1.0], [1.0, 2.0]];
            assert!((&r.x - &e).norm_max() < 1e-10, "{uplo:?}");
            assert!(r.converged && r.rcond.unwrap() > 0.0 && r.wr.iter().all(|&w| w < 0.0));
        }
    }
}
