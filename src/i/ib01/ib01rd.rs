//! IB01RD: initial state of a discrete-time system from input-output
//! data, given (A, B, C, D) with A in real Schur form (SSS-IB01RD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::dgelss::dgelss;
use crate::la::dgeqrf::dgeqrf;
use crate::la::dlamch::{dlamch, Mach};
use crate::la::dlange::Norm;
use crate::la::dormqr::dormqr;
use crate::la::dtrcon::dtrcon;
use crate::la::dtrsv::dtrsv;
use crate::m::mb01::mb01td;
use crate::types::{Diag, Side, Trans, Uplo};
use faer::{Col, Mat, MatRef};

/// Whether the feedthrough matrix D is zero (Fortran JOB).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Ib01rdJob {
    /// 'Z': D is zero (not referenced).
    ZeroD,
    /// 'N': D is not zero.
    NonzeroD,
}

/// Results of [`ib01rd`].
#[derive(Debug, Clone)]
pub struct Ib01rdOut {
    /// Estimated initial state `x0` (length N).
    pub x0: Col<f64>,
    /// Reciprocal condition number of the triangular factor of Gamma (Fortran DWORK(2)).
    pub rcond: f64,
    /// 4 when the least squares problem is rank deficient, else 0.
    pub iwarn: i32,
}

/// `dst[(r0.., ..)] = src_rows * hess(p)`: product with the upper Hessenberg part of `p`.
fn mul_hess(g: &mut Mat<f64>, src: usize, dst: usize, nrow: usize, p: &Mat<f64>) {
    let n = p.nrows();
    for c in 0..n {
        for r in 0..nrow {
            let mut t = 0.0;
            for k in 0..(c + 2).min(n) {
                t += g[(src + r, k)] * p[(k, c)];
            }
            g[(dst + r, c)] = t;
        }
    }
}

/// IB01RD: estimates `x0` of `x(k+1) = A x(k) + B u(k), y(k) = C x(k) + D u(k)`
/// from `u` (NSMP-by-M; M may be 0) and `y` (NSMP-by-L). `a` (N-by-N) must
/// be in real Schur form (only its upper Hessenberg part is used); `b` is
/// N-by-M, `c` L-by-N, `d` L-by-M (not used for `ZeroD`). `tol <= 0`
/// selects EPS; `tol` is the rank decision bound.
///
/// Errors: IllegalArgument for bad dimensions, NSMP < N or TOL > 1;
/// Computation (INFO = 2) when the SVD does not converge.
///
/// Purpose: Initial state estimation for subspace identification (IB01CD).
/// Rationale: Gamma is built by the same doubling (A^(2^j) via MB01TD); the
/// whole data set is processed in one cycle, as Fortran with a large LDWORK.
/// Reference: Req: SSS-IB01RD, plans/20261218_173616_complete-slicot-port.md
#[allow(clippy::too_many_arguments)]
pub fn ib01rd(
    job: Ib01rdJob,
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
    c: MatRef<'_, f64>,
    d: MatRef<'_, f64>,
    u: MatRef<'_, f64>,
    y: MatRef<'_, f64>,
    tol: f64,
) -> Result<Ib01rdOut> {
    let withd = job == Ib01rdJob::NonzeroD;
    let n = a.nrows();
    let m = u.ncols();
    let l = y.ncols();
    let nsmp = y.nrows();
    if a.ncols() != n {
        return Err(Error::IllegalArgument("A"));
    }
    if l == 0 {
        return Err(Error::IllegalArgument("L"));
    }
    if nsmp < n {
        return Err(Error::IllegalArgument("NSMP"));
    }
    if m > 0 && (b.nrows() != n || b.ncols() != m) {
        return Err(Error::IllegalArgument("B"));
    }
    if c.nrows() != l || c.ncols() != n {
        return Err(Error::IllegalArgument("C"));
    }
    if withd && m > 0 && (d.nrows() != l || d.ncols() != m) {
        return Err(Error::IllegalArgument("D"));
    }
    if m > 0 && u.nrows() != nsmp {
        return Err(Error::IllegalArgument("U"));
    }
    if tol > 1.0 {
        return Err(Error::IllegalArgument("TOL"));
    }
    if n == 0 {
        return Ok(Ib01rdOut { x0: Col::zeros(0), rcond: 1.0, iwarn: 0 });
    }
    let nobs = nsmp;
    let lddw = nsmp * l;
    let ah = Mat::from_fn(n, n, |i, j| if i <= j + 1 { a[(i, j)] } else { 0.0 });

    // Gamma = [C; C A; C A^2; ...] by doubling.
    let mut iexpon = ((nobs as f64).ln() / 2f64.ln()) as u32;
    let irem = l * (nobs - (1usize << iexpon));
    let power2 = irem == 0;
    if !power2 {
        iexpon += 1;
    }
    let mut g = Mat::<f64>::zeros(lddw, n);
    g.as_mut().submatrix_mut(0, 0, l, n).copy_from(c);
    let mut apow = ah.clone();
    let mut i2 = l;
    for j in 1..=iexpon {
        let nrow = if j < iexpon || power2 { i2 } else { irem };
        mul_hess(&mut g, 0, i2, nrow, &apow);
        if j < iexpon {
            let s = apow.clone();
            // Fortran ignores an MB01TD failure (A^(2^j) left unchanged).
            let _ = mb01td(s.as_ref(), apow.as_mut());
            i2 *= 2;
        }
    }

    // Right-hand side: y(k) minus the zero-initial-state response.
    let mut rhs = Mat::<f64>::zeros(lddw, 1);
    let mut x = vec![0.0; n];
    for k in 0..nobs {
        for j in 0..l {
            let mut t = y[(k, j)];
            for i in 0..n {
                t -= c[(j, i)] * x[i];
            }
            if withd && m > 0 {
                for i in 0..m {
                    t -= d[(j, i)] * u[(k, i)];
                }
            }
            rhs[(k * l + j, 0)] = t;
        }
        let mut xn = vec![0.0; n];
        for i in 0..n {
            let mut t = 0.0;
            for q in i.saturating_sub(1)..n {
                t += ah[(i, q)] * x[q];
            }
            for q in 0..m {
                t += b[(i, q)] * u[(k, q)];
            }
            xn[i] = t;
        }
        x = xn;
    }

    let tau = dgeqrf(g.as_mut());
    dormqr(Side::Left, Trans::Yes, g.as_ref(), &tau, rhs.as_mut());
    let r = Mat::from_fn(n, n, |i, j| if i <= j { g[(i, j)] } else { 0.0 });
    let rcond = dtrcon(Norm::One, Uplo::Upper, Diag::NonUnit, r.as_ref());
    let toll = if tol <= 0.0 { dlamch(Mach::Precision) } else { tol };
    let mut iwarn = 0;
    let x0 = if rcond <= toll.powf(2.0 / 3.0) {
        iwarn = 4;
        let o = dgelss(r.as_ref(), rhs.as_ref().subrows(0, n), toll)
            .map_err(|_| Error::Computation { info: 2, reason: "the SVD algorithm did not converge" })?;
        Col::from_fn(n, |i| o.x[(i, 0)])
    } else {
        let mut v = Col::from_fn(n, |i| rhs[(i, 0)]);
        dtrsv(Uplo::Upper, Trans::No, Diag::NonUnit, r.as_ref(), v.as_mut());
        v
    };
    Ok(Ib01rdOut { x0, rcond, iwarn })
}
