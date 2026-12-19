//! IB01QD: initial state and system matrices B and D of a discrete-time
//! system from input-output data, given A (real Schur form) and C (SSS-IB01QD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::dgelss::dgelss;
use crate::la::dgeqrf::dgeqrf;
use crate::la::dlamch::{dlamch, Mach};
use crate::la::dlange::Norm;
use crate::la::dormqr::dormqr;
use crate::la::dtrcon::dtrcon;
use crate::la::dtrsm::dtrsm;
use crate::m::mb01::mb01td;
use crate::m::mb02::mb02ud;
use crate::m::mb04::mb04od;
use crate::types::{Diag, Side, Trans, Uplo};
use faer::{Col, Mat, MatRef};

/// Whether the initial state is estimated (Fortran JOBX0).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Ib01qdJobx0 {
    /// 'X': compute x(0).
    Compute,
    /// 'N': x(0) is known to be zero.
    Zero,
}

/// Which matrices are estimated (Fortran JOB).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Ib01qdJob {
    /// 'B': B only (D is zero).
    B,
    /// 'D': B and D.
    D,
}

/// Results of [`ib01qd`].
#[derive(Debug, Clone)]
pub struct Ib01qdOut {
    /// Initial state (zero for `Ib01qdJobx0::Zero`).
    pub x0: Col<f64>,
    /// System input matrix B (N-by-M).
    pub b: Mat<f64>,
    /// Feedthrough matrix D (L-by-M) for `Ib01qdJob::D`.
    pub d: Option<Mat<f64>>,
    /// Reciprocal condition number of the triangular factor of the main least squares problem (DWORK(2)).
    pub rcond: f64,
    /// Reciprocal condition number of the triangular factor of U, when D is computed and M > 0 (DWORK(3)).
    pub rcondu: Option<f64>,
    /// 4 when a least squares problem is rank deficient, else 0.
    pub iwarn: i32,
}

/// IB01QD: estimates `x0`, `B` and optionally `D` of
/// `x(k+1) = A x(k) + B u(k), y(k) = C x(k) + D u(k)` from `u`
/// (NSMP-by-M) and `y` (NSMP-by-L). `a` (N-by-N) must be in real Schur
/// form (only its upper Hessenberg part is used); `c` is L-by-N.
/// `tol <= 0` selects EPS.
///
/// Errors: IllegalArgument for bad dimensions, short NSMP or TOL > 1;
/// Computation (INFO = 2) when an SVD does not converge.
///
/// Purpose: B, D and x0 estimation for subspace identification (IB01CD).
/// Rationale: The whole data set is processed in one cycle, as Fortran does with a large LDWORK.
/// Reference: Req: SSS-IB01QD, plans/20261218_173616_complete-slicot-port.md
#[allow(clippy::too_many_arguments)]
pub fn ib01qd(
    jobx0: Ib01qdJobx0,
    job: Ib01qdJob,
    a: MatRef<'_, f64>,
    c: MatRef<'_, f64>,
    u: MatRef<'_, f64>,
    y: MatRef<'_, f64>,
    tol: f64,
) -> Result<Ib01qdOut> {
    let withx0 = jobx0 == Ib01qdJobx0::Compute;
    let withd = job == Ib01qdJob::D;
    let n = a.nrows();
    let m = u.ncols();
    let l = y.ncols();
    let nsmp = y.nrows();
    let nm = n * m;
    let ncol = nm + if withx0 { n } else { 0 };
    let minsmp = if withd { ncol + m } else if !withx0 { ncol + 1 } else { ncol };
    if a.ncols() != n {
        return Err(Error::IllegalArgument("A"));
    }
    if l == 0 {
        return Err(Error::IllegalArgument("L"));
    }
    if nsmp < minsmp {
        return Err(Error::IllegalArgument("NSMP"));
    }
    if c.nrows() != l || c.ncols() != n {
        return Err(Error::IllegalArgument("C"));
    }
    if m > 0 && u.nrows() != nsmp {
        return Err(Error::IllegalArgument("U"));
    }
    if tol > 1.0 {
        return Err(Error::IllegalArgument("TOL"));
    }
    if n.max(m) == 0 {
        return Ok(Ib01qdOut {
            x0: Col::zeros(0),
            b: Mat::zeros(0, 0),
            d: if withd { Some(Mat::zeros(l, 0)) } else { None },
            rcond: 1.0,
            rcondu: None,
            iwarn: 0,
        });
    }
    let nobs = nsmp;
    let lddw = (nsmp * l).max(1);
    let ah = Mat::from_fn(n, n, |i, j| if i <= j + 1 { a[(i, j)] } else { 0.0 });
    // W = [regressors | rhs]; row k*NOBS + t holds output k at time t.
    let mut w = Mat::<f64>::zeros(lddw, ncol + 1);
    for j in 0..m {
        for i in 0..n {
            let col = j * n + i;
            let mut x = vec![0.0; n];
            for t in 0..nobs {
                for k in 0..l {
                    let mut s = 0.0;
                    for q in 0..n {
                        s += c[(k, q)] * x[q];
                    }
                    w[(k * nobs + t, col)] = s;
                }
                let mut xn = vec![0.0; n];
                for r in 0..n {
                    let mut s = 0.0;
                    for q in r.saturating_sub(1)..n {
                        s += ah[(r, q)] * x[q];
                    }
                    xn[r] = s;
                }
                xn[i] += u[(t, j)];
                x = xn;
            }
        }
    }
    if n > 0 && withx0 {
        // Columns NM.. : C A^t by doubling, separately for each output.
        let mut iexpon = ((nobs as f64).ln() / 2f64.ln()) as u32;
        let irem = nobs - (1usize << iexpon);
        let power2 = irem == 0;
        if !power2 {
            iexpon += 1;
        }
        for k in 0..l {
            for i in 0..n {
                w[(k * nobs, nm + i)] = c[(k, i)];
            }
        }
        let mut apow = ah.clone();
        let mut i2 = 1;
        for j in 1..=iexpon {
            let nrow = if j < iexpon || power2 { i2 } else { irem };
            for k in 0..l {
                let base = k * nobs;
                for cc in 0..n {
                    for r in 0..nrow {
                        let mut s = 0.0;
                        for q in 0..(cc + 2).min(n) {
                            s += w[(base + r, nm + q)] * apow[(q, cc)];
                        }
                        w[(base + i2 + r, nm + cc)] = s;
                    }
                }
            }
            if j < iexpon {
                let s = apow.clone();
                // Fortran ignores an MB01TD failure (the power is left unchanged).
                let _ = mb01td(s.as_ref(), apow.as_mut());
                i2 *= 2;
            }
        }
    }
    for k in 0..l {
        for t in 0..nobs {
            w[(k * nobs + t, ncol)] = y[(t, k)];
        }
    }

    let mut uq = u.to_owned();
    // Rows of W holding the triangular factor R and the reduced rhs.
    let r0;
    if m > 0 && withd {
        let tauu = dgeqrf(uq.as_mut());
        for k in 0..l {
            dormqr(Side::Left, Trans::Yes, uq.as_ref(), &tauu, w.as_mut().subrows_mut(k * nobs, nobs));
        }
        r0 = m;
        if ncol > 0 {
            let mut b0 = w.as_ref().submatrix(m, 0, nobs - m, ncol).to_owned();
            let tau = dgeqrf(b0.as_mut());
            w.as_mut().submatrix_mut(m, 0, nobs - m, ncol).copy_from(&b0);
            dormqr(Side::Left, Trans::Yes, b0.as_ref(), &tau, w.as_mut().submatrix_mut(m, ncol, nobs - m, 1));
            for k in 1..l {
                let mut rr = w.as_ref().submatrix(m, 0, ncol, ncol).to_owned();
                let mut aa = w.as_ref().submatrix(k * nobs + m, 0, nobs - m, ncol).to_owned();
                let mut bb = w.as_ref().submatrix(m, ncol, ncol, 1).to_owned();
                let mut cc = w.as_ref().submatrix(k * nobs + m, ncol, nobs - m, 1).to_owned();
                mb04od(Uplo::Lower, rr.as_mut(), aa.as_mut(), bb.as_mut(), cc.as_mut())?;
                for j in 0..ncol {
                    for i in 0..=j {
                        w[(m + i, j)] = rr[(i, j)];
                    }
                }
                w.as_mut().submatrix_mut(k * nobs + m, 0, nobs - m, ncol).copy_from(&aa);
                w.as_mut().submatrix_mut(m, ncol, ncol, 1).copy_from(&bb);
                w.as_mut().submatrix_mut(k * nobs + m, ncol, nobs - m, 1).copy_from(&cc);
            }
        }
    } else {
        r0 = 0;
        if ncol > 0 {
            let mut g = w.as_ref().subcols(0, ncol).to_owned();
            let tau = dgeqrf(g.as_mut());
            w.as_mut().subcols_mut(0, ncol).copy_from(&g);
            dormqr(Side::Left, Trans::Yes, g.as_ref(), &tau, w.as_mut().subcols_mut(ncol, 1));
        }
    }

    let r = Mat::from_fn(ncol, ncol, |i, j| if i <= j { w[(r0 + i, j)] } else { 0.0 });
    let rcond = dtrcon(Norm::One, Uplo::Upper, Diag::NonUnit, r.as_ref());
    let toll = if tol <= 0.0 { dlamch(Mach::Precision) } else { tol };
    let thr = toll.powf(2.0 / 3.0);
    let mut iwarn = 0;
    let mut xs = w.as_ref().submatrix(r0, ncol, ncol, 1).to_owned();
    if rcond <= thr {
        iwarn = 4;
        let o = dgelss(r.as_ref(), xs.as_ref(), toll)
            .map_err(|_| Error::Computation { info: 2, reason: "the SVD algorithm did not converge" })?;
        xs = o.x;
    } else {
        dtrsm(Side::Left, Uplo::Upper, Trans::No, Diag::NonUnit, 1.0, r.as_ref(), xs.as_mut());
    }
    let b = Mat::from_fn(n, m, |i, j| xs[(j * n + i, 0)]);
    let x0 = if n > 0 && withx0 { Col::from_fn(n, |i| xs[(nm + i, 0)]) } else { Col::zeros(n) };

    let mut d = None;
    let mut rcondu = None;
    if withd {
        if m > 0 {
            let mut z = Mat::<f64>::zeros(m, l);
            for k in 0..l {
                for i in 0..m {
                    let mut s = w[(k * nobs + i, ncol)];
                    for j in 0..ncol {
                        s -= w[(k * nobs + i, j)] * xs[(j, 0)];
                    }
                    z[(i, k)] = s;
                }
            }
            let mut ru = Mat::from_fn(m, m, |i, j| if i <= j { uq[(i, j)] } else { 0.0 });
            let rcu = dtrcon(Norm::One, Uplo::Upper, Diag::NonUnit, ru.as_ref());
            if rcu <= thr {
                iwarn = 4;
                let mut q = Mat::<f64>::zeros(m, m);
                let mut sv = vec![0.0; m];
                let mut rp = Mat::<f64>::zeros(0, 0);
                mb02ud(false, Side::Left, Trans::No, false, 1.0, toll, 0, ru.as_mut(), q.as_mut(), &mut sv, z.as_mut(), rp.as_mut())
                    .map_err(|_| Error::Computation { info: 2, reason: "the SVD algorithm did not converge" })?;
            } else {
                dtrsm(Side::Left, Uplo::Upper, Trans::No, Diag::NonUnit, 1.0, ru.as_ref(), z.as_mut());
            }
            d = Some(z.transpose().to_owned());
            rcondu = Some(rcu);
        } else {
            d = Some(Mat::zeros(l, 0));
        }
    }
    Ok(Ib01qdOut { x0, b, d, rcond, rcondu, iwarn })
}
