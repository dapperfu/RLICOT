//! IB01CD: initial state and, optionally, B and D of a discrete-time
//! system from input-output data, given (A, C) or (A, B, C, D) (SSS-IB01CD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::i::ib01::{ib01qd, ib01rd, Ib01qdJob, Ib01qdJobx0, Ib01rdJob};
use crate::t::tb01::tb01wd;
use faer::linalg::matmul::matmul;
use faer::{Accum, Col, Mat, MatRef, Par};

/// Whether B and D are computed, used, or ignored (Fortran COMUSE).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Ib01cdComuse {
    /// 'C': compute B (and D for `Ib01qdJob::D`).
    Compute,
    /// 'U': use the given B (and D).
    Use,
    /// 'N': neither compute nor use B and D.
    No,
}

/// Results of [`ib01cd`].
#[derive(Debug, Clone)]
pub struct Ib01cdOut {
    /// Initial state (length N; zero unless JOBX0 = 'X'; empty for
    /// JOBX0 = 'N' with COMUSE = 'N', where Fortran does not reference X0).
    pub x0: Col<f64>,
    /// Estimated B (N-by-M) for `Compute`.
    pub b: Option<Mat<f64>>,
    /// Estimated D (L-by-M) for `Compute` with `Ib01qdJob::D`.
    pub d: Option<Mat<f64>>,
    /// Orthogonal Schur basis V of A (N-by-N); `None` on the quick return.
    pub v: Option<Mat<f64>>,
    /// Reciprocal condition number of the main least squares factor (DWORK(2)).
    pub rcond: f64,
    /// Reciprocal condition number of the QR factor of U (DWORK(3)), when computed.
    pub rcondu: Option<f64>,
    /// 6 when A has an eigenvalue of modulus >= 1, 4 for rank deficiency, else 0 (max).
    pub iwarn: i32,
}

/// IB01CD: estimates `x0` and, for `Compute`, `B` (and `D`) of
/// `x(k+1) = A x(k) + B u(k), y(k) = C x(k) + D u(k)`. `a` is N-by-N, `b`
/// N-by-M and `d` L-by-M (only read for `Use`), `c` L-by-N, `u` NSMP-by-M,
/// `y` NSMP-by-L. `tol <= 0` selects EPS. A is reduced to real Schur form
/// (TB01WD) and the reduced problem is solved by IB01QD or IB01RD.
///
/// Errors: IllegalArgument for bad dimensions, short NSMP or TOL > 1;
/// Computation INFO = 1 (Schur form failed) or 2 (SVD failure).
///
/// Purpose: Initial state and B/D estimation driver of subspace identification.
/// Rationale: The Fortran workspace outputs (At, Bt, Ct) are internal; U is not overwritten.
/// Assumptions: The Fortran result with a large LDWORK.
/// Reference: Req: SSS-IB01CD, plans/20261218_173616_complete-slicot-port.md
#[allow(clippy::too_many_arguments)]
pub fn ib01cd(
    jobx0: Ib01qdJobx0,
    comuse: Ib01cdComuse,
    job: Ib01qdJob,
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
    c: MatRef<'_, f64>,
    d: MatRef<'_, f64>,
    u: MatRef<'_, f64>,
    y: MatRef<'_, f64>,
    tol: f64,
) -> Result<Ib01cdOut> {
    let withx0 = jobx0 == Ib01qdJobx0::Compute;
    let compbd = comuse == Ib01cdComuse::Compute;
    let usebd = comuse == Ib01cdComuse::Use;
    let withd = job == Ib01qdJob::D;
    let maxdim = (withx0 && usebd) || compbd;
    let maxdia = withx0 || compbd;
    let n = a.nrows();
    let m = u.ncols();
    let l = y.ncols();
    let nsmp = y.nrows();
    let nm = n * m;
    let minsmp = if compbd {
        let ncol = nm + if withx0 { n } else { 0 };
        if withd { ncol + m } else if !withx0 { ncol + 1 } else { ncol }
    } else if withx0 {
        n
    } else {
        0
    };
    if l == 0 {
        return Err(Error::IllegalArgument("L"));
    }
    if nsmp < minsmp {
        return Err(Error::IllegalArgument("NSMP"));
    }
    if maxdia && a.ncols() != n {
        return Err(Error::IllegalArgument("A"));
    }
    if m > 0 && withx0 && usebd && (b.nrows() != n || b.ncols() != m) {
        return Err(Error::IllegalArgument("B"));
    }
    if n > 0 && maxdia && (c.nrows() != l || c.ncols() != n) {
        return Err(Error::IllegalArgument("C"));
    }
    if m > 0 && withx0 && usebd && withd && (d.nrows() != l || d.ncols() != m) {
        return Err(Error::IllegalArgument("D"));
    }
    if m > 0 && maxdim && u.nrows() != nsmp {
        return Err(Error::IllegalArgument("U"));
    }
    if tol > 1.0 {
        return Err(Error::IllegalArgument("TOL"));
    }

    if !maxdia || n.max(m) == 0 {
        let x0 = if usebd || maxdia { Col::zeros(n) } else { Col::zeros(0) };
        let cm = compbd && m > 0 && withd;
        return Ok(Ib01cdOut {
            x0,
            b: if compbd { Some(Mat::zeros(n, m)) } else { None },
            d: if compbd && withd { Some(Mat::zeros(l, m)) } else { None },
            v: if maxdia { Some(Mat::zeros(n, n)) } else { None },
            rcond: 1.0,
            rcondu: if cm { Some(1.0) } else { None },
            iwarn: 0,
        });
    }

    // Schur form At = V' A V, Ct = C V, Bt = V' B (B only when used).
    let mtmp = if usebd { m } else { 0 };
    let mut at = a.to_owned();
    let mut ct = c.to_owned();
    let mut bt = if usebd { b.to_owned() } else { Mat::zeros(n, 0) };
    let mut v = Mat::<f64>::zeros(n, n);
    let (mut wr, mut wi) = (vec![0.0; n], vec![0.0; n]);
    tb01wd(at.as_mut(), bt.as_mut(), ct.as_mut(), v.as_mut(), &mut wr, &mut wi).map_err(|e| match e {
        Error::Computation { .. } => Error::Computation { info: 1, reason: "QR algorithm failed to compute the Schur form of A" },
        e => e,
    })?;
    let mut iwarn = 0;
    if (0..n).any(|i| wr[i].hypot(wi[i]) >= 1.0) {
        iwarn = 6;
    }

    let (xt, b_out, d_out, rcond, rcondu) = if compbd {
        let o = ib01qd(jobx0, job, at.as_ref(), ct.as_ref(), u, y, tol)?;
        iwarn = iwarn.max(o.iwarn);
        let mut bo = Mat::<f64>::zeros(n, m);
        matmul(bo.as_mut(), Accum::Replace, v.as_ref(), o.b.as_ref(), 1.0, Par::Seq);
        (o.x0, Some(bo), o.d, o.rcond, if m > 0 && withd { o.rcondu } else { None })
    } else {
        let jobd = if withd { Ib01rdJob::NonzeroD } else { Ib01rdJob::ZeroD };
        let uu = u.subcols(0, mtmp);
        let dd = if withd && mtmp > 0 { d } else { d.subcols(0, 0) };
        let o = ib01rd(jobd, at.as_ref(), bt.as_ref(), ct.as_ref(), dd, uu, y, tol)?;
        iwarn = iwarn.max(o.iwarn);
        (o.x0, None, None, o.rcond, None)
    };
    let x0 = if withx0 { &v * &xt } else { xt };
    Ok(Ib01cdOut { x0, b: b_out, d: d_out, v: Some(v), rcond, rcondu, iwarn })
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::mat;

    fn sim(a: &Mat<f64>, b: &Mat<f64>, c: &Mat<f64>, d: &Mat<f64>, x0: &[f64], u: &Mat<f64>) -> Mat<f64> {
        let n = a.nrows();
        let mut x = Mat::from_fn(n, 1, |i, _| x0[i]);
        let mut y = Mat::<f64>::zeros(u.nrows(), c.nrows());
        for t in 0..u.nrows() {
            let ut = Mat::from_fn(u.ncols(), 1, |j, _| u[(t, j)]);
            let yt = c * &x + d * &ut;
            for k in 0..c.nrows() {
                y[(t, k)] = yt[(k, 0)];
            }
            x = a * &x + b * &ut;
        }
        y
    }

    #[test]
    fn recovers_b_d_x0() {
        let a = mat![[0.5, 0.2], [-0.1, 0.3]];
        let b = mat![[1.0], [0.5]];
        let c = mat![[1.0, -1.0]];
        let d = mat![[0.25]];
        let u = Mat::from_fn(40, 1, |i, _| ((i * 7 + 3) % 11) as f64 - 5.0);
        let y = sim(&a, &b, &c, &d, &[1.0, -2.0], &u);
        let o = ib01cd(Ib01qdJobx0::Compute, Ib01cdComuse::Compute, Ib01qdJob::D, a.as_ref(), Mat::zeros(0, 0).as_ref(), c.as_ref(), Mat::zeros(0, 0).as_ref(), u.as_ref(), y.as_ref(), 0.0).unwrap();
        assert!((o.b.unwrap() - &b).norm_max() < 1e-9);
        assert!((o.d.unwrap() - &d).norm_max() < 1e-9);
        assert!((o.x0[0] - 1.0).abs() < 1e-9 && (o.x0[1] + 2.0).abs() < 1e-9);
        let o = ib01cd(Ib01qdJobx0::Compute, Ib01cdComuse::Use, Ib01qdJob::D, a.as_ref(), b.as_ref(), c.as_ref(), d.as_ref(), u.as_ref(), y.as_ref(), 0.0).unwrap();
        assert!((o.x0[0] - 1.0).abs() < 1e-9 && (o.x0[1] + 2.0).abs() < 1e-9);
    }

    #[test]
    fn bad_tol() {
        let z = Mat::<f64>::zeros(0, 0);
        let y = Mat::<f64>::zeros(3, 1);
        let e = ib01cd(Ib01qdJobx0::Zero, Ib01cdComuse::No, Ib01qdJob::B, z.as_ref(), z.as_ref(), z.as_ref(), z.as_ref(), Mat::zeros(3, 0).as_ref(), y.as_ref(), 2.0);
        assert!(matches!(e, Err(Error::IllegalArgument("TOL"))));
    }
}
