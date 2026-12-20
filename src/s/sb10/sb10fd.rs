//! SB10FD: H-infinity (sub)optimal n-state controller for a continuous-time system (SSS-SB10FD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::s::sb10::{check_dims, sb10pd, sb10qd, sb10rd};
use faer::{Mat, MatRef};

/// Controller returned by [`sb10fd`].
#[derive(Debug, Clone)]
pub struct Sb10fd {
    /// Controller state matrix AK (n-by-n).
    pub ak: Mat<f64>,
    /// Controller input matrix BK (n-by-nmeas).
    pub bk: Mat<f64>,
    /// Controller output matrix CK (ncon-by-n).
    pub ck: Mat<f64>,
    /// Controller feedthrough DK (ncon-by-nmeas).
    pub dk: Mat<f64>,
    /// RCOND(1..4): control and measurement transformations, X- and Y-Riccati equations.
    pub rcond: [f64; 4],
}

/// Map an SB10QD/SB10RD error to the SB10FD INFO, keeping argument errors.
fn remap(e: Error, f: impl Fn(i32) -> (i32, &'static str)) -> Error {
    match e {
        Error::Computation { info, .. } => {
            let (info, reason) = f(info);
            Error::Computation { info, reason }
        }
        other => other,
    }
}

/// Purpose: Port of SLICOT SB10FD: H-infinity (sub)optimal controller `K = [AK BK; CK DK]`
/// for the continuous-time plant `P = [A B; C D]` and a given `gamma >= 0`.
/// Rationale: SB10PD normalizes D12/D21, SB10QD solves the X/Y Riccati equations,
/// SB10RD forms the controller, in the Fortran order.
/// Assumptions: `a` n-by-n, `b` n-by-m, `c` np-by-n, `d` np-by-m, `m = m1 + ncon`,
/// `np = np1 + nmeas`; `tol <= 0` means `sqrt(eps)` (inside SB10PD).
/// Constraints: Errors (Fortran INFO) 1-5 from SB10PD, 6 not admissible, 7 X-Riccati,
/// 8 Y-Riccati, 9 `Im2 + Tu*D11HAT*Ty*D22` singular.
/// Reference: Req: SSS-SB10FD, plans/20261218_173616_complete-slicot-port.md
#[allow(clippy::too_many_arguments)]
pub fn sb10fd(
    ncon: usize,
    nmeas: usize,
    gamma: f64,
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
    c: MatRef<'_, f64>,
    d: MatRef<'_, f64>,
    tol: f64,
) -> Result<Sb10fd> {
    let n = a.nrows();
    let (m, np) = (b.ncols(), c.nrows());
    let (m1, m2, np1, np2) = check_dims(ncon, nmeas, m, np)?;
    if !(gamma >= 0.0) {
        return Err(Error::IllegalArgument("GAMMA"));
    }
    for (ok, name) in [
        (a.ncols() == n, "A"),
        (b.nrows() == n, "B"),
        (c.ncols() == n, "C"),
        (d.nrows() == np && d.ncols() == m, "D"),
    ] {
        if !ok {
            return Err(Error::IllegalArgument(name));
        }
    }
    let mut out = Sb10fd {
        ak: Mat::zeros(n, n),
        bk: Mat::zeros(n, np2),
        ck: Mat::zeros(m2, n),
        dk: Mat::zeros(m2, np2),
        rcond: [1.0; 4],
    };
    if n == 0 || m == 0 || np == 0 || m1 == 0 || m2 == 0 || np1 == 0 || np2 == 0 {
        return Ok(out);
    }
    let (mut bw, mut cw, mut dw) = (b.to_owned(), c.to_owned(), d.to_owned());
    let p = sb10pd(ncon, nmeas, a, bw.as_mut(), cw.as_mut(), dw.as_mut(), tol)?;
    out.rcond[0] = p.rcond[0];
    out.rcond[1] = p.rcond[1];
    let q = sb10qd(ncon, nmeas, gamma, a, bw.as_ref(), cw.as_ref(), dw.as_ref()).map_err(|e| {
        remap(e, |i| match i {
            1 => (6, "the controller is not admissible (gamma too small)"),
            2 => (7, "the X-Riccati equation was not solved successfully"),
            _ => (8, "the Y-Riccati equation was not solved successfully"),
        })
    })?;
    out.rcond[2] = q.xycond[0];
    out.rcond[3] = q.xycond[1];
    let r = sb10rd(
        ncon,
        nmeas,
        gamma,
        a,
        bw.as_ref(),
        cw.as_ref(),
        dw.as_ref(),
        q.f.as_ref(),
        q.h.as_ref(),
        p.tu.as_ref(),
        p.ty.as_ref(),
        q.x.as_ref(),
        q.y.as_ref(),
    )
    .map_err(|e| {
        remap(e, |i| match i {
            1 => (6, "the controller is not admissible (gamma too small)"),
            _ => (9, "Im2 + Tu*D11HAT*Ty*D22 is singular"),
        })
    })?;
    out.ak = r.ak;
    out.bk = r.bk;
    out.ck = r.ck;
    out.dk = r.dk;
    Ok(out)
}
