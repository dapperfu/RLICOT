//! SB10ED: H2 optimal state controller for a discrete-time system (SSS-SB10ED).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::aux::EPS;
use crate::s::sb10::{check_dims, sb10pd, sb10sd, sb10td};
use faer::{Mat, MatRef};

/// Controller returned by [`sb10ed`].
#[derive(Debug, Clone)]
pub struct Sb10ed {
    /// Controller state matrix AK (n-by-n).
    pub ak: Mat<f64>,
    /// Controller input matrix BK (n-by-nmeas).
    pub bk: Mat<f64>,
    /// Controller output matrix CK (ncon-by-n).
    pub ck: Mat<f64>,
    /// Controller feedthrough DK (ncon-by-nmeas).
    pub dk: Mat<f64>,
    /// RCOND(1..7) as documented for the Fortran routine.
    pub rcond: [f64; 7],
}

/// Purpose: Port of SLICOT SB10ED: H2 optimal controller `K = [AK BK; CK DK]` for the
/// discrete-time plant `P = [A B; C D]`, via SB10PD (normalization), SB10SD (normalized
/// controller) and SB10TD (back transformation).
/// Rationale: Same call sequence as the Fortran; the callees work on copies of B, C, D.
/// Assumptions: `a` n-by-n, `b` n-by-m, `c` np-by-n, `d` np-by-m, `m = m1 + ncon`,
/// `np = np1 + nmeas`; `tol <= 0` means sqrt(eps).
/// Constraints: Errors (Fortran INFO) 1-5 from SB10PD, 6-9 from SB10SD (its INFO + 5),
/// 10 `Im2 + DKHAT*D22` singular. Quick return (zero controller, RCOND = 1) when any
/// dimension is zero.
/// Reference: Req: SSS-SB10ED, plans/20261218_173616_complete-slicot-port.md
#[allow(clippy::too_many_arguments)]
pub fn sb10ed(
    ncon: usize,
    nmeas: usize,
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
    c: MatRef<'_, f64>,
    d: MatRef<'_, f64>,
    tol: f64,
) -> Result<Sb10ed> {
    let n = a.nrows();
    let (m, np) = (b.ncols(), c.nrows());
    let (m1, m2, np1, np2) = check_dims(ncon, nmeas, m, np)?;
    if a.ncols() != n {
        return Err(Error::IllegalArgument("A"));
    }
    if b.nrows() != n {
        return Err(Error::IllegalArgument("B"));
    }
    if c.ncols() != n {
        return Err(Error::IllegalArgument("C"));
    }
    if d.nrows() != np || d.ncols() != m {
        return Err(Error::IllegalArgument("D"));
    }
    let mut out = Sb10ed {
        ak: Mat::zeros(n, n),
        bk: Mat::zeros(n, np2),
        ck: Mat::zeros(m2, n),
        dk: Mat::zeros(m2, np2),
        rcond: [1.0; 7],
    };
    if n == 0 || m == 0 || np == 0 || m1 == 0 || m2 == 0 || np1 == 0 || np2 == 0 {
        return Ok(out);
    }
    let toll = if tol <= 0.0 { EPS.sqrt() } else { tol };
    let (mut bw, mut cw, mut dw) = (b.to_owned(), c.to_owned(), d.to_owned());
    let p = sb10pd(ncon, nmeas, a, bw.as_mut(), cw.as_mut(), dw.as_mut(), toll)?;
    out.rcond[0] = p.rcond[0];
    out.rcond[1] = p.rcond[1];
    let s = sb10sd(ncon, nmeas, a, bw.as_ref(), cw.as_ref(), dw.as_ref(), toll).map_err(|e| match e {
        Error::Computation { info, reason } => Error::Computation { info: info + 5, reason },
        e => e,
    })?;
    out.rcond[2..6].copy_from_slice(&s.rcond);
    let (mut ak, mut bk, mut ck, mut dk) = (s.ak, s.bk, s.ck, s.dk);
    out.rcond[6] = sb10td(
        ncon,
        nmeas,
        dw.as_ref(),
        p.tu.as_ref(),
        p.ty.as_ref(),
        ak.as_mut(),
        bk.as_mut(),
        ck.as_mut(),
        dk.as_mut(),
        toll,
    )
    .map_err(|e| match e {
        Error::Computation { reason, .. } => Error::Computation { info: 10, reason },
        e => e,
    })?;
    (out.ak, out.bk, out.ck, out.dk) = (ak, bk, ck, dk);
    Ok(out)
}
