//! SB10HD: H2 optimal n-state controller for a continuous-time system (SSS-SB10HD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::aux::EPS;
use crate::s::sb10::{check_dims, sb10ud, sb10vd, sb10wd};
use faer::{Mat, MatRef};

/// Controller returned by [`sb10hd`].
#[derive(Debug, Clone)]
pub struct Sb10hd {
    /// Controller state matrix AK (n-by-n).
    pub ak: Mat<f64>,
    /// Controller input matrix BK (n-by-nmeas).
    pub bk: Mat<f64>,
    /// Controller output matrix CK (ncon-by-n).
    pub ck: Mat<f64>,
    /// Controller feedthrough DK (ncon-by-nmeas), zero.
    pub dk: Mat<f64>,
    /// RCOND(1..4): TU, TY, X-Riccati, Y-Riccati reciprocal condition numbers.
    pub rcond: [f64; 4],
}

/// Purpose: Port of SLICOT SB10HD: H2 optimal controller `K = [AK BK; CK DK]` for the
/// continuous-time plant `P = [A B; C D]` with `m = m1 + ncon`, `np = np1 + nmeas`.
/// Rationale: Same SB10UD -> SB10VD -> SB10WD sequence as the Fortran.
/// Assumptions: `a` n-by-n, `b` n-by-m, `c` np-by-n, `d` np-by-m; D11 is not used.
/// `tol <= 0` means `sqrt(eps)`.
/// Constraints: Errors (Fortran INFO) 1 D12 rank, 2 D21 rank, 3 SVD failure,
/// 4 X-Riccati, 5 Y-Riccati failed. Quick return (zero controller, RCOND = 1) when any
/// dimension is zero. SB10UD uses faer's SVD, so intermediate quantities differ from the
/// Fortran by singular-vector signs; the controller does not.
/// Reference: Req: SSS-SB10HD, plans/20261218_173616_complete-slicot-port.md
pub fn sb10hd(
    ncon: usize,
    nmeas: usize,
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
    c: MatRef<'_, f64>,
    d: MatRef<'_, f64>,
    tol: f64,
) -> Result<Sb10hd> {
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
    if n == 0 || m == 0 || np == 0 || m1 == 0 || m2 == 0 || np1 == 0 || np2 == 0 {
        return Ok(Sb10hd {
            ak: Mat::zeros(n, n),
            bk: Mat::zeros(n, np2),
            ck: Mat::zeros(m2, n),
            dk: Mat::zeros(m2, np2),
            rcond: [1.0; 4],
        });
    }
    let toll = if tol <= 0.0 { EPS.sqrt() } else { tol };
    let (mut bw, mut cw, mut dw) = (b.to_owned(), c.to_owned(), d.to_owned());
    let t = sb10ud(ncon, nmeas, toll, bw.as_mut(), cw.as_mut(), dw.as_mut())?;
    let fh = sb10vd(ncon, nmeas, a, bw.as_ref(), cw.as_ref()).map_err(|e| match e {
        Error::Computation { info, reason } => Error::Computation { info: info + 3, reason },
        e => e,
    })?;
    let k = sb10wd(
        ncon,
        nmeas,
        a,
        bw.as_ref(),
        cw.as_ref(),
        dw.as_ref(),
        fh.f.as_ref(),
        fh.h.as_ref(),
        t.tu.as_ref(),
        t.ty.as_ref(),
    )?;
    Ok(Sb10hd {
        ak: k.ak,
        bk: k.bk,
        ck: k.ck,
        dk: k.dk,
        rcond: [t.rcond[0], t.rcond[1], fh.xycond[0], fh.xycond[1]],
    })
}
