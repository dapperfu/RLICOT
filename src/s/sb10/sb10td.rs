//! SB10TD: H2 optimal discrete-time controller from the normalized-system controller (SSS-SB10TD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::aux::EPS;
use crate::la::dgecon::dgecon;
use crate::la::dlange::{dlange, Norm};
use crate::la::dgetrf::dgetrf;
use crate::la::dgetrs::dgetrs;
use crate::la::level3::dgemm;
use crate::s::sb10::check_dims;
use crate::types::Trans;
use faer::{Mat, MatMut, MatRef};

/// Purpose: SB10TD converts the controller AK, BK, CK, DK of the normalized
/// system (SB10SD) into the controller of the original system, using TU, TY (SB10PD).
/// Rationale: Same sequence of products and LU solves as the Fortran, so RCOND is
/// LAPACK's DGECON estimate.
/// Assumptions: `d` is `np x m` (only D22 is read), `tu` is `ncon x ncon`, `ty` is
/// `nmeas x nmeas`, `ak` is `n x n`, `bk` is `n x nmeas`, `ck` is `ncon x n`,
/// `dk` is `ncon x nmeas`. `tol <= 0` means sqrt(EPS). Returns RCOND of Im2 + DKHAT*D22.
/// Constraints: INFO = 1 maps to `Error::Computation`.
/// Reference: Req: SSS-SB10TD, plans/20261218_173616_complete-slicot-port.md
#[allow(clippy::too_many_arguments)]
pub fn sb10td(
    ncon: usize,
    nmeas: usize,
    d: MatRef<'_, f64>,
    tu: MatRef<'_, f64>,
    ty: MatRef<'_, f64>,
    mut ak: MatMut<'_, f64>,
    mut bk: MatMut<'_, f64>,
    mut ck: MatMut<'_, f64>,
    mut dk: MatMut<'_, f64>,
    tol: f64,
) -> Result<f64> {
    let n = ak.nrows();
    let (np, m) = (d.nrows(), d.ncols());
    let (m1, m2, np1, np2) = check_dims(ncon, nmeas, m, np)?;
    if tu.nrows() != m2 || tu.ncols() != m2 {
        return Err(Error::IllegalArgument("TU"));
    }
    if ty.nrows() != np2 || ty.ncols() != np2 {
        return Err(Error::IllegalArgument("TY"));
    }
    if ak.ncols() != n {
        return Err(Error::IllegalArgument("AK"));
    }
    if bk.nrows() != n || bk.ncols() != np2 {
        return Err(Error::IllegalArgument("BK"));
    }
    if ck.nrows() != m2 || ck.ncols() != n {
        return Err(Error::IllegalArgument("CK"));
    }
    if dk.nrows() != m2 || dk.ncols() != np2 {
        return Err(Error::IllegalArgument("DK"));
    }
    if n == 0 || m == 0 || np == 0 || m1 == 0 || m2 == 0 || np1 == 0 || np2 == 0 {
        return Ok(1.0);
    }
    let toll = if tol <= 0.0 { EPS.sqrt() } else { tol };
    let d22 = d.submatrix(np1, m1, np2, m2);

    let mut t = Mat::<f64>::zeros(n, np2);
    dgemm(Trans::No, Trans::No, 1.0, bk.as_ref(), ty, 0.0, t.as_mut());
    bk.copy_from(&t);
    let mut t = Mat::<f64>::zeros(m2, n);
    dgemm(Trans::No, Trans::No, 1.0, tu, ck.as_ref(), 0.0, t.as_mut());
    ck.copy_from(&t);
    let mut t = Mat::<f64>::zeros(m2, np2);
    dgemm(Trans::No, Trans::No, 1.0, tu, dk.as_ref(), 0.0, t.as_mut());
    dgemm(Trans::No, Trans::No, 1.0, t.as_ref(), ty, 0.0, dk.as_mut());

    let mut p = Mat::<f64>::identity(m2, m2);
    dgemm(Trans::No, Trans::No, 1.0, dk.as_ref(), d22, 1.0, p.as_mut());
    let anorm = dlange(Norm::One, p.as_ref());
    let (ipiv, info) = dgetrf(p.as_mut());
    let singular = Error::Computation { info: 1, reason: "Im2 + DKHAT*D22 is singular or ill-conditioned" };
    if info.is_some() {
        return Err(singular);
    }
    let rcond = dgecon(Norm::One, p.as_ref(), anorm);
    if rcond < toll {
        return Err(singular);
    }
    dgetrs(Trans::No, p.as_ref(), &ipiv, ck.as_mut());
    dgetrs(Trans::No, p.as_ref(), &ipiv, dk.as_mut());
    let mut w = Mat::<f64>::zeros(n, m2);
    dgemm(Trans::No, Trans::No, 1.0, bk.as_ref(), d22, 0.0, w.as_mut());
    dgemm(Trans::No, Trans::No, -1.0, w.as_ref(), ck.as_ref(), 1.0, ak.as_mut());
    dgemm(Trans::No, Trans::No, -1.0, w.as_ref(), dk.as_ref(), 1.0, bk.as_mut());
    Ok(rcond)
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::mat;

    #[test]
    fn controller() {
        // n = 2, m = 2 (m1 = m2 = 1), np = 2 (np1 = np2 = 1).
        let d = mat![[0.0, 1.0], [1.0, 0.5]];
        let (tu, ty) = (mat![[2.0]], mat![[0.5]]);
        let ak0 = mat![[1.0, 2.0], [3.0, 4.0]];
        let bk0 = mat![[1.0], [-1.0]];
        let ck0 = mat![[0.5, 1.0]];
        let dk0 = mat![[2.0]];
        let (mut ak, mut bk, mut ck, mut dk) = (ak0.clone(), bk0.clone(), ck0.clone(), dk0.clone());
        let rcond = sb10td(1, 1, d.as_ref(), tu.as_ref(), ty.as_ref(), ak.as_mut(), bk.as_mut(), ck.as_mut(), dk.as_mut(), 0.0).unwrap();
        // DKHAT = 2*2*0.5 = 2, P = 1 + 2*0.5 = 2.
        assert_eq!(rcond, 1.0);
        assert_eq!(dk[(0, 0)], 1.0);
        assert_eq!((ck[(0, 0)], ck[(0, 1)]), (0.5, 1.0));
        // BKHAT = bk0*0.5, W = BKHAT*0.5; AK = AK0 - W*CK; BK = BKHAT - W*DK.
        assert_eq!((bk[(0, 0)], bk[(1, 0)]), (0.5 - 0.25, -0.5 + 0.25));
        assert_eq!(ak[(0, 0)], 1.0 - 0.25 * 0.5);
        assert_eq!(ak[(1, 1)], 4.0 + 0.25 * 1.0);
        let d = mat![[0.0, 1.0], [1.0, -0.5]];
        let (mut ak, mut bk, mut ck, mut dk) = (ak0.clone(), bk0.clone(), ck0.clone(), dk0.clone());
        let e = sb10td(1, 1, d.as_ref(), tu.as_ref(), ty.as_ref(), ak.as_mut(), bk.as_mut(), ck.as_mut(), dk.as_mut(), 0.0);
        assert!(matches!(e, Err(Error::Computation { info: 1, .. })));
        let e = sb10td(1, 2, d.as_ref(), tu.as_ref(), ty.as_ref(), ak.as_mut(), bk.as_mut(), ck.as_mut(), dk.as_mut(), 0.0);
        assert_eq!(e, Err(Error::IllegalArgument("NCON"))); // NP1 = 0 < NCON, checked first as in Fortran
    }
}
