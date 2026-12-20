//! SB10PD: normalize D12 and D21 of an H2/H-infinity plant and check rank conditions (SSS-SB10PD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::aux::EPS;
use crate::la::dgesvd::{dgesvd_full, dgesvd_values};
use crate::la::level3::dgemm;
use crate::types::Trans;
use faer::{Mat, MatMut, MatRef};

/// Output of [`sb10pd`].
#[derive(Debug, Clone)]
pub struct Sb10pd {
    /// Control transformation matrix TU (`ncon x ncon`).
    pub tu: Mat<f64>,
    /// Measurement transformation matrix TY (`nmeas x nmeas`).
    pub ty: Mat<f64>,
    /// Reciprocal condition numbers of TU and TY.
    pub rcond: [f64; 2],
}

/// Check the SB10-family partition and the shapes of A, B, C, D.
pub(crate) fn check_dims(
    ncon: usize,
    nmeas: usize,
    m: usize,
    np: usize,
) -> Result<(usize, usize, usize, usize)> {
    if ncon > m || ncon > np.saturating_sub(nmeas) {
        return Err(Error::IllegalArgument("NCON"));
    }
    if nmeas > np || nmeas > m - ncon {
        return Err(Error::IllegalArgument("NMEAS"));
    }
    Ok((m - ncon, ncon, np - nmeas, nmeas))
}

/// Purpose: SB10PD transforms B, C, D of the plant so that D12 = [0; I] and
/// D21 = [0 I], returning TU and TY, after checking the rank conditions at w = 0.
/// Rationale: Follows the Fortran step order; SVDs come from faer, so TU, TY and
/// the transformed matrices are determined up to the sign of singular vectors.
/// Assumptions: `a` is `n x n`, `b` is `n x m`, `c` is `np x n`, `d` is `np x m`;
/// `m = m1 + ncon`, `np = np1 + nmeas`. D22 is not referenced. `tol <= 0` means sqrt(EPS).
/// Constraints: INFO = 1..4 map to `Error::Computation` (RCOND is not returned then);
/// INFO = 5 (SVD failure) likewise. The D12 and D21 rank tests fail when RCOND is NaN,
/// which is sigma_min / sigma_max = 0/0 for a zero block: the Fortran tests
/// `RCOND <= TOLL`, so a zero D12 or D21 passed and INFO 3/4 never fired.
/// Reference: Req: SSS-SB10PD, plans/20261218_173616_complete-slicot-port.md
pub fn sb10pd(
    ncon: usize,
    nmeas: usize,
    a: MatRef<'_, f64>,
    mut b: MatMut<'_, f64>,
    mut c: MatMut<'_, f64>,
    mut d: MatMut<'_, f64>,
    tol: f64,
) -> Result<Sb10pd> {
    let n = a.nrows();
    let (m, np) = (b.ncols(), c.nrows());
    if a.ncols() != n || b.nrows() != n || c.ncols() != n || d.nrows() != np || d.ncols() != m {
        return Err(Error::IllegalArgument("A/B/C/D"));
    }
    let (m1, m2, np1, np2) = check_dims(ncon, nmeas, m, np)?;
    let quick = Sb10pd { tu: Mat::zeros(m2, m2), ty: Mat::zeros(np2, np2), rcond: [1.0, 1.0] };
    if n == 0 || m == 0 || np == 0 || m1 == 0 || m2 == 0 || np1 == 0 || np2 == 0 {
        return Ok(quick);
    }
    let (nd1, nd2) = (np1 - m2, m1 - np2);
    let toll = if tol <= 0.0 { EPS.sqrt() } else { tol };
    let svd_fail = Error::Computation { info: 5, reason: "the SVD algorithm did not converge" };

    // [A B2; C1 D12] full column rank.
    let ext = Mat::from_fn(n + np1, n + m2, |i, j| match (i < n, j < n) {
        (true, true) => a[(i, j)],
        (false, true) => c[(i - n, j)],
        (true, false) => b[(i, m1 + j - n)],
        (false, false) => d[(i - n, m1 + j - n)],
    });
    let s = dgesvd_values(ext.as_ref()).ok_or(svd_fail.clone())?;
    if s[n + m2 - 1] / s[0] <= EPS {
        return Err(Error::Computation { info: 1, reason: "[A B2; C1 D12] has not full column rank" });
    }
    // [A B1; C2 D21] full row rank.
    let ext = Mat::from_fn(n + np2, n + m1, |i, j| match (i < n, j < n) {
        (true, true) => a[(i, j)],
        (false, true) => c[(np1 + i - n, j)],
        (true, false) => b[(i, j - n)],
        (false, false) => d[(np1 + i - n, j - n)],
    });
    let s = dgesvd_values(ext.as_ref()).ok_or(svd_fail.clone())?;
    if s[n + np2 - 1] / s[0] <= EPS {
        return Err(Error::Computation { info: 2, reason: "[A B1; C2 D21] has not full row rank" });
    }

    // D12 = U12 S12 V12'.
    let r = dgesvd_full(d.as_ref().submatrix(0, m1, np1, m2)).ok_or(svd_fail.clone())?;
    let rc1 = r.s[m2 - 1] / r.s[0];
    // Rationale: `!(rc > toll)` also rejects NaN from a zero block.
    // Reference: Req: SSS-SB10PD
    if !(rc1 > toll) {
        return Err(Error::Computation { info: 3, reason: "D12 has not full column rank" });
    }
    // Q12 = [U12(:, m2..) U12(:, ..m2)].
    let q12 = Mat::from_fn(np1, np1, |i, j| if j < nd1 { r.u[(i, m2 + j)] } else { r.u[(i, j - nd1)] });
    let tu = Mat::from_fn(m2, m2, |i, j| r.vt[(j, i)] / r.s[j]);
    let mut t = Mat::<f64>::zeros(np1, n);
    dgemm(Trans::Yes, Trans::No, 1.0, q12.as_ref(), c.as_ref().subrows(0, np1), 0.0, t.as_mut());
    c.as_mut().subrows_mut(0, np1).copy_from(&t);
    let mut t = Mat::<f64>::zeros(np1, m1);
    dgemm(Trans::Yes, Trans::No, 1.0, q12.as_ref(), d.as_ref().submatrix(0, 0, np1, m1), 0.0, t.as_mut());
    d.as_mut().submatrix_mut(0, 0, np1, m1).copy_from(&t);
    // Store Q12 parts in the D12 area as the Fortran does (no useful information).
    if nd1 > 0 {
        d.as_mut().submatrix_mut(0, m1, np1, m2).copy_from(q12.as_ref().subcols(nd1, m2));
    }

    // D21 = U21 S21 V21'.
    let r = dgesvd_full(d.as_ref().submatrix(np1, 0, np2, m1)).ok_or(svd_fail)?;
    let rc2 = r.s[np2 - 1] / r.s[0];
    if !(rc2 > toll) {
        return Err(Error::Computation { info: 4, reason: "D21 has not full row rank" });
    }
    // Q21 = [V21'(np2.., :); V21'(..np2, :)].
    let q21 = Mat::from_fn(m1, m1, |i, j| if i < nd2 { r.vt[(np2 + i, j)] } else { r.vt[(i - nd2, j)] });
    if nd2 > 0 {
        d.as_mut().submatrix_mut(np1, 0, np2, m1).copy_from(q21.as_ref().subrows(nd2, np2));
    }
    let ty = Mat::from_fn(np2, np2, |i, j| r.u[(j, i)] / r.s[i]);
    let mut t = Mat::<f64>::zeros(n, m1);
    dgemm(Trans::No, Trans::Yes, 1.0, b.as_ref().subcols(0, m1), q21.as_ref(), 0.0, t.as_mut());
    b.as_mut().subcols_mut(0, m1).copy_from(&t);
    let mut t = Mat::<f64>::zeros(np1, m1);
    dgemm(Trans::No, Trans::Yes, 1.0, d.as_ref().submatrix(0, 0, np1, m1), q21.as_ref(), 0.0, t.as_mut());
    d.as_mut().submatrix_mut(0, 0, np1, m1).copy_from(&t);
    let mut t = Mat::<f64>::zeros(n, m2);
    dgemm(Trans::No, Trans::No, 1.0, b.as_ref().subcols(m1, m2), tu.as_ref(), 0.0, t.as_mut());
    b.as_mut().subcols_mut(m1, m2).copy_from(&t);
    let mut t = Mat::<f64>::zeros(np2, n);
    dgemm(Trans::No, Trans::No, 1.0, ty.as_ref(), c.as_ref().subrows(np1, np2), 0.0, t.as_mut());
    c.as_mut().subrows_mut(np1, np2).copy_from(&t);
    Ok(Sb10pd { tu, ty, rcond: [rc1, rc2] })
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::mat;

    fn close(a: MatRef<'_, f64>, b: MatRef<'_, f64>, tol: f64) -> bool {
        (0..a.nrows()).all(|i| (0..a.ncols()).all(|j| (a[(i, j)] - b[(i, j)]).abs() < tol))
    }

    #[test]
    fn normalizes_d12_d21() {
        // n = 2, m = 3 (m1 = 2, m2 = 1), np = 3 (np1 = 2, np2 = 1).
        let a = mat![[-1.0, 2.0], [0.5, -3.0]];
        let b0 = mat![[1.0, 0.2, 1.0], [0.0, 1.0, -2.0]];
        let c0 = mat![[1.0, 0.0], [0.3, 1.0], [2.0, -1.0]];
        let d0 = mat![[0.1, 0.2, 2.0], [0.4, -0.3, 1.0], [3.0, 1.0, 7.0]];
        let (mut b, mut c, mut d) = (b0.clone(), c0.clone(), d0.clone());
        let r = sb10pd(1, 1, a.as_ref(), b.as_mut(), c.as_mut(), d.as_mut(), 0.0).unwrap();
        // Q12' * D12 * TU = [0; I] and TY * D21 * Q21' = [0 I]: check via the
        // invariants Tu' D12' D12 Tu = I and Ty D21 D21' Ty' = I.
        let d12 = d0.as_ref().submatrix(0, 2, 2, 1);
        let g: Mat<f64> = r.tu.transpose() * d12.transpose() * d12 * &r.tu;
        assert!((g[(0, 0)] - 1.0).abs() < 1e-13);
        let d21 = d0.as_ref().submatrix(2, 0, 1, 2);
        let h: Mat<f64> = &r.ty * d21 * d21.transpose() * r.ty.transpose();
        assert!((h[(0, 0)] - 1.0).abs() < 1e-13);
        assert_eq!(r.rcond, [1.0, 1.0]);
        // B2 := B2 * TU and C2 := TY * C2.
        let b2: Mat<f64> = b0.as_ref().subcols(2, 1) * &r.tu;
        assert!(close(b.as_ref().subcols(2, 1), b2.as_ref(), 1e-13));
        let c2: Mat<f64> = &r.ty * c0.as_ref().subrows(2, 1);
        assert!(close(c.as_ref().subrows(2, 1), c2.as_ref(), 1e-13));
        // Orthogonal transforms preserve the Frobenius norm of D11.
        let n0 = d0.as_ref().submatrix(0, 0, 2, 2).norm_l2();
        assert!((d.as_ref().submatrix(0, 0, 2, 2).norm_l2() - n0).abs() < 1e-13);
    }

    #[test]
    fn errors() {
        let a = mat![[-1.0]];
        // m1 = 1, m2 = 2, np1 = 2, np2 = 1; D12 nearly rank deficient.
        let mut b = mat![[1.0, 1.0, 1.0]];
        let mut c = mat![[1.0], [1.0], [1.0]];
        let mut d = mat![[0.0, 1.0, 0.0], [0.0, 0.0, 1e-10], [1.0, 0.0, 0.0]];
        let e = sb10pd(2, 1, a.as_ref(), b.as_mut(), c.as_mut(), d.as_mut(), 0.0).unwrap_err();
        assert_eq!(e, Error::Computation { info: 3, reason: "D12 has not full column rank" });
        let mut b = mat![[1.0, 1.0]];
        let mut c = mat![[1.0], [1.0]];
        let mut d = mat![[0.0, 0.0], [1.0, 0.0]];
        let e = sb10pd(2, 1, a.as_ref(), b.as_mut(), c.as_mut(), d.as_mut(), 0.0).unwrap_err();
        assert_eq!(e, Error::IllegalArgument("NCON"));
        let mut d = mat![[0.0, 1.0], [0.0, 0.0]];
        let mut c = mat![[1.0], [0.0]];
        let mut b = mat![[0.0, 1.0]];
        let e = sb10pd(1, 1, a.as_ref(), b.as_mut(), c.as_mut(), d.as_mut(), 0.0).unwrap_err();
        assert!(matches!(e, Error::Computation { info: 2, .. }));
    }

    #[test]
    fn zero_d12_d21_blocks_are_rank_deficient() {
        // sigma_min / sigma_max of a zero block is 0/0 = NaN, which must not pass.
        let a = mat![[-1.0]];
        let mut b = mat![[1.0, 1.0]];
        let mut c = mat![[1.0], [1.0]];
        let mut d = mat![[0.0, 0.0], [1.0, 0.0]];
        let e = sb10pd(1, 1, a.as_ref(), b.as_mut(), c.as_mut(), d.as_mut(), 0.0).unwrap_err();
        assert_eq!(e, Error::Computation { info: 3, reason: "D12 has not full column rank" });
        let mut b = mat![[1.0, 1.0]];
        let mut c = mat![[1.0], [1.0]];
        let mut d = mat![[0.0, 1.0], [0.0, 0.0]];
        let e = sb10pd(1, 1, a.as_ref(), b.as_mut(), c.as_mut(), d.as_mut(), 0.0).unwrap_err();
        assert_eq!(e, Error::Computation { info: 4, reason: "D21 has not full row rank" });
    }
}
