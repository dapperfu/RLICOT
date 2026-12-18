//! SB10UD: reduce D12 and D21 to unit diagonal form for H2 synthesis (SSS-SB10UD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::aux::EPS;
use faer::linalg::matmul::matmul;
use faer::{Accum, Mat, MatMut, MatRef, Par};

/// Transformations returned by [`sb10ud`].
#[derive(Debug, Clone)]
pub struct H2Transform {
    /// Control transformation TU (`ncon x ncon`).
    pub tu: Mat<f64>,
    /// Measurement transformation TY (`nmeas x nmeas`).
    pub ty: Mat<f64>,
    /// Reciprocal condition numbers of TU and TY.
    pub rcond: [f64; 2],
}

/// Full SVD `a = U diag(s) V'` with `s` nonincreasing.
fn svd(a: MatRef<'_, f64>) -> Result<(Mat<f64>, Vec<f64>, Mat<f64>)> {
    let s = a.svd().map_err(|_| Error::Computation { info: 3, reason: "SVD did not converge" })?;
    let sv = (0..a.nrows().min(a.ncols())).map(|i| s.S()[i]).collect();
    Ok((s.U().to_owned(), sv, s.V().to_owned()))
}

/// SB10UD: for `P = [A B1 B2; C1 0 D12; C2 D21 D22]`, transform B, C and D so
/// that `D12 = [0; I]` and `D21 = [0 I]`, as needed by the H2 controller
/// formulas.
///
/// `b` is `n x m`, `c` is `np x n`, `d` is `np x m`; `ncon = m2` and
/// `nmeas = np2`. D11 is not referenced. On exit B and C hold the transformed
/// matrices and the trailing `np2 x m2` block of `d` the transformed D22; the
/// D12 and D21 parts of `d` hold no useful information. `tol <= 0` selects
/// `sqrt(EPS)`.
///
/// Errors: `Computation { info: 1 }` if D12 is not of full column rank and
/// `info: 2` if D21 is not of full row rank with respect to `tol`; `info: 3`
/// if the SVD fails. The singular vectors come from faer's SVD, so TU, TY and
/// the transformed matrices agree with the Fortran results up to the sign
/// (and, for repeated singular values, rotation) freedom of the SVD.
pub fn sb10ud(
    ncon: usize,
    nmeas: usize,
    tol: f64,
    mut b: MatMut<'_, f64>,
    mut c: MatMut<'_, f64>,
    mut d: MatMut<'_, f64>,
) -> Result<H2Transform> {
    let n = b.nrows();
    let m = b.ncols();
    let np = c.nrows();
    let (m2, np2) = (ncon, nmeas);
    if ncon > m || m2 > np.saturating_sub(np2) {
        return Err(Error::IllegalArgument("NCON"));
    }
    if nmeas > np || np2 > m - m2 {
        return Err(Error::IllegalArgument("NMEAS"));
    }
    let (m1, np1) = (m - m2, np - np2);
    if c.ncols() != n {
        return Err(Error::IllegalArgument("C"));
    }
    if d.nrows() != np || d.ncols() != m {
        return Err(Error::IllegalArgument("D"));
    }
    if n == 0 || m == 0 || np == 0 || m1 == 0 || m2 == 0 || np1 == 0 || np2 == 0 {
        return Ok(H2Transform { tu: Mat::zeros(m2, m2), ty: Mat::zeros(np2, np2), rcond: [1.0, 1.0] });
    }
    let nd1 = np1 - m2;
    let nd2 = m1 - np2;
    let toll = if tol <= 0.0 { EPS.sqrt() } else { tol };

    // D12 = U12 S12 V12'; TU = V12 inv(S12); Q12 = [U12(:, m2..) U12(:, ..m2)].
    let (u12, s12, v12) = svd(d.as_ref().submatrix(0, m1, np1, m2))?;
    let rc1 = s12[m2 - 1] / s12[0];
    if !(rc1 > toll) {
        return Err(Error::Computation { info: 1, reason: "D12 is not of full column rank" });
    }
    let tu = Mat::from_fn(m2, m2, |i, j| v12[(i, j)] / s12[j]);
    let q12 = Mat::from_fn(np1, np1, |i, j| if j < nd1 { u12[(i, m2 + j)] } else { u12[(i, j - nd1)] });
    let c1 = c.as_ref().subrows(0, np1).to_owned();
    matmul(c.as_mut().subrows_mut(0, np1), Accum::Replace, q12.transpose(), c1.as_ref(), 1.0, Par::Seq);

    // D21 = U21 S21 V21'; TY = inv(S21) U21'; Q21 = [V21'(np2.., :); V21'(..np2, :)].
    let (u21, s21, v21) = svd(d.as_ref().submatrix(np1, 0, np2, m1))?;
    let rc2 = s21[np2 - 1] / s21[0];
    if !(rc2 > toll) {
        return Err(Error::Computation { info: 2, reason: "D21 is not of full row rank" });
    }
    let ty = Mat::from_fn(np2, np2, |i, j| u21[(j, i)] / s21[i]);
    // Q21(i, j) = V21'(row, j) = V21(j, row).
    let q21 = Mat::from_fn(m1, m1, |i, j| if i < nd2 { v21[(j, np2 + i)] } else { v21[(j, i - nd2)] });

    // B1 := B1*Q21', B2 := B2*TU.
    let b1 = b.as_ref().subcols(0, m1).to_owned();
    matmul(b.as_mut().subcols_mut(0, m1), Accum::Replace, b1.as_ref(), q21.transpose(), 1.0, Par::Seq);
    let b2 = b.as_ref().subcols(m1, m2).to_owned();
    matmul(b.as_mut().subcols_mut(m1, m2), Accum::Replace, b2.as_ref(), tu.as_ref(), 1.0, Par::Seq);
    // C2 := TY*C2.
    let c2 = c.as_ref().subrows(np1, np2).to_owned();
    matmul(c.as_mut().subrows_mut(np1, np2), Accum::Replace, ty.as_ref(), c2.as_ref(), 1.0, Par::Seq);
    // D22 := TY*D22*TU.
    let tyd = ty.as_ref() * d.as_ref().submatrix(np1, m1, np2, m2);
    matmul(d.as_mut().submatrix_mut(np1, m1, np2, m2), Accum::Replace, tyd.as_ref(), tu.as_ref(), 1.0, Par::Seq);

    Ok(H2Transform { tu, ty, rcond: [rc1, rc2] })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn m(r: usize, c: usize, s: f64) -> Mat<f64> {
        Mat::from_fn(r, c, |i, j| ((i * 7 + j * 3 + 1) as f64 * s).sin())
    }

    #[test]
    fn unit_diagonal_form() {
        let (n, mm, np, ncon, nmeas) = (3, 5, 5, 2, 2);
        let (b0, c0, d0) = (m(n, mm, 0.5), m(np, n, 0.7), m(np, mm, 1.1));
        let (mut b, mut c, mut d) = (b0.clone(), c0.clone(), d0.clone());
        let t = sb10ud(ncon, nmeas, 0.0, b.as_mut(), c.as_mut(), d.as_mut()).unwrap();
        let (m1, np1) = (3, 3);
        // Transformed D12 = Q12' D12 TU = [0; I] and D21 = TY D21 Q21' = [0 I]:
        // check via the transformed B2, C2 and D22 and the unit-form identities.
        let d12 = d0.submatrix(0, m1, np1, ncon);
        let d21 = d0.submatrix(np1, 0, nmeas, m1);
        let g = d12 * &t.tu;
        let gtg = g.transpose() * &g;
        assert!((&gtg - Mat::<f64>::identity(ncon, ncon)).norm_max() < 1e-12);
        let h = &t.ty * d21;
        let hht = &h * h.transpose();
        assert!((&hht - Mat::<f64>::identity(nmeas, nmeas)).norm_max() < 1e-12);
        let b2 = b0.subcols(m1, ncon) * &t.tu;
        assert!((b.subcols(m1, ncon) - &b2).norm_max() < 1e-12);
        let c2 = &t.ty * c0.subrows(np1, nmeas);
        assert!((c.subrows(np1, nmeas) - &c2).norm_max() < 1e-12);
        let d22 = &t.ty * d0.submatrix(np1, m1, nmeas, ncon) * &t.tu;
        assert!((d.submatrix(np1, m1, nmeas, ncon) - &d22).norm_max() < 1e-12);
        // Orthogonal transformations preserve the norms of B1 and C1.
        assert!((b.subcols(0, m1).norm_l2() - b0.subcols(0, m1).norm_l2()).abs() < 1e-12);
        assert!((c.subrows(0, np1).norm_l2() - c0.subrows(0, np1).norm_l2()).abs() < 1e-12);
        assert!(t.rcond[0] > 0.0 && t.rcond[0] <= 1.0 && t.rcond[1] > 0.0 && t.rcond[1] <= 1.0);
    }

    #[test]
    fn rank_deficient_d12() {
        let mut b = Mat::<f64>::zeros(2, 4);
        let mut c = Mat::<f64>::zeros(4, 2);
        let mut d = Mat::<f64>::from_fn(4, 4, |i, j| if i == j { 1.0 } else { 0.0 });
        d[(0, 2)] = 0.0;
        d[(1, 3)] = 0.0;
        // D12 = D(0..2, 2..4) = 0.
        let r = sb10ud(2, 2, 0.0, b.as_mut(), c.as_mut(), d.as_mut());
        assert!(matches!(r, Err(Error::Computation { info: 1, .. })));
    }
}
