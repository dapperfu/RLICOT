//! MB05MD: matrix exponential exp(A*delta) for a diagonalizable A via its
//! eigenvalues and eigenvectors (SSS-MB05MD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::dtrcon::dtrcon;
use crate::la::dlange::Norm;
use crate::la::dtrsm::dtrsm;
use crate::la::level3::{dgemm, dtrmm};
use crate::m::mb05::mb05my::{mb05my, Mb05myBalance};
use crate::types::{Diag, Side, Trans, Uplo};
use faer::{Mat, MatMut};

/// Output of [`mb05md`].
#[derive(Debug, Clone, PartialEq)]
pub struct Mb05md {
    /// Real parts of the eigenvalues of A.
    pub valr: Vec<f64>,
    /// Imaginary parts (complex pairs consecutive, positive part first).
    pub vali: Vec<f64>,
    /// Reciprocal 1-norm condition number of the triangular eigenvector matrix (Fortran DWORK(2)).
    pub rcond: f64,
}

/// MB05MD: overwrite square `a` with exp(A*delta) = V exp(Lambda*delta) inv(V).
/// On exit `v` holds the (real) eigenvector matrix V of A and `y` holds
/// exp(Lambda*delta) inv(V), so that `a = v * y`.
///
/// Purpose: Port of SLICOT MB05MD.
/// Rationale: Faithful port: MB05MY (Schur form, eigenvectors of T), DTRCON,
/// DTRMM/DTRSM back-transformation, then the block-diagonal exponential.
/// Assumptions: A is diagonalizable; `v` and `y` are n x n.
/// Constraints: Errors are `Computation { info }` with `info` in 1..=n when
/// the QR algorithm failed (MB05MY), `n + 1` when the eigenvector matrix of
/// the Schur form is singular, `n + 2` when it is numerically singular
/// (rcond < eps), i.e. A is defective.
/// Reference: Req: SSS-MB05MD, plans/20261218_173616_complete-slicot-port.md
pub fn mb05md(balanc: Mb05myBalance, delta: f64, mut a: MatMut<'_, f64>, mut v: MatMut<'_, f64>, mut y: MatMut<'_, f64>) -> Result<Mb05md> {
    let n = a.nrows();
    if a.ncols() != n {
        return Err(Error::IllegalArgument("A"));
    }
    if v.nrows() != n || v.ncols() != n {
        return Err(Error::IllegalArgument("V"));
    }
    if y.nrows() != n || y.ncols() != n {
        return Err(Error::IllegalArgument("Y"));
    }
    if n == 0 {
        return Ok(Mb05md { valr: vec![], vali: vec![], rcond: 1.0 });
    }
    let scale = balanc == Mb05myBalance::Scale;
    // Schur form T = Y' A Y, eigenvectors of T in V.
    let my = mb05my(balanc, a.as_mut(), v.as_mut(), y.as_mut())?;
    let (valr, vali, d) = (my.wr, my.wi, my.scale);
    for i in 0..n {
        if v[(i, i)] == 0.0 {
            return Err(Error::Computation { info: n as i32 + 1, reason: "the eigenvector matrix is singular (A is defective)" });
        }
    }
    let rcond = dtrcon(Norm::One, Uplo::Upper, Diag::NonUnit, v.as_ref());
    if rcond < crate::la::aux::EPS {
        return Err(Error::Computation { info: n as i32 + 2, reason: "the eigenvector matrix is nearly singular (A is defective)" });
    }
    // Eigenvectors of A: A := D Y V.
    a.copy_from(y.as_ref());
    dtrmm(Side::Right, Uplo::Upper, Trans::No, Diag::NonUnit, 1.0, v.as_ref(), a.as_mut());
    if scale {
        // DGEBAK('S', 'R', N, 1, N, ...): scale the rows.
        for i in 0..n {
            for j in 0..n {
                a[(i, j)] *= d[i];
            }
        }
    }
    // Y := inv(V) Y' inv(D).
    for i in 1..n {
        for k in 0..i {
            let t = y[(i, k)];
            y[(i, k)] = y[(k, i)];
            y[(k, i)] = t;
        }
    }
    dtrsm(Side::Left, Uplo::Upper, Trans::No, Diag::NonUnit, 1.0, v.as_ref(), y.as_mut());
    if scale {
        for i in 0..n {
            let t = 1.0 / d[i];
            for k in 0..n {
                y[(k, i)] *= t;
            }
        }
    }
    v.copy_from(a.as_ref());
    // Y := exp(Lambda*delta) Y, one real or 2x2 block row at a time.
    let mut i = 0;
    while i < n {
        if vali[i] == 0.0 {
            let t = (valr[i] * delta).exp();
            for k in 0..n {
                y[(i, k)] *= t;
            }
            i += 1;
        } else {
            let tr = valr[i] * delta;
            let ti = vali[i] * delta;
            let c = ti.cos() * tr.exp();
            let s = ti.sin() * tr.exp();
            let tmp = faer::mat![[c, s], [-s, c]];
            let w: Mat<f64> = y.as_ref().subrows(i, 2).to_owned();
            dgemm(Trans::No, Trans::No, 1.0, tmp.as_ref(), w.as_ref(), 0.0, y.as_mut().subrows_mut(i, 2));
            i += 2;
        }
    }
    dgemm(Trans::No, Trans::No, 1.0, v.as_ref(), y.as_ref(), 0.0, a.as_mut());
    Ok(Mb05md { valr, vali, rcond })
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::mat;

    #[test]
    fn diagonal_matrix() {
        let mut a = mat![[1.0, 0.0], [0.0, -2.0]];
        let mut v = Mat::<f64>::zeros(2, 2);
        let mut y = Mat::<f64>::zeros(2, 2);
        mb05md(Mb05myBalance::None, 0.5, a.as_mut(), v.as_mut(), y.as_mut()).unwrap();
        assert!((a[(0, 0)] - 0.5f64.exp()).abs() < 1e-14);
        assert!((a[(1, 1)] - (-1.0f64).exp()).abs() < 1e-14);
        assert!(a[(0, 1)].abs() < 1e-14 && a[(1, 0)].abs() < 1e-14);
    }

    #[test]
    fn defective_rejected() {
        let mut a = mat![[1.0, 1.0], [0.0, 1.0]];
        let mut v = Mat::<f64>::zeros(2, 2);
        let mut y = Mat::<f64>::zeros(2, 2);
        let r = mb05md(Mb05myBalance::None, 1.0, a.as_mut(), v.as_mut(), y.as_mut());
        assert!(matches!(r, Err(Error::Computation { info: 3 | 4, .. })));
    }
}
