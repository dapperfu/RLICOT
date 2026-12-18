//! SB02MU: Hamiltonian or symplectic matrix of a linear-quadratic problem (SSS-SB02MU).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::aux::EPS;
use crate::la::dgecon::dgecon;
use crate::la::dlange::Norm;
use crate::la::dgetrf::dgetrf;
use crate::la::dgetri::dgetri;
use crate::la::dgetrs::dgetrs;
use crate::la::level3::dgemm;
use crate::types::{Dico, Trans, Uplo};
use faer::{Mat, MatMut, MatRef};

/// Which discrete-time symplectic matrix is built (Fortran HINV).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Hinv {
    /// 'D': matrix (2), `[[A^-1, A^-1 G], [Q A^-1, A' + Q A^-1 G]]`.
    Direct,
    /// 'I': matrix (3), `[[A + G A^-T Q, -G A^-T], [-A^-T Q, A^-T]]`.
    Inverse,
}

/// Full symmetric matrix from its `uplo` triangle.
fn full(uplo: Uplo, s: MatRef<'_, f64>) -> Mat<f64> {
    Mat::from_fn(s.nrows(), s.ncols(), |i, j| {
        if (uplo == Uplo::Upper) == (i <= j) { s[(i, j)] } else { s[(j, i)] }
    })
}

/// SB02MU: build the 2n-by-2n matrix `S`: for `Dico::Continuous` the
/// Hamiltonian `[[A, -G], [-Q, -A']]` (`hinv` not referenced); for
/// `Dico::Discrete` the symplectic matrix selected by `hinv`, in which case
/// `a` is overwritten by `A^-1`. Only the `uplo` triangles of `g` and `q` are
/// read. Returns `S` and, for `Dico::Discrete`, the reciprocal condition
/// number estimate of `A`.
///
/// Errors: `Computation { info: i }` if `U(i,i)` of the LU factor of `A` is
/// zero, `info = n+1` if `A` is numerically singular (rcond < eps).
pub fn sb02mu(
    dico: Dico,
    hinv: Hinv,
    uplo: Uplo,
    mut a: MatMut<'_, f64>,
    g: MatRef<'_, f64>,
    q: MatRef<'_, f64>,
) -> Result<(Mat<f64>, Option<f64>)> {
    let n = a.nrows();
    if a.ncols() != n {
        return Err(Error::IllegalArgument("A"));
    }
    if g.nrows() != n || g.ncols() != n {
        return Err(Error::IllegalArgument("G"));
    }
    if q.nrows() != n || q.ncols() != n {
        return Err(Error::IllegalArgument("Q"));
    }
    let discr = dico == Dico::Discrete;
    let mut s = Mat::<f64>::zeros(2 * n, 2 * n);
    if n == 0 {
        return Ok((s, discr.then_some(1.0)));
    }
    let (gf, qf) = (full(uplo, g), full(uplo, q));
    if !discr {
        s.as_mut().submatrix_mut(0, 0, n, n).copy_from(a.as_ref());
        s.as_mut().submatrix_mut(0, n, n, n).copy_from(-&gf);
        s.as_mut().submatrix_mut(n, 0, n, n).copy_from(-&qf);
        s.as_mut().submatrix_mut(n, n, n, n).copy_from(-a.as_ref().transpose());
        return Ok((s, None));
    }
    let at = a.as_ref().transpose().to_owned();
    let a0 = a.as_ref().to_owned();
    let anorm = (0..n).map(|j| (0..n).map(|i| a[(i, j)].abs()).sum::<f64>()).fold(0.0, f64::max);
    let (ipiv, info) = dgetrf(a.as_mut());
    if let Some(i) = info {
        return Err(Error::Computation { info: i as i32, reason: "A is singular" });
    }
    let rcond = dgecon(Norm::One, a.as_ref(), anorm);
    if rcond < EPS {
        return Err(Error::Computation { info: n as i32 + 1, reason: "A is numerically singular" });
    }
    match hinv {
        Hinv::Direct => {
            // Q A^-1 = (A^-T Q)^T, Q symmetric.
            let mut x = qf.clone();
            dgetrs(Trans::Yes, a.as_ref(), &ipiv, x.as_mut());
            let qai = x.transpose().to_owned();
            let mut s22 = at;
            dgemm(Trans::No, Trans::No, 1.0, qai.as_ref(), gf.as_ref(), 1.0, s22.as_mut());
            let mut y = gf;
            dgetrs(Trans::No, a.as_ref(), &ipiv, y.as_mut());
            dgetri(a.as_mut(), &ipiv);
            s.as_mut().submatrix_mut(0, 0, n, n).copy_from(a.as_ref());
            s.as_mut().submatrix_mut(0, n, n, n).copy_from(&y);
            s.as_mut().submatrix_mut(n, 0, n, n).copy_from(&qai);
            s.as_mut().submatrix_mut(n, n, n, n).copy_from(&s22);
        }
        Hinv::Inverse => {
            // -G A^-T = (-A^-1 G)^T, G symmetric.
            let mut x = -&gf;
            dgetrs(Trans::No, a.as_ref(), &ipiv, x.as_mut());
            let s12 = x.transpose().to_owned();
            let mut s11 = a0;
            let mq = -&qf;
            dgemm(Trans::No, Trans::No, 1.0, s12.as_ref(), mq.as_ref(), 1.0, s11.as_mut());
            let mut y = mq;
            dgetrs(Trans::Yes, a.as_ref(), &ipiv, y.as_mut());
            dgetri(a.as_mut(), &ipiv);
            s.as_mut().submatrix_mut(0, 0, n, n).copy_from(&s11);
            s.as_mut().submatrix_mut(0, n, n, n).copy_from(&s12);
            s.as_mut().submatrix_mut(n, 0, n, n).copy_from(&y);
            s.as_mut().submatrix_mut(n, n, n, n).copy_from(a.as_ref().transpose());
        }
    }
    Ok((s, Some(rcond)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::mat;

    fn data() -> (Mat<f64>, Mat<f64>, Mat<f64>) {
        let a = mat![[2.0, 1.0], [0.5, 3.0]];
        // Only the upper triangles are meaningful; 99 marks unreferenced entries.
        let g = mat![[1.0, 0.5], [99.0, 2.0]];
        let q = mat![[3.0, -1.0], [99.0, 1.0]];
        (a, g, q)
    }

    #[test]
    fn continuous() {
        let (mut a, g, q) = data();
        let (s, rc) = sb02mu(Dico::Continuous, Hinv::Direct, Uplo::Upper, a.as_mut(), g.as_ref(), q.as_ref()).unwrap();
        assert_eq!(rc, None);
        let e = mat![
            [2.0, 1.0, -1.0, -0.5],
            [0.5, 3.0, -0.5, -2.0],
            [-3.0, 1.0, -2.0, -0.5],
            [1.0, -1.0, -1.0, -3.0]
        ];
        assert_eq!(s, e);
    }

    #[test]
    fn discrete_direct_and_inverse() {
        let (a0, g, q) = data();
        let (gf, qf) = (full(Uplo::Upper, g.as_ref()), full(Uplo::Upper, q.as_ref()));
        let mut a = a0.clone();
        let (s2, rc) = sb02mu(Dico::Discrete, Hinv::Direct, Uplo::Upper, a.as_mut(), g.as_ref(), q.as_ref()).unwrap();
        assert!((&a0 * &a - Mat::<f64>::identity(2, 2)).norm_max() < 1e-15);
        let ai = a.clone();
        assert!((s2.as_ref().submatrix(0, 2, 2, 2) - &ai * &gf).norm_max() < 1e-14);
        assert!((s2.as_ref().submatrix(2, 2, 2, 2) - (a0.transpose() + &qf * &ai * &gf)).norm_max() < 1e-14);
        // ||A||_1 = 4, A^-1 = [[3,-1],[-0.5,2]]/5.5, ||A^-1||_1 = 3.5/5.5.
        assert!((rc.unwrap() - 5.5 / 14.0).abs() < 1e-14);
        let mut b = a0.clone();
        let (s3, _) = sb02mu(Dico::Discrete, Hinv::Inverse, Uplo::Lower, b.as_mut(), g.transpose(), q.transpose()).unwrap();
        // S3 = S2^-1.
        assert!((&s2 * &s3 - Mat::<f64>::identity(4, 4)).norm_max() < 1e-13);
    }

    #[test]
    fn singular() {
        let (_, g, q) = data();
        let mut a = mat![[1.0, 2.0], [2.0, 4.0]];
        let r = sb02mu(Dico::Discrete, Hinv::Direct, Uplo::Upper, a.as_mut(), g.as_ref(), q.as_ref());
        assert!(matches!(r, Err(Error::Computation { info: 2, .. })));
    }
}
