//! SB10JD: descriptor system to regular state-space form (SSS-SB10JD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::aux::EPS;
use crate::la::dgesvd::dgesvd;
use crate::la::level3::dgemm;
use crate::types::Trans;
use faer::{Mat, MatMut, MatRef};

/// SB10JD: convert `E dx/dt = A x + B u, y = C x + D u` into
/// `dx/dt = Ad x + Bd u, y = Cd x + Dd u` (Chiang and Safonov).
///
/// On exit the leading NSYS-by-NSYS part of `a`, NSYS rows of `b`, NSYS
/// columns of `c` and all of `d` hold Ad, Bd, Cd, Dd; NSYS is returned.
/// `e` is not modified. When E has no singular value above sqrt(eps), A is
/// set to -I/eps, B and C to zero and NSYS = N. INFO = 1 when an SVD fails.
pub fn sb10jd(
    mut a: MatMut<'_, f64>,
    mut b: MatMut<'_, f64>,
    mut c: MatMut<'_, f64>,
    mut d: MatMut<'_, f64>,
    e: MatRef<'_, f64>,
) -> Result<usize> {
    let n = a.nrows();
    let (m, np) = (b.ncols(), c.nrows());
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
    if e.nrows() != n || e.ncols() != n {
        return Err(Error::IllegalArgument("E"));
    }
    if n == 0 {
        return Ok(0);
    }
    let tol = EPS.sqrt();
    let (s, u, v) = dgesvd(e)?;
    let ns1 = (0..n).filter(|&i| s[i] > tol).count();
    if ns1 == 0 {
        for j in 0..n {
            for i in 0..n {
                a[(i, j)] = if i == j { -1.0 / EPS } else { 0.0 };
            }
        }
        b.fill(0.0);
        c.fill(0.0);
        return Ok(n);
    }
    // A := U^T A V, B := U^T B, C := C V.
    let mut w = Mat::<f64>::zeros(n, n);
    dgemm(Trans::Yes, Trans::No, 1.0, u.as_ref(), a.as_ref(), 0.0, w.as_mut());
    dgemm(Trans::No, Trans::No, 1.0, w.as_ref(), v.as_ref(), 0.0, a.as_mut());
    let bw = b.to_owned();
    dgemm(Trans::Yes, Trans::No, 1.0, u.as_ref(), bw.as_ref(), 0.0, b.as_mut());
    let cw = c.to_owned();
    dgemm(Trans::No, Trans::No, 1.0, cw.as_ref(), v.as_ref(), 0.0, c.as_mut());

    let k = n - ns1;
    if k > 0 {
        let (sa, ua, va) = dgesvd(a.as_ref().submatrix(ns1, ns1, k, k))?;
        // A12 V2, CC2 = C2 V2, A21 = U2^T A21, BB2 = U2^T B2.
        let mut a12 = Mat::<f64>::zeros(ns1, k);
        dgemm(Trans::No, Trans::No, 1.0, a.as_ref().submatrix(0, ns1, ns1, k), va.as_ref(), 0.0, a12.as_mut());
        let mut c2 = Mat::<f64>::zeros(np, k);
        dgemm(Trans::No, Trans::No, 1.0, c.as_ref().submatrix(0, ns1, np, k), va.as_ref(), 0.0, c2.as_mut());
        let mut a21 = Mat::<f64>::zeros(k, ns1);
        dgemm(Trans::Yes, Trans::No, 1.0, ua.as_ref(), a.as_ref().submatrix(ns1, 0, k, ns1), 0.0, a21.as_mut());
        let mut b2 = Mat::<f64>::zeros(k, m);
        dgemm(Trans::Yes, Trans::No, 1.0, ua.as_ref(), b.as_ref().submatrix(ns1, 0, k, m), 0.0, b2.as_mut());
        // Multiply by the pseudo-inverse of diag(sa): singular values <= tol are dropped.
        for j in 0..k {
            let scale = if sa[j] > tol { 1.0 / sa[j] } else { 0.0 };
            for i in 0..ns1 {
                a12[(i, j)] *= scale;
            }
            for i in 0..np {
                c2[(i, j)] *= scale;
            }
        }
        dgemm(Trans::No, Trans::No, -1.0, a12.as_ref(), a21.as_ref(), 1.0, a.as_mut().submatrix_mut(0, 0, ns1, ns1));
        dgemm(Trans::No, Trans::No, -1.0, a12.as_ref(), b2.as_ref(), 1.0, b.as_mut().submatrix_mut(0, 0, ns1, m));
        dgemm(Trans::No, Trans::No, -1.0, c2.as_ref(), a21.as_ref(), 1.0, c.as_mut().submatrix_mut(0, 0, np, ns1));
        dgemm(Trans::No, Trans::No, -1.0, c2.as_ref(), b2.as_ref(), 1.0, d.as_mut());
    }
    for i in 0..ns1 {
        let scale = 1.0 / s[i].sqrt();
        for j in 0..ns1 {
            a[(i, j)] *= scale;
            a[(j, i)] *= scale;
        }
        for j in 0..m {
            b[(i, j)] *= scale;
        }
        for j in 0..np {
            c[(j, i)] *= scale;
        }
    }
    Ok(ns1)
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::mat;

    #[test]
    fn regular_e_gives_e_inverse_system() {
        // E = diag(2, 0.5): Ad has the eigenvalues of E^{-1} A and the same transfer function.
        let mut a = mat![[1.0, 0.0], [0.0, -3.0]];
        let mut b = mat![[1.0], [1.0]];
        let mut c = mat![[1.0, 1.0]];
        let mut d = mat![[0.0]];
        let e = mat![[2.0, 0.0], [0.0, 0.5]];
        let nsys = sb10jd(a.as_mut(), b.as_mut(), c.as_mut(), d.as_mut(), e.as_ref()).unwrap();
        assert_eq!(nsys, 2);
        // Markov parameter C B equals C E^{-1} B = 0.5 + 2.
        let cb = c[(0, 0)] * b[(0, 0)] + c[(0, 1)] * b[(1, 0)];
        assert!((cb - 2.5).abs() < 1e-13);
        let tr = a[(0, 0)] + a[(1, 1)];
        assert!((tr - (0.5 - 6.0)).abs() < 1e-13);
    }

    #[test]
    fn singular_e_eliminates_algebraic_part() {
        // x2 = -(u)/a22 algebraic: E = diag(1,0), A = diag(-1, 2), B = [1;1], C = [1 1].
        let mut a = mat![[-1.0, 0.0], [0.0, 2.0]];
        let mut b = mat![[1.0], [1.0]];
        let mut c = mat![[1.0, 1.0]];
        let mut d = mat![[0.0]];
        let e = mat![[1.0, 0.0], [0.0, 0.0]];
        let nsys = sb10jd(a.as_mut(), b.as_mut(), c.as_mut(), d.as_mut(), e.as_ref()).unwrap();
        assert_eq!(nsys, 1);
        assert!((a[(0, 0)] + 1.0).abs() < 1e-13);
        assert!((c[(0, 0)] * b[(0, 0)] - 1.0).abs() < 1e-13);
        assert!((d[(0, 0)] + 0.5).abs() < 1e-13);
    }
}
