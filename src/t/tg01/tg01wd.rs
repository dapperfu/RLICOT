//! TG01WD: reduce (A,E) to real generalized Schur form and transform B and C (SSS-TG01WD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::dgges::dgges;
use faer::{Mat, MatMut};

/// Result of [`tg01wd`].
#[derive(Debug, Clone)]
pub struct Tg01wd {
    /// Q: left orthogonal transformation.
    pub q: Mat<f64>,
    /// Z: right orthogonal transformation.
    pub z: Mat<f64>,
    /// ALPHAR, ALPHAI, BETA: generalized eigenvalues (alphar + i*alphai)/beta.
    pub alphar: Vec<f64>,
    pub alphai: Vec<f64>,
    pub beta: Vec<f64>,
}

/// TG01WD: `(A,E) <- (Q'*A*Z, Q'*E*Z)` with A upper quasi-triangular and E
/// upper triangular, `B <- Q'*B`, `C <- C*Z`, for N-by-N `a`, `e`, N-by-M `b`
/// and P-by-N `c`. Fails with INFO = 1..N+1 (`Error::Computation`) when QZ fails.
///
/// Purpose: Generalized Schur form of a descriptor system.
/// Rationale: DGGES followed by the products of the Fortran; blocking is a workspace optimisation and is dropped.
/// Reference: Req: SSS-TG01WD, plans/20261218_173616_complete-slicot-port.md
pub fn tg01wd(
    mut a: MatMut<'_, f64>,
    mut e: MatMut<'_, f64>,
    mut b: MatMut<'_, f64>,
    mut c: MatMut<'_, f64>,
) -> Result<Tg01wd> {
    let n = a.nrows();
    if a.ncols() != n {
        return Err(Error::IllegalArgument("A"));
    }
    if e.nrows() != n || e.ncols() != n {
        return Err(Error::IllegalArgument("E"));
    }
    if b.nrows() != n {
        return Err(Error::IllegalArgument("B"));
    }
    if c.ncols() != n {
        return Err(Error::IllegalArgument("C"));
    }
    let g = dgges(a.as_mut(), e.as_mut())?;
    let nb = g.q.transpose() * b.as_ref();
    b.copy_from(&nb);
    let nc = c.as_ref() * &g.z;
    c.copy_from(&nc);
    Ok(Tg01wd { q: g.q, z: g.z, alphar: g.alphar, alphai: g.alphai, beta: g.beta })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn transforms_system() {
        let n = 4;
        let a0 = Mat::from_fn(n, n, |i, j| ((i * 5 + j * 3) % 7) as f64 - 2.0);
        let e0 = Mat::from_fn(n, n, |i, j| if i == j { 3.0 } else { ((i + j) % 3) as f64 * 0.5 });
        let b0 = Mat::from_fn(n, 2, |i, j| (i + j) as f64);
        let c0 = Mat::from_fn(3, n, |i, j| (i * j) as f64 - 1.0);
        let (mut a, mut e, mut b, mut c) = (a0.clone(), e0.clone(), b0.clone(), c0.clone());
        let r = tg01wd(a.as_mut(), e.as_mut(), b.as_mut(), c.as_mut()).unwrap();
        let tol = 1e-12 * 50.0;
        assert!((r.q.transpose() * &a0 * &r.z - &a).norm_l2() < tol);
        assert!((r.q.transpose() * &e0 * &r.z - &e).norm_l2() < tol);
        assert!((r.q.transpose() * &b0 - &b).norm_l2() < tol);
        assert!((&c0 * &r.z - &c).norm_l2() < tol);
        for j in 0..n {
            for i in j + 1..n {
                assert_eq!(e[(i, j)], 0.0);
            }
        }
        let mut empty = Mat::<f64>::zeros(0, 0);
        let r = tg01wd(empty.as_mut(), Mat::<f64>::zeros(0, 0).as_mut(), Mat::<f64>::zeros(0, 1).as_mut(), Mat::<f64>::zeros(1, 0).as_mut()).unwrap();
        assert!(r.beta.is_empty());
        assert_eq!(
            tg01wd(Mat::<f64>::zeros(2, 2).as_mut(), Mat::<f64>::zeros(2, 1).as_mut(), Mat::<f64>::zeros(2, 1).as_mut(), Mat::<f64>::zeros(1, 2).as_mut()).unwrap_err(),
            Error::IllegalArgument("E")
        );
    }
}
