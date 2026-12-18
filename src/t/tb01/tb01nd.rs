//! TB01ND: upper or lower observer Hessenberg form of (A, C) (SSS-TB01ND).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use super::tb01md::{JobU, apply_split};
use crate::error::{Error, Result};
use crate::la::dlarfg::dlarfg;
use crate::types::{Side, Uplo};
use faer::{Col, MatMut};

/// TB01ND: reduce `(A, C)` (`a` is `n x n`, `c` is `p x n`) to upper
/// (`Uplo::Upper`) or lower observer Hessenberg form by an orthogonal
/// similarity `U' A U`, `C U`. `u` (`n x n`) is not referenced for `JobU::None`.
///
/// Purpose: Port of SLICOT TB01ND.
/// Rationale: Reflectors are generated and applied in the Fortran order so the form matches.
/// Reference: Req: SSS-TB01ND, plans/20261218_173616_complete-slicot-port.md
pub fn tb01nd(jobu: JobU, uplo: Uplo, mut a: MatMut<'_, f64>, mut c: MatMut<'_, f64>, mut u: MatMut<'_, f64>) -> Result<()> {
    let n = a.nrows();
    let p = c.nrows();
    if a.ncols() != n {
        return Err(Error::IllegalArgument("A"));
    }
    if p > 0 && c.ncols() != n {
        return Err(Error::IllegalArgument("C"));
    }
    if jobu != JobU::None && (u.nrows() != n || u.ncols() != n) {
        return Err(Error::IllegalArgument("U"));
    }
    if n == 0 || p == 0 {
        return Ok(());
    }
    if jobu == JobU::Identity {
        u.fill(0.0);
        u.as_mut().diagonal_mut().column_vector_mut().fill(1.0);
    }
    let up = uplo == Uplo::Upper;
    for j in 1..=p.min(n - 1) {
        let nj = n - j;
        let (p1, p2, p3, p4, p5) = if up { (p - j + 1, nj + 1, 1, p - j, nj) } else { (j, j, j + 1, p, n) };
        let mut alpha = c[(p1 - 1, p2 - 1)];
        let mut v = Col::from_fn(nj, |i| c[(p1 - 1, p3 - 1 + i)]);
        let tau = dlarfg(&mut alpha, v.as_mut());
        c[(p1 - 1, p2 - 1)] = alpha;
        apply_split(Side::Left, a.as_mut(), p2, p3, &v, tau, 1, n);
        apply_split(Side::Right, a.as_mut(), p2, p3, &v, tau, 1, n);
        if jobu != JobU::None {
            apply_split(Side::Right, u.as_mut(), p2, p3, &v, tau, 1, n);
        }
        if j != p {
            apply_split(Side::Right, c.as_mut(), p2, p3, &v, tau, p3, p4);
        }
        for ii in p3..=p5 {
            c[(p1 - 1, ii - 1)] = 0.0;
        }
    }
    for j in p + 1..n {
        let nj = n - j;
        let (p1, p2, p3, p4, p5, p6) =
            if up { (n + p + 1 - j, nj + 1, 1, nj, 1, n + p - j) } else { (j - p, j, j + 1, n, j - p + 1, n) };
        let mut alpha = a[(p1 - 1, p2 - 1)];
        let mut v = Col::from_fn(nj, |i| a[(p1 - 1, p3 - 1 + i)]);
        let tau = dlarfg(&mut alpha, v.as_mut());
        a[(p1 - 1, p2 - 1)] = alpha;
        apply_split(Side::Left, a.as_mut(), p2, p3, &v, tau, 1, n);
        apply_split(Side::Right, a.as_mut(), p2, p3, &v, tau, p5, p6);
        if jobu != JobU::None {
            apply_split(Side::Right, u.as_mut(), p2, p3, &v, tau, 1, n);
        }
        for ii in p3..=p4 {
            a[(p1 - 1, ii - 1)] = 0.0;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::Mat;

    #[test]
    fn similarity_holds() {
        let (n, p) = (5, 2);
        let a0 = Mat::from_fn(n, n, |i, j| ((3 * i + 7 * j) % 11) as f64 - 5.0);
        let c0 = Mat::from_fn(p, n, |i, j| ((5 * i + 2 * j) % 7) as f64 - 3.0);
        for uplo in [Uplo::Upper, Uplo::Lower] {
            let (mut a, mut c, mut u) = (a0.clone(), c0.clone(), Mat::zeros(n, n));
            tb01nd(JobU::Identity, uplo, a.as_mut(), c.as_mut(), u.as_mut()).unwrap();
            assert!((u.transpose() * &a0 * &u - &a).norm_max() < 1e-12);
            assert!((&c0 * &u - &c).norm_max() < 1e-12);
            if uplo == Uplo::Lower {
                // Lower form: [A; C] is zero above its p-th superdiagonal.
                for i in 0..n + p {
                    for j in 0..n {
                        let x = if i < n { a[(i, j)] } else { c[(i - n, j)] };
                        if i < n && j > i + p {
                            assert_eq!(x, 0.0, "({i},{j})");
                        }
                    }
                }
            }
        }
    }
}
