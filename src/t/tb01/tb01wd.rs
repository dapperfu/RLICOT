//! TB01WD: orthogonal similarity reducing A to real Schur form (SSS-TB01WD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::dgees::dgees;
use faer::linalg::matmul::matmul;
use faer::{Accum, MatMut, Par};

/// TB01WD: reduce `A` (`n x n`) to real Schur form `U' A U` with the
/// orthogonal `U` (written to `u`, `n x n`), and transform `B <- U' B`
/// (`n x m`) and `C <- C U` (`p x n`). Eigenvalues of `A` go to `wr`/`wi`
/// (length `n`). `Error::Computation { info: i }` means the QR algorithm
/// failed; eigenvalues `i+1..n` are then valid and B, C are not transformed.
///
/// Purpose: Port of SLICOT TB01WD.
/// Reference: Req: SSS-TB01WD, plans/20261218_173616_complete-slicot-port.md
pub fn tb01wd(
    mut a: MatMut<'_, f64>,
    mut b: MatMut<'_, f64>,
    mut c: MatMut<'_, f64>,
    mut u: MatMut<'_, f64>,
    wr: &mut [f64],
    wi: &mut [f64],
) -> Result<()> {
    let n = a.nrows();
    if a.ncols() != n {
        return Err(Error::IllegalArgument("A"));
    }
    if b.ncols() > 0 && b.nrows() != n {
        return Err(Error::IllegalArgument("B"));
    }
    if c.nrows() > 0 && c.ncols() != n {
        return Err(Error::IllegalArgument("C"));
    }
    if u.nrows() != n || u.ncols() != n {
        return Err(Error::IllegalArgument("U"));
    }
    if wr.len() < n || wi.len() < n {
        return Err(Error::IllegalArgument("WR/WI"));
    }
    if n == 0 {
        return Ok(());
    }
    dgees(a.as_mut(), u.as_mut(), wr, wi)?;
    let b0 = b.to_owned();
    matmul(b.as_mut(), Accum::Replace, u.as_ref().transpose(), b0.as_ref(), 1.0, Par::Seq);
    let c0 = c.to_owned();
    matmul(c.as_mut(), Accum::Replace, c0.as_ref(), u.as_ref(), 1.0, Par::Seq);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::Mat;

    #[test]
    fn transforms_system() {
        let n = 4;
        let a0 = Mat::from_fn(n, n, |i, j| (((5 * i + 3 * j + 2) % 9) as f64) - 4.0);
        let b0 = Mat::from_fn(n, 2, |i, j| (i + 2 * j) as f64);
        let c0 = Mat::from_fn(1, n, |_, j| j as f64 - 1.0);
        let (mut a, mut b, mut c, mut u) = (a0.clone(), b0.clone(), c0.clone(), Mat::zeros(n, n));
        let (mut wr, mut wi) = (vec![0.0; n], vec![0.0; n]);
        tb01wd(a.as_mut(), b.as_mut(), c.as_mut(), u.as_mut(), &mut wr, &mut wi).unwrap();
        assert!((u.transpose() * &a0 * &u - &a).norm_max() < 1e-12);
        assert!((u.transpose() * &b0 - &b).norm_max() < 1e-12);
        assert!((&c0 * &u - &c).norm_max() < 1e-12);
    }

    #[test]
    fn bad_u() {
        let mut a = Mat::<f64>::zeros(2, 2);
        let mut b = Mat::<f64>::zeros(2, 1);
        let mut c = Mat::<f64>::zeros(1, 2);
        let mut u = Mat::<f64>::zeros(1, 2);
        let r = tb01wd(a.as_mut(), b.as_mut(), c.as_mut(), u.as_mut(), &mut [0.0; 2], &mut [0.0; 2]);
        assert_eq!(r, Err(Error::IllegalArgument("U")));
    }
}
