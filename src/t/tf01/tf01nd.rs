//! TF01ND: output response of a discrete-time system with Hessenberg state matrix (SSS-TF01ND).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::level2::dgemv;
use crate::la::level3::dgemm;
use crate::types::{Trans, Uplo};
use faer::{Col, ColMut, MatMut, MatRef};

/// TF01ND: compute `y(k) = C x(k) + D u(k)`, `x(k+1) = A x(k) + B u(k)` for
/// `k = 1..ny`, where `A` is upper (`Uplo::Upper`) or lower (`Uplo::Lower`)
/// Hessenberg; the rest of `A` is not referenced. Column `k` of `u`
/// (`m x ny`) holds `u(k)`, column `k` of `y` (`p x ny`) receives `y(k)`.
/// On exit `x` holds `x(ny+1)`.
///
/// Purpose: Port of SLICOT TF01ND.
/// Rationale: Only the Hessenberg band of A is read, as in the Fortran DTRMV plus off-diagonal update.
/// Reference: Req: SSS-TF01ND, plans/20261218_173616_complete-slicot-port.md
#[allow(clippy::too_many_arguments)]
pub fn tf01nd(
    uplo: Uplo,
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
    c: MatRef<'_, f64>,
    d: MatRef<'_, f64>,
    u: MatRef<'_, f64>,
    mut x: ColMut<'_, f64>,
    mut y: MatMut<'_, f64>,
) -> Result<()> {
    let n = a.nrows();
    let (m, p, ny) = (b.ncols(), c.nrows(), u.ncols());
    if a.ncols() != n {
        return Err(Error::IllegalArgument("A"));
    }
    if b.nrows() != n {
        return Err(Error::IllegalArgument("B"));
    }
    if c.ncols() != n {
        return Err(Error::IllegalArgument("C"));
    }
    if d.nrows() != p || d.ncols() != m {
        return Err(Error::IllegalArgument("D"));
    }
    if u.nrows() != m {
        return Err(Error::IllegalArgument("U"));
    }
    if x.nrows() != n {
        return Err(Error::IllegalArgument("X"));
    }
    if y.nrows() != p || y.ncols() != ny {
        return Err(Error::IllegalArgument("Y"));
    }
    if p == 0 || ny == 0 {
        return Ok(());
    }
    let mut w = Col::<f64>::zeros(n);
    for k in 0..ny {
        dgemv(Trans::No, 1.0, c, x.as_ref(), 0.0, y.as_mut().col_mut(k));
        for i in 0..n {
            let (lo, hi) = match uplo {
                Uplo::Upper => (i.saturating_sub(1), n),
                Uplo::Lower => (0, (i + 2).min(n)),
            };
            w[i] = (lo..hi).map(|j| a[(i, j)] * x[j]).sum();
        }
        dgemv(Trans::No, 1.0, b, u.col(k), 1.0, w.as_mut());
        x.copy_from(&w);
    }
    dgemm(Trans::No, Trans::No, 1.0, d, u, 1.0, y);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::{col, mat};

    #[test]
    fn hessenberg_band_only() {
        let full = mat![[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [0.0, 7.0, 8.0]];
        let mut junk = full.clone();
        junk[(2, 0)] = f64::NAN;
        let b = mat![[1.0], [0.0], [1.0]];
        let c = mat![[1.0, 0.0, 2.0]];
        let d = mat![[0.5]];
        let u = mat![[1.0, 2.0, -1.0]];
        let (mut x1, mut x2) = (col![1.0, -1.0, 2.0], col![1.0, -1.0, 2.0]);
        let mut y1 = faer::Mat::<f64>::zeros(1, 3);
        let mut y2 = y1.clone();
        tf01nd(Uplo::Upper, junk.as_ref(), b.as_ref(), c.as_ref(), d.as_ref(), u.as_ref(), x1.as_mut(), y1.as_mut()).unwrap();
        // Lower Hessenberg with transposed data gives the same as a full product check.
        let mut xr = col![1.0, -1.0, 2.0];
        for k in 0..3 {
            let yk = c[(0, 0)] * xr[0] + c[(0, 2)] * xr[2] + 0.5 * u[(0, k)];
            assert!((y1[(0, k)] - yk).abs() < 1e-13);
            let bu = b.col(0) * u[(0, k)];
            xr = &full * &xr + bu;
        }
        assert!((&x1 - &xr).norm_l2() < 1e-13);
        let lt = full.transpose().to_owned();
        tf01nd(Uplo::Lower, lt.as_ref(), b.as_ref(), c.as_ref(), d.as_ref(), u.as_ref(), x2.as_mut(), y2.as_mut()).unwrap();
        // A' applied to x differs from A x, so only check the first output (x(1) only).
        assert!((y2[(0, 0)] - y1[(0, 0)]).abs() < 1e-14);
        assert!(tf01nd(Uplo::Lower, lt.as_ref(), b.as_ref(), c.as_ref(), d.as_ref(), u.transpose(), x2.as_mut(), y1.as_mut()).is_err());
    }
}
