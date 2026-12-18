//! MB02VD: solve X * op(A) = B by LU factorization (SSS-MB02VD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::dgetrf::dgetrf;
use crate::m::ma02::ma02gd;
use crate::types::Trans;
use faer::MatMut;

/// MB02VD: overwrite `b` (m-by-n) with `X` solving `X op(A) = B`, and `a`
/// (n-by-n) with the `L`, `U` factors of `A = P L U`. Returns the 0-based
/// row interchanges. INFO = i (1-based) when `U(i,i)` is exactly zero; then
/// `a` holds the factors but `b` is unchanged.
pub fn mb02vd(trans: Trans, mut a: MatMut<'_, f64>, mut b: MatMut<'_, f64>) -> Result<Vec<usize>> {
    let n = a.nrows();
    if a.ncols() != n {
        return Err(Error::IllegalArgument("A"));
    }
    if b.ncols() != n {
        return Err(Error::IllegalArgument("B"));
    }
    let m = b.nrows();
    let (ipiv, info) = dgetrf(a.as_mut());
    if let Some(info) = info {
        return Err(Error::Computation { info: info as i32, reason: "A is singular" });
    }
    if n == 0 || m == 0 {
        return Ok(ipiv);
    }
    match trans {
        Trans::Yes => {
            ma02gd(b.as_mut(), 0, n - 1, &ipiv, 1)?;
            for r in 0..m {
                for j in 0..n {
                    let mut s = b[(r, j)];
                    for k in 0..j {
                        s -= b[(r, k)] * a[(j, k)];
                    }
                    b[(r, j)] = s;
                }
                for j in (0..n).rev() {
                    let mut s = b[(r, j)];
                    for k in j + 1..n {
                        s -= b[(r, k)] * a[(j, k)];
                    }
                    b[(r, j)] = s / a[(j, j)];
                }
            }
        }
        Trans::No => {
            for r in 0..m {
                for j in 0..n {
                    let mut s = b[(r, j)];
                    for k in 0..j {
                        s -= b[(r, k)] * a[(k, j)];
                    }
                    b[(r, j)] = s / a[(j, j)];
                }
                for j in (0..n).rev() {
                    let mut s = b[(r, j)];
                    for k in j + 1..n {
                        s -= b[(r, k)] * a[(k, j)];
                    }
                    b[(r, j)] = s;
                }
            }
            ma02gd(b.as_mut(), 0, n - 1, &ipiv, -1)?;
        }
    }
    Ok(ipiv)
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::{mat, Mat};

    #[test]
    fn both_modes() {
        let a0 = mat![[1.0, 2.0, 3.0], [4.0, -5.0, 6.0], [7.0, 8.0, 10.0]];
        let x = mat![[1.0, -2.0, 0.5], [0.0, 3.0, 1.0]];
        for t in [Trans::No, Trans::Yes] {
            let op = if t == Trans::No { a0.clone() } else { a0.transpose().to_owned() };
            let mut b: Mat<f64> = &x * &op;
            let mut a = a0.clone();
            mb02vd(t, a.as_mut(), b.as_mut()).unwrap();
            assert!((&b - &x).norm_max() < 1e-13, "{t:?}");
        }
        let mut s = mat![[1.0, 2.0], [2.0, 4.0]];
        let mut b = Mat::<f64>::zeros(1, 2);
        assert!(mb02vd(Trans::No, s.as_mut(), b.as_mut()).is_err());
    }
}
