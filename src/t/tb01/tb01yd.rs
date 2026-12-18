//! TB01YD: reverse the order of the state variables of (A, B, C) (SSS-TB01YD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use faer::{MatMut, Mat};

/// TB01YD: apply the similarity `x <- J x`, with `J` the order-reversing
/// permutation, to the `n`-state system: `A <- J A J`, `B <- J B`, `C <- C J`.
/// `a` is `n x n`, `b` is `n x m`, `c` is `p x n`.
pub fn tb01yd(mut a: MatMut<'_, f64>, mut b: MatMut<'_, f64>, mut c: MatMut<'_, f64>) -> Result<()> {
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
    if n <= 1 {
        return Ok(());
    }
    let t = Mat::from_fn(n, n, |i, j| a[(n - 1 - i, n - 1 - j)]);
    a.copy_from(&t);
    for i in 0..n / 2 {
        for j in 0..b.ncols() {
            let x = b[(i, j)];
            b[(i, j)] = b[(n - 1 - i, j)];
            b[(n - 1 - i, j)] = x;
        }
        for k in 0..c.nrows() {
            let x = c[(k, i)];
            c[(k, i)] = c[(k, n - 1 - i)];
            c[(k, n - 1 - i)] = x;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::mat;

    #[test]
    fn reverses_states() {
        let mut a = mat![[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]];
        let mut b = mat![[1.0], [2.0], [3.0]];
        let mut c = mat![[1.0, 2.0, 3.0]];
        tb01yd(a.as_mut(), b.as_mut(), c.as_mut()).unwrap();
        assert_eq!(a, mat![[9.0, 8.0, 7.0], [6.0, 5.0, 4.0], [3.0, 2.0, 1.0]]);
        assert_eq!(b, mat![[3.0], [2.0], [1.0]]);
        assert_eq!(c, mat![[3.0, 2.0, 1.0]]);
    }

    #[test]
    fn rejects_bad_b() {
        let mut a = Mat::<f64>::zeros(2, 2);
        let mut b = Mat::<f64>::zeros(3, 1);
        let mut c = Mat::<f64>::zeros(0, 2);
        assert!(tb01yd(a.as_mut(), b.as_mut(), c.as_mut()).is_err());
    }
}
