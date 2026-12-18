//! DPTTRS: solve with the L*D*L' factorization of a tridiagonal matrix from DPTTRF.
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use faer::MatMut;

/// DPTTRS: overwrite `b` with the solution of `A*X = B`, where `A = L*D*L'`
/// was factored by [`crate::la::dpttrf::dpttrf`] into `d` and `e`.
pub fn dpttrs(d: &[f64], e: &[f64], mut b: MatMut<'_, f64>) -> Result<()> {
    let n = d.len();
    if n > 0 && e.len() < n - 1 {
        return Err(Error::IllegalArgument("E"));
    }
    if b.nrows() != n {
        return Err(Error::IllegalArgument("B"));
    }
    for j in 0..b.ncols() {
        for i in 1..n {
            let v = b[(i - 1, j)];
            b[(i, j)] -= v * e[i - 1];
        }
        if n > 0 {
            b[(n - 1, j)] /= d[n - 1];
        }
        for i in (0..n.saturating_sub(1)).rev() {
            let v = b[(i + 1, j)];
            b[(i, j)] = b[(i, j)] / d[i] - v * e[i];
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::la::dpttrf::dpttrf;
    use faer::Mat;

    #[test]
    fn solves_tridiagonal() {
        let (d0, e0) = ([4.0, 5.0, 6.0, 3.0], [1.0, -2.0, 0.5]);
        let a = Mat::from_fn(4, 4, |i, j| {
            if i == j { d0[i] } else if i == j + 1 { e0[j] } else if j == i + 1 { e0[i] } else { 0.0 }
        });
        let x = Mat::from_fn(4, 2, |i, j| (i + 2 * j) as f64 - 1.5);
        let mut b = &a * &x;
        let (mut d, mut e) = (d0, e0);
        dpttrf(&mut d, &mut e).unwrap();
        dpttrs(&d, &e, b.as_mut()).unwrap();
        for i in 0..4 {
            for j in 0..2 {
                assert!((b[(i, j)] - x[(i, j)]).abs() < 1e-13);
            }
        }
    }
}
