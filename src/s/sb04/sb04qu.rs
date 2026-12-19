//! SB04QU: construct and solve the order-2M system for two columns of the discrete Sylvester solution (SSS-SB04QU).
//! Reference: Req: SSS-SB04QU, plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::s::sb04::sb04qr::sb04qr;
use faer::{MatMut, MatRef};

/// SB04QU: for the discrete-time Sylvester equation `X + A*X*B' = C` (as set
/// up by SB04QD) with `A` (`m x m`) upper Hessenberg and `B` (`n x n`) upper
/// quasi-triangular, update columns `ind-1` and `ind` (1-based, a 2x2 block
/// of `B`) of `c` with the already solved columns `ind+1..=n`, then solve the
/// order-`2m` system for them with SB04QR, overwriting those columns of `c`.
///
/// A singular system gives `Error::Computation` with INFO = `ind`.
/// Reference: Req: SSS-SB04QU, plans/20261218_173616_complete-slicot-port.md
pub fn sb04qu(ind: usize, a: MatRef<'_, f64>, b: MatRef<'_, f64>, mut c: MatMut<'_, f64>) -> Result<()> {
    let m = a.nrows();
    let n = b.nrows();
    if a.ncols() != m {
        return Err(Error::IllegalArgument("A"));
    }
    if b.ncols() != n {
        return Err(Error::IllegalArgument("B"));
    }
    if ind < 2 || ind > n {
        return Err(Error::IllegalArgument("IND"));
    }
    if c.nrows() != m || c.ncols() != n {
        return Err(Error::IllegalArgument("C"));
    }
    let (k0, k1) = (ind - 2, ind - 1);
    if ind < n {
        for &col in &[k0, k1] {
            let mut d = vec![0.0; m];
            for i in ind..n {
                let s = b[(col, i)];
                for r in 0..m {
                    d[r] += s * c[(r, i)];
                }
            }
            for r in 0..m {
                let mut s = 0.0;
                for j in r.saturating_sub(1)..m {
                    s += a[(r, j)] * d[j];
                }
                c[(r, col)] -= s;
            }
        }
    }
    if m == 0 {
        return Ok(());
    }
    // Compact storage as in the Fortran: row pairs of the Kronecker form,
    // row lengths shrink by 2 after the first row pair.
    let m2 = 2 * m;
    let mut d = vec![0.0; m2 * m2 / 2 + 4 * m2];
    let mut k1i: isize = -1;
    let mut i2 = m2 * (m + 3);
    let mut k = m2;
    let mut k2 = 0usize;
    for i in 1..=m {
        for j in i.max(2) - 1..=m {
            k1i += 2;
            let kk = k1i as usize;
            k2 = kk + k;
            let t = a[(i - 1, j - 1)];
            d[kk - 1] = t * b[(k0, k0)];
            d[kk] = t * b[(k0, k1)];
            d[k2 - 1] = t * b[(k1, k0)];
            d[k2] = t * b[(k1, k1)];
            if i == j {
                d[kk - 1] += 1.0;
                d[k2] += 1.0;
            }
        }
        k1i = k2 as isize;
        if i > 1 {
            k -= 2;
        }
        i2 += 2;
        d[i2 - 1] = c[(i - 1, k1)];
        d[i2 - 2] = c[(i - 1, k0)];
    }
    let ipr = sb04qr(m2, &mut d).map_err(|_| Error::Computation { info: ind as i32, reason: "singular system" })?;
    for i in 0..m {
        c[(i, k0)] = d[ipr[2 * i]];
        c[(i, k1)] = d[ipr[2 * i + 1]];
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::Mat;

    #[test]
    fn solves_two_columns() {
        let m = 3;
        let n = 3;
        let a = Mat::from_fn(m, m, |i, j| if i > j + 1 { 0.0 } else { (i + 2 * j) as f64 * 0.3 + 1.0 });
        let b = Mat::from_fn(n, n, |i, j| if i > j + 1 || (i == 2 && j == 1) { 0.0 } else { 0.5 + (i * 2 + j) as f64 * 0.7 });
        let x = Mat::from_fn(m, n, |i, j| i as f64 - j as f64 + 0.25);
        let c0 = &x + &a * &x * b.transpose();
        let mut c = c0.clone();
        c.col_mut(2).copy_from(x.col(2));
        sb04qu(2, a.as_ref(), b.as_ref(), c.as_mut()).unwrap();
        for i in 0..m {
            for j in 0..2 {
                assert!((c[(i, j)] - x[(i, j)]).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn args() {
        let a = Mat::<f64>::zeros(1, 1);
        let b = Mat::<f64>::zeros(1, 1);
        let mut c = Mat::<f64>::zeros(1, 1);
        assert_eq!(sb04qu(1, a.as_ref(), b.as_ref(), c.as_mut()), Err(Error::IllegalArgument("IND")));
    }
}
