//! SB04QY: construct and solve the order-M system for one column of the discrete Sylvester solution (SSS-SB04QY).
//! Reference: Req: SSS-SB04QY, plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::s::sb04::sb04mw::sb04mw;
use faer::{MatMut, MatRef};

/// SB04QY: for the discrete-time Sylvester equation `X + A*X*B' = C` (as set up by SB04QD) with
/// `A` (`m x m`) upper Hessenberg and `B` (`n x n`) upper quasi-triangular,
/// update column `ind` (1-based) of `c` with the already solved columns
/// `ind+1..=n` and then solve the upper Hessenberg system
/// `(I + B(ind,ind)*A) x = c(:,ind)`, overwriting `c(:,ind)` with `x`.
///
/// A singular system gives `Error::Computation` with INFO = `ind`.
/// Reference: Req: SSS-SB04QY, plans/20261218_173616_complete-slicot-port.md
pub fn sb04qy(ind: usize, a: MatRef<'_, f64>, b: MatRef<'_, f64>, mut c: MatMut<'_, f64>) -> Result<()> {
    let m = a.nrows();
    let n = b.nrows();
    if a.ncols() != m {
        return Err(Error::IllegalArgument("A"));
    }
    if b.ncols() != n {
        return Err(Error::IllegalArgument("B"));
    }
    if ind == 0 || ind > n {
        return Err(Error::IllegalArgument("IND"));
    }
    if c.nrows() != m || c.ncols() != n {
        return Err(Error::IllegalArgument("C"));
    }
    let k0 = ind - 1;
    if ind < n {
        // d = sum_{i > ind} B(ind,i) * C(:,i); C(:,ind) -= A*d (A Hessenberg).
        let mut d = vec![0.0; m];
        for i in ind..n {
            let s = b[(k0, i)];
            for r in 0..m {
                d[r] += s * c[(r, i)];
            }
        }
        for r in 0..m {
            let lo = r.saturating_sub(1);
            let mut s = 0.0;
            for j in lo..m {
                s += a[(r, j)] * d[j];
            }
            c[(r, k0)] -= s;
        }
    }
    if m == 0 {
        return Ok(());
    }
    // Compact row-wise Hessenberg storage of I + B(ind,ind)*A, then rhs.
    let bkk = b[(k0, k0)];
    let mut d = vec![0.0; m * (m + 1) / 2 + 2 * m];
    let mut pos = 0;
    for i in 0..m {
        let lo = i.saturating_sub(1);
        for j in lo..m {
            d[pos] = bkk * a[(i, j)] + if i == j { 1.0 } else { 0.0 };
            pos += 1;
        }
    }
    let base = m * (m + 3) / 2;
    for i in 0..m {
        d[base + i] = c[(i, k0)];
    }
    let ipr = sb04mw(m, &mut d).map_err(|_| Error::Computation { info: ind as i32, reason: "singular system" })?;
    for i in 0..m {
        c[(i, k0)] = d[ipr[i]];
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::Mat;

    #[test]
    fn solves_column() {
        let m = 3;
        let n = 2;
        let a = Mat::from_fn(m, m, |i, j| if i > j + 1 { 0.0 } else { (i + 2 * j) as f64 * 0.3 + 1.0 });
        let b = Mat::from_fn(n, n, |i, j| if i > j { 0.0 } else { 0.5 + (i + j) as f64 });
        let x = Mat::from_fn(m, n, |i, j| i as f64 - j as f64 + 0.25);
        let c0 = &x + &a * &x * b.transpose();
        let mut c = c0.clone();
        c.col_mut(1).copy_from(x.col(1));
        sb04qy(1, a.as_ref(), b.as_ref(), c.as_mut()).unwrap();
        for i in 0..m {
            assert!((c[(i, 0)] - x[(i, 0)]).abs() < 1e-12);
        }
        let mut c = c0.clone();
        sb04qy(2, a.as_ref(), b.as_ref(), c.as_mut()).unwrap();
        for i in 0..m {
            assert!((c[(i, 1)] - x[(i, 1)]).abs() < 1e-12);
        }
    }

    #[test]
    fn singular() {
        let a = Mat::from_fn(1, 1, |_, _| 1.0);
        let b = Mat::from_fn(1, 1, |_, _| -1.0);
        let mut c = Mat::<f64>::zeros(1, 1);
        assert!(matches!(sb04qy(1, a.as_ref(), b.as_ref(), c.as_mut()), Err(Error::Computation { info: 1, .. })));
    }
}
