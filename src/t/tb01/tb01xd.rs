//! TB01XD: special similarity transformation of the dual system (SSS-TB01XD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use faer::{Mat, MatMut};

/// Whether TB01XD transforms D (Fortran JOBD = 'D') or D is zero ('Z').
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JobD {
    WithD,
    ZeroD,
}

/// TB01XD: replace `(A, B, C, D)` (`n` states, `m` inputs, `p` outputs) by the
/// pertransposed dual system `(P A' P, P C', B' P, D')`, `P` the order-reversing
/// permutation. `a` is `n x n` with lower bandwidth `kl` and upper bandwidth
/// `ku` (entries outside the band are not referenced); `b` is `n x max(m,p)`,
/// holding `B` on entry and `P C'` (`n x p`) on exit; `c` is `max(m,p) x n`,
/// holding `C` on entry and `B' P` (`m x n`) on exit; `d` is
/// `max(m,p) x max(m,p)`, holding `D` (`p x m`) on entry and `D'` on exit, and is
/// not referenced when `jobd` is `ZeroD`.
///
/// Purpose: Port of SLICOT TB01XD.
/// Reference: Req: SSS-TB01XD, plans/20261218_173616_complete-slicot-port.md
#[allow(clippy::too_many_arguments)]
pub fn tb01xd(
    jobd: JobD,
    m: usize,
    p: usize,
    kl: usize,
    ku: usize,
    mut a: MatMut<'_, f64>,
    mut b: MatMut<'_, f64>,
    mut c: MatMut<'_, f64>,
    mut d: MatMut<'_, f64>,
) -> Result<()> {
    let n = a.nrows();
    let mx = m.max(p);
    if a.ncols() != n {
        return Err(Error::IllegalArgument("A"));
    }
    if kl > n.saturating_sub(1) {
        return Err(Error::IllegalArgument("KL"));
    }
    if ku > n.saturating_sub(1) {
        return Err(Error::IllegalArgument("KU"));
    }
    if n > 0 && mx > 0 && (b.nrows() < n || b.ncols() < mx) {
        return Err(Error::IllegalArgument("B"));
    }
    if n > 0 && mx > 0 && (c.nrows() < mx || c.ncols() < n) {
        return Err(Error::IllegalArgument("C"));
    }
    if jobd == JobD::WithD && (d.nrows() < mx || d.ncols() < mx) {
        return Err(Error::IllegalArgument("D"));
    }
    if jobd == JobD::WithD {
        let t = Mat::from_fn(m, p, |i, j| d[(j, i)]);
        d.as_mut().submatrix_mut(0, 0, m, p).copy_from(&t);
    }
    if n == 0 {
        return Ok(());
    }
    // Pertransposition maps (i, j) to (n-1-j, n-1-i), staying on diagonal j-i.
    for i in 0..n {
        for j in 0..n {
            let (k, l) = (n - 1 - j, n - 1 - i);
            let inband = j + kl >= i && i + ku >= j;
            if inband && (i, j) < (k, l) {
                let x = a[(i, j)];
                a[(i, j)] = a[(k, l)];
                a[(k, l)] = x;
            }
        }
    }
    if mx == 0 {
        return Ok(());
    }
    let bt = Mat::from_fn(n, p, |i, j| c[(j, n - 1 - i)]);
    let ct = Mat::from_fn(m, n, |j, i| b[(n - 1 - i, j)]);
    b.as_mut().submatrix_mut(0, 0, n, p).copy_from(&bt);
    c.as_mut().submatrix_mut(0, 0, m, n).copy_from(&ct);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::mat;

    fn empty() -> Mat<f64> {
        Mat::zeros(0, 0)
    }

    #[test]
    fn full_dual() {
        let mut a = mat![[1.0, 2.0], [3.0, 4.0]];
        let mut b = mat![[1.0, 0.0], [2.0, 0.0]];
        let mut c = mat![[5.0, 6.0], [7.0, 8.0]];
        let mut d = mat![[1.0, 2.0], [3.0, 4.0]];
        tb01xd(JobD::WithD, 1, 2, 1, 1, a.as_mut(), b.as_mut(), c.as_mut(), d.as_mut()).unwrap();
        assert_eq!(a, mat![[4.0, 2.0], [3.0, 1.0]]);
        // B <- P C' (2 x 2), C <- B' P (1 x 2), D <- D' (1 x 2).
        assert_eq!(b, mat![[6.0, 8.0], [5.0, 7.0]]);
        assert_eq!(c.as_ref().submatrix(0, 0, 1, 2), mat![[2.0, 1.0]].as_ref());
        assert_eq!(d.as_ref().submatrix(0, 0, 1, 2), mat![[1.0, 3.0]].as_ref());
    }

    #[test]
    fn band_outside_untouched() {
        let mut a = Mat::from_fn(4, 4, |i, j| (10 * i + j) as f64);
        let (mut b, mut c, mut d) = (empty(), empty(), empty());
        tb01xd(JobD::ZeroD, 0, 0, 0, 1, a.as_mut(), b.as_mut(), c.as_mut(), d.as_mut()).unwrap();
        assert_eq!(a[(0, 0)], 33.0);
        assert_eq!(a[(0, 1)], 23.0);
        assert_eq!(a[(1, 2)], 12.0);
        assert_eq!(a[(0, 3)], 3.0);
        assert_eq!(a[(1, 0)], 10.0);
    }

    #[test]
    fn bad_kl() {
        let mut a = Mat::<f64>::zeros(2, 2);
        let (mut b, mut c, mut d) = (empty(), empty(), empty());
        let r = tb01xd(JobD::ZeroD, 0, 0, 2, 0, a.as_mut(), b.as_mut(), c.as_mut(), d.as_mut());
        assert_eq!(r, Err(Error::IllegalArgument("KL")));
    }
}
