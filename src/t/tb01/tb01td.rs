//! TB01TD: balance a state-space system by permutations and powers of the base (SSS-TB01TD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use super::tb01ty::{tb01ty, BalanceMode};
use crate::error::{Error, Result};
use crate::la::dgebal::{dgebal, BalanceJob};
use crate::la::dlange::{dlange, Norm};
use faer::MatMut;

/// Result of [`tb01td`].
#[derive(Debug, Clone, PartialEq)]
pub struct Tb01td {
    /// First row/column of the balanced block of A (0-based, Fortran LOW - 1).
    pub low: usize,
    /// One past the last row/column of the balanced block (Fortran IGH).
    pub igh: usize,
    /// Fortran SCSTAT: state permutations (1-based indices) outside
    /// `low..igh` and state scale factors inside it.
    pub scstat: Vec<f64>,
    /// Input scale factors (length M): the inputs of the balanced system
    /// are the original inputs divided by these.
    pub scin: Vec<f64>,
    /// Output scale factors (length P): the outputs of the balanced system
    /// are the original outputs multiplied by these.
    pub scout: Vec<f64>,
}

/// TB01TD: balance `(A, B, C, D)` in place. A is permuted and balanced with
/// DGEBAL('B') and the same state transformation is applied to B and C;
/// then the columns of B are scaled toward the 1-norm of A, the rows of C
/// toward its infinity norm, and D is scaled accordingly. All scale
/// factors are integer powers of the machine base.
///
/// `a` is `n x n`, `b` is `n x m`, `c` is `p x n`, `d` is `p x m`.
/// Reference: Req: SSS-TB01TD, plans/20261218_173616_complete-slicot-port.md
pub fn tb01td(
    mut a: MatMut<'_, f64>,
    mut b: MatMut<'_, f64>,
    mut c: MatMut<'_, f64>,
    mut d: MatMut<'_, f64>,
) -> Result<Tb01td> {
    let n = a.nrows();
    let (m, p) = (b.ncols(), c.nrows());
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
    let mut out = Tb01td { low: 0, igh: n, scstat: vec![1.0; n], scin: vec![1.0; m], scout: vec![1.0; p] };
    if n.max(m).max(p) == 0 {
        return Ok(out);
    }
    let bal = dgebal(BalanceJob::Both, a.as_mut())?;
    // 1-based Fortran LOW and IGH.
    let (low, igh) = (bal.ilo + 1, bal.ihi);
    let sc = &bal.scale;
    for k in 1..=n {
        let mut kold = k;
        if low > kold || kold > igh {
            if kold < low {
                kold = low - kold;
            }
            let knew = sc[kold - 1] as usize;
            if knew != kold {
                for j in 0..m {
                    let t = b[(kold - 1, j)];
                    b[(kold - 1, j)] = b[(knew - 1, j)];
                    b[(knew - 1, j)] = t;
                }
                for i in 0..p {
                    let t = c[(i, kold - 1)];
                    c[(i, kold - 1)] = c[(i, knew - 1)];
                    c[(i, knew - 1)] = t;
                }
            }
        }
    }
    if igh != low {
        for k in low - 1..igh {
            let s = sc[k];
            for j in 0..m {
                b[(k, j)] *= 1.0 / s;
            }
            for i in 0..p {
                c[(i, k)] *= s;
            }
        }
    }
    let acnorm = dlange(Norm::One, a.as_ref());
    let arnorm = dlange(Norm::Inf, a.as_ref());
    tb01ty(BalanceMode::Columns, 0, 0, n, m, acnorm, b.as_mut(), &mut out.scin);
    tb01ty(BalanceMode::Rows, 0, 0, p, n, arnorm, c.as_mut(), &mut out.scout);
    for j in 0..m {
        let s = out.scin[j];
        for i in 0..p {
            d[(i, j)] *= s * out.scout[i];
        }
        out.scin[j] = 1.0 / s;
    }
    out.low = bal.ilo;
    out.igh = bal.ihi;
    out.scstat = bal.scale;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::mat;

    #[test]
    fn transfer_function_preserved() {
        // G(s) = C (sI - A)^-1 B + D is unchanged up to the input/output scalings.
        let a0 = mat![[1.0, 100.0, 0.0], [0.01, 2.0, 0.0], [3.0, 0.0, 5.0]];
        let b0 = mat![[1.0], [10.0], [0.5]];
        let c0 = mat![[2.0, 0.0, 1000.0]];
        let d0 = mat![[3.0]];
        let (mut a, mut b, mut c, mut d) = (a0.clone(), b0.clone(), c0.clone(), d0.clone());
        let r = tb01td(a.as_mut(), b.as_mut(), c.as_mut(), d.as_mut()).unwrap();
        // Markov parameters C A^k B scale by scout/scin.
        let f = r.scout[0] / r.scin[0];
        assert!((d[(0, 0)] - d0[(0, 0)] * f).abs() < 1e-12);
        let mut x0 = b0.clone();
        let mut x = b.clone();
        for _ in 0..3 {
            let g0 = (&c0 * &x0)[(0, 0)];
            let g = (&c * &x)[(0, 0)];
            assert!((g - g0 * f).abs() < 1e-9 * g0.abs().max(1.0));
            x0 = &a0 * &x0;
            x = &a * &x;
        }
        assert!(r.scin.iter().chain(&r.scout).all(|s| s.log2().fract() == 0.0));
    }

    #[test]
    fn rejects_bad_shapes() {
        let mut a = faer::Mat::<f64>::zeros(2, 2);
        let mut b = faer::Mat::<f64>::zeros(3, 1);
        let mut c = faer::Mat::<f64>::zeros(1, 2);
        let mut d = faer::Mat::<f64>::zeros(1, 1);
        assert_eq!(tb01td(a.as_mut(), b.as_mut(), c.as_mut(), d.as_mut()), Err(Error::IllegalArgument("B")));
    }
}
