//! MB02KD: product of a block Toeplitz matrix with a general matrix (SSS-MB02KD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::types::Trans;
use faer::linalg::matmul::matmul;
use faer::{Accum, MatMut, MatRef, Par};

/// Where the (1,1) block of T is stored (Fortran LDBLK).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Ldblk {
    /// 'C': in the first block of `tc`.
    Column,
    /// 'R': in the first block of `tr`.
    Row,
}

/// MB02KD: `c = alpha * op(T) * b + beta * c`, T the `m*k`-by-`n*l` block
/// Toeplitz matrix with `k`-by-`l` blocks given by its first block column
/// `tc` and first block row `tr`.
///
/// With `Ldblk::Column`, `tc` is `m*k`-by-`l` (blocks 1..m of the first
/// block column) and `tr` is `k`-by-`(n-1)*l` (blocks 2..n of the first row).
/// With `Ldblk::Row`, `tc` is `(m-1)*k`-by-`l` and `tr` is `k`-by-`n*l`.
/// `b` is `n*l`-by-r (`Trans::No`) or `m*k`-by-r (`Trans::Yes`); `c` has
/// `m*k` resp. `n*l` rows and r columns. When `alpha = 0`, `tc`, `tr` and `b`
/// are not referenced; when `beta = 0`, `c` need not be set on entry.
///
/// Rationale: the Fortran chooses between blockwise DGEMM and a fast Hartley
/// convolution for speed only; the blockwise product gives the same result
/// to rounding (SRS-003).
/// Reference: Req: SSS-MB02KD, plans/20261218_173616_complete-slicot-port.md
#[allow(clippy::too_many_arguments)]
pub fn mb02kd(
    ldblk: Ldblk,
    trans: Trans,
    k: usize,
    l: usize,
    m: usize,
    n: usize,
    alpha: f64,
    beta: f64,
    tc: MatRef<'_, f64>,
    tr: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
    mut c: MatMut<'_, f64>,
) -> Result<()> {
    let ltran = trans == Trans::Yes;
    let fullc = ldblk == Ldblk::Column;
    let (mk, nl) = (m * k, n * l);
    let r = c.ncols();
    let lmult = alpha != 0.0;
    if lmult {
        let tcr = if fullc { mk } else { m.saturating_sub(1) * k };
        if tc.nrows() < tcr || (tcr > 0 && tc.ncols() < l) {
            return Err(Error::IllegalArgument("TC"));
        }
        let trc = if fullc { n.saturating_sub(1) * l } else { nl };
        if tr.ncols() < trc || (trc > 0 && tr.nrows() < k) {
            return Err(Error::IllegalArgument("TR"));
        }
        let brows = if ltran { mk } else { nl };
        if b.nrows() < brows || b.ncols() != r {
            return Err(Error::IllegalArgument("B"));
        }
    }
    let crows = if ltran { nl } else { mk };
    if c.nrows() < crows {
        return Err(Error::IllegalArgument("C"));
    }
    let mut c = c.as_mut().subrows_mut(0, crows);
    if beta == 0.0 {
        c.fill(0.0);
    } else if beta != 1.0 {
        c *= faer::Scale(beta);
    }
    if !lmult || mk.min(nl).min(r) == 0 {
        return Ok(());
    }
    // Block (i, j) of T, 0-based.
    let block = |i: usize, j: usize| -> MatRef<'_, f64> {
        if i >= j {
            let d = i - j;
            if fullc {
                tc.submatrix(d * k, 0, k, l)
            } else if d == 0 {
                tr.submatrix(0, 0, k, l)
            } else {
                tc.submatrix((d - 1) * k, 0, k, l)
            }
        } else {
            let d = j - i;
            if fullc {
                tr.submatrix(0, (d - 1) * l, k, l)
            } else {
                tr.submatrix(0, d * l, k, l)
            }
        }
    };
    for i in 0..m {
        for j in 0..n {
            let t = block(i, j);
            if ltran {
                matmul(
                    c.as_mut().subrows_mut(j * l, l),
                    Accum::Add,
                    t.transpose(),
                    b.subrows(i * k, k),
                    alpha,
                    Par::Seq,
                );
            } else {
                matmul(c.as_mut().subrows_mut(i * k, k), Accum::Add, t, b.subrows(j * l, l), alpha, Par::Seq);
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::{mat, Mat};

    /// Dense T built from the column-stored blocks.
    fn dense(tc: &Mat<f64>, tr: &Mat<f64>, k: usize, l: usize, m: usize, n: usize) -> Mat<f64> {
        Mat::from_fn(m * k, n * l, |p, q| {
            let (i, j) = (p / k, q / l);
            if i >= j {
                tc[((i - j) * k + p % k, q % l)]
            } else {
                tr[(p % k, (j - i - 1) * l + q % l)]
            }
        })
    }

    #[test]
    fn matches_dense_both_layouts() {
        let (k, l, m, n) = (2, 1, 3, 2);
        let tc = mat![[1.0], [2.0], [3.0], [-1.0], [0.5], [4.0]];
        let tr = mat![[7.0], [-2.0]];
        let t = dense(&tc, &tr, k, l, m, n);
        let b = mat![[1.0, 2.0], [3.0, -1.0]];
        let c0 = Mat::<f64>::from_fn(6, 2, |i, j| (i + 2 * j) as f64);
        let mut c = c0.clone();
        mb02kd(Ldblk::Column, Trans::No, k, l, m, n, 2.0, 0.5, tc.as_ref(), tr.as_ref(), b.as_ref(), c.as_mut())
            .unwrap();
        let exp: Mat<f64> = &t * &b * 2.0 + &c0 * 0.5;
        assert!((&c - &exp).norm_max() < 1e-13);
        // Row layout: first block of tr is the (1,1) block.
        let tc2 = tc.subrows(k, 2 * k).to_owned();
        let tr2 = mat![[1.0, 7.0], [2.0, -2.0]];
        let b3 = Mat::<f64>::from_fn(6, 2, |i, j| (i as f64) - (j as f64));
        let mut c2 = Mat::<f64>::zeros(2, 2);
        mb02kd(Ldblk::Row, Trans::Yes, k, l, m, n, 1.0, 0.0, tc2.as_ref(), tr2.as_ref(), b3.as_ref(), c2.as_mut())
            .unwrap();
        let exp: Mat<f64> = t.transpose() * &b3;
        assert!((&c2 - &exp).norm_max() < 1e-13);
    }

    #[test]
    fn alpha_zero_scales_only() {
        let e = Mat::<f64>::zeros(0, 0);
        let mut c = mat![[2.0], [4.0]];
        mb02kd(Ldblk::Column, Trans::No, 1, 1, 2, 2, 0.0, 0.5, e.as_ref(), e.as_ref(), e.as_ref(), c.as_mut()).unwrap();
        assert_eq!(c, mat![[1.0], [2.0]]);
    }
}
