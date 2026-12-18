//! MB03RY: solve `-A X + X B = C` with A, B in real Schur form, bounding the
//! elementary blocks of X (SSS-MB03RY).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::dlasy2::dlasy2;
use faer::linalg::matmul::matmul;
use faer::{Accum, MatMut, MatRef, Par};

/// Purpose: Bartels-Stewart solve used by MB03RD for block diagonalization,
/// aborting when an elementary block of X exceeds `pmax` in infinity norm.
/// Reference: Req: SSS-MB03RY, plans/20261218_173616_complete-slicot-port.md
///
/// `a` is M-by-M, `b` N-by-N (elements below the Schur form not referenced);
/// `c` (M-by-N) is overwritten by X. Error INFO = 1 when a block norm exceeds
/// `pmax` (or scaling was needed); C is then partly overwritten.
pub fn mb03ry(pmax: f64, a: MatRef<'_, f64>, b: MatRef<'_, f64>, mut c: MatMut<'_, f64>) -> Result<()> {
    let m = a.nrows();
    let n = b.nrows();
    if a.ncols() != m {
        return Err(Error::IllegalArgument("A"));
    }
    if b.ncols() != n {
        return Err(Error::IllegalArgument("B"));
    }
    if c.nrows() != m || c.ncols() != n {
        return Err(Error::IllegalArgument("C"));
    }
    let mut l = 0;
    while l < n {
        let dl = if l + 1 < n && b[(l + 1, l)] != 0.0 { 2 } else { 1 };
        if l > 0 {
            let (left, mut right) = c.as_mut().split_at_col_mut(l);
            matmul(
                right.as_mut().subcols_mut(0, dl),
                Accum::Add,
                left.as_ref(),
                b.submatrix(0, l, l, dl),
                -1.0,
                Par::Seq,
            );
        }
        let mut kk = m; // one past the last row of the current block
        while kk > 0 {
            let dk = if kk > 1 && a[(kk - 1, kk - 2)] != 0.0 { 2 } else { 1 };
            let k = kk - dk;
            if kk < m {
                for j in l..l + dl {
                    for i in k..kk {
                        let mut s = 0.0;
                        for p in kk..m {
                            s += a[(i, p)] * c[(p, j)];
                        }
                        c[(i, j)] += s;
                    }
                }
            }
            let r = dlasy2(
                false,
                false,
                -1,
                a.submatrix(k, k, dk, dk),
                b.submatrix(l, l, dl, dl),
                c.as_ref().submatrix(k, l, dk, dl),
            );
            if r.scale != 1.0 || r.xnorm > pmax {
                return Err(Error::Computation { info: 1, reason: "an elementary submatrix of X exceeded PMAX" });
            }
            for j in 0..dl {
                for i in 0..dk {
                    c[(k + i, l + j)] = -r.x[(i, j)];
                }
            }
            kk = k;
        }
        l += dl;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::{mat, Mat};

    #[test]
    fn solves_sylvester() {
        let a = mat![[1.0, 2.0, 3.0], [-2.0, 1.0, 1.0], [0.0, 0.0, 4.0]];
        let b = mat![[-1.0, 1.0, 2.0], [0.0, -3.0, 1.0], [0.0, 2.0, -3.0]];
        let c0 = mat![[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]];
        let mut x = c0.clone();
        mb03ry(1e6, a.as_ref(), b.as_ref(), x.as_mut()).unwrap();
        let r: Mat<f64> = &x * &b - &a * &x;
        for i in 0..3 {
            for j in 0..3 {
                assert!((r[(i, j)] - c0[(i, j)]).abs() < 1e-12);
            }
        }
        let mut x = c0.clone();
        assert!(matches!(mb03ry(1e-3, a.as_ref(), b.as_ref(), x.as_mut()), Err(Error::Computation { info: 1, .. })));
    }
}
