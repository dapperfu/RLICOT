//! DTRSV: triangular solve with one right-hand side.
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::types::{Diag, Trans, Uplo};
use faer::{ColMut, MatRef};

/// DTRSV: `x := op(a)^{-1} x` for triangular `a` (only the `uplo` triangle
/// is read). No singularity test is made, as in reference BLAS.
pub fn dtrsv(uplo: Uplo, trans: Trans, diag: Diag, a: MatRef<'_, f64>, mut x: ColMut<'_, f64>) {
    let n = a.nrows();
    assert_eq!(a.ncols(), n);
    assert_eq!(x.nrows(), n);
    let lower = (uplo == Uplo::Lower) != (trans == Trans::Yes);
    let el = |i: usize, j: usize| if trans == Trans::Yes { a[(j, i)] } else { a[(i, j)] };
    let solve = |i: usize, s: f64| if diag == Diag::Unit { s } else { s / el(i, i) };
    if lower {
        for i in 0..n {
            let mut s = x[i];
            for j in 0..i {
                s -= el(i, j) * x[j];
            }
            x[i] = solve(i, s);
        }
    } else {
        for i in (0..n).rev() {
            let mut s = x[i];
            for j in i + 1..n {
                s -= el(i, j) * x[j];
            }
            x[i] = solve(i, s);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::la::level2::dtrmv;
    use faer::{col, mat};

    #[test]
    fn inverts_trmv() {
        let a = mat![[2.0, 1.0, 3.0], [99.0, 4.0, 5.0], [7.0, 99.0, 8.0]];
        let x0 = col![1.0, -2.0, 3.0];
        for uplo in [Uplo::Upper, Uplo::Lower] {
            for trans in [Trans::No, Trans::Yes] {
                for diag in [Diag::NonUnit, Diag::Unit] {
                    let mut x = x0.clone();
                    dtrmv(uplo, trans, diag, a.as_ref(), x.as_mut());
                    dtrsv(uplo, trans, diag, a.as_ref(), x.as_mut());
                    for i in 0..3 {
                        assert!((x[i] - x0[i]).abs() < 1e-12);
                    }
                }
            }
        }
    }
}
