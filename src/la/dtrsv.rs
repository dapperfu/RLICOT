//! DTRSV: solve a triangular system with one right-hand side.
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::types::{Diag, Trans, Uplo};
use faer::{ColMut, MatRef};

/// DTRSV: overwrite `x` with `op(A)^{-1} x`, where `A` is the `uplo`
/// triangle of the square matrix `a` (the other triangle is not referenced).
/// No singularity test is made, as in BLAS.
pub fn dtrsv(uplo: Uplo, trans: Trans, diag: Diag, a: MatRef<'_, f64>, mut x: ColMut<'_, f64>) {
    let n = a.nrows();
    assert!(a.ncols() == n && x.nrows() == n);
    // op(A) is lower triangular when exactly one of (Lower, transposed) holds.
    let lower = (uplo == Uplo::Lower) != (trans == Trans::Yes);
    let at = |i: usize, j: usize| if trans == Trans::Yes { a[(j, i)] } else { a[(i, j)] };
    let order: Box<dyn Iterator<Item = usize>> = if lower { Box::new(0..n) } else { Box::new((0..n).rev()) };
    for i in order {
        let mut t = x[i];
        let range = if lower { 0..i } else { i + 1..n };
        for j in range {
            t -= at(i, j) * x[j];
        }
        if diag == Diag::NonUnit {
            t /= at(i, i);
        }
        x[i] = t;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::{col, mat};

    #[test]
    fn solves() {
        let a = mat![[2.0, 1.0, 3.0], [9.0, 4.0, 1.0], [9.0, 9.0, 5.0]];
        let b = col![1.0, 2.0, 3.0];
        for (uplo, trans, diag) in [
            (Uplo::Upper, Trans::No, Diag::NonUnit),
            (Uplo::Upper, Trans::Yes, Diag::Unit),
            (Uplo::Lower, Trans::No, Diag::Unit),
            (Uplo::Lower, Trans::Yes, Diag::NonUnit),
        ] {
            let mut t = crate::la::level3::triangle(uplo, diag, a.as_ref());
            if trans == Trans::Yes {
                t = t.transpose().to_owned();
            }
            let mut x = b.clone();
            dtrsv(uplo, trans, diag, a.as_ref(), x.as_mut());
            let r = &t * &x - &b;
            assert!(r.norm_max() < 1e-14);
        }
    }
}
