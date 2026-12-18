//! DSYMV: symmetric matrix-vector product using one stored triangle.
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::types::Uplo;
use faer::{ColMut, ColRef, MatRef};

/// DSYMV: `y = alpha * A x + beta * y`, where `A` is symmetric and only the
/// `uplo` triangle of `a` is referenced.
pub fn dsymv(uplo: Uplo, alpha: f64, a: MatRef<'_, f64>, x: ColRef<'_, f64>, beta: f64, mut y: ColMut<'_, f64>) {
    let n = a.nrows();
    for i in 0..n {
        let mut s = 0.0;
        for j in 0..n {
            let (r, c) = match uplo {
                Uplo::Upper if i <= j => (i, j),
                Uplo::Lower if i >= j => (i, j),
                _ => (j, i),
            };
            s += a[(r, c)] * x[j];
        }
        y[i] = if beta == 0.0 { alpha * s } else { alpha * s + beta * y[i] };
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::{col, mat};

    #[test]
    fn uses_one_triangle() {
        let a = mat![[2.0, 1.0], [f64::NAN, 3.0]];
        let mut y = col![1.0, 1.0];
        dsymv(Uplo::Upper, 1.0, a.as_ref(), col![1.0, 2.0].as_ref(), -1.0, y.as_mut());
        assert_eq!(y, col![3.0, 6.0]);
    }
}
