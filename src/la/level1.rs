//! Level 1 BLAS: DDOT, DAXPY, DCOPY, DSCAL, DSWAP.
//! Reference: plans/20261218_171119_mb01-and-blas-helpers.md

use faer::{ColMut, ColRef};

/// DDOT: `x^T y`.
pub fn ddot(x: ColRef<'_, f64>, y: ColRef<'_, f64>) -> f64 {
    assert_eq!(x.nrows(), y.nrows());
    (0..x.nrows()).map(|i| x[i] * y[i]).sum()
}

/// DAXPY: `y += alpha * x`.
pub fn daxpy(alpha: f64, x: ColRef<'_, f64>, mut y: ColMut<'_, f64>) {
    assert_eq!(x.nrows(), y.nrows());
    if alpha == 0.0 {
        return;
    }
    for i in 0..x.nrows() {
        y[i] += alpha * x[i];
    }
}

/// DCOPY: `y = x`.
pub fn dcopy(x: ColRef<'_, f64>, mut y: ColMut<'_, f64>) {
    y.copy_from(x);
}

/// DSCAL: `x *= alpha`.
pub fn dscal(alpha: f64, mut x: ColMut<'_, f64>) {
    for i in 0..x.nrows() {
        x[i] *= alpha;
    }
}

/// DSWAP: exchange `x` and `y`.
pub fn dswap(mut x: ColMut<'_, f64>, mut y: ColMut<'_, f64>) {
    assert_eq!(x.nrows(), y.nrows());
    for i in 0..x.nrows() {
        std::mem::swap(&mut x[i], &mut y[i]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::col;

    #[test]
    fn level1() {
        let x = col![1.0, 2.0, 3.0];
        let mut y = col![4.0, 5.0, 6.0];
        assert_eq!(ddot(x.as_ref(), y.as_ref()), 32.0);
        daxpy(2.0, x.as_ref(), y.as_mut());
        assert_eq!(y, col![6.0, 9.0, 12.0]);
        dscal(0.5, y.as_mut());
        assert_eq!(y, col![3.0, 4.5, 6.0]);
        let mut z = col![0.0, 0.0, 0.0];
        dcopy(x.as_ref(), z.as_mut());
        assert_eq!(z, x);
        dswap(y.as_mut(), z.as_mut());
        assert_eq!(z, col![3.0, 4.5, 6.0]);
    }
}
