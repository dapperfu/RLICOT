//! MB03QY: standardize/split a 2-by-2 diagonal block of a quasi-triangular
//! matrix (SSS-MB03QY).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::dlanv2::dlanv2;
use faer::MatMut;

/// Purpose: put the block `A(l:l+1, l:l+1)` in LAPACK standard form (or split
/// it when its eigenvalues are real), updating `A <- UT^T A UT`, `U <- U UT`.
/// Reference: Req: SSS-MB03QY, plans/20261218_173616_complete-slicot-port.md
///
/// `l` is 0-based, `0 <= l < n-1`. Returns `(e1, e2)`: the two real
/// eigenvalues, or the real part and positive imaginary part.
pub fn mb03qy(l: usize, mut a: MatMut<'_, f64>, mut u: MatMut<'_, f64>) -> Result<(f64, f64)> {
    let n = a.nrows();
    if n < 2 {
        return Err(Error::IllegalArgument("N"));
    }
    if l + 1 >= n {
        return Err(Error::IllegalArgument("L"));
    }
    if a.ncols() != n {
        return Err(Error::IllegalArgument("A"));
    }
    if u.nrows() != n || u.ncols() != n {
        return Err(Error::IllegalArgument("U"));
    }
    let l1 = l + 1;
    let r = dlanv2(a[(l, l)], a[(l, l1)], a[(l1, l)], a[(l1, l1)]);
    a[(l, l)] = r.a;
    a[(l, l1)] = r.b;
    a[(l1, l)] = r.c;
    a[(l1, l1)] = r.d;
    let e1 = r.rt1r;
    let e2 = if r.rt1i == 0.0 { r.rt2r } else { r.rt1i };
    let (cs, sn) = (r.cs, r.sn);
    // DROT on rows l, l1 (columns right of the block) and columns l, l1.
    for j in l1 + 1..n {
        let (x, y) = (a[(l, j)], a[(l1, j)]);
        a[(l, j)] = cs * x + sn * y;
        a[(l1, j)] = cs * y - sn * x;
    }
    for i in 0..l {
        let (x, y) = (a[(i, l)], a[(i, l1)]);
        a[(i, l)] = cs * x + sn * y;
        a[(i, l1)] = cs * y - sn * x;
    }
    for i in 0..n {
        let (x, y) = (u[(i, l)], u[(i, l1)]);
        u[(i, l)] = cs * x + sn * y;
        u[(i, l1)] = cs * y - sn * x;
    }
    Ok((e1, e2))
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::{mat, Mat};

    fn similar(a0: &Mat<f64>, a: &Mat<f64>, u: &Mat<f64>) {
        let r: Mat<f64> = u * a * u.transpose();
        for i in 0..3 {
            for j in 0..3 {
                assert!((r[(i, j)] - a0[(i, j)]).abs() < 1e-13);
            }
        }
    }

    #[test]
    fn split_and_standardize() {
        let a0 = mat![[1.0, 2.0, 3.0], [0.0, 4.0, 1.0], [0.0, 2.0, 3.0]];
        let mut a = a0.clone();
        let mut u = Mat::<f64>::identity(3, 3);
        let (e1, e2) = mb03qy(1, a.as_mut(), u.as_mut()).unwrap();
        assert_eq!(a[(2, 1)], 0.0);
        assert!((e1 + e2 - 7.0).abs() < 1e-13 && (e1 * e2 - 10.0).abs() < 1e-12);
        similar(&a0, &a, &u);

        let a0 = mat![[1.0, -2.0, 3.0], [3.0, 2.0, 1.0], [0.0, 0.0, 3.0]];
        let mut a = a0.clone();
        let mut u = Mat::<f64>::identity(3, 3);
        let (e1, e2) = mb03qy(0, a.as_mut(), u.as_mut()).unwrap();
        assert_eq!(a[(0, 0)], a[(1, 1)]);
        assert!((e1 - 1.5).abs() < 1e-14 && e2 > 0.0);
        similar(&a0, &a, &u);
        assert!(mb03qy(2, a.as_mut(), u.as_mut()).is_err());
    }
}
