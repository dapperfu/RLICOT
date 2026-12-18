//! DGETRS: solve `op(A) * X = B` with the LU factors from DGETRF.
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::types::Trans;
use faer::{MatMut, MatRef};

/// DGETRS: overwrite `b` with the solution of `op(A) x = b`, where `lu` and
/// `ipiv` are the output of `dgetrf` for the square `A`.
pub fn dgetrs(trans: Trans, lu: MatRef<'_, f64>, ipiv: &[usize], mut b: MatMut<'_, f64>) {
    let n = lu.nrows();
    assert_eq!(lu.ncols(), n);
    assert_eq!(b.nrows(), n);
    assert_eq!(ipiv.len(), n);
    let swap = |b: &mut MatMut<'_, f64>, i: usize, p: usize| {
        if i != p {
            for c in 0..b.ncols() {
                let t = b[(i, c)];
                b[(i, c)] = b[(p, c)];
                b[(p, c)] = t;
            }
        }
    };
    if trans == Trans::No {
        for (i, &p) in ipiv.iter().enumerate() {
            swap(&mut b, i, p);
        }
        for c in 0..b.ncols() {
            for j in 0..n {
                let x = b[(j, c)];
                if x != 0.0 {
                    for i in j + 1..n {
                        b[(i, c)] -= x * lu[(i, j)];
                    }
                }
            }
            for j in (0..n).rev() {
                if b[(j, c)] != 0.0 {
                    b[(j, c)] /= lu[(j, j)];
                    let x = b[(j, c)];
                    for i in 0..j {
                        b[(i, c)] -= x * lu[(i, j)];
                    }
                }
            }
        }
    } else {
        for c in 0..b.ncols() {
            for j in 0..n {
                let mut s = b[(j, c)];
                for i in 0..j {
                    s -= lu[(i, j)] * b[(i, c)];
                }
                b[(j, c)] = s / lu[(j, j)];
            }
            for j in (0..n).rev() {
                let mut s = b[(j, c)];
                for i in j + 1..n {
                    s -= lu[(i, j)] * b[(i, c)];
                }
                b[(j, c)] = s;
            }
        }
        for (i, &p) in ipiv.iter().enumerate().rev() {
            swap(&mut b, i, p);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::la::dgetrf::dgetrf;
    use faer::{mat, Mat};

    #[test]
    fn solves_both_transposes() {
        let a = mat![[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 10.0]];
        let x = mat![[1.0, -1.0], [2.0, 0.5], [3.0, 4.0]];
        let mut lu = a.clone();
        let (ipiv, _) = dgetrf(lu.as_mut());
        for t in [Trans::No, Trans::Yes] {
            let mut b: Mat<f64> = if t == Trans::No { &a * &x } else { a.transpose() * &x };
            dgetrs(t, lu.as_ref(), &ipiv, b.as_mut());
            for i in 0..3 {
                for j in 0..2 {
                    assert!((b[(i, j)] - x[(i, j)]).abs() < 1e-12);
                }
            }
        }
    }
}
