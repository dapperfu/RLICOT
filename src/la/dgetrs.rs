//! DGETRS: solve `op(A)*X = B` with the LU factors from DGETRF.
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::types::Trans;
use faer::{MatMut, MatRef};

/// DGETRS: overwrite `b` with the solution of `op(A)*X = B`, where `lu` and
/// `ipiv` are the output of [`crate::la::dgetrf::dgetrf`] for square `A`.
pub fn dgetrs(trans: Trans, lu: MatRef<'_, f64>, ipiv: &[usize], mut b: MatMut<'_, f64>) {
    let n = lu.nrows();
    assert!(lu.ncols() == n && b.nrows() == n && ipiv.len() == n);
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
            for i in 0..n {
                let s = b[(i, c)];
                for k in i + 1..n {
                    b[(k, c)] -= lu[(k, i)] * s;
                }
            }
            for i in (0..n).rev() {
                b[(i, c)] /= lu[(i, i)];
                let s = b[(i, c)];
                for k in 0..i {
                    b[(k, c)] -= lu[(k, i)] * s;
                }
            }
        }
    } else {
        for c in 0..b.ncols() {
            for i in 0..n {
                let mut s = b[(i, c)];
                for k in 0..i {
                    s -= lu[(k, i)] * b[(k, c)];
                }
                b[(i, c)] = s / lu[(i, i)];
            }
            for i in (0..n).rev() {
                let mut s = b[(i, c)];
                for k in i + 1..n {
                    s -= lu[(k, i)] * b[(k, c)];
                }
                b[(i, c)] = s;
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
    use faer::mat;

    #[test]
    fn solves() {
        let a = mat![[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 10.0]];
        let x = mat![[1.0, -1.0], [2.0, 0.5], [3.0, 4.0]];
        let mut lu = a.clone();
        let (ipiv, _) = dgetrf(lu.as_mut());
        for t in [Trans::No, Trans::Yes] {
            let opa = if t == Trans::No { a.clone() } else { a.transpose().to_owned() };
            let mut b = &opa * &x;
            dgetrs(t, lu.as_ref(), &ipiv, b.as_mut());
            for i in 0..3 {
                for j in 0..2 {
                    assert!((b[(i, j)] - x[(i, j)]).abs() < 1e-12);
                }
            }
        }
    }
}
