//! DSYTRS: solve `A X = B` with the DSYTRF factorization, ported from reference LAPACK.
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::types::Uplo;
use faer::{MatMut, MatRef};

/// DSYTRS: overwrite `b` by `A^-1 b`, where the `uplo` triangle of `f` and
/// `ipiv` hold the factorization of A from [`crate::la::dsytrf::dsytrf`].
/// Purpose: solves SB02ND's indefinite system with the factored R in LAPACK storage.
/// Reference: plans/20261218_173616_complete-slicot-port.md
pub fn dsytrs(uplo: Uplo, f: MatRef<'_, f64>, ipiv: &[isize], mut b: MatMut<'_, f64>) {
    let n = f.nrows();
    let nrhs = b.ncols();
    let a = |i: usize, j: usize| f[(i - 1, j - 1)];
    let swap = |b: &mut MatMut<'_, f64>, r1: usize, r2: usize| {
        if r1 != r2 {
            for j in 0..nrhs {
                let t = b[(r1 - 1, j)];
                b[(r1 - 1, j)] = b[(r2 - 1, j)];
                b[(r2 - 1, j)] = t;
            }
        }
    };
    // B(rows) -= A(rows, c) * B(src, :)
    let ger = |b: &mut MatMut<'_, f64>, rows: std::ops::Range<usize>, c: usize, src: usize| {
        for j in 0..nrhs {
            let s = b[(src - 1, j)];
            for i in rows.clone() {
                b[(i - 1, j)] -= a(i, c) * s;
            }
        }
    };
    // B(dst, :) -= A(rows, c)' * B(rows, :)
    let gemv = |b: &mut MatMut<'_, f64>, rows: std::ops::Range<usize>, c: usize, dst: usize| {
        for j in 0..nrhs {
            let s: f64 = rows.clone().map(|i| a(i, c) * b[(i - 1, j)]).sum();
            b[(dst - 1, j)] -= s;
        }
    };
    let solve2 = |b: &mut MatMut<'_, f64>, r1: usize, r2: usize, off: f64, d1: f64, d2: f64| {
        let akm1 = d1 / off;
        let ak = d2 / off;
        let denom = akm1 * ak - 1.0;
        for j in 0..nrhs {
            let bkm1 = b[(r1 - 1, j)] / off;
            let bk = b[(r2 - 1, j)] / off;
            b[(r1 - 1, j)] = (ak * bkm1 - bk) / denom;
            b[(r2 - 1, j)] = (akm1 * bk - bkm1) / denom;
        }
    };
    if uplo == Uplo::Upper {
        let mut k = n;
        while k >= 1 {
            if ipiv[k - 1] > 0 {
                swap(&mut b, k, ipiv[k - 1] as usize);
                ger(&mut b, 1..k, k, k);
                let d = a(k, k);
                for j in 0..nrhs {
                    b[(k - 1, j)] /= d;
                }
                k -= 1;
            } else {
                swap(&mut b, k - 1, (-ipiv[k - 1]) as usize);
                ger(&mut b, 1..k - 1, k, k);
                ger(&mut b, 1..k - 1, k - 1, k - 1);
                solve2(&mut b, k - 1, k, a(k - 1, k), a(k - 1, k - 1), a(k, k));
                k -= 2;
            }
        }
        let mut k = 1;
        while k <= n {
            if ipiv[k - 1] > 0 {
                gemv(&mut b, 1..k, k, k);
                swap(&mut b, k, ipiv[k - 1] as usize);
                k += 1;
            } else {
                gemv(&mut b, 1..k, k, k);
                gemv(&mut b, 1..k, k + 1, k + 1);
                swap(&mut b, k, (-ipiv[k - 1]) as usize);
                k += 2;
            }
        }
    } else {
        let mut k = 1;
        while k <= n {
            if ipiv[k - 1] > 0 {
                swap(&mut b, k, ipiv[k - 1] as usize);
                ger(&mut b, k + 1..n + 1, k, k);
                let d = a(k, k);
                for j in 0..nrhs {
                    b[(k - 1, j)] /= d;
                }
                k += 1;
            } else {
                swap(&mut b, k + 1, (-ipiv[k - 1]) as usize);
                ger(&mut b, k + 2..n + 1, k, k);
                ger(&mut b, k + 2..n + 1, k + 1, k + 1);
                solve2(&mut b, k, k + 1, a(k + 1, k), a(k, k), a(k + 1, k + 1));
                k += 2;
            }
        }
        let mut k = n;
        while k >= 1 {
            if ipiv[k - 1] > 0 {
                gemv(&mut b, k + 1..n + 1, k, k);
                swap(&mut b, k, ipiv[k - 1] as usize);
                k -= 1;
            } else {
                gemv(&mut b, k + 1..n + 1, k, k);
                gemv(&mut b, k + 1..n + 1, k - 1, k - 1);
                swap(&mut b, k, (-ipiv[k - 1]) as usize);
                k -= 2;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::la::dsytrf::dsytrf;
    use faer::{mat, Mat};

    #[test]
    fn solves_indefinite() {
        let full = mat![
            [0.0, 1.0, 2.0, -1.0, 0.3],
            [1.0, 0.0, 3.0, 0.5, -2.0],
            [2.0, 3.0, -1.0, 1.0, 0.0],
            [-1.0, 0.5, 1.0, 0.1, 4.0],
            [0.3, -2.0, 0.0, 4.0, 1.0]
        ];
        let x = Mat::from_fn(5, 2, |i, j| (i as f64) - 2.0 * j as f64 + 0.5);
        let rhs = &full * &x;
        for uplo in [Uplo::Upper, Uplo::Lower] {
            let mut f = full.clone();
            let (ipiv, info) = dsytrf(uplo, f.as_mut());
            assert_eq!(info, None);
            let mut b = rhs.clone();
            dsytrs(uplo, f.as_ref(), &ipiv, b.as_mut());
            assert!((&b - &x).norm_max() < 1e-12, "{uplo:?}");
        }
    }
}
