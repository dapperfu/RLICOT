//! DLACN2: Hager/Higham estimate of the 1-norm of a matrix known only
//! through products with it and its transpose.
//! Reference: plans/20261218_173616_complete-slicot-port.md

use faer::Col;

/// DLACN2: estimate of `||A||_1` for an `n`-by-`n` operator. The reverse
/// communication of the Fortran routine becomes the callback `apply(x, trans)`,
/// which must overwrite `x` with `A * x` (`trans == false`) or `A^T * x`.
/// The iteration (start vector, at most 5 steps, alternating-sign fallback)
/// is that of reference LAPACK, so estimates agree with DLACN2.
pub fn dlacn2(n: usize, mut apply: impl FnMut(&mut Col<f64>, bool)) -> f64 {
    if n == 0 {
        return 0.0;
    }
    let asum = |x: &Col<f64>| (0..n).map(|i| x[i].abs()).sum::<f64>();
    let sgn = |v: f64| if v >= 0.0 { 1.0 } else { -1.0 };
    let idamax = |x: &Col<f64>| {
        let mut j = 0;
        for i in 1..n {
            if x[i].abs() > x[j].abs() {
                j = i;
            }
        }
        j
    };
    let mut x = Col::<f64>::from_fn(n, |_| 1.0 / n as f64);
    apply(&mut x, false);
    if n == 1 {
        return x[0].abs();
    }
    let mut est = asum(&x);
    let mut isgn: Vec<f64> = (0..n).map(|i| sgn(x[i])).collect();
    for i in 0..n {
        x[i] = isgn[i];
    }
    apply(&mut x, true);
    let mut j = idamax(&x);
    let mut iter = 2;
    loop {
        x.fill(0.0);
        x[j] = 1.0;
        apply(&mut x, false);
        let estold = est;
        est = asum(&x);
        if (0..n).all(|i| sgn(x[i]) == isgn[i]) || est <= estold {
            break;
        }
        for i in 0..n {
            isgn[i] = sgn(x[i]);
            x[i] = isgn[i];
        }
        apply(&mut x, true);
        let jlast = j;
        j = idamax(&x);
        if x[jlast] == x[j].abs() || iter >= 5 {
            break;
        }
        iter += 1;
    }
    let mut altsgn = 1.0;
    for i in 0..n {
        x[i] = altsgn * (1.0 + i as f64 / (n - 1) as f64);
        altsgn = -altsgn;
    }
    apply(&mut x, false);
    let temp = 2.0 * asum(&x) / (3 * n) as f64;
    est.max(temp)
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::{mat, Mat};

    #[test]
    fn exact_for_small_matrices() {
        let a = mat![[1.0, -2.0, 0.5], [3.0, 4.0, -1.0], [0.0, 2.0, 6.0]];
        let est = dlacn2(3, |x, t| {
            let op = if t { a.transpose().to_owned() } else { a.clone() };
            *x = &op * &*x;
        });
        // Exact 1-norm is 8 (column 2); the estimator never overestimates.
        assert_eq!(est, 8.0);
        let d: Mat<f64> = Mat::from_fn(1, 1, |_, _| -3.0);
        assert_eq!(dlacn2(1, |x, _| *x = &d * &*x), 3.0);
    }
}
