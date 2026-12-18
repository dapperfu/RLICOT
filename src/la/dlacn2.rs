//! DLACN2: estimate the 1-norm of a square matrix from products with it.
//! Reference: plans/20261218_173616_complete-slicot-port.md

/// DLACN2 (Hager/Higham estimator) with the reverse communication replaced
/// by a callback: `apply(x, transpose)` must overwrite `x` with `A x`
/// (`transpose == false`, LAPACK KASE = 1) or `A^T x` (KASE = 2).
/// Returns the estimate of `||A||_1` for the `n x n` operator.
pub fn dlacn2(n: usize, mut apply: impl FnMut(&mut [f64], bool)) -> f64 {
    const ITMAX: usize = 5;
    if n == 0 {
        return 0.0;
    }
    let asum = |x: &[f64]| x.iter().map(|v| v.abs()).sum::<f64>();
    let idamax = |x: &[f64]| {
        let mut k = 0;
        for i in 1..x.len() {
            if x[i].abs() > x[k].abs() {
                k = i;
            }
        }
        k
    };
    let sgn = |v: f64| if v >= 0.0 { 1.0 } else { -1.0 };
    let mut x = vec![1.0 / n as f64; n];
    apply(&mut x, false);
    if n == 1 {
        return x[0].abs();
    }
    let mut est = asum(&x);
    let mut isgn: Vec<f64> = x.iter().map(|&v| sgn(v)).collect();
    x.copy_from_slice(&isgn);
    apply(&mut x, true);
    let mut j = idamax(&x);
    let mut iter = 2;
    loop {
        // Label 50: X = e_j.
        x.iter_mut().for_each(|v| *v = 0.0);
        x[j] = 1.0;
        apply(&mut x, false);
        let estold = est;
        est = asum(&x);
        let same = x.iter().zip(&isgn).all(|(&v, &s)| sgn(v) == s);
        if same || est <= estold {
            break;
        }
        for (v, s) in x.iter_mut().zip(isgn.iter_mut()) {
            *v = sgn(*v);
            *s = *v;
        }
        apply(&mut x, true);
        let jlast = j;
        j = idamax(&x);
        if x[jlast] != x[j].abs() && iter < ITMAX {
            iter += 1;
            continue;
        }
        break;
    }
    // Label 120: alternating-sign test vector.
    let mut alt = 1.0;
    for (i, v) in x.iter_mut().enumerate() {
        *v = alt * (1.0 + i as f64 / (n - 1) as f64);
        alt = -alt;
    }
    apply(&mut x, false);
    let temp = 2.0 * asum(&x) / (3 * n) as f64;
    est.max(temp)
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::mat;

    #[test]
    fn estimates() {
        let a = mat![[1.0, -2.0, 0.5], [3.0, 4.0, -1.0], [0.0, 1.0, 7.0]];
        let est = dlacn2(3, |x, t| {
            let op = if t { a.transpose().to_owned() } else { a.clone() };
            let y: Vec<f64> = (0..3).map(|i| (0..3).map(|k| op[(i, k)] * x[k]).sum()).collect();
            x.copy_from_slice(&y);
        });
        // Exact 1-norm is 8.5; LAPACK's iteration stops at column 2 (sum 7)
        // because the sign vector repeats (hand-traced reference behaviour).
        assert_eq!(est, 7.0);
        let d = mat![[1.0, 0.0], [0.0, -5.0]];
        assert_eq!(dlacn2(2, |x, _| x[1] *= d[(1, 1)]), 5.0);
        assert_eq!(dlacn2(1, |x, _| x[0] *= -3.0), 3.0);
    }
}
