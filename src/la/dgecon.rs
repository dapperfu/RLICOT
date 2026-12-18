//! DGECON (NORM = '1') with the DLACN2 1-norm estimator.
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::la::dgetrf::dgetrs_col;
use faer::MatRef;

/// DLACN2: Hager/Higham estimate of the 1-norm of an n-by-n operator.
/// `apply(x, trans)` overwrites `x` with `B x` (`trans = false`) or
/// `B^T x` (`trans = true`). Follows the reference iteration exactly.
pub fn dlacn2(n: usize, mut apply: impl FnMut(&mut [f64], bool)) -> f64 {
    if n == 0 {
        return 0.0;
    }
    let sgn = |v: f64| if v >= 0.0 { 1.0 } else { -1.0 };
    let asum = |x: &[f64]| x.iter().map(|v| v.abs()).sum::<f64>();
    let idamax = |x: &[f64]| {
        let mut j = 0;
        for i in 1..x.len() {
            if x[i].abs() > x[j].abs() {
                j = i;
            }
        }
        j
    };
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
        x.fill(0.0);
        x[j] = 1.0;
        apply(&mut x, false);
        let v = x.clone();
        let estold = est;
        est = asum(&v);
        if x.iter().zip(&isgn).all(|(&xi, &s)| sgn(xi) == s) || est <= estold {
            break;
        }
        for i in 0..n {
            x[i] = sgn(x[i]);
            isgn[i] = x[i];
        }
        apply(&mut x, true);
        let jlast = j;
        j = idamax(&x);
        if x[jlast] != x[j].abs() && iter < 5 {
            iter += 1;
            continue;
        }
        break;
    }
    let mut altsgn = 1.0;
    for (i, xi) in x.iter_mut().enumerate() {
        *xi = altsgn * (1.0 + i as f64 / (n - 1) as f64);
        altsgn = -altsgn;
    }
    apply(&mut x, false);
    let temp = 2.0 * asum(&x) / (3 * n) as f64;
    est.max(temp)
}

/// DGECON (1-norm): reciprocal condition estimate of A from its
/// [`crate::la::dgetrf::dgetrf`] factors and `anorm` = ||A||_1.
/// Triangular solves are unscaled (DLATRS without overflow scaling).
pub fn dgecon(lu: MatRef<'_, f64>, ipiv: &[usize], anorm: f64) -> f64 {
    let n = lu.nrows();
    if n == 0 {
        return 1.0;
    }
    if anorm == 0.0 || !anorm.is_finite() {
        return 0.0;
    }
    let ainvnm = dlacn2(n, |x, t| dgetrs_col(lu, ipiv, t, x));
    if ainvnm != 0.0 && ainvnm.is_finite() { (1.0 / ainvnm) / anorm } else { 0.0 }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::la::dgetrf::dgetrf;
    use faer::mat;

    #[test]
    fn estimates_exact_small_cases() {
        // diag(1, 1e-3): ||A||_1 = 1, ||A^-1||_1 = 1e3.
        let mut a = mat![[1.0, 0.0], [0.0, 1e-3]];
        let (ipiv, _) = dgetrf(a.as_mut());
        assert!((dgecon(a.as_ref(), &ipiv, 1.0) - 1e-3).abs() < 1e-15);
        // [[2,1],[1,3]]: inverse = [[3,-1],[-1,2]]/5, 1-norm 4/5; ||A||_1 = 4.
        let mut b = mat![[2.0, 1.0], [1.0, 3.0]];
        let (ipiv, _) = dgetrf(b.as_mut());
        assert!((dgecon(b.as_ref(), &ipiv, 4.0) - 1.0 / 3.2).abs() < 1e-14);
        assert_eq!(dlacn2(1, |x, _| x[0] *= -5.0), 5.0);
    }
}
