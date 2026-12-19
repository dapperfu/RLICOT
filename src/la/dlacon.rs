//! DLACON: Hager/Higham estimate of the 1-norm of a square linear operator
//! (the older LAPACK routine that SLICOT's SB03MD/SB03PD call).
//! Reference: plans/20261218_173616_complete-slicot-port.md

/// DLACON: estimate `||A||_1` of an n-by-n operator given only products.
/// `apply(x, transpose)` must overwrite `x` with `A x` (`transpose = false`)
/// or `A^T x` (`transpose = true`).
///
/// Purpose: SB03MD and SB03PD estimate SEP with DLACON, not DLACN2.
/// Rationale: DLACON takes signs with Fortran SIGN(ONE, X), so a negative zero gives -1, while
/// DLACN2 tests X >= 0. The estimator's inputs are unit vectors whose images often contain
/// signed zeros, and the two rules then follow different iterations.
/// Constraints: Otherwise identical to [`crate::la::dlacn2::dlacn2`].
/// Reference: plans/20261218_173616_complete-slicot-port.md
pub fn dlacon(n: usize, mut apply: impl FnMut(&mut [f64], bool)) -> f64 {
    const ITMAX: usize = 5;
    if n == 0 {
        return 0.0;
    }
    let sgn = |t: f64| 1.0f64.copysign(t);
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
    let mut isgn: Vec<f64> = x.iter().map(|&t| sgn(t)).collect();
    x.copy_from_slice(&isgn);
    apply(&mut x, true);
    let mut j = idamax(&x);
    let mut iter = 2;
    loop {
        x.iter_mut().for_each(|v| *v = 0.0);
        x[j] = 1.0;
        apply(&mut x, false);
        let estold = est;
        est = asum(&x);
        let same = x.iter().zip(&isgn).all(|(&t, &s)| sgn(t) == s);
        if same || est <= estold {
            break;
        }
        for (t, s) in x.iter_mut().zip(isgn.iter_mut()) {
            *s = sgn(*t);
            *t = *s;
        }
        apply(&mut x, true);
        let jlast = j;
        j = idamax(&x);
        if x[jlast] != x[j].abs() && iter < ITMAX {
            iter += 1;
        } else {
            break;
        }
    }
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

    #[test]
    fn negative_zero_sign() {
        // A = diag(1, -0 * 1): the image of 1/n has a -0.0 entry.
        let est = dlacon(2, |x, _| {
            x[1] *= -0.0;
        });
        assert_eq!(est, 1.0);
        let a = [[1.0, -2.0, 0.5], [3.0, 4.0, -1.0], [0.0, 1.0, 2.0]];
        let est = dlacon(3, |x, t| {
            let y: Vec<f64> = (0..3).map(|i| (0..3).map(|k| if t { a[k][i] } else { a[i][k] } * x[k]).sum()).collect();
            x.copy_from_slice(&y);
        });
        assert!((est - 7.0).abs() < 1e-14);
    }
}
