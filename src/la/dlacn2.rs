//! DLACN2: Hager/Higham estimate of the 1-norm of a matrix known only
//! through products. Reference: plans/20261218_173616_complete-slicot-port.md

use crate::types::Trans;
use faer::{Col, ColMut};

/// DLACN2: estimate `||B||_1` for an `n`-by-`n` matrix `B`. The Fortran
/// reverse communication is replaced by `apply(trans, x)`, which must
/// overwrite `x` with `B x` (`Trans::No`, KASE = 1) or `B^T x` (`Trans::Yes`,
/// KASE = 2). The sequence of products follows reference LAPACK.
pub fn dlacn2(n: usize, mut apply: impl FnMut(Trans, ColMut<'_, f64>)) -> f64 {
    const ITMAX: usize = 5;
    if n == 0 {
        return 0.0;
    }
    let sgn = |v: f64| if v >= 0.0 { 1.0 } else { -1.0 };
    let asum = |x: &Col<f64>| x.iter().map(|v| v.abs()).sum::<f64>();
    let idamax = |x: &Col<f64>| {
        let mut j = 0;
        for i in 1..x.nrows() {
            if x[i].abs() > x[j].abs() {
                j = i;
            }
        }
        j
    };
    let mut x = Col::<f64>::from_fn(n, |_| 1.0 / n as f64);
    apply(Trans::No, x.as_mut());
    if n == 1 {
        return x[0].abs();
    }
    let mut est = asum(&x);
    let mut isgn: Vec<f64> = (0..n).map(|i| sgn(x[i])).collect();
    for i in 0..n {
        x[i] = isgn[i];
    }
    apply(Trans::Yes, x.as_mut());
    let mut j = idamax(&x);
    let mut iter = 2;
    loop {
        // Main loop: x = e_j.
        x.fill(0.0);
        x[j] = 1.0;
        apply(Trans::No, x.as_mut());
        let estold = est;
        est = asum(&x);
        let repeated = (0..n).all(|i| sgn(x[i]) == isgn[i]);
        if repeated || est <= estold {
            break;
        }
        for i in 0..n {
            isgn[i] = sgn(x[i]);
            x[i] = isgn[i];
        }
        apply(Trans::Yes, x.as_mut());
        let jlast = j;
        j = idamax(&x);
        if x[jlast] != x[j].abs() && iter < ITMAX {
            iter += 1;
            continue;
        }
        break;
    }
    // Iteration complete; final stage with the alternating-sign vector.
    let mut altsgn = 1.0;
    for i in 0..n {
        x[i] = altsgn * (1.0 + i as f64 / (n - 1) as f64);
        altsgn = -altsgn;
    }
    apply(Trans::No, x.as_mut());
    let temp = 2.0 * asum(&x) / (3 * n) as f64;
    est.max(temp)
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::{mat, Mat};

    fn est(b: &Mat<f64>) -> f64 {
        dlacn2(b.nrows(), |t, mut x| {
            let op = if t == Trans::Yes { b.transpose().to_owned() } else { b.clone() };
            let y: Col<f64> = &op * x.as_ref();
            x.copy_from(&y);
        })
    }

    #[test]
    fn follows_reference_sequence() {
        let b = mat![[1.0, -2.0, 0.5], [3.0, 4.0, -1.0], [0.0, 1.0, 7.0]];
        // Column sums of |b| are 4, 7, 8.5. Traced by hand, reference DLACN2
        // stops at column 2 (sign vector repeats) and returns the lower bound 7.
        assert_eq!(est(&b), 7.0);
        let d = mat![[1.0, 0.0], [-9.0, 2.0]];
        assert_eq!(est(&d), 10.0);
        assert_eq!(est(&mat![[-3.0]]), 3.0);
        assert_eq!(dlacn2(0, |_, _| {}), 0.0);
    }
}
