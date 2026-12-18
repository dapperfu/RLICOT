//! DLACN2: Higham/Hager estimate of the 1-norm of a matrix given only
//! products with it. The reverse-communication loop of the reference
//! routine becomes a callback; the iteration sequence is unchanged.
//! Reference: plans/20261218_173616_complete-slicot-port.md

fn asum(x: &[f64]) -> f64 {
    x.iter().map(|v| v.abs()).sum()
}

/// First index of the largest `|x(i)|` (IDAMAX); 0 for an empty slice.
pub fn idamax(x: &[f64]) -> usize {
    let mut j = 0;
    for i in 1..x.len() {
        if x[i].abs() > x[j].abs() {
            j = i;
        }
    }
    j
}

/// DLACN2: estimate `||A||_1` for an n-by-n `A`. `apply(x, kase)` must
/// overwrite `x` by `A x` (`kase == 1`) or `A^T x` (`kase == 2`); it returns
/// `false` to abort, in which case `None` is returned.
pub fn dlacn2(n: usize, mut apply: impl FnMut(&mut [f64], i32) -> bool) -> Option<f64> {
    const ITMAX: usize = 5;
    if n == 0 {
        return Some(0.0);
    }
    let sgn = |v: f64| if v >= 0.0 { 1.0 } else { -1.0 };
    let mut x = vec![1.0 / n as f64; n];
    if !apply(&mut x, 1) {
        return None;
    }
    if n == 1 {
        return Some(x[0].abs());
    }
    let mut est = asum(&x);
    let mut isgn = vec![0.0; n];
    for i in 0..n {
        x[i] = sgn(x[i]);
        isgn[i] = x[i];
    }
    if !apply(&mut x, 2) {
        return None;
    }
    let mut j = idamax(&x);
    let mut iter = 2;
    loop {
        // Label 50: x = e_j.
        x.iter_mut().for_each(|v| *v = 0.0);
        x[j] = 1.0;
        if !apply(&mut x, 1) {
            return None;
        }
        let estold = est;
        est = asum(&x);
        let changed = (0..n).any(|i| sgn(x[i]) != isgn[i]);
        if !changed || est <= estold {
            break;
        }
        for i in 0..n {
            x[i] = sgn(x[i]);
            isgn[i] = x[i];
        }
        if !apply(&mut x, 2) {
            return None;
        }
        let jlast = j;
        j = idamax(&x);
        if x[jlast] != x[j].abs() && iter < ITMAX {
            iter += 1;
            continue;
        }
        break;
    }
    // Label 120: alternating-sign test vector.
    let mut altsgn = 1.0;
    for (i, v) in x.iter_mut().enumerate() {
        *v = altsgn * (1.0 + i as f64 / (n - 1) as f64);
        altsgn = -altsgn;
    }
    if !apply(&mut x, 1) {
        return None;
    }
    let temp = 2.0 * (asum(&x) / (3 * n) as f64);
    Some(if temp > est { temp } else { est })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_small() {
        let a = [[1.0, -4.0], [2.0, 3.0]];
        let est = dlacn2(2, |x, k| {
            let y = if k == 1 {
                [a[0][0] * x[0] + a[0][1] * x[1], a[1][0] * x[0] + a[1][1] * x[1]]
            } else {
                [a[0][0] * x[0] + a[1][0] * x[1], a[0][1] * x[0] + a[1][1] * x[1]]
            };
            x.copy_from_slice(&y);
            true
        })
        .unwrap();
        assert!((est - 7.0).abs() < 1e-14);
        assert_eq!(idamax(&[1.0, -3.0, 3.0]), 1);
    }
}
