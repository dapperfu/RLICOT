//! DLACN2/DLACON: Hager-Higham estimate of the 1-norm of a real matrix.
//! Reference: plans/20261218_173616_complete-slicot-port.md

/// Estimate `||A||_1` for an `n`-by-`n` matrix seen only through products.
///
/// The Fortran reverse-communication loop is replaced by `apply(kase, x)`,
/// which must overwrite `x` with `A x` when `kase == 1` and with `A^T x`
/// when `kase == 2`. If `apply` returns `false` the estimation stops early
/// and `None` is returned (used by callers that abandon on overflow).
pub fn dlacn2<F>(n: usize, mut apply: F) -> Option<f64>
where
    F: FnMut(i32, &mut [f64]) -> bool,
{
    const ITMAX: usize = 5;
    if n == 0 {
        return Some(0.0);
    }
    let dasum = |x: &[f64]| x.iter().map(|v| v.abs()).sum::<f64>();
    let idamax = |x: &[f64]| {
        let mut j = 0;
        for i in 1..x.len() {
            if x[i].abs() > x[j].abs() {
                j = i;
            }
        }
        j
    };
    let sign = |v: f64| if v >= 0.0 { 1.0 } else { -1.0 };
    let mut x = vec![1.0 / n as f64; n];
    if !apply(1, &mut x) {
        return None;
    }
    if n == 1 {
        return Some(x[0].abs());
    }
    let mut est = dasum(&x);
    let mut isgn = vec![0.0; n];
    for i in 0..n {
        x[i] = sign(x[i]);
        isgn[i] = x[i];
    }
    if !apply(2, &mut x) {
        return None;
    }
    let mut j = idamax(&x);
    let mut iter = 2;
    loop {
        // Main loop (label 50): x = e_j.
        x.iter_mut().for_each(|v| *v = 0.0);
        x[j] = 1.0;
        if !apply(1, &mut x) {
            return None;
        }
        let estold = est;
        est = dasum(&x);
        let repeated = (0..n).all(|i| sign(x[i]) == isgn[i]);
        if repeated || est <= estold {
            break;
        }
        for i in 0..n {
            x[i] = sign(x[i]);
            isgn[i] = x[i];
        }
        if !apply(2, &mut x) {
            return None;
        }
        let jlast = j;
        j = idamax(&x);
        if x[jlast] != x[j].abs() && iter < ITMAX {
            iter += 1;
        } else {
            break;
        }
    }
    // Label 120: alternating-sign test vector.
    let mut altsgn = 1.0;
    for i in 0..n {
        x[i] = altsgn * (1.0 + i as f64 / (n - 1) as f64);
        altsgn = -altsgn;
    }
    if !apply(1, &mut x) {
        return None;
    }
    let temp = 2.0 * (dasum(&x) / (3 * n) as f64);
    Some(if temp > est { temp } else { est })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_for_small_matrix() {
        let a = [[1.0, -2.0, 0.5], [3.0, 1.0, -1.0], [0.0, 4.0, 2.0]];
        let est = dlacn2(3, |kase, x| {
            let y: Vec<f64> = (0..3)
                .map(|i| (0..3).map(|k| if kase == 1 { a[i][k] } else { a[k][i] } * x[k]).sum())
                .collect();
            x.copy_from_slice(&y);
            true
        })
        .unwrap();
        // Column sums of |A|: 4, 7, 3.5.
        assert!((est - 7.0).abs() < 1e-14);
    }
}
