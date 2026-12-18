//! ZLACN2/ZLACON: Hager-Higham estimate of the 1-norm of a complex matrix.
//! Reference: plans/20261218_173616_complete-slicot-port.md

use faer::c64;

/// Estimate `||A||_1` for an `n`-by-`n` complex matrix seen only through
/// products: `apply(kase, x)` overwrites `x` with `A x` (`kase == 1`) or
/// `A^H x` (`kase == 2`). Returning `false` from `apply` abandons the
/// estimate and yields `None`.
pub fn zlacn2<F>(n: usize, mut apply: F) -> Option<f64>
where
    F: FnMut(i32, &mut [c64]) -> bool,
{
    const ITMAX: usize = 5;
    if n == 0 {
        return Some(0.0);
    }
    let safmin = f64::MIN_POSITIVE;
    let sum = |x: &[c64]| x.iter().map(|v| v.norm()).sum::<f64>();
    let imax = |x: &[c64]| {
        let mut j = 0;
        for i in 1..x.len() {
            if x[i].norm() > x[j].norm() {
                j = i;
            }
        }
        j
    };
    let unit = |x: &mut [c64]| {
        for v in x.iter_mut() {
            let a = v.norm();
            *v = if a > safmin { *v / a } else { c64::new(1.0, 0.0) };
        }
    };
    let mut x = vec![c64::new(1.0 / n as f64, 0.0); n];
    if !apply(1, &mut x) {
        return None;
    }
    if n == 1 {
        return Some(x[0].norm());
    }
    let mut est = sum(&x);
    unit(&mut x);
    if !apply(2, &mut x) {
        return None;
    }
    let mut j = imax(&x);
    let mut iter = 2;
    loop {
        x.iter_mut().for_each(|v| *v = c64::new(0.0, 0.0));
        x[j] = c64::new(1.0, 0.0);
        if !apply(1, &mut x) {
            return None;
        }
        let estold = est;
        est = sum(&x);
        if est <= estold {
            break;
        }
        unit(&mut x);
        if !apply(2, &mut x) {
            return None;
        }
        let jlast = j;
        j = imax(&x);
        if x[jlast].norm() != x[j].norm() && iter < ITMAX {
            iter += 1;
        } else {
            break;
        }
    }
    let mut altsgn = 1.0;
    for i in 0..n {
        x[i] = c64::new(altsgn * (1.0 + i as f64 / (n - 1) as f64), 0.0);
        altsgn = -altsgn;
    }
    if !apply(1, &mut x) {
        return None;
    }
    let temp = 2.0 * (sum(&x) / (3 * n) as f64);
    Some(if temp > est { temp } else { est })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_for_diagonal() {
        let d = [c64::new(1.0, 1.0), c64::new(0.0, -3.0), c64::new(2.0, 0.0)];
        let est = zlacn2(3, |kase, x| {
            for i in 0..3 {
                x[i] *= if kase == 1 { d[i] } else { d[i].conj() };
            }
            true
        })
        .unwrap();
        assert!((est - 3.0).abs() < 1e-14);
    }
}
