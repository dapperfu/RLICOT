//! DLACN2: Hager/Higham estimate of the 1-norm of a matrix known only through products.
//! Reference: plans/20261218_173616_complete-slicot-port.md

/// Purpose: Estimate norm1(A) with the reverse-communication steps of DLACN2.
/// Rationale: Condition estimates must match LAPACK, so the iteration (5 steps
/// at most, sign-vector test, alternating-sign final vector) is kept as is.
/// Assumptions: `apply(false, x)` overwrites x with A*x, `apply(true, x)` with A'*x.
/// Reference: plans/20261218_173616_complete-slicot-port.md
pub fn dlacn2(n: usize, mut apply: impl FnMut(bool, &mut [f64])) -> f64 {
    const ITMAX: usize = 5;
    if n == 0 {
        return 0.0;
    }
    let sgn = |v: f64| if v >= 0.0 { 1.0 } else { -1.0 };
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
    let mut x = vec![1.0 / n as f64; n];
    apply(false, &mut x);
    if n == 1 {
        return x[0].abs();
    }
    let mut est = asum(&x);
    let mut isgn: Vec<f64> = x.iter().map(|&v| sgn(v)).collect();
    x.copy_from_slice(&isgn);
    apply(true, &mut x);
    let mut j = idamax(&x);
    let mut iter = 2;
    loop {
        // Label 50: x = e_j.
        x.iter_mut().for_each(|v| *v = 0.0);
        x[j] = 1.0;
        apply(false, &mut x);
        let estold = est;
        est = asum(&x);
        let same = x.iter().zip(&isgn).all(|(&v, &s)| sgn(v) == s);
        if same || est <= estold {
            break;
        }
        for (v, s) in x.iter_mut().zip(isgn.iter_mut()) {
            *s = sgn(*v);
            *v = *s;
        }
        apply(true, &mut x);
        let jlast = j;
        j = idamax(&x);
        if x[jlast] != x[j].abs() && iter < ITMAX {
            iter += 1;
            continue;
        }
        break;
    }
    // Label 120: alternating-sign vector.
    let mut alt = 1.0;
    for (i, v) in x.iter_mut().enumerate() {
        *v = alt * (1.0 + i as f64 / (n - 1) as f64);
        alt = -alt;
    }
    apply(false, &mut x);
    let temp = 2.0 * (asum(&x) / (3 * n) as f64);
    if temp > est { temp } else { est }
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::{mat, Mat};

    #[test]
    fn exact_on_small_matrix() {
        let a = mat![[1.0, -2.0, 0.5], [3.0, 4.0, -1.0], [0.0, 1.0, 2.0]];
        let est = dlacn2(3, |t, x| {
            let op = if t { a.transpose().to_owned() } else { a.clone() };
            let v = Mat::from_fn(3, 1, |i, _| x[i]);
            let r = &op * &v;
            for i in 0..3 {
                x[i] = r[(i, 0)];
            }
        });
        assert!((est - 7.0).abs() < 1e-14);
    }
}
