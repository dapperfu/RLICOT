//! DLACN2: Hager/Higham estimate of the 1-norm of a matrix given only products.
//! Reference: plans/20261218_173616_complete-slicot-port.md

fn idamax(x: &[f64]) -> usize {
    let mut j = 0;
    for i in 1..x.len() {
        if x[i].abs() > x[j].abs() {
            j = i;
        }
    }
    j
}

fn sgn(x: f64) -> f64 {
    if x >= 0.0 { 1.0 } else { -1.0 }
}

/// DLACN2: estimate `||A||_1` for an `n x n` operator. `apply(x, trans)`
/// overwrites `x` with `A*x` (`trans == false`) or `A'*x` (`trans == true`).
/// The reverse-communication loop of LAPACK is driven internally, with the
/// same sequence of products, so the estimate equals LAPACK's.
pub fn dlacn2(n: usize, mut apply: impl FnMut(&mut [f64], bool)) -> f64 {
    const ITMAX: usize = 5;
    if n == 0 {
        return 0.0;
    }
    let mut x = vec![1.0 / n as f64; n];
    apply(&mut x, false);
    if n == 1 {
        return x[0].abs();
    }
    let mut est: f64 = x.iter().map(|v| v.abs()).sum();
    let mut isgn: Vec<f64> = x.iter().map(|&v| sgn(v)).collect();
    x.copy_from_slice(&isgn);
    apply(&mut x, true);
    let mut j = idamax(&x);
    let mut iter = 2;
    loop {
        x.fill(0.0);
        x[j] = 1.0;
        apply(&mut x, false);
        let estold = est;
        est = x.iter().map(|v| v.abs()).sum();
        let repeated = x.iter().zip(&isgn).all(|(&v, &s)| sgn(v) == s);
        if repeated || est <= estold {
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
        } else {
            break;
        }
    }
    let mut altsgn = 1.0;
    for (i, v) in x.iter_mut().enumerate() {
        *v = altsgn * (1.0 + i as f64 / (n - 1) as f64);
        altsgn = -altsgn;
    }
    apply(&mut x, false);
    let temp = 2.0 * (x.iter().map(|v| v.abs()).sum::<f64>() / (3 * n) as f64);
    est.max(temp)
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::mat;

    #[test]
    fn estimates() {
        let a = mat![[1.0, -2.0, 0.5], [3.0, 1.0, 0.0], [-1.0, 4.0, 2.0]];
        let est = dlacn2(3, |x, t| {
            let y: Vec<f64> = (0..3)
                .map(|i| (0..3).map(|k| if t { a[(k, i)] } else { a[(i, k)] } * x[k]).sum())
                .collect();
            x.copy_from_slice(&y);
        });
        assert_eq!(est, 7.0); // exact column-sum norm
        assert_eq!(dlacn2(1, |x, _| x[0] *= -3.0), 3.0);
    }
}
