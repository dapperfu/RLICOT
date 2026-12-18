//! LAPACK DLARFG: generate an elementary reflector.
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::la::aux::{EPS, SAFE_MIN};
use faer::ColMut;

/// DLARFG: find `H = I - tau * [1; v] * [1; v]^T` with `H * [alpha; x] = [beta; 0]`.
/// On exit `alpha` holds `beta` and `x` holds `v`; returns `tau`
/// (`tau = 0` and `H = I` when `x` is zero). The order of `H` is `x.nrows() + 1`.
pub fn dlarfg(alpha: &mut f64, mut x: ColMut<'_, f64>) -> f64 {
    let n = x.nrows();
    if n == 0 {
        return 0.0;
    }
    let nrm = |x: &ColMut<'_, f64>| (0..x.nrows()).fold(0.0f64, |s, i| s.hypot(x[i]));
    let mut xnorm = nrm(&x);
    if xnorm == 0.0 {
        return 0.0;
    }
    let mut beta = -alpha.hypot(xnorm).copysign(*alpha);
    let safmin = SAFE_MIN / EPS;
    let rsafmn = 1.0 / safmin;
    let mut knt = 0;
    if beta.abs() < safmin {
        // xnorm and beta may be inaccurate; scale x and recompute them.
        loop {
            knt += 1;
            for i in 0..n {
                x[i] *= rsafmn;
            }
            beta *= rsafmn;
            *alpha *= rsafmn;
            if beta.abs() >= safmin || knt >= 20 {
                break;
            }
        }
        xnorm = nrm(&x);
        beta = -alpha.hypot(xnorm).copysign(*alpha);
    }
    let tau = (beta - *alpha) / beta;
    let scal = 1.0 / (*alpha - beta);
    for i in 0..n {
        x[i] *= scal;
    }
    for _ in 0..knt {
        beta *= safmin;
    }
    *alpha = beta;
    tau
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::Col;

    #[test]
    fn annihilates() {
        let (a0, x0) = (3.0, [1.0, -2.0, 4.0]);
        let mut alpha = a0;
        let mut x = Col::from_fn(3, |i| x0[i]);
        let tau = dlarfg(&mut alpha, x.as_mut());
        // Apply H to [a0; x0] and check it equals [alpha; 0].
        let v = [1.0, x[0], x[1], x[2]];
        let y = [a0, x0[0], x0[1], x0[2]];
        let d: f64 = (0..4).map(|i| v[i] * y[i]).sum();
        let hy: Vec<f64> = (0..4).map(|i| y[i] - tau * v[i] * d).collect();
        assert!((hy[0] - alpha).abs() < 1e-13);
        assert!(hy[1..].iter().all(|t| t.abs() < 1e-13));
        assert!((alpha.abs() - 30f64.sqrt()).abs() < 1e-13 && alpha < 0.0);
    }

    #[test]
    fn zero_x_is_identity() {
        let mut alpha = 2.0;
        let mut x = Col::<f64>::zeros(2);
        assert_eq!(dlarfg(&mut alpha, x.as_mut()), 0.0);
        assert_eq!(alpha, 2.0);
    }

    #[test]
    fn tiny_values_rescaled() {
        let mut alpha = 1e-300;
        let mut x = Col::from_fn(1, |_| 1e-300);
        let tau = dlarfg(&mut alpha, x.as_mut());
        assert!((alpha + 2f64.sqrt() * 1e-300).abs() < 1e-310);
        assert!((tau - (1.0 + 1.0 / 2f64.sqrt())).abs() < 1e-12);
    }
}
