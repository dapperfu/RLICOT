//! DLARFG: generate an elementary reflector (reference LAPACK semantics).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use faer::ColMut;

/// DLARFG: find `H = I - tau*(1;v)*(1;v)'` with `H*(alpha;x) = (beta;0)`.
/// On return `alpha` holds `beta` and `x` holds `v`; `tau` is returned
/// (`tau == 0` means `H = I`).
/// Rationale: SLICOT stores and reapplies the reflector, so the exact LAPACK
/// form (sign of beta, unit first element, rescaling) is kept.
pub fn dlarfg(alpha: &mut f64, mut x: ColMut<'_, f64>) -> f64 {
    let n1 = x.nrows();
    if n1 == 0 {
        return 0.0;
    }
    let mut xnorm = x.as_ref().norm_l2();
    if xnorm == 0.0 {
        return 0.0;
    }
    let mut beta = -alpha.hypot(xnorm).copysign(*alpha);
    let safmin = f64::MIN_POSITIVE / (f64::EPSILON * 0.5);
    let rsafmn = 1.0 / safmin;
    let mut knt = 0;
    if beta.abs() < safmin {
        loop {
            knt += 1;
            for i in 0..n1 {
                x[i] *= rsafmn;
            }
            beta *= rsafmn;
            *alpha *= rsafmn;
            if beta.abs() >= safmin || knt >= 20 {
                break;
            }
        }
        xnorm = x.as_ref().norm_l2();
        beta = -alpha.hypot(xnorm).copysign(*alpha);
    }
    let tau = (beta - *alpha) / beta;
    let s = 1.0 / (*alpha - beta);
    for i in 0..n1 {
        x[i] *= s;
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
    use faer::col;

    #[test]
    fn annihilates() {
        let x0 = col![3.0, -1.0, 2.0];
        let a0 = 2.0;
        let mut a = a0;
        let mut x = x0.clone();
        let tau = dlarfg(&mut a, x.as_mut());
        let v = col![1.0, x[0], x[1], x[2]];
        let y = col![a0, x0[0], x0[1], x0[2]];
        let vy: f64 = (0..4).map(|i| v[i] * y[i]).sum();
        let hy: Vec<f64> = (0..4).map(|i| y[i] - tau * v[i] * vy).collect();
        assert!((hy[0] - a).abs() < 1e-13 && a < 0.0);
        assert!(hy[1..].iter().all(|t| t.abs() < 1e-13));
        let mut b = 1.0;
        assert_eq!(dlarfg(&mut b, col![0.0, 0.0].as_mut()), 0.0);
    }
}
