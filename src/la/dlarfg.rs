//! DLARFG: generate an elementary reflector (reference LAPACK semantics).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::la::aux::{EPS, SAFE_MIN};
use crate::la::dnrm2::dnrm2;
use faer::ColMut;

/// DLARFG: finds `H = I - tau * [1; v] [1; v]^T` with
/// `H [alpha; x] = [beta; 0]`. On return `alpha` holds `beta`, `x` holds `v`,
/// and `tau` is returned (0 when `x` is already zero, so `H = I`).
pub fn dlarfg(alpha: &mut f64, mut x: ColMut<'_, f64>) -> f64 {
    if x.nrows() == 0 {
        return 0.0;
    }
    let mut xnorm = dnrm2(x.as_ref());
    if xnorm == 0.0 {
        return 0.0;
    }
    let mut beta = -alpha.hypot(xnorm).copysign(*alpha);
    let safmin = SAFE_MIN / EPS;
    let rsafmn = 1.0 / safmin;
    let mut knt = 0;
    if beta.abs() < safmin {
        loop {
            knt += 1;
            for i in 0..x.nrows() {
                x[i] *= rsafmn;
            }
            beta *= rsafmn;
            *alpha *= rsafmn;
            if beta.abs() >= safmin || knt >= 20 {
                break;
            }
        }
        xnorm = dnrm2(x.as_ref());
        beta = -alpha.hypot(xnorm).copysign(*alpha);
    }
    let tau = (beta - *alpha) / beta;
    let s = 1.0 / (*alpha - beta);
    for i in 0..x.nrows() {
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
        let mut a = 3.0;
        let mut x = col![4.0, 0.0];
        let tau = dlarfg(&mut a, x.as_mut());
        assert!((a + 5.0).abs() < 1e-15);
        // Apply H to [3; 4; 0]: v = [1; x].
        let v = [1.0, x[0], x[1]];
        let y = [3.0, 4.0, 0.0];
        let d: f64 = v.iter().zip(y.iter()).map(|(p, q)| p * q).sum();
        let h: Vec<f64> = (0..3).map(|i| y[i] - tau * d * v[i]).collect();
        assert!((h[0] + 5.0).abs() < 1e-14 && h[1].abs() < 1e-14 && h[2].abs() < 1e-14);
        let mut z = col![0.0];
        assert_eq!(dlarfg(&mut a, z.as_mut()), 0.0);
    }
}
