//! LAPACK DLARFG: elementary reflector `H = I - tau [1; v] [1; v]^T` with
//! `H [alpha; x] = [beta; 0]`. Reference: plans/20261218_173616_complete-slicot-port.md

use faer::ColMut;

/// DLARFG: overwrites `x` with `v` and returns `(beta, tau)`.
/// `tau = 0` (H = I) when `x` is zero. The LAPACK rescaling loop for
/// `|beta| < safmin` is omitted; `hypot` already avoids overflow.
pub fn dlarfg(alpha: f64, mut x: ColMut<'_, f64>) -> (f64, f64) {
    let xnorm = (0..x.nrows()).fold(0.0f64, |s, i| s.hypot(x[i]));
    if xnorm == 0.0 {
        return (alpha, 0.0);
    }
    let beta = -alpha.hypot(xnorm).copysign(alpha);
    let tau = (beta - alpha) / beta;
    let scal = 1.0 / (alpha - beta);
    for i in 0..x.nrows() {
        x[i] *= scal;
    }
    (beta, tau)
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::col;

    #[test]
    fn reflects_onto_e1() {
        let (alpha, x0) = (3.0, col![4.0, 0.0]);
        let mut v = x0.clone();
        let (beta, tau) = dlarfg(alpha, v.as_mut());
        assert!((beta + 5.0).abs() < 1e-15);
        // H [alpha; x] = [alpha; x] - tau * (alpha + v.x) [1; v]
        let w = tau * (alpha + v[0] * x0[0] + v[1] * x0[1]);
        assert!((alpha - w - beta).abs() < 1e-14);
        assert!((x0[0] - w * v[0]).abs() < 1e-14 && (x0[1] - w * v[1]).abs() < 1e-14);
        let mut z = col![0.0];
        assert_eq!(dlarfg(2.0, z.as_mut()), (2.0, 0.0));
    }
}
