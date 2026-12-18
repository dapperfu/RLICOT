//! LAPACK DLARFG: generate an elementary reflector, ported from reference LAPACK.
//! Reference: plans/20261218_173616_complete-slicot-port.md

use super::aux::{EPS, SAFE_MIN};
use faer::ColMut;

/// Euclidean norm without destructive overflow or underflow (BLAS DNRM2).
pub fn dnrm2(x: faer::ColRef<'_, f64>) -> f64 {
    let amax = (0..x.nrows()).fold(0.0f64, |m, i| m.max(x[i].abs()));
    if amax == 0.0 || !amax.is_finite() {
        return amax;
    }
    let s: f64 = (0..x.nrows()).map(|i| (x[i] / amax).powi(2)).sum();
    amax * s.sqrt()
}

/// DLARFG: find `H = I - tau [1; v] [1; v]^T` with `H [alpha; x] = [beta; 0]`.
/// On return `alpha` holds `beta`, `x` holds `v`, and `tau` is returned
/// (`tau = 0`, `H = I` when `x` is zero).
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
    let mut knt = 0;
    if beta.abs() < safmin {
        let rsafmn = 1.0 / safmin;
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
    let scal = 1.0 / (*alpha - beta);
    for i in 0..x.nrows() {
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
    use faer::col;

    #[test]
    fn annihilates_x() {
        let (a0, x0) = (3.0, [4.0, 12.0]);
        let mut alpha = a0;
        let mut x = col![x0[0], x0[1]];
        let tau = dlarfg(&mut alpha, x.as_mut());
        assert!((alpha + 13.0).abs() < 1e-14);
        // Apply H to [a0; x0]: w = [1; v]^T [a0; x0].
        let w = a0 + x[0] * x0[0] + x[1] * x0[1];
        assert!((a0 - tau * w - alpha).abs() < 1e-13);
        assert!((x0[0] - tau * w * x[0]).abs() < 1e-13);
        assert!((x0[1] - tau * w * x[1]).abs() < 1e-13);
    }

    #[test]
    fn zero_x_and_tiny() {
        let mut alpha = 2.0;
        let mut x = col![0.0];
        assert_eq!(dlarfg(&mut alpha, x.as_mut()), 0.0);
        assert_eq!(alpha, 2.0);
        let mut alpha = 3e-300;
        let mut x = col![4e-300];
        let tau = dlarfg(&mut alpha, x.as_mut());
        assert!((alpha + 5e-300).abs() < 1e-312);
        assert!((tau - 1.6).abs() < 1e-14);
        assert_eq!(dnrm2(col![3.0, 4.0].as_ref()), 5.0);
    }
}
