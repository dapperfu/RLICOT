//! SB03OV: complex plane rotation annihilating a real number (SSS-SB03OV).

use crate::la::dlapy3::dlapy3;

/// SB03OV: construct `c` (complex, as `[re, im]`) and real `s` such that
/// `[conj(c) s; -s c] * [a; b] = [d; 0]` with `d` real. On return `a` holds
/// `[d, 0]`; when `d == 0`, `a` is unchanged and `c = 1`, `s = 0`.
/// Returns `(c, s)`.
///
/// Purpose: Rotation used by the Lyapunov Cholesky-factor solvers.
/// Rationale: Direct port; d = dlapy3(re a, im a, b).
/// Reference: Req: SSS-SB03OV, plans/20261218_173616_complete-slicot-port.md
pub fn sb03ov(a: &mut [f64; 2], b: f64) -> ([f64; 2], f64) {
    let d = dlapy3(a[0], a[1], b);
    if d == 0.0 {
        return ([1.0, 0.0], 0.0);
    }
    let c = [a[0] / d, a[1] / d];
    *a = [d, 0.0];
    (c, b / d)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rotation() {
        let a0 = [3.0, -4.0];
        let b = 12.0;
        let mut a = a0;
        let (c, s) = sb03ov(&mut a, b);
        assert_eq!(a, [13.0, 0.0]);
        // conj(c)*a0 + s*b = d ; -s*a0 + c*b = 0 (complex arithmetic).
        let re = c[0] * a0[0] + c[1] * a0[1] + s * b;
        let im = c[0] * a0[1] - c[1] * a0[0];
        assert!((re - 13.0).abs() < 1e-14 && im.abs() < 1e-14);
        assert!((-s * a0[0] + c[0] * b).abs() < 1e-14 && (-s * a0[1] + c[1] * b).abs() < 1e-14);
        let mut z = [0.0, 0.0];
        assert_eq!(sb03ov(&mut z, 0.0), ([1.0, 0.0], 0.0));
    }
}
