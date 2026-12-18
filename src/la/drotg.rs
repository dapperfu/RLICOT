//! DROTG: construct a Givens plane rotation (reference BLAS 3.10+ semantics).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::la::aux::SAFE_MIN;

/// Givens rotation produced by [`drotg`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Rotation {
    /// Cosine.
    pub c: f64,
    /// Sine.
    pub s: f64,
}

/// DROTG: compute `c`, `s` with `[c s; -s c] [a; b] = [r; 0]`.
/// On return `a` holds `r` and `b` holds the reconstruction value `z`.
pub fn drotg(a: &mut f64, b: &mut f64) -> Rotation {
    let safmax = 1.0 / SAFE_MIN;
    let (anorm, bnorm) = (a.abs(), b.abs());
    if bnorm == 0.0 {
        *b = 0.0;
        Rotation { c: 1.0, s: 0.0 }
    } else if anorm == 0.0 {
        *a = *b;
        *b = 1.0;
        Rotation { c: 0.0, s: 1.0 }
    } else {
        let scl = safmax.min(SAFE_MIN.max(anorm).max(bnorm));
        let sigma = if anorm > bnorm { 1f64.copysign(*a) } else { 1f64.copysign(*b) };
        let r = sigma * (scl * ((*a / scl).powi(2) + (*b / scl).powi(2)).sqrt());
        let (c, s) = (*a / r, *b / r);
        let z = if anorm > bnorm {
            s
        } else if c != 0.0 {
            1.0 / c
        } else {
            1.0
        };
        *a = r;
        *b = z;
        Rotation { c, s }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn annihilates_b() {
        let (a0, b0) = (3.0, -4.0);
        let (mut a, mut b) = (a0, b0);
        let g = drotg(&mut a, &mut b);
        assert!((g.c * a0 + g.s * b0 - a).abs() < 1e-15);
        assert!((-g.s * a0 + g.c * b0).abs() < 1e-15);
        assert!((a - (-5.0)).abs() < 1e-15);
        assert!((b - 1.0 / g.c).abs() < 1e-15);
    }

    #[test]
    fn zero_cases() {
        let (mut a, mut b) = (2.0, 0.0);
        assert_eq!(drotg(&mut a, &mut b), Rotation { c: 1.0, s: 0.0 });
        let (mut a, mut b) = (0.0, -2.0);
        assert_eq!(drotg(&mut a, &mut b), Rotation { c: 0.0, s: 1.0 });
        assert_eq!((a, b), (-2.0, 1.0));
    }
}
