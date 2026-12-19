//! MC01SD: scaling of a real polynomial for minimal coefficient variation.
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::m::mc01::mc01sw::mc01sw;
use crate::m::mc01::mc01sx::mc01sx;
use crate::m::mc01::mc01sy::mc01sy;

/// Result of [`mc01sd`].
#[derive(Debug, Clone, PartialEq)]
pub struct Mc01sd {
    /// Exponent S of the scaling factor `s = BASE**S`.
    pub s: i32,
    /// Exponent T of the scaling factor `t = BASE**T`.
    pub t: i32,
    /// Mantissas of the coefficients of `Q(x)`.
    pub mant: Vec<f64>,
    /// Exponents of the coefficients of `Q(x)`.
    pub e: Vec<i32>,
}

/// MC01SD: scale the coefficients of `P(x)` (increasing powers, degree
/// `p.len() - 1`) in place to those of `Q(x) = s P(t x)` whose lowest
/// nonzero coefficient has `1 <= |q| < BASE` and whose exponent variation
/// is minimal (SSS-MC01SD). BASE is the f64 radix, 2.
///
/// Fails with INFO = 1 when `P(x)` is the zero polynomial.
///
/// Purpose: Port of SLICOT MC01SD.
/// Reference: Req: SSS-MC01SD, plans/20261218_173616_complete-slicot-port.md
pub fn mc01sd(p: &mut [f64]) -> Result<Mc01sd> {
    if p.is_empty() {
        return Err(Error::IllegalArgument("DP"));
    }
    let n = p.len();
    let Some(lb) = p.iter().position(|&x| x != 0.0) else {
        return Err(Error::Computation { info: 1, reason: "P(x) is the zero polynomial" });
    };
    let ub = p.iter().rposition(|&x| x != 0.0).unwrap_or(lb);
    let beta = f64::RADIX as i32;
    let mut mant = vec![0.0; n];
    let mut e = vec![0; n];
    for i in 0..n {
        (mant[i], e[i]) = mc01sw(p[i], beta);
    }
    // First prescaling.
    let mut m = e[lb];
    if m != 0 {
        for i in lb..=ub {
            if mant[i] != 0.0 {
                e[i] -= m;
            }
        }
    }
    let s = -m;
    // Second prescaling (0-based index i is Fortran I-1).
    if ub > 0 {
        m = (f64::from(e[ub]) / ub as f64).round() as i32;
    }
    for i in lb..=ub {
        if mant[i] != 0.0 {
            e[i] -= m * i as i32;
        }
    }
    let mut t = -m;
    let mut iw = vec![0; n];
    let mut v0 = mc01sx(&e[lb..=ub], &mant[lb..=ub]);
    let mut j: i32 = 1;
    for i in lb..=ub {
        if mant[i] != 0.0 {
            iw[i] = e[i] + i as i32;
        }
    }
    let mut v1 = mc01sx(&iw[lb..=ub], &mant[lb..=ub]);
    let mut dv = v1 - v0;
    if dv != 0 {
        let inc;
        if dv > 0 {
            j = 0;
            inc = -1;
            v1 = v0;
            dv = -dv;
            iw[lb..=ub].copy_from_slice(&e[lb..=ub]);
        } else {
            inc = 1;
        }
        while dv < 0 {
            v0 = v1;
            e[lb..=ub].copy_from_slice(&iw[lb..=ub]);
            j += inc;
            for i in lb..=ub {
                iw[i] = e[i] + inc * i as i32;
            }
            v1 = mc01sx(&iw[lb..=ub], &mant[lb..=ub]);
            dv = v1 - v0;
        }
        t += j - inc;
    }
    for i in lb..=ub {
        // On overflow MC01SY leaves P(I) unchanged, as in the Fortran.
        if let Some(q) = mc01sy(mant[i], e[i], beta) {
            p[i] = q;
        }
    }
    Ok(Mc01sd { s, t, mant, e })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn example_exact() {
        let orig = [10.0, -40.5, 159.5, 0.0, 2560.0, -10236.5];
        let mut p = orig;
        let r = mc01sd(&mut p).unwrap();
        assert_eq!((r.s, r.t), (-3, -2));
        for i in 0..6 {
            assert_eq!(p[i], orig[i] * 0.125 * 0.25f64.powi(i as i32));
        }
    }

    #[test]
    fn errors() {
        assert!(matches!(mc01sd(&mut []), Err(Error::IllegalArgument(_))));
        assert!(matches!(mc01sd(&mut [0.0, 0.0]), Err(Error::Computation { info: 1, .. })));
    }
}
