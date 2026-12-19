//! MC01VD: roots of a quadratic equation with real coefficients.
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::dlamch::{dlamch, Mach};
use crate::m::mc01::mc01sw::mc01sw;
use crate::m::mc01::mc01sy::mc01sy;

/// Roots of `a*x^2 + b*x + c = 0` returned by [`mc01vd`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct QuadRoots {
    /// Real part of the largest root in magnitude.
    pub z1re: f64,
    /// Imaginary part of the largest root in magnitude.
    pub z1im: f64,
    /// Real part of the smallest root in magnitude.
    pub z2re: f64,
    /// Imaginary part of the smallest root in magnitude.
    pub z2im: f64,
    /// 0, or the Fortran INFO = 2 (A = 0; z1re = BIG) or INFO = 3
    /// (largest root overflows; z1re = BIG).
    pub iwarn: i32,
}

/// MC01VD: roots of a real quadratic equation, avoiding overflow and
/// underflow (SSS-MC01VD).
///
/// Errors: INFO = 1 (A = B = 0, or A = 0 and -C/B overflows) and
/// INFO = 4 (roots cannot be computed without overflow) give
/// `Error::Computation`. INFO = 2 and 3 are returned as `iwarn`.
///
/// Reference: Req: SSS-MC01VD, plans/20261218_173616_complete-slicot-port.md
pub fn mc01vd(a: f64, b: f64, c: f64) -> Result<QuadRoots> {
    let err1 = Error::Computation {
        info: 1,
        reason: "A = B = 0, or A = 0 and the root -C/B overflows",
    };
    let err4 = Error::Computation {
        info: 4,
        reason: "the roots cannot be computed without overflow",
    };
    let beta = dlamch(Mach::Base) as i32;
    let sfmin = dlamch(Mach::SafeMin);
    let big = 1.0 / sfmin;
    let sign = |x: f64| if x >= 0.0 { 1.0 } else { -1.0 };
    let r = |z1re, z1im, z2re, z2im, iwarn| QuadRoots {
        z1re,
        z1im,
        z2re,
        z2im,
        iwarn,
    };

    if a == 0.0 {
        if b == 0.0 {
            return Err(err1);
        }
        let mut z2re = 0.0;
        if c != 0.0 {
            let absb = b.abs();
            if absb >= 1.0 {
                if c.abs() >= absb * sfmin {
                    z2re = -c / b;
                }
            } else if c.abs() <= absb * big {
                z2re = -c / b;
            } else {
                return Err(err1);
            }
        }
        return Ok(r(big, 0.0, z2re, 0.0, 2));
    }

    if c == 0.0 {
        let mut z1re = 0.0;
        let mut iwarn = 0;
        if b != 0.0 {
            let absa = a.abs();
            if absa >= 1.0 {
                if b.abs() >= absa * sfmin {
                    z1re = -b / a;
                }
            } else if b.abs() <= absa * big {
                z1re = -b / a;
            } else {
                z1re = big;
                iwarn = 3;
            }
        }
        return Ok(r(z1re, 0.0, 0.0, 0.0, iwarn));
    }

    if b == 0.0 {
        let absc = c.abs().sqrt();
        let absa = a.abs().sqrt();
        let mut w = 0.0;
        if absa >= 1.0 {
            if absc >= absa * sfmin {
                w = absc / absa;
            }
        } else if absc <= absa * big {
            w = absc / absa;
        } else {
            return Err(err4);
        }
        return Ok(if sign(a) * sign(c) > 0.0 {
            r(0.0, w, 0.0, -w, 0)
        } else {
            r(w, 0.0, -w, 0.0, 0)
        });
    }

    // A, B and C are non-zero.
    let (ma, ea) = mc01sw(a, beta);
    let (mb, eb) = mc01sw(b, beta);
    let (mc, ec) = mc01sw(c, beta);
    let bf = f64::from(beta);

    // Discriminant D = MD * BETA**ED.
    let eaplec = ea + ec;
    let eb2 = 2 * eb;
    let (mut md, mut ed);
    if eaplec > eb2 {
        let w = mc01sy(mb * mb, eb2 - eaplec, beta).unwrap_or(0.0) - 4.0 * ma * mc;
        (md, ed) = mc01sw(w, beta);
        ed += eaplec;
    } else {
        let w = mb * mb - mc01sy(4.0 * ma * mc, eaplec - eb2, beta).unwrap_or(0.0);
        (md, ed) = mc01sw(w, beta);
        ed += eb2;
    }
    if ed % 2 != 0 {
        ed += 1;
        md /= bf;
    }

    if md < 0.0 {
        // Complex roots.
        let z1re = mc01sy(-mb / (2.0 * ma), eb - ea, beta).ok_or(err4.clone())?;
        let z1im = mc01sy((-md).sqrt() / (2.0 * ma), ed / 2 - ea, beta).ok_or(err4)?;
        return Ok(r(z1re, z1im, z1re, -z1im, 0));
    }

    // Real roots.
    md = md.sqrt();
    ed /= 2;
    let (w, e1, e2) = if ed > eb {
        (
            mc01sy(mb.abs(), eb - ed, beta).unwrap_or(0.0) + md,
            ed - ea,
            ec - ed,
        )
    } else {
        (
            mc01sy(md, ed - eb, beta).unwrap_or(0.0) + mb.abs(),
            eb - ea,
            ec - eb,
        )
    };
    let m1 = -sign(mb) * w / (2.0 * ma);
    let (z1re, iwarn) = match mc01sy(m1, e1, beta) {
        Some(z) => (z, 0),
        None => (big, 3),
    };
    let m2 = -sign(mb) * 2.0 * mc / w;
    let z2re = mc01sy(m2, e2, beta).unwrap_or(0.0);
    Ok(r(z1re, 0.0, z2re, 0.0, iwarn))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn complex_roots() {
        let z = mc01vd(0.5, -1.0, 2.0).unwrap();
        let s = 3f64.sqrt();
        assert!((z.z1re - 1.0).abs() < 1e-14 && (z.z1im - s).abs() < 1e-14);
        assert!((z.z2re - 1.0).abs() < 1e-14 && (z.z2im + s).abs() < 1e-14);
    }

    #[test]
    fn real_roots() {
        // (x - 1)(x - 1e6) = x^2 - (1e6 + 1) x + 1e6
        let z = mc01vd(1.0, -1_000_001.0, 1e6).unwrap();
        assert!((z.z1re - 1e6).abs() < 1e-8 && (z.z2re - 1.0).abs() < 1e-14);
        assert_eq!(z.iwarn, 0);
        let z = mc01vd(2.0, 0.0, -8.0).unwrap();
        assert_eq!((z.z1re, z.z2re), (2.0, -2.0));
        let z = mc01vd(1.0, 3.0, 0.0).unwrap();
        assert_eq!((z.z1re, z.z2re), (-3.0, 0.0));
    }

    #[test]
    fn special_cases() {
        assert!(matches!(
            mc01vd(0.0, 0.0, 1.0),
            Err(Error::Computation { info: 1, .. })
        ));
        let z = mc01vd(0.0, 2.0, 4.0).unwrap();
        assert_eq!((z.z2re, z.iwarn), (-2.0, 2));
    }
}
