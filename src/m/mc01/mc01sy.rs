//! MC01SY: real number from mantissa and exponent in base B.
//! Reference: plans/20261218_173616_complete-slicot-port.md

/// MC01SY: `a = m * b**e` (SSS-MC01SY). Returns `None` when `a` would
/// overflow (OVFLOW = .TRUE., A not set); underflow gives `Some(0.0)`.
///
/// Reference: Req: SSS-MC01SY, plans/20261218_173616_complete-slicot-port.md
pub fn mc01sy(m: f64, e: i32, b: i32) -> Option<f64> {
    if m == 0.0 || e == 0 {
        return Some(m);
    }
    // DLAMCH('Minimum exponent') and DLAMCH('Largest exponent').
    let emin = f64::MIN_EXP;
    let emax = f64::MAX_EXP;
    let bf = f64::from(b);
    let mut mt = m;
    let mut et = e;
    while mt.abs() >= bf {
        mt /= bf;
        et += 1;
    }
    while mt.abs() < 1.0 {
        mt *= bf;
        et -= 1;
    }
    if et < emin {
        return Some(0.0);
    }
    if et >= emax {
        return None;
    }
    let mut expon = et.unsigned_abs();
    let mut a = mt;
    let mut base = if et < 0 { 1.0 / bf } else { bf };
    while expon != 0 {
        if expon % 2 == 0 {
            base *= base;
            expon /= 2;
        } else {
            a *= base;
            expon -= 1;
        }
    }
    Some(a)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn values() {
        assert_eq!(mc01sy(1.5, 3, 2), Some(12.0));
        assert_eq!(mc01sy(-5.0, 2, 10), Some(-500.0));
        assert_eq!(mc01sy(1.0, -2, 2), Some(0.25));
        assert_eq!(mc01sy(3.0, 0, 2), Some(3.0));
        assert_eq!(mc01sy(1.0, 5000, 2), None);
        assert_eq!(mc01sy(1.0, -5000, 2), Some(0.0));
    }
}
