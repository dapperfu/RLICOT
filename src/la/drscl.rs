//! DRSCL: multiply a vector by 1/a without forming 1/a when that would over- or underflow.
//! Reference: plans/20261219_211924_check-known-mismatches.md

use crate::la::aux::SAFE_MIN;

/// Purpose: Port of LAPACK DRSCL: `x <- x / a`, computed as multiplication by 1/a.
/// Rationale: Callers that port a Fortran DRSCL must round like it; `x / a` differs from `x * (1/a)` in the last bit.
/// Assumptions: `a` is nonzero (as in LAPACK, a zero `a` gives infinities).
/// Constraints: Same SMLNUM/BIGNUM stepping as reference DRSCL, so extreme `a` never overflows 1/a.
/// Reference: plans/20261219_211924_check-known-mismatches.md
pub fn drscl(x: &mut [f64], a: f64) {
    let smlnum = SAFE_MIN;
    let bignum = 1.0 / smlnum;
    let (mut cden, mut cnum) = (a, 1.0f64);
    loop {
        let cden1 = cden * smlnum;
        let cnum1 = cnum / bignum;
        let (mul, done) = if cden1.abs() > cnum.abs() && cnum != 0.0 {
            cden = cden1;
            (smlnum, false)
        } else if cnum1.abs() > cden.abs() {
            cnum = cnum1;
            (bignum, false)
        } else {
            (cnum / cden, true)
        };
        x.iter_mut().for_each(|v| *v *= mul);
        if done {
            break;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn multiplies_by_reciprocal() {
        let mut x = [1.0, -3.0, 0.7];
        drscl(&mut x, 3.0);
        let r = 1.0 / 3.0;
        assert_eq!(x, [1.0 * r, -3.0 * r, 0.7 * r]);
    }

    #[test]
    fn extreme_scale_does_not_overflow() {
        let mut x = [1e-300];
        drscl(&mut x, 1e-310);
        assert!((x[0] - 1e10).abs() < 1e-3);
    }
}
