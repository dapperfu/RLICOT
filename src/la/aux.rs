//! LAPACK auxiliaries: DLACPY, DLASET, DLASCL and machine constants (DLAMCH).
//! DLABAD is a no-op on IEEE arithmetic and is omitted.
//! Reference: plans/20261218_171119_mb01-and-blas-helpers.md

use crate::error::{Error, Result};
use crate::types::Part;
use faer::{MatMut, MatRef};

/// DLAMCH('S'): safe minimum, 1/sfmin does not overflow.
pub const SAFE_MIN: f64 = f64::MIN_POSITIVE;
/// DLAMCH('P'): eps * base.
pub const PRECISION: f64 = f64::EPSILON;
/// DLAMCH('E'): relative machine epsilon (rounding).
pub const EPS: f64 = f64::EPSILON * 0.5;

fn in_part(part: Part, i: usize, j: usize) -> bool {
    match part {
        Part::Upper => i <= j,
        Part::Lower => i >= j,
        Part::Full => true,
    }
}

/// DLACPY: copy the `part` of `a` into `b` (same shape).
pub fn dlacpy(part: Part, a: MatRef<'_, f64>, mut b: MatMut<'_, f64>) {
    assert_eq!(a.shape(), b.shape());
    for j in 0..a.ncols() {
        for i in 0..a.nrows() {
            if in_part(part, i, j) {
                b[(i, j)] = a[(i, j)];
            }
        }
    }
}

/// DLASET: off-diagonal entries of the `part` set to `alpha`, diagonal to `beta`.
pub fn dlaset(part: Part, alpha: f64, beta: f64, mut a: MatMut<'_, f64>) {
    for j in 0..a.ncols() {
        for i in 0..a.nrows() {
            if i == j {
                a[(i, j)] = beta;
            } else if in_part(part, i, j) {
                a[(i, j)] = alpha;
            }
        }
    }
}

/// DLASCL (TYPE = 'G', 'U', 'L'): multiply the `part` of `a` by `cto / cfrom`
/// in steps that avoid overflow and underflow.
pub fn dlascl(part: Part, cfrom: f64, cto: f64, mut a: MatMut<'_, f64>) -> Result<()> {
    if cfrom == 0.0 || cfrom.is_nan() {
        return Err(Error::IllegalArgument("CFROM"));
    }
    if cto.is_nan() {
        return Err(Error::IllegalArgument("CTO"));
    }
    let smlnum = SAFE_MIN;
    let bignum = 1.0 / smlnum;
    let (mut cfromc, mut ctoc) = (cfrom, cto);
    loop {
        let cfrom1 = cfromc * smlnum;
        let mul;
        let done;
        if cfrom1 == cfromc {
            // cfromc is inf: multiply by a correctly signed zero or NaN.
            mul = ctoc / cfromc;
            done = true;
        } else {
            let cto1 = ctoc / bignum;
            if cto1 == ctoc {
                // ctoc is zero or inf.
                mul = ctoc;
                done = true;
                cfromc = 1.0;
            } else if cfrom1.abs() > ctoc.abs() && ctoc != 0.0 {
                mul = smlnum;
                done = false;
                cfromc = cfrom1;
            } else if cto1.abs() > cfromc.abs() {
                mul = bignum;
                done = false;
                ctoc = cto1;
            } else {
                mul = ctoc / cfromc;
                done = true;
                if mul == 1.0 {
                    return Ok(());
                }
            }
        }
        for j in 0..a.ncols() {
            for i in 0..a.nrows() {
                if in_part(part, i, j) {
                    a[(i, j)] *= mul;
                }
            }
        }
        if done {
            return Ok(());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::{mat, Mat};

    #[test]
    fn copy_set() {
        let a = mat![[1.0, 2.0], [3.0, 4.0]];
        let mut b = Mat::<f64>::zeros(2, 2);
        dlacpy(Part::Upper, a.as_ref(), b.as_mut());
        assert_eq!(b, mat![[1.0, 2.0], [0.0, 4.0]]);
        dlaset(Part::Lower, 7.0, 9.0, b.as_mut());
        assert_eq!(b, mat![[9.0, 2.0], [7.0, 9.0]]);
    }

    #[test]
    fn scale() {
        let mut a = mat![[1.0, 2.0], [3.0, 4.0]];
        dlascl(Part::Lower, 2.0, 6.0, a.as_mut()).unwrap();
        assert_eq!(a, mat![[3.0, 2.0], [9.0, 12.0]]);
        // Extreme ratio that would overflow if formed directly.
        let mut a = mat![[1e-300]];
        dlascl(Part::Full, 1e-300, 1e300, a.as_mut()).unwrap();
        assert!((a[(0, 0)] / 1e300 - 1.0).abs() < 1e-14);
        assert!(dlascl(Part::Full, 0.0, 1.0, a.as_mut()).is_err());
    }
}
