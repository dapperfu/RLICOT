//! MC01TD: stability test of a real polynomial (Routh / Schur-Cohn).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::types::Dico;

/// Result of [`mc01td`].
#[derive(Debug, Clone, PartialEq)]
pub struct Mc01td {
    /// True when `P(x)` is stable (NZ = 0).
    pub stable: bool,
    /// Number of unstable zeros.
    pub nz: usize,
    /// Number of zero leading coefficients dropped (IWARN).
    pub iwarn: usize,
}

/// MC01TD: whether the real polynomial `P(x)`, coefficients in increasing
/// powers, is stable in the continuous-time (Routh algorithm) or
/// discrete-time (Schur-Cohn algorithm) sense, and how many zeros are
/// unstable (SSS-MC01TD).
///
/// Fails with INFO = 1 when `P(x)` is the zero polynomial, and INFO = 2
/// when `P(x)` is most probably unstable but NZ could not be determined.
///
/// Reference: Req: SSS-MC01TD, plans/20261218_173616_complete-slicot-port.md
pub fn mc01td(dico: Dico, p: &[f64]) -> Result<Mc01td> {
    if p.is_empty() {
        return Err(Error::IllegalArgument("DP"));
    }
    let mut dp = p.len() as isize - 1;
    let mut iwarn = 0;
    while dp >= 0 && p[dp as usize] == 0.0 {
        dp -= 1;
        iwarn += 1;
    }
    if dp == -1 {
        return Err(Error::Computation { info: 1, reason: "P(x) is the zero polynomial" });
    }
    let dp = dp as usize;
    let unknown = Error::Computation {
        info: 2,
        reason: "P(x) is most probably unstable; NZ not determined",
    };
    // d[i] is DWORK(i) (1-based); d[0] is unused.
    let mut d = vec![0.0; 2 * dp + 3];
    let mut nz = 0;
    match dico {
        Dico::Continuous => {
            d[1..=dp + 1].copy_from_slice(&p[..=dp]);
            let mut k = dp;
            while k > 0 {
                if d[k] == 0.0 {
                    return Err(unknown);
                }
                let alpha = d[k + 1] / d[k];
                if alpha < 0.0 {
                    nz += 1;
                }
                k -= 1;
                let mut i = k;
                while i >= 2 {
                    d[i] -= alpha * d[i - 1];
                    i -= 2;
                }
            }
        }
        Dico::Discrete => {
            for i in 1..=dp + 1 {
                d[i] = p[dp + 1 - i];
            }
            let mut signum = 1.0f64;
            let k2 = dp + 2;
            for k in 1..=dp {
                let k1 = dp - k + 2;
                // IDAMAX: first entry of largest magnitude.
                let mut imax = k;
                for i in k + 1..k + k1 {
                    if d[i].abs() > d[imax].abs() {
                        imax = i;
                    }
                }
                let alpha = d[imax];
                if alpha == 0.0 {
                    return Err(unknown);
                }
                /* Purpose: DCOPY then DRSCL, as MC01TD.f does: scale by 1/ALPHA, not divide.
                 * Rationale: The rounding of x*(1/a) and x/a differs, and on ill-conditioned degree-64
                 * inputs that flipped NZ against the Fortran.
                 * Reference: plans/20261219_211924_check-known-mismatches.md */
                d.copy_within(k..k + k1, k2);
                crate::la::drscl::drscl(&mut d[k2..k2 + k1], alpha);
                let p1 = d[k2];
                let pk1 = d[k2 + k1 - 1];
                for i in 1..k1 {
                    d[k + i] = p1 * d[dp + 1 + i] - pk1 * d[k2 + k1 - i];
                }
                if d[k + 1] == 0.0 {
                    return Err(unknown);
                }
                signum *= d[k + 1].signum();
                if signum < 0.0 {
                    nz += 1;
                }
            }
        }
    }
    Ok(Mc01td { stable: nz == 0, nz, iwarn })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn continuous() {
        // (x + 1)(x + 2) = 2 + 3x + x^2: stable
        let r = mc01td(Dico::Continuous, &[2.0, 3.0, 1.0, 0.0]).unwrap();
        assert_eq!(r, Mc01td { stable: true, nz: 0, iwarn: 1 });
        // (x - 1)(x + 2) = -2 + x + x^2: one unstable zero
        assert_eq!(mc01td(Dico::Continuous, &[-2.0, 1.0, 1.0]).unwrap().nz, 1);
    }

    #[test]
    fn discrete() {
        // (x - 0.5)(x + 0.25): stable
        let r = mc01td(Dico::Discrete, &[-0.125, -0.25, 1.0]).unwrap();
        assert!(r.stable);
        // (x - 2)(x - 0.25) = 0.5 - 2.25x + x^2: one zero outside
        assert_eq!(mc01td(Dico::Discrete, &[0.5, -2.25, 1.0]).unwrap().nz, 1);
        // (x - 2)(x - 3) = 6 - 5x + x^2: two zeros outside
        assert_eq!(mc01td(Dico::Discrete, &[6.0, -5.0, 1.0]).unwrap().nz, 2);
    }

    #[test]
    fn errors() {
        assert_eq!(mc01td(Dico::Continuous, &[]), Err(Error::IllegalArgument("DP")));
        assert!(matches!(
            mc01td(Dico::Discrete, &[0.0, 0.0]),
            Err(Error::Computation { info: 1, .. })
        ));
        // x^2 + 1: zeros on the imaginary axis
        assert!(matches!(
            mc01td(Dico::Continuous, &[1.0, 0.0, 1.0]),
            Err(Error::Computation { info: 2, .. })
        ));
    }
}
