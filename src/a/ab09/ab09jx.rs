//! AB09JX: stability/antistability check of finite eigenvalues (SSS-AB09JX).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::types::Dico;

/// Type of the domain of interest (Fortran STDOM).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stdom {
    /// 'S': left half plane / inside the circle.
    Stable,
    /// 'U': right half plane / outside the circle.
    Unstable,
}

/// Origin of the eigenvalues (Fortran EVTYPE).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EvType {
    /// 'S': standard eigenvalues `er + i*ei`; `ed` is not referenced.
    Standard,
    /// 'G': generalized eigenvalues `(er + i*ei)/ed`.
    Generalized,
    /// 'R': reciprocal generalized eigenvalues; the test applies to `1/lambda`.
    Reciprocal,
}

/// AB09JX: checks that all finite eigenvalues lie in the domain defined by
/// `dico`, `stdom` and `alpha`. `ed` is not referenced (may be `None`) when
/// `evtype` is `Standard`. Eigenvalues with `|scale| <= tolinf` are treated as
/// infinite and skipped. Returns INFO = 1 as `Error::Computation` when some
/// eigenvalue lies outside the domain.
///
/// Purpose: Stability test of computed eigenvalues used by the AB09 model reduction routines.
/// Reference: Req: SSS-AB09JX, plans/20261218_173616_complete-slicot-port.md
#[allow(clippy::too_many_arguments)]
pub fn ab09jx(
    dico: Dico,
    stdom: Stdom,
    evtype: EvType,
    alpha: f64,
    er: &[f64],
    ei: &[f64],
    ed: Option<&[f64]>,
    tolinf: f64,
) -> Result<()> {
    let n = er.len();
    let discr = dico == Dico::Discrete;
    if ei.len() != n {
        return Err(Error::IllegalArgument("EI"));
    }
    let ed = match evtype {
        EvType::Standard => None,
        _ => match ed {
            Some(d) if d.len() == n => Some(d),
            _ => return Err(Error::IllegalArgument("ED")),
        },
    };
    if discr && alpha < 0.0 {
        return Err(Error::IllegalArgument("ALPHA"));
    }
    if !(0.0..1.0).contains(&tolinf) {
        return Err(Error::IllegalArgument("TOLINF"));
    }
    let stab = stdom == Stdom::Stable;
    for i in 0..n {
        let mut scale = 1.0;
        let mut val = if discr { er[i].hypot(ei[i]) } else { er[i] };
        match (evtype, ed) {
            (EvType::Reciprocal, Some(d)) => {
                scale = val;
                val = if discr { d[i].abs() } else { d[i] };
            }
            (EvType::Generalized, Some(d)) => scale = d[i],
            _ => {}
        }
        let bound = alpha * scale;
        let outside = if stab { val >= bound } else { val <= bound };
        if scale.abs() > tolinf && outside {
            return Err(Error::Computation {
                info: 1,
                reason: "some eigenvalues lie outside the domain of interest",
            });
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn continuous_standard() {
        let er = [-1.0, -2.0];
        let ei = [1.0, -1.0];
        assert!(ab09jx(Dico::Continuous, Stdom::Stable, EvType::Standard, 0.0, &er, &ei, None, 0.0).is_ok());
        assert!(ab09jx(Dico::Continuous, Stdom::Unstable, EvType::Standard, 0.0, &er, &ei, None, 0.0).is_err());
        assert!(ab09jx(Dico::Continuous, Stdom::Unstable, EvType::Standard, -3.0, &er, &ei, None, 0.0).is_ok());
    }

    #[test]
    fn discrete_generalized_and_infinite() {
        let er = [0.3, 4.0];
        let ei = [0.4, 0.0];
        let ed = [1.0, 0.0]; // second eigenvalue infinite: skipped
        assert!(ab09jx(Dico::Discrete, Stdom::Stable, EvType::Generalized, 1.0, &er, &ei, Some(&ed), 1e-10).is_ok());
        let ed2 = [1.0, 2.0]; // 4/2 = 2 lies outside the unit circle
        assert!(matches!(
            ab09jx(Dico::Discrete, Stdom::Stable, EvType::Generalized, 1.0, &er, &ei, Some(&ed2), 1e-10),
            Err(Error::Computation { info: 1, .. })
        ));
    }

    #[test]
    fn reciprocal() {
        // lambda = 0.5, 1/lambda = 2: outside the unit circle.
        let ed = [1.0];
        assert!(ab09jx(Dico::Discrete, Stdom::Unstable, EvType::Reciprocal, 1.0, &[0.5], &[0.0], Some(&ed), 0.0).is_ok());
        assert!(ab09jx(Dico::Discrete, Stdom::Stable, EvType::Reciprocal, 1.0, &[0.5], &[0.0], Some(&ed), 0.0).is_err());
        // Continuous: the Fortran compares ED against ALPHA*ER without
        // dividing, so the sign of ER enters as written (ER = 0.5, ED = -1).
        assert!(ab09jx(Dico::Continuous, Stdom::Stable, EvType::Reciprocal, 0.0, &[0.5], &[0.0], Some(&[-1.0]), 0.0).is_ok());
        assert!(ab09jx(Dico::Continuous, Stdom::Stable, EvType::Reciprocal, 0.0, &[-0.5], &[0.0], Some(&ed), 0.0).is_err());
    }

    #[test]
    fn illegal_arguments() {
        assert_eq!(
            ab09jx(Dico::Discrete, Stdom::Stable, EvType::Standard, -1.0, &[], &[], None, 0.0),
            Err(Error::IllegalArgument("ALPHA"))
        );
        assert_eq!(
            ab09jx(Dico::Continuous, Stdom::Stable, EvType::Standard, 0.0, &[], &[], None, 1.0),
            Err(Error::IllegalArgument("TOLINF"))
        );
        assert_eq!(
            ab09jx(Dico::Continuous, Stdom::Stable, EvType::Generalized, 0.0, &[1.0], &[0.0], None, 0.0),
            Err(Error::IllegalArgument("ED"))
        );
    }
}
