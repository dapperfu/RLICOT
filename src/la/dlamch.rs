//! DLAMCH: double precision machine parameters, as reference LAPACK 3.x
//! returns them (rounding arithmetic). Reference: plans/20261218_173616_complete-slicot-port.md

/// Machine parameter selected by the Fortran CMACH character.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mach {
    /// 'E': relative machine epsilon, `2^-53`.
    Eps,
    /// 'S': safe minimum, such that `1/sfmin` does not overflow.
    SafeMin,
    /// 'B': base of the machine.
    Base,
    /// 'P': `eps * base`.
    Precision,
    /// 'U': underflow threshold.
    Underflow,
    /// 'O': overflow threshold.
    Overflow,
}

/// DLAMCH: the machine parameter `m`.
pub fn dlamch(m: Mach) -> f64 {
    let eps = f64::EPSILON * 0.5;
    match m {
        Mach::Eps => eps,
        Mach::SafeMin => {
            let small = 1.0 / f64::MAX;
            if small >= f64::MIN_POSITIVE { small * (1.0 + eps) } else { f64::MIN_POSITIVE }
        }
        Mach::Base => 2.0,
        Mach::Precision => eps * 2.0,
        Mach::Underflow => f64::MIN_POSITIVE,
        Mach::Overflow => f64::MAX,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn values() {
        assert_eq!(dlamch(Mach::Eps), 1.1102230246251565e-16);
        assert_eq!(dlamch(Mach::SafeMin), f64::MIN_POSITIVE);
        assert_eq!(dlamch(Mach::Precision), f64::EPSILON);
        assert!(1.0 / dlamch(Mach::SafeMin) < f64::INFINITY);
    }
}
