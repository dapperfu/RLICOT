//! Auxiliary routines: default eigenvalue-selection callbacks.
//! Reference: plans/20261218_165926_crate-setup-aux-and-ma-routines.md

/// DELCTG: dummy generalized-eigenvalue selector; always selects (SSS-AUX-DELCTG).
pub fn delctg(_par1: f64, _par2: f64, _par3: f64) -> bool {
    true
}

/// SELECT: dummy eigenvalue selector; always selects (SSS-AUX-SELECT).
pub fn select(_par1: f64, _par2: f64) -> bool {
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn always_true() {
        assert!(delctg(1.0, -2.0, 0.0));
        assert!(select(-1.0, 3.0));
    }
}
