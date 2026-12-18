//! IB01OD: estimate the system order from Hankel singular values (SSS-IB01OD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::i::ib01::ib01oy::ib01oy;
use crate::la::dlamch::{dlamch, Mach};
use std::io::{BufRead, Write};

/// User confirmation channel for IB01OD (Fortran CTRL = 'C'); `None` is CTRL = 'N'.
pub type Confirm<'a> = Option<(&'a mut dyn BufRead, &'a mut dyn Write)>;

/// IB01OD: estimates the order `n` from the singular values `sv`
/// (length at least `l*nobr`, descending). `tol >= 0` keeps the singular
/// values `>= tol` (`tol = 0` uses `nobr*eps*sv[0]`); `tol < 0` picks the
/// largest logarithmic gap. With `confirm` set, IB01OY asks the user to
/// accept or change `n`. Returns `(n, iwarn)`; `iwarn = 3` when all
/// singular values are zero (`n = 0`).
///
/// Purpose: System order estimation for subspace identification.
/// Rationale: Confirmation is an optional reader/writer pair instead of a mode character.
/// Reference: Req: SSS-IB01OD, plans/20261218_173616_complete-slicot-port.md
pub fn ib01od(confirm: Confirm<'_>, nobr: usize, l: usize, sv: &[f64], tol: f64) -> Result<(usize, i32)> {
    if nobr == 0 {
        return Err(Error::IllegalArgument("NOBR"));
    }
    if l == 0 {
        return Err(Error::IllegalArgument("L"));
    }
    let lnobr = l * nobr;
    if sv.len() < lnobr {
        return Err(Error::IllegalArgument("SV"));
    }
    let toll = if tol == 0.0 { dlamch(Mach::Precision) * sv[0] * nobr as f64 } else { tol };
    let mut n = 0;
    if sv[0] != 0.0 {
        n = nobr;
        if toll >= 0.0 {
            if let Some(i) = (1..nobr).find(|&i| sv[i] < toll) {
                n = i;
            }
        } else {
            let mut gap = 0.0;
            for i in 1..nobr {
                let r = sv[i];
                if r != 0.0 {
                    let g = sv[i - 1].log10() - r.log10();
                    if g > gap {
                        gap = g;
                        n = i;
                    }
                } else {
                    if gap == 0.0 {
                        n = i;
                    }
                    break;
                }
            }
        }
    }
    if n == 0 {
        return Ok((0, 3));
    }
    if let Some((input, output)) = confirm {
        let mut input = input;
        let mut output = output;
        n = ib01oy(nobr - 1, n, &sv[..lnobr], &mut input, &mut output)?;
    }
    Ok((n, 0))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tolerance_and_gap() {
        let sv = [10.0, 5.0, 1e-3, 1e-4, 0.0, 0.0];
        assert_eq!(ib01od(None, 3, 2, &sv, 0.01).unwrap(), (2, 0));
        assert_eq!(ib01od(None, 3, 2, &sv, -1.0).unwrap(), (2, 0));
        assert_eq!(ib01od(None, 3, 2, &sv, 0.0).unwrap(), (3, 0));
        assert_eq!(ib01od(None, 3, 2, &[0.0; 6], 0.0).unwrap(), (0, 3));
        assert!(ib01od(None, 0, 2, &sv, 0.0).is_err());
    }

    #[test]
    fn confirmation_changes_order() {
        let sv = [10.0, 5.0, 1e-3, 1e-4];
        let mut inp: &[u8] = b"no\n1\n";
        let mut out = Vec::new();
        let r = ib01od(Some((&mut inp, &mut out)), 4, 1, &sv, 0.01).unwrap();
        assert_eq!(r, (1, 0));
    }
}
