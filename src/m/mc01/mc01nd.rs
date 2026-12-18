//! MC01ND: value of a real polynomial at a complex point by Horner's algorithm (SSS-MC01ND).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};

/// MC01ND: evaluate P(x0), `p` in increasing powers (degree `p.len() - 1`), at
/// x0 = `xr` + i `xi`. Returns `(vr, vi)`, the real and imaginary parts.
///
/// Purpose: Port of SLICOT MC01ND.
/// Reference: Req: SSS-MC01ND, plans/20261218_173616_complete-slicot-port.md
pub fn mc01nd(xr: f64, xi: f64, p: &[f64]) -> Result<(f64, f64)> {
    let Some((&last, rest)) = p.split_last() else {
        return Err(Error::IllegalArgument("DP"));
    };
    let (mut vr, mut vi) = (last, 0.0);
    if xi == 0.0 {
        for &c in rest.iter().rev() {
            vr = vr * xr + c;
        }
    } else {
        for &c in rest.iter().rev() {
            let t = vr * xr - vi * xi + c;
            vi = vi * xr + vr * xi;
            vr = t;
        }
    }
    Ok((vr, vi))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn real_and_complex() {
        assert_eq!(mc01nd(2.0, 0.0, &[1.0, 2.0, 3.0]).unwrap(), (17.0, 0.0));
        // 1 + x^2 vanishes at x = i.
        assert_eq!(mc01nd(0.0, 1.0, &[1.0, 0.0, 1.0]).unwrap(), (0.0, 0.0));
        assert!(mc01nd(0.0, 0.0, &[]).is_err());
    }
}
