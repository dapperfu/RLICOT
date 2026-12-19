//! NF01BU: `J'J + c*I` for a block-structured (Wiener system) Jacobian given
//! in compressed form, in full or packed storage (SSS-NF01BU).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::n::nf01::{nf01bv, Jtj, Stor};
use crate::types::Uplo;
use faer::{Mat, MatRef};

/// Purpose: Form the `uplo` triangle of `J'J + c*I`, `c = dpar[0]`, where J is
/// the block-diagonal-plus-last-block-column Jacobian stored compressed in `j`
/// (`ipar = [ST, BN, BSM, BSN]`, see SLICOT NF01BU).
/// Rationale: The compressed J is expanded and handed to NF01BV; the zero
/// blocks contribute exact zeros, so the result equals the blocked Fortran sums.
/// Reference: Req: SSS-NF01BU, plans/20261218_173616_complete-slicot-port.md
pub fn nf01bu(stor: Stor, uplo: Uplo, ipar: &[i32], dpar: &[f64], j: MatRef<'_, f64>) -> Result<Jtj> {
    if ipar.len() < 4 {
        return Err(Error::IllegalArgument("LIPAR"));
    }
    if dpar.is_empty() {
        return Err(Error::IllegalArgument("LDPAR"));
    }
    if ipar[..4].iter().any(|&v| v < 0) {
        return Err(Error::IllegalArgument("IPAR"));
    }
    let [st, bn, bsm, bsn] = [ipar[0], ipar[1], ipar[2], ipar[3]].map(|v| v as usize);
    let nths = bn * bsn;
    let n = nths + st;
    let m = if bn > 1 { bn * bsm } else { bsm };
    if n == 0 {
        return nf01bv(stor, uplo, &[0], dpar, Mat::<f64>::zeros(0, 0).as_ref());
    }
    let full_case = bn <= 1 || bsn == 0 || bsm == 0;
    let nc = if full_case { n } else { bsn + st };
    if j.nrows() < m || j.ncols() < nc {
        return Err(Error::IllegalArgument("J"));
    }
    if full_case {
        return nf01bv(stor, uplo, &[m as i32], dpar, j.subrows(0, m).subcols(0, n));
    }
    let jf = Mat::from_fn(m, n, |i, c| {
        if c < nths {
            if i / bsm == c / bsn { j[(i, c % bsn)] } else { 0.0 }
        } else {
            j[(i, bsn + c - nths)]
        }
    });
    nf01bv(stor, uplo, &[m as i32], dpar, jf.as_ref())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_expanded_product() {
        let (st, bn, bsm, bsn) = (2usize, 3usize, 3usize, 2usize);
        let (m, n) = (bn * bsm, bn * bsn + st);
        let jc = Mat::from_fn(m, bsn + st, |i, c| ((i * 5 + c * 3) % 7) as f64 - 3.0);
        let c = 0.25;
        let ipar = [st as i32, bn as i32, bsm as i32, bsn as i32];
        let Jtj::Full(u) = nf01bu(Stor::Full, Uplo::Upper, &ipar, &[c], jc.as_ref()).unwrap() else { panic!() };
        let Jtj::Packed(pl) = nf01bu(Stor::Packed, Uplo::Lower, &ipar, &[c], jc.as_ref()).unwrap() else { panic!() };
        let mut q = 0;
        for col in 0..n {
            for row in 0..n {
                let bl = |r: usize, k: usize| -> f64 {
                    if k < bn * bsn {
                        if r / bsm == k / bsn { jc[(r, k % bsn)] } else { 0.0 }
                    } else {
                        jc[(r, bsn + k - bn * bsn)]
                    }
                };
                let mut v: f64 = (0..m).map(|r| bl(r, row) * bl(r, col)).sum();
                if row == col {
                    v += c;
                }
                assert!((u[(row, col)] - if row <= col { v } else { 0.0 }).abs() < 1e-12);
                if row >= col {
                    assert!((pl[q] - v).abs() < 1e-12);
                    q += 1;
                }
            }
        }
        assert!(nf01bu(Stor::Full, Uplo::Upper, &[1, 2, 3], &[c], jc.as_ref()).is_err());
        assert!(nf01bu(Stor::Full, Uplo::Upper, &[-1, 2, 3, 2], &[c], jc.as_ref()).is_err());
    }
}
