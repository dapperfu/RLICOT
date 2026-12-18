//! UD01ND: print the coefficient matrices of a matrix polynomial (SSS-UD01ND).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use super::fortran_io::{column_header, fmt_i, put, row_line, trimmed_text};
use crate::error::{Error, Result};
use faer::Mat;
use std::io::Write;

/// UD01ND: writes `P(0), ..., P(dp)` (`p[k]` is the coefficient of `s^k`,
/// all of the same size) to `nout`, `l` (1..=5) columns per block, each
/// element as Fortran `D15.7`. Each matrix is titled `text(k) (MPxNP)`; with
/// an all-blank `text` a blank record is written instead. A write failure
/// gives `Error::Computation` (INFO = 2).
///
/// Purpose: Port of SLICOT UD01ND with the Fortran unit replaced by a writer.
/// Reference: Req: SSS-UD01ND, plans/20261218_173616_complete-slicot-port.md
pub fn ud01nd<W: Write>(l: usize, nout: &mut W, p: &[Mat<f64>], text: &str) -> Result<()> {
    let Some(p0) = p.first() else {
        return Err(Error::IllegalArgument("DP"));
    };
    let (mp, np) = (p0.nrows(), p0.ncols());
    if mp < 1 {
        return Err(Error::IllegalArgument("MP"));
    }
    if np < 1 {
        return Err(Error::IllegalArgument("NP"));
    }
    if p.iter().any(|pk| pk.nrows() != mp || pk.ncols() != np) {
        return Err(Error::IllegalArgument("P"));
    }
    if !(1..=5).contains(&l) {
        return Err(Error::IllegalArgument("L"));
    }
    let t = trimmed_text(text, 0);
    for (k, pk) in p.iter().enumerate() {
        if t.is_empty() {
            put(nout, " ")?;
        } else {
            put(nout, "")?;
            put(nout, &format!(" {t}({}) ({}X{})", fmt_i(k, 2), fmt_i(mp, 2), fmt_i(np, 2)))?;
        }
        let mut j1 = 0;
        while j1 < np {
            let j2 = (j1 + l).min(np);
            put(nout, &column_header(j1 + 1, j2))?;
            for i in 0..mp {
                put(nout, &row_line(i + 1, (j1..j2).map(|j| pk[(i, j)])))?;
            }
            j1 = j2;
        }
    }
    put(nout, " ")
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::mat;

    #[test]
    fn two_coefficients() {
        let p = vec![mat![[1.0]], mat![[-2.0]]];
        let mut out = Vec::new();
        ud01nd(5, &mut out, &p, "P").unwrap();
        let s = String::from_utf8(out).unwrap();
        let want = "\n P( 0) ( 1X 1)\n            1\n  1    0.1000000D+01\n\n P( 1) ( 1X 1)\n            1\n  1   -0.2000000D+01\n \n";
        assert_eq!(s, want);
    }

    #[test]
    fn errors() {
        let p = vec![faer::Mat::<f64>::zeros(1, 1), faer::Mat::<f64>::zeros(2, 1)];
        assert_eq!(ud01nd(1, &mut Vec::new(), &p, "x"), Err(Error::IllegalArgument("P")));
        assert_eq!(ud01nd(0, &mut Vec::new(), &p[..1], "x"), Err(Error::IllegalArgument("L")));
        assert_eq!(ud01nd(1, &mut Vec::new(), &[], "x"), Err(Error::IllegalArgument("DP")));
    }
}
