//! UD01CD: read the nonzero elements of a sparse matrix polynomial (SSS-UD01CD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use super::fortran_io::{parse_int, parse_real, read_error, read_list, skip_record};
use crate::error::{Error, Result};
use faer::Mat;
use std::io::BufRead;

/// UD01CD: reads a sparse `P(s) = P(0) + P(1) s + ... + P(dp) s^dp` from `nin`.
///
/// All coefficients start at zero. Until end of input, a record `i j d`
/// (1-based indices, degree `d`) is read, then the `d + 1` coefficients of
/// `s^0 .. s^d` of element `(i, j)`. Returns the `dp + 1` matrices and the
/// warning IWARN: 1 when an index was out of range or `d < 0` or `d > dp + 1`
/// (that element's coefficient record is skipped), else 0.
/// For `d = dp + 1` the coefficient of `s^(dp+1)` has no place in `P` and is
/// dropped (Fortran writes past the array there).
/// A read error or end of input inside a record list gives
/// `Error::Computation` (INFO = 2, an RLICOT addition).
///
/// Purpose: Port of SLICOT UD01CD with the Fortran unit replaced by a reader.
/// Reference: Req: SSS-UD01CD, plans/20261218_173616_complete-slicot-port.md
pub fn ud01cd<R: BufRead>(mp: usize, np: usize, dp: usize, nin: &mut R) -> Result<(Vec<Mat<f64>>, i32)> {
    if mp < 1 {
        return Err(Error::IllegalArgument("MP"));
    }
    if np < 1 {
        return Err(Error::IllegalArgument("NP"));
    }
    let mut p = vec![Mat::<f64>::zeros(mp, np); dp + 1];
    let mut iwarn = 0;
    let int = |s: &Option<String>| s.as_deref().map_or(Err(read_error()), parse_int);
    while let Some(idx) = read_list(nin, 3)? {
        let (i, j, d) = (int(&idx[0])?, int(&idx[1])?, int(&idx[2])?);
        if i < 1 || i > mp as i64 || j < 1 || j > np as i64 || d < 0 || d > dp as i64 + 1 {
            iwarn = 1;
            skip_record(nin)?;
            continue;
        }
        let vals = read_list(nin, d as usize + 1)?.ok_or_else(read_error)?;
        for (k, v) in vals.iter().enumerate().take(dp + 1) {
            if let Some(v) = v {
                p[k][(i as usize - 1, j as usize - 1)] = parse_real(v)?;
            }
        }
    }
    Ok((p, iwarn))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn reads_and_warns() {
        let mut c = Cursor::new("1 2 1\n3.0 4.0\n5 1 0\n9.0\n2 1 0\n7\n");
        let (p, w) = ud01cd(2, 2, 1, &mut c).unwrap();
        assert_eq!(w, 1);
        assert_eq!(p[0][(0, 1)], 3.0);
        assert_eq!(p[1][(0, 1)], 4.0);
        assert_eq!(p[0][(1, 0)], 7.0);
        assert_eq!(p[0][(0, 0)], 0.0);
    }

    #[test]
    fn errors() {
        assert_eq!(ud01cd(0, 1, 0, &mut Cursor::new("")), Err(Error::IllegalArgument("MP")));
        assert!(matches!(ud01cd(1, 1, 0, &mut Cursor::new("1 1 0\n")), Err(Error::Computation { info: 2, .. })));
    }
}
