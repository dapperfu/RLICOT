//! UD01DD: read the nonzero elements of a sparse matrix (SSS-UD01DD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use super::fortran_io::{parse_int, parse_real, read_error, read_list};
use crate::error::Result;
use faer::Mat;
use std::io::BufRead;

/// UD01DD: reads an `m x n` sparse matrix from `nin`.
///
/// The matrix starts at zero; until end of input each record `i j aij`
/// (1-based indices) sets `A(i, j) = aij`. Returns the matrix and IWARN:
/// 1 when an index was out of range (that entry is ignored), else 0.
/// A read error or end of input inside a record list gives
/// `Error::Computation` (INFO = 2, an RLICOT addition).
///
/// Purpose: Port of SLICOT UD01DD with the Fortran unit replaced by a reader.
/// Reference: Req: SSS-UD01DD, plans/20261218_173616_complete-slicot-port.md
pub fn ud01dd<R: BufRead>(m: usize, n: usize, nin: &mut R) -> Result<(Mat<f64>, i32)> {
    let mut a = Mat::<f64>::zeros(m, n);
    let mut iwarn = 0;
    while let Some(v) = read_list(nin, 3)? {
        let s = |k: usize| v[k].as_deref().ok_or_else(read_error);
        let (i, j, aij) = (parse_int(s(0)?)?, parse_int(s(1)?)?, parse_real(s(2)?)?);
        if i < 1 || i > m as i64 || j < 1 || j > n as i64 {
            iwarn = 1;
        } else {
            a[(i as usize - 1, j as usize - 1)] = aij;
        }
    }
    Ok((a, iwarn))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::Error;
    use std::io::Cursor;

    #[test]
    fn reads_and_warns() {
        let (a, w) = ud01dd(2, 2, &mut Cursor::new("1 2 3.5\n3 1 1\n2 1 -1D0\n")).unwrap();
        assert_eq!(w, 1);
        assert_eq!(a[(0, 1)], 3.5);
        assert_eq!(a[(1, 0)], -1.0);
        assert_eq!(a[(0, 0)], 0.0);
        let (a, w) = ud01dd(0, 0, &mut Cursor::new("")).unwrap();
        assert_eq!((a.nrows(), w), (0, 0));
        assert!(matches!(ud01dd(1, 1, &mut Cursor::new("1 1\n")), Err(Error::Computation { info: 2, .. })));
    }
}
