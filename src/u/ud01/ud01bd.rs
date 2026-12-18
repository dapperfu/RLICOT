//! UD01BD: read the coefficients of a matrix polynomial (SSS-UD01BD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use super::fortran_io::{parse_real, read_list, read_error, skip_record};
use crate::error::{Error, Result};
use faer::Mat;
use std::io::BufRead;

/// UD01BD: reads `P(s) = P(0) + P(1) s + ... + P(dp) s^dp` from `nin`.
///
/// For each `k = 0..=dp` one record (a title such as `P0`) is skipped, then
/// each of the `mp` rows of `P(k)` is read list-directed (`np` values,
/// possibly over several records). Returns `dp + 1` matrices of size
/// `mp x np`; element `k` is the coefficient of `s^k`.
/// A read error or premature end of input gives `Error::Computation` (INFO = 2,
/// an RLICOT addition for the Fortran run-time I/O error).
///
/// Purpose: Port of SLICOT UD01BD with the Fortran unit replaced by a reader.
/// Reference: Req: SSS-UD01BD, plans/20261218_173616_complete-slicot-port.md
pub fn ud01bd<R: BufRead>(mp: usize, np: usize, dp: usize, nin: &mut R) -> Result<Vec<Mat<f64>>> {
    if mp < 1 {
        return Err(Error::IllegalArgument("MP"));
    }
    if np < 1 {
        return Err(Error::IllegalArgument("NP"));
    }
    let mut p = vec![Mat::<f64>::zeros(mp, np); dp + 1];
    for pk in p.iter_mut() {
        skip_record(nin)?;
        for i in 0..mp {
            let items = read_list(nin, np)?.ok_or_else(read_error)?;
            for (j, v) in items.iter().enumerate() {
                if let Some(v) = v {
                    pk[(i, j)] = parse_real(v)?;
                }
            }
        }
    }
    Ok(p)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn reads_two_coefficients() {
        let mut c = Cursor::new("P0\n1 2\n3 4\nP1\n5\n6\n7 8\n");
        let p = ud01bd(2, 2, 1, &mut c).unwrap();
        assert_eq!(p[0][(1, 0)], 3.0);
        assert_eq!(p[1][(0, 1)], 6.0);
        assert_eq!(p[1][(1, 1)], 8.0);
    }

    #[test]
    fn errors() {
        assert_eq!(ud01bd(0, 1, 0, &mut Cursor::new("")), Err(Error::IllegalArgument("MP")));
        assert_eq!(ud01bd(1, 0, 0, &mut Cursor::new("")), Err(Error::IllegalArgument("NP")));
        assert!(matches!(ud01bd(1, 2, 0, &mut Cursor::new("P0\n1\n")), Err(Error::Computation { info: 2, .. })));
    }
}
