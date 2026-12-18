//! SB04NW: one right-hand side for the Hessenberg–Schur Sylvester solver
//! (SSS-SB04NW). Reference: Req: SSS-SB04NW, plans/20261218_173616_complete-slicot-port.md

use super::sb04nv::AbSchr;
use crate::error::{Error, Result};
use crate::la::level2::dgemv;
use crate::types::{Trans, Uplo};
use faer::{Col, MatRef};

/// SB04NW: build the right-hand side D for SB04NY from the `n`-by-`m`
/// matrix `c` (partly solved), using column (`AbSchr::B`) or row
/// (`AbSchr::A`) `indx` (0-based; Fortran INDX - 1), where `ab` is the
/// upper or lower Hessenberg A (`n`-by-`n`) or B (`m`-by-`m`).
///
/// Returns D of length `n` for `AbSchr::B`, `m` for `AbSchr::A`. If `n` or
/// `m` is 0 it is zero.
pub fn sb04nw(abschr: AbSchr, ul: Uplo, c: MatRef<'_, f64>, indx: usize, ab: MatRef<'_, f64>) -> Result<Col<f64>> {
    let (n, m) = (c.nrows(), c.ncols());
    let k = if abschr == AbSchr::B { m } else { n };
    if ab.nrows() != k || ab.ncols() != k {
        return Err(Error::IllegalArgument("AB"));
    }
    if n == 0 || m == 0 {
        return Ok(Col::zeros(if abschr == AbSchr::B { n } else { m }));
    }
    if indx >= k {
        return Err(Error::IllegalArgument("INDX"));
    }
    let r = match (abschr, ul) {
        (AbSchr::B, Uplo::Upper) | (AbSchr::A, Uplo::Lower) => 0..indx,
        (AbSchr::B, Uplo::Lower) | (AbSchr::A, Uplo::Upper) => indx + 1..k,
    };
    let mut d;
    match abschr {
        AbSchr::B => {
            d = c.col(indx).to_owned();
            if !r.is_empty() {
                let x = ab.col(indx).subrows(r.start, r.len());
                dgemv(Trans::No, -1.0, c.subcols(r.start, r.len()), x, 1.0, d.as_mut());
            }
        }
        AbSchr::A => {
            d = c.row(indx).transpose().to_owned();
            if !r.is_empty() {
                let x = ab.row(indx).subcols(r.start, r.len()).transpose();
                dgemv(Trans::Yes, -1.0, c.subrows(r.start, r.len()), x, 1.0, d.as_mut());
            }
        }
    }
    Ok(d)
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::Mat;

    #[test]
    fn matches_direct_sums() {
        let (n, m) = (3, 4);
        let c = Mat::from_fn(n, m, |i, j| (i * 4 + j) as f64 + 1.0);
        let b = Mat::from_fn(m, m, |i, j| (i as f64) - 2.0 * j as f64 + 0.5);
        let a = Mat::from_fn(n, n, |i, j| (i * j) as f64 + 1.0);
        let d = sb04nw(AbSchr::B, Uplo::Upper, c.as_ref(), 2, b.as_ref()).unwrap();
        for k in 0..n {
            assert_eq!(d[k], c[(k, 2)] - (0..2).map(|l| c[(k, l)] * b[(l, 2)]).sum::<f64>());
        }
        let d = sb04nw(AbSchr::B, Uplo::Lower, c.as_ref(), 3, b.as_ref()).unwrap();
        assert_eq!(d[1], c[(1, 3)]);
        let d = sb04nw(AbSchr::A, Uplo::Upper, c.as_ref(), 1, a.as_ref()).unwrap();
        assert_eq!(d.nrows(), m);
        assert_eq!(d[2], c[(1, 2)] - a[(1, 2)] * c[(2, 2)]);
        let d = sb04nw(AbSchr::A, Uplo::Lower, c.as_ref(), 2, a.as_ref()).unwrap();
        assert_eq!(d[0], c[(2, 0)] - a[(2, 0)] * c[(0, 0)] - a[(2, 1)] * c[(1, 0)]);
        assert!(sb04nw(AbSchr::A, Uplo::Lower, c.as_ref(), 3, a.as_ref()).is_err());
    }
}
