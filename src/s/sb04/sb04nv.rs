//! SB04NV: two right-hand sides for the Hessenberg–Schur Sylvester solver
//! (SSS-SB04NV). Reference: Req: SSS-SB04NV, plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::level2::dgemv;
use crate::types::{Trans, Uplo};
use faer::{Col, MatRef};

/// Which matrix of `AX + XB = C` is passed as AB (ABSCHR).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AbSchr {
    /// AB contains A ('A'): rows of C are used.
    A,
    /// AB contains B ('B'): columns of C are used.
    B,
}

/// Interleave two columns into the two-row storage of D.
pub(crate) fn interleave(d0: &Col<f64>, d1: &Col<f64>) -> Vec<f64> {
    (0..d0.nrows()).flat_map(|k| [d0[k], d1[k]]).collect()
}

/// SB04NV: build the right-hand sides D for SB04NX from the `n`-by-`m`
/// matrix `c` (partly solved), using columns (`AbSchr::B`) or rows
/// (`AbSchr::A`) `indx` and `indx + 1` (0-based; Fortran INDX - 1), where
/// `ab` is the upper or lower Hessenberg A (`n`-by-`n`) or B (`m`-by-`m`).
///
/// Returns D as a matrix with two rows stored column-wise: length `2*n`
/// for `AbSchr::B`, `2*m` for `AbSchr::A`. If `n` or `m` is 0 it is zero.
pub fn sb04nv(abschr: AbSchr, ul: Uplo, c: MatRef<'_, f64>, indx: usize, ab: MatRef<'_, f64>) -> Result<Vec<f64>> {
    let (n, m) = (c.nrows(), c.ncols());
    let k = if abschr == AbSchr::B { m } else { n };
    if ab.nrows() != k || ab.ncols() != k {
        return Err(Error::IllegalArgument("AB"));
    }
    if n == 0 || m == 0 {
        return Ok(vec![0.0; 2 * if abschr == AbSchr::B { n } else { m }]);
    }
    if indx + 1 >= k {
        return Err(Error::IllegalArgument("INDX"));
    }
    let (mut d0, mut d1);
    match abschr {
        AbSchr::B => {
            d0 = c.col(indx).to_owned();
            d1 = c.col(indx + 1).to_owned();
            let (cs, r) = match ul {
                Uplo::Upper => (0..indx, 0..indx),
                Uplo::Lower => (indx + 2..m, indx + 2..m),
            };
            if !cs.is_empty() {
                let cc = c.subcols(cs.start, cs.len());
                let ab0 = ab.col(indx).subrows(r.start, r.len());
                let ab1 = ab.col(indx + 1).subrows(r.start, r.len());
                dgemv(Trans::No, -1.0, cc, ab0, 1.0, d0.as_mut());
                dgemv(Trans::No, -1.0, cc, ab1, 1.0, d1.as_mut());
            }
        }
        AbSchr::A => {
            d0 = c.row(indx).transpose().to_owned();
            d1 = c.row(indx + 1).transpose().to_owned();
            let r = match ul {
                Uplo::Upper => indx + 2..n,
                Uplo::Lower => 0..indx,
            };
            if !r.is_empty() {
                let cc = c.subrows(r.start, r.len());
                let ab0 = ab.row(indx).subcols(r.start, r.len()).transpose();
                let ab1 = ab.row(indx + 1).subcols(r.start, r.len()).transpose();
                dgemv(Trans::Yes, -1.0, cc, ab0, 1.0, d0.as_mut());
                dgemv(Trans::Yes, -1.0, cc, ab1, 1.0, d1.as_mut());
            }
        }
    }
    Ok(interleave(&d0, &d1))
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
        // B, upper, indx = 2: d_r[k] = c[k, 2+r] - sum_{l<2} c[k, l] b[l, 2+r].
        let d = sb04nv(AbSchr::B, Uplo::Upper, c.as_ref(), 2, b.as_ref()).unwrap();
        for k in 0..n {
            for r in 0..2 {
                let e = c[(k, 2 + r)] - (0..2).map(|l| c[(k, l)] * b[(l, 2 + r)]).sum::<f64>();
                assert_eq!(d[2 * k + r], e);
            }
        }
        // B, lower, indx = 0: sum over l >= 2.
        let d = sb04nv(AbSchr::B, Uplo::Lower, c.as_ref(), 0, b.as_ref()).unwrap();
        let e = c[(1, 1)] - (2..4).map(|l| c[(1, l)] * b[(l, 1)]).sum::<f64>();
        assert_eq!(d[3], e);
        // A, upper, indx = 0: d_r[k] = c[r, k] - sum_{l>=2} a[r, l] c[l, k].
        let d = sb04nv(AbSchr::A, Uplo::Upper, c.as_ref(), 0, a.as_ref()).unwrap();
        assert_eq!(d.len(), 2 * m);
        assert_eq!(d[2 * 3 + 1], c[(1, 3)] - a[(1, 2)] * c[(2, 3)]);
        // A, lower, indx = 1: sum over l < 1.
        let d = sb04nv(AbSchr::A, Uplo::Lower, c.as_ref(), 1, a.as_ref()).unwrap();
        assert_eq!(d[0], c[(1, 0)] - a[(1, 0)] * c[(0, 0)]);
        assert_eq!(d[1], c[(2, 0)] - a[(2, 0)] * c[(0, 0)]);
        assert!(sb04nv(AbSchr::A, Uplo::Lower, c.as_ref(), 2, a.as_ref()).is_err());
    }
}
