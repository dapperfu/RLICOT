//! SB04RV: right-hand side for a Hessenberg system with two offdiagonals (SSS-SB04RV).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::types::Uplo;
use faer::MatRef;

/// Which Sylvester coefficient the `ab` argument holds (Fortran ABSCHR).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Sb04rvAbSchr {
    /// `ab` contains `A` (`n x n`), `ba` contains `B` (`m x m`); rows of `C` are used.
    A,
    /// `ab` contains `B` (`m x m`), `ba` contains `A` (`n x n`); columns of `C` are used.
    B,
}

/// Check the shapes shared by SB04RV and SB04RW and return the length of
/// one right-hand-side vector (`n` for `Sb04rvAbSchr::B`, `m` for `Sb04rvAbSchr::A`).
pub(crate) fn rhs_shapes(
    abschr: Sb04rvAbSchr,
    c: MatRef<'_, f64>,
    ab: MatRef<'_, f64>,
    ba: MatRef<'_, f64>,
    width: usize,
    indx: usize,
) -> Result<usize> {
    let (n, m) = (c.nrows(), c.ncols());
    let (kab, kba, lim) = match abschr {
        Sb04rvAbSchr::B => (m, n, m),
        Sb04rvAbSchr::A => (n, m, n),
    };
    if ab.nrows() != kab || ab.ncols() != kab {
        return Err(Error::IllegalArgument("AB"));
    }
    if ba.nrows() != kba || ba.ncols() != kba {
        return Err(Error::IllegalArgument("BA"));
    }
    if n > 0 && m > 0 && indx + width > lim {
        return Err(Error::IllegalArgument("INDX"));
    }
    Ok(kba)
}

/// Compute `d_q = c_q - BA * sum_k c_k * ab_k` (or the transposed row form)
/// for the selected columns/rows `q` of `C`; shared by SB04RV and SB04RW.
pub(crate) fn rhs_vectors(
    abschr: Sb04rvAbSchr,
    uplo: Uplo,
    c: MatRef<'_, f64>,
    indx: usize,
    width: usize,
    ab: MatRef<'_, f64>,
    ba: MatRef<'_, f64>,
) -> Vec<f64> {
    let (n, m) = (c.nrows(), c.ncols());
    let len = if abschr == Sb04rvAbSchr::B { n } else { m };
    let mut d = vec![0.0; width * len];
    if n == 0 || m == 0 {
        return d;
    }
    // Entry of C along the solved direction: column q (B) or row q (A).
    let cq = |q: usize, k: usize| if abschr == Sb04rvAbSchr::B { c[(k, q)] } else { c[(q, k)] };
    // Already computed part of the solution: k ranges over solved columns/rows.
    let lim = if abschr == Sb04rvAbSchr::B { m } else { n };
    let range = match (abschr, uplo) {
        (Sb04rvAbSchr::B, Uplo::Upper) | (Sb04rvAbSchr::A, Uplo::Lower) => 0..indx,
        (Sb04rvAbSchr::B, Uplo::Lower) | (Sb04rvAbSchr::A, Uplo::Upper) => (indx + width).min(lim)..lim,
    };
    // Coupling coefficient between solved index k and current index q.
    let coef = |k: usize, q: usize| if abschr == Sb04rvAbSchr::B { ab[(k, q)] } else { ab[(q, k)] };
    for w in 0..width {
        let q = indx + w;
        let mut work = vec![0.0; len];
        for k in range.clone() {
            let f = coef(k, q);
            for (p, wp) in work.iter_mut().enumerate() {
                *wp += cq(k, p) * f;
            }
        }
        for p in 0..len {
            let mut s = cq(q, p);
            if !range.is_empty() {
                for (r, wr) in work.iter().enumerate() {
                    s -= if abschr == Sb04rvAbSchr::B { ba[(p, r)] } else { ba[(r, p)] } * wr;
                }
            }
            d[width * p + w] = s;
        }
    }
    d
}

/// SB04RV: construct the right-hand side `D` of a system with two
/// right-hand sides, for the Sylvester equation `X + A X B = C` solved by a
/// Hessenberg-Schur method. `c` (`n x m`) holds the untouched part of `C`
/// and the solution computed so far; `indx` (0-based) is the first of the
/// two columns (`Sb04rvAbSchr::B`) or rows (`Sb04rvAbSchr::A`) of `C` used. `uplo` tells
/// whether `ab` is upper or lower Hessenberg.
///
/// Returns `D` of length `2*n` (`Sb04rvAbSchr::B`) or `2*m` (`Sb04rvAbSchr::A`),
/// stored as a matrix with two rows (entries interleaved). For `n == 0` or
/// `m == 0` the result is all zero (the Fortran routine leaves D unset).
pub fn sb04rv(
    abschr: Sb04rvAbSchr,
    uplo: Uplo,
    c: MatRef<'_, f64>,
    indx: usize,
    ab: MatRef<'_, f64>,
    ba: MatRef<'_, f64>,
) -> Result<Vec<f64>> {
    rhs_shapes(abschr, c, ab, ba, 2, indx)?;
    Ok(rhs_vectors(abschr, uplo, c, indx, 2, ab, ba))
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::{mat, Mat};

    /// Direct formula from the Fortran: D(:,w) = C(:,q) - BA * C(:,K) * AB(K,q).
    fn reference(abschr: Sb04rvAbSchr, uplo: Uplo, c: &Mat<f64>, indx: usize, ab: &Mat<f64>, ba: &Mat<f64>) -> Vec<f64> {
        let (cc, abm, bam) = if abschr == Sb04rvAbSchr::B {
            (c.clone(), ab.clone(), ba.clone())
        } else {
            (c.transpose().to_owned(), ab.transpose().to_owned(), ba.transpose().to_owned())
        };
        let (n, m) = (cc.nrows(), cc.ncols());
        let flip = (abschr == Sb04rvAbSchr::A) != (uplo == Uplo::Lower);
        let ks: Vec<usize> = if !flip { (0..indx).collect() } else { (indx + 2..m).collect() };
        let mut d = vec![0.0; 2 * n];
        for w in 0..2 {
            let q = indx + w;
            let mut work = vec![0.0; n];
            for &k in &ks {
                for p in 0..n {
                    work[p] += cc[(p, k)] * abm[(k, q)];
                }
            }
            for p in 0..n {
                d[2 * p + w] = cc[(p, q)] - (0..n).map(|r| bam[(p, r)] * work[r]).sum::<f64>();
            }
        }
        d
    }

    #[test]
    fn all_modes() {
        let c = Mat::from_fn(3, 4, |i, j| (i * 4 + j) as f64 * 0.5 - 2.0);
        let a3 = mat![[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [0.0, 7.0, 8.0]];
        let b4 = Mat::from_fn(4, 4, |i, j| (i + 2 * j) as f64 - 3.0);
        for uplo in [Uplo::Upper, Uplo::Lower] {
            for indx in 0..3 {
                let d = sb04rv(Sb04rvAbSchr::B, uplo, c.as_ref(), indx, b4.as_ref(), a3.as_ref()).unwrap();
                assert_eq!(d, reference(Sb04rvAbSchr::B, uplo, &c, indx, &b4, &a3));
            }
            for indx in 0..2 {
                let d = sb04rv(Sb04rvAbSchr::A, uplo, c.as_ref(), indx, a3.as_ref(), b4.as_ref()).unwrap();
                assert_eq!(d, reference(Sb04rvAbSchr::A, uplo, &c, indx, &a3, &b4));
            }
        }
        // Upper, B, first index: D is just the two columns of C, interleaved.
        let d = sb04rv(Sb04rvAbSchr::B, Uplo::Upper, c.as_ref(), 0, b4.as_ref(), a3.as_ref()).unwrap();
        assert_eq!(&d[..2], &[c[(0, 0)], c[(0, 1)]]);
        assert!(sb04rv(Sb04rvAbSchr::B, Uplo::Upper, c.as_ref(), 3, b4.as_ref(), a3.as_ref()).is_err());
    }
}
