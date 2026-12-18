//! MB01QD: overflow-safe scaling of a structured matrix by CTO/CFROM (SSS-MB01QD).
//! Reference: plans/20261218_171119_mb01-and-blas-helpers.md

use crate::la::aux::SAFE_MIN;
use faer::MatMut;
use std::ops::Range;

/// Structure of the matrix scaled by MB01QD/MB01PD (Fortran TYPE).
/// Banded types use LAPACK band storage in the array passed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MatType {
    /// 'G': full matrix.
    General,
    /// 'L': (block) lower triangular.
    Lower,
    /// 'U': (block) upper triangular.
    Upper,
    /// 'H': (block) upper Hessenberg.
    Hessenberg,
    /// 'B': symmetric band, lower half stored, bandwidth `kl` (= `ku`).
    SymBandLower { kl: usize },
    /// 'Q': symmetric band, upper half stored, bandwidth `ku` (= `kl`).
    SymBandUpper { ku: usize },
    /// 'Z': general `m x n` band matrix with `kl` sub- and `ku` superdiagonals
    /// (DGBTRF storage, at least `2*kl + ku + 1` array rows).
    Band { kl: usize, ku: usize, m: usize },
}

/// Row range of the stored part of column `j` (0-based) of an `m x n` array.
/// `nrows` holds diagonal block sizes; empty means unblocked.
pub(crate) fn rows_of(ty: MatType, m: usize, n: usize, nrows: &[usize], j: usize) -> Range<usize> {
    // Block holding column j: (start, end) column indices, and the next block's size.
    let block = || {
        let mut start = 0;
        for (k, &s) in nrows.iter().enumerate() {
            let last = k + 1 == nrows.len();
            let end = if last { n } else { start + s };
            if j < end || last {
                let next = if last { None } else { Some(nrows[k + 1]) };
                return (start, end, next);
            }
            start += s;
        }
        (0, n, None)
    };
    let r = match ty {
        MatType::General => 0..m,
        MatType::Lower if nrows.is_empty() => j..m,
        MatType::Lower => block().0..m,
        MatType::Upper if nrows.is_empty() => 0..(j + 1).min(m),
        MatType::Upper => 0..block().1.min(m),
        MatType::Hessenberg if nrows.is_empty() => 0..(j + 2).min(m),
        MatType::Hessenberg => {
            let (_, end, next) = block();
            0..next.map_or(n, |s| end + s).min(m)
        }
        MatType::SymBandLower { kl } => 0..(kl + 1).min(n - j),
        MatType::SymBandUpper { ku } => ku.saturating_sub(j)..ku + 1,
        MatType::Band { kl, ku, m } => {
            let start = (kl + ku).saturating_sub(j).max(kl);
            let end = (2 * kl + ku + 1).min((kl + ku + m).saturating_sub(j));
            start..end.max(start)
        }
    };
    r
}

/// MB01QD: multiply the stored part of `a` by `cto / cfrom` without
/// intermediate over/underflow. `nrows` gives diagonal block sizes for the
/// block triangular/Hessenberg types (empty: not blocked). `cfrom` must be nonzero.
pub fn mb01qd(ty: MatType, cfrom: f64, cto: f64, nrows: &[usize], mut a: MatMut<'_, f64>) {
    let (m, n) = (a.nrows(), a.ncols());
    if m.min(n) == 0 {
        return;
    }
    let smlnum = SAFE_MIN;
    let bignum = 1.0 / smlnum;
    let (mut cfromc, mut ctoc) = (cfrom, cto);
    loop {
        let cfrom1 = cfromc * smlnum;
        let cto1 = ctoc / bignum;
        let (mul, done);
        if cfrom1.abs() > ctoc.abs() && ctoc != 0.0 {
            mul = smlnum;
            done = false;
            cfromc = cfrom1;
        } else if cto1.abs() > cfromc.abs() {
            mul = bignum;
            done = false;
            ctoc = cto1;
        } else {
            mul = ctoc / cfromc;
            done = true;
        }
        for j in 0..n {
            for i in rows_of(ty, m, n, nrows, j) {
                a[(i, j)] *= mul;
            }
        }
        if done {
            return;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::Mat;

    fn touched(ty: MatType, m: usize, n: usize, nrows: &[usize]) -> Mat<f64> {
        let mut a = Mat::from_fn(m, n, |_, _| 1.0);
        mb01qd(ty, 1.0, 2.0, nrows, a.as_mut());
        a
    }

    #[test]
    fn structures() {
        let u = touched(MatType::Upper, 3, 3, &[]);
        assert_eq!(u, Mat::from_fn(3, 3, |i, j| if i <= j { 2.0 } else { 1.0 }));
        let h = touched(MatType::Hessenberg, 3, 3, &[]);
        assert_eq!(h, Mat::from_fn(3, 3, |i, j| if i <= j + 1 { 2.0 } else { 1.0 }));
        // Block lower with blocks [2, 1]: columns 0,1 from row 0; column 2 from row 2.
        let l = touched(MatType::Lower, 3, 3, &[2, 1]);
        assert_eq!(l, Mat::from_fn(3, 3, |i, j| if i >= if j < 2 { 0 } else { 2 } { 2.0 } else { 1.0 }));
        // Block upper with blocks [2, 1]: columns 0,1 rows 0..2; column 2 all rows.
        let bu = touched(MatType::Upper, 3, 3, &[2, 1]);
        assert_eq!(bu, Mat::from_fn(3, 3, |i, j| if j == 2 || i < 2 { 2.0 } else { 1.0 }));
        // Band kl=1, ku=1, n=m=3, storage rows 2*kl+ku+1 = 4: rows kl.. hold the band.
        let b = touched(MatType::Band { kl: 1, ku: 1, m: 3 }, 4, 3, &[]);
        assert_eq!(b.col(0).iter().copied().collect::<Vec<_>>(), [1.0, 1.0, 2.0, 2.0]);
        assert_eq!(b.col(2).iter().copied().collect::<Vec<_>>(), [1.0, 2.0, 2.0, 1.0]);
    }

    #[test]
    fn safe_scaling() {
        let mut a = Mat::from_fn(1, 1, |_, _| 1e-300);
        mb01qd(MatType::General, 1e-300, 1e300, &[], a.as_mut());
        assert!((a[(0, 0)] / 1e300 - 1.0).abs() < 1e-14);
    }
}
