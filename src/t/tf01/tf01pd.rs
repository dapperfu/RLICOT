//! TF01PD: block Toeplitz expansion of a multivariable parameter sequence (SSS-TF01PD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use faer::{MatMut, MatRef};

/// TF01PD: build the `nh1*nr x nh2*nc` block Toeplitz matrix `t` whose block
/// `(i, j)` (0-based) is `M(nc - j + i)`, where `h` (`nh1 x (nr+nc-1)*nh2` at
/// least) stores `M(k)` in columns `(k-1)*nh2 .. k*nh2`. `nh1 = h.nrows()`.
///
/// Purpose: Port of SLICOT TF01PD.
/// Reference: Req: SSS-TF01PD, plans/20261218_173616_complete-slicot-port.md
pub fn tf01pd(nh2: usize, nr: usize, nc: usize, h: MatRef<'_, f64>, mut t: MatMut<'_, f64>) -> Result<()> {
    let nh1 = h.nrows();
    if t.nrows() != nh1 * nr || t.ncols() != nh2 * nc {
        return Err(Error::IllegalArgument("T"));
    }
    if nr * nc > 0 && h.ncols() < (nr + nc - 1) * nh2 {
        return Err(Error::IllegalArgument("H"));
    }
    if t.nrows() == 0 || t.ncols() == 0 {
        return Ok(());
    }
    // Fast path, as in the Fortran: fill one block column from H, then build each
    // other block column from its right neighbour shifted up by nh1 rows (one memmove
    // per column) plus a new bottom block. This avoids a dispatch per tiny block.
    // Reference: docs/simd-evaluation.md (TF01PD per-block overhead)
    if let (Some(h), Some(tc)) = (h.try_as_col_major(), t.as_mut().try_as_col_major_mut()) {
        let (hs, ts) = (h.col_stride() as usize, tc.col_stride() as usize);
        let nrow = (nr - 1) * nh1;
        // SAFETY: both are column-major with >= 1 column (checked non-empty above), so
        // these lengths stay inside their storage; T is borrowed mutably and H shared.
        let hd = unsafe { core::slice::from_raw_parts(h.as_ptr(), (h.ncols() - 1) * hs + nh1) };
        let td = unsafe { core::slice::from_raw_parts_mut(tc.as_ptr_mut(), (tc.ncols() - 1) * ts + tc.nrows()) };
        let block = |td: &mut [f64], row: usize, col: usize, k: usize| {
            for c in 0..nh2 {
                let (d, s) = ((col + c) * ts + row, (k * nh2 + c) * hs);
                td[d..d + nh1].copy_from_slice(&hd[s..s + nh1]);
            }
        };
        let bj = nc - 1;
        for bi in 0..nr {
            block(td, bi * nh1, bj * nh2, bi);
        }
        for bj in (0..nc - 1).rev() {
            for c in 0..nh2 {
                let src = (bj + 1) * nh2 + c;
                td.copy_within(src * ts + nh1..src * ts + nh1 + nrow, (bj * nh2 + c) * ts);
            }
            block(td, nrow, bj * nh2, nc - 1 - bj + nr - 1);
        }
        return Ok(());
    }
    for bi in 0..nr {
        for bj in 0..nc {
            t.as_mut()
                .submatrix_mut(bi * nh1, bj * nh2, nh1, nh2)
                .copy_from(h.submatrix(0, (nc - 1 - bj + bi) * nh2, nh1, nh2));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::mat;

    #[test]
    fn toeplitz() {
        let h = mat![[1.0, 2.0, 3.0, 4.0]];
        let mut t = faer::Mat::<f64>::zeros(2, 3);
        tf01pd(1, 2, 3, h.as_ref(), t.as_mut()).unwrap();
        assert_eq!(t, mat![[3.0, 2.0, 1.0], [4.0, 3.0, 2.0]]);
        let mut t = faer::Mat::<f64>::zeros(3, 3);
        assert!(tf01pd(1, 3, 3, h.as_ref(), t.as_mut()).is_err());
    }

    #[test]
    fn fast_path_matches_strided() {
        let h = faer::Mat::<f64>::from_fn(2, 15, |i, j| (10 * i + j) as f64);
        let mut fast = faer::Mat::<f64>::zeros(8, 6);
        tf01pd(3, 4, 2, h.as_ref(), fast.as_mut()).unwrap();
        // Transposed storage has no unit row stride, so it takes the per-block path.
        let ht = h.transpose().to_owned();
        let mut slow = faer::Mat::<f64>::zeros(6, 8);
        tf01pd(3, 4, 2, ht.transpose(), slow.as_mut().transpose_mut()).unwrap();
        assert_eq!(fast, slow.transpose().to_owned());
        let mut empty = faer::Mat::<f64>::zeros(0, 6);
        tf01pd(3, 4, 2, faer::Mat::<f64>::zeros(0, 15).as_ref(), empty.as_mut()).unwrap();
    }
}
