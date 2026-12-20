//! TB01TY: balance rows or columns of a block by integer powers of the base (SSS-TB01TY).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::la::simd::{scal, with_mat_col};
use faer::MatMut;

/// What TB01TY balances (Fortran MODE /= 0 or MODE = 0).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BalanceMode {
    Columns,
    Rows,
}

/// TB01TY: balance the `nrow x ncol` block of `x` starting at `(ioff, joff)`.
/// Each column (`Columns`) or row (`Rows`) whose 1-norm divided by `|size|`
/// exceeds `eps` times its length is scaled by a power of the floating-point
/// base bringing that ratio into `(1/base, 1]`; the scale factor is stored in
/// `bvect` at the column (or row) index of `x`, and 1 is stored otherwise.
///
/// Purpose: Port of SLICOT TB01TY.
/// Reference: Req: SSS-TB01TY, plans/20261218_173616_complete-slicot-port.md
#[allow(clippy::too_many_arguments)]
pub fn tb01ty(
    mode: BalanceMode,
    ioff: usize,
    joff: usize,
    nrow: usize,
    ncol: usize,
    size: f64,
    mut x: MatMut<'_, f64>,
    bvect: &mut [f64],
) {
    let base = 2.0f64;
    let eps = f64::EPSILON * 0.5;
    let div = 1.0 / base.ln();
    let scale_for = |abssum: f64, len: usize| -> Option<f64> {
        if abssum / len as f64 > eps {
            let expt = -div * abssum.ln();
            let mut iexpt = expt as i32;
            if iexpt < 0 && iexpt as f64 != expt {
                iexpt -= 1;
            }
            Some(base.powi(iexpt))
        } else {
            None
        }
    };
// Reference: plans/20261219_184953_simd-vectorization.md
    // The abs-sums stay serial (bitwise case); only the scaling is vectorized.
    match mode {
        BalanceMode::Columns => {
            for j in joff..joff + ncol {
                let s: f64 = (ioff..ioff + nrow).map(|i| x[(i, j)].abs()).sum::<f64>() / size.abs();
                bvect[j] = match scale_for(s, nrow) {
                    Some(sc) => {
                        with_mat_col(x.as_mut(), j, |col| scal(sc, &mut col[ioff..ioff + nrow]));
                        sc
                    }
                    None => 1.0,
                };
            }
        }
        BalanceMode::Rows => {
            for i in ioff..ioff + nrow {
                let s: f64 = (joff..joff + ncol).map(|j| x[(i, j)].abs()).sum::<f64>() / size.abs();
                bvect[i] = match scale_for(s, ncol) {
                    Some(sc) => {
                        for j in joff..joff + ncol {
                            x[(i, j)] *= sc;
                        }
                        sc
                    }
                    None => 1.0,
                };
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::mat;

    #[test]
    fn columns_and_rows() {
        let mut x = mat![[8.0, 0.0], [8.0, 0.0]];
        let mut bv = [0.0; 2];
        tb01ty(BalanceMode::Columns, 0, 0, 2, 2, 1.0, x.as_mut(), &mut bv);
        // Column sum 16 -> exponent -4, scale 1/16; zero column keeps scale 1.
        assert_eq!(bv, [0.0625, 1.0]);
        assert_eq!(x[(0, 0)], 0.5);
        let mut y = mat![[0.0, 0.0], [3.0, 0.0]];
        let mut bv = [0.0; 2];
        tb01ty(BalanceMode::Rows, 1, 0, 1, 2, 1.0, y.as_mut(), &mut bv);
        // Row sum 3 -> -log2(3) = -1.58 -> floor -2, scale 1/4.
        assert_eq!(bv[1], 0.25);
        assert_eq!(y[(1, 0)], 0.75);
    }
}
