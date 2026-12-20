//! NF01AY: output of a set of one-hidden-layer tanh neural networks (SSS-NF01AY).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::aux::{PRECISION, SAFE_MIN};
use crate::la::simd::{axpy, mat_col, with_mat_col};
use faer::{MatMut, MatRef};

/// Purpose: Compute `y(:, k) = b2_k + sum_j ws_k(j) * tanh(W_k' z(i,:)' + b1_k(j))`
/// for each sample row `i` of `z` (NSMP-by-NZ) and each output `k` of `y`
/// (NSMP-by-L). `ipar[0]` = NN neurons; `wb` holds, per output, W (NZ-by-NN,
/// column-major), ws (NN), b1 (NN), b2 (1): `NN*(NZ+2)+1` values each.
/// Rationale: tanh is evaluated as `2/(1+exp(-2t)) - 1` with the Fortran
/// overflow guards, so results match the reference; the Fortran sample
/// blocking only reorders the same sums and is not reproduced.
/// Reference: Req: SSS-NF01AY, plans/20261218_173616_complete-slicot-port.md
pub fn nf01ay(ipar: &[i32], wb: &[f64], z: MatRef<'_, f64>, mut y: MatMut<'_, f64>) -> Result<()> {
    let (nsmp, nz, l) = (z.nrows(), z.ncols(), y.ncols());
    let nn = match ipar.first() {
        None => return Err(Error::IllegalArgument("LIPAR")),
        Some(&v) if v < 0 => return Err(Error::IllegalArgument("IPAR")),
        Some(&v) => v as usize,
    };
    let ldwb = nn * (nz + 2) + 1;
    if wb.len() < ldwb * l {
        return Err(Error::IllegalArgument("WB"));
    }
    if y.nrows() != nsmp {
        return Err(Error::IllegalArgument("Y"));
    }
    if nsmp == 0 || l == 0 {
        return Ok(());
    }
    let sml = SAFE_MIN / PRECISION;
    let (smlnum, bignum) = (sml.ln(), (1.0 / sml).ln());
    // Reference: plans/20261219_184953_simd-vectorization.md
    // Sums run across samples (contiguous columns of z), keeping each
    // sample's summation order over p and j.
    let zc: Vec<_> = (0..nz).map(|p| mat_col(z, p)).collect();
    let (mut s, mut act, mut acc) = (vec![0.0; nsmp], vec![0.0; nsmp], vec![0.0; nsmp]);
    for k in 0..l {
        let w = &wb[k * ldwb..(k + 1) * ldwb];
        let (ws, b1, b2) = (&w[nz * nn..nz * nn + nn], &w[nz * nn + nn..nz * nn + 2 * nn], w[nz * nn + 2 * nn]);
        acc.fill(0.0);
        for j in 0..nn {
            s.fill(0.0);
            for p in 0..nz {
                axpy(w[p + j * nz], &zc[p], &mut s);
            }
            for (a, &sv) in act.iter_mut().zip(&s) {
                let df = -2.0 * sv - 2.0 * b1[j];
                *a = if df.abs() >= bignum {
                    if df > 0.0 { -1.0 } else { 1.0 }
                } else if df.abs() <= smlnum {
                    0.0
                } else {
                    2.0 / (1.0 + df.exp()) - 1.0
                };
            }
            axpy(ws[j], &act, &mut acc);
        }
        with_mat_col(y.as_mut(), k, |c| {
            for (cv, a) in c.iter_mut().zip(&acc) {
                *cv = a + b2;
            }
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::{mat, Mat};

    #[test]
    fn matches_tanh_network() {
        // NZ = 2, NN = 2, L = 1: W = [[1, 0.5], [-1, 2]] (column-major), ws, b1, b2.
        let wb = [1.0, -1.0, 0.5, 2.0, 0.3, -0.7, 0.1, -0.2, 0.05];
        let z = mat![[0.2, 0.4], [-1.0, 3.0], [500.0, 0.0]];
        let mut y = Mat::<f64>::zeros(3, 1);
        nf01ay(&[2], &wb, z.as_ref(), y.as_mut()).unwrap();
        for i in 0..3 {
            let h1 = (z[(i, 0)] - z[(i, 1)] + 0.1).tanh();
            let h2 = (0.5 * z[(i, 0)] + 2.0 * z[(i, 1)] - 0.2).tanh();
            let exp = 0.3 * h1 - 0.7 * h2 + 0.05;
            assert!((y[(i, 0)] - exp).abs() < 1e-14);
        }
        assert!(nf01ay(&[2], &wb[..8], z.as_ref(), y.as_mut()).is_err());
        assert!(nf01ay(&[-1], &wb, z.as_ref(), y.as_mut()).is_err());
        let mut y0 = Mat::<f64>::zeros(3, 1);
        nf01ay(&[0], &[1.5], z.as_ref(), y0.as_mut()).unwrap();
        assert_eq!(y0[(1, 0)], 1.5);
    }
}
