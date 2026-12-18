//! SB03MV: 2-by-2 symmetric discrete-time Lyapunov equation `op(T)'*X*op(T) - X = scale*B` (SSS-SB03MV).

use super::sb03mu::{gecp_solve, SmallSolution};
use crate::error::{Error, Result};
use crate::la::aux::{PRECISION, SAFE_MIN};
use crate::types::{Trans, Uplo};
use faer::{Mat, MatRef};

/// SB03MV: solve `op(T)'*X*op(T) - X = scale*B` for the symmetric 2-by-2 `X`.
/// Only the `uplo` triangle of `B` is read; the returned `X` is full
/// (both triangles set). `perturbed` (Fortran INFO = 1) is set when `T` has
/// almost reciprocal eigenvalues and was perturbed.
///
/// Purpose: 2-by-2 block solver for the discrete-time Lyapunov routines.
/// Rationale: Ported faithfully: the 3 unknowns x11, x12, x22 are solved by complete pivoting.
/// Reference: Req: SSS-SB03MV, plans/20261218_173616_complete-slicot-port.md
pub fn sb03mv(ltran: Trans, uplo: Uplo, t: MatRef<'_, f64>, b: MatRef<'_, f64>) -> Result<SmallSolution> {
    if t.nrows() != 2 || t.ncols() != 2 {
        return Err(Error::IllegalArgument("T"));
    }
    if b.nrows() != 2 || b.ncols() != 2 {
        return Err(Error::IllegalArgument("B"));
    }
    let eps = PRECISION;
    let smlnum = SAFE_MIN / eps;
    let tmax = t[(0, 0)].abs().max(t[(0, 1)].abs()).max(t[(1, 0)].abs()).max(t[(1, 1)].abs());
    let smin = (eps * tmax).max(smlnum);
    let (t11, t12, t21, t22) = (t[(0, 0)], t[(0, 1)], t[(1, 0)], t[(1, 1)]);
    // With op(T) = T' the roles of T12 and T21 exchange.
    let (p, q) = if ltran == Trans::Yes { (t12, t21) } else { (t21, t12) };
    let t9 = [
        [t11 * t11 - 1.0, t11 * p + t11 * p, p * p],
        [t11 * q, t11 * t22 + t12 * t21 - 1.0, p * t22],
        [q * q, q * t22 + q * t22, t22 * t22 - 1.0],
    ];
    let b12 = if uplo == Uplo::Upper { b[(0, 1)] } else { b[(1, 0)] };
    let (tmp, scale, perturbed) = gecp_solve(t9, [b[(0, 0)], b12, b[(1, 1)]], smin, 4.0);
    let x = Mat::from_fn(2, 2, |i, j| tmp[i + j]);
    let xnorm = (tmp[0].abs() + tmp[1].abs()).max(tmp[1].abs() + tmp[2].abs());
    Ok(SmallSolution { x, scale, xnorm, perturbed })
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::mat;

    #[test]
    fn residual() {
        let t = mat![[0.5, 0.7], [-0.3, 0.4]];
        let b = mat![[1.0, -2.0], [-2.0, 3.0]];
        for tr in [Trans::No, Trans::Yes] {
            for uplo in [Uplo::Upper, Uplo::Lower] {
                let s = sb03mv(tr, uplo, t.as_ref(), b.as_ref()).unwrap();
                let op = if tr == Trans::Yes { t.transpose().to_owned() } else { t.clone() };
                let r: Mat<f64> = op.transpose() * &s.x * &op - &s.x - &b * s.scale;
                assert!(r.norm_max() < 1e-13 && !s.perturbed);
                assert_eq!(s.x[(0, 1)], s.x[(1, 0)]);
            }
        }
        let i = Mat::<f64>::identity(2, 2);
        assert!(sb03mv(Trans::No, Uplo::Upper, i.as_ref(), b.as_ref()).unwrap().perturbed);
        assert!(sb03mv(Trans::No, Uplo::Upper, mat![[1.0]].as_ref(), b.as_ref()).is_err());
    }
}
