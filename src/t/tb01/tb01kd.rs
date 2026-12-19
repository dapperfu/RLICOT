//! TB01KD: additive spectral decomposition of a state-space system (SSS-TB01KD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::a::ab09::Stdom;
use crate::error::{Error, Result};
use crate::la::dtrsyl::dtrsyl;
use crate::la::level3::dgemm;
use crate::t::tb01::{tb01ld, Tb01ldJoba};
use crate::types::{Dico, Trans};
use faer::{MatMut, MatRef};

/// Purpose: Port of SLICOT TB01KD. Compute a nonsingular `U` so that
/// `inv(U) A U = diag(A11, A22)` with the `ndim` eigenvalues of the domain
/// (`dico`, `stdom`, `alpha`) in `A11`, both blocks in real Schur form, and
/// transform `B <- inv(U) B`, `C <- C U`. Returns `ndim`; eigenvalues go to
/// `wr`/`wi` (length `n`).
/// Rationale: Same steps as the Fortran: TB01LD, then DTRSYL for
/// `A11 X - X A22 = A12` and the three DGEMM updates.
/// Assumptions: `a` is `n x n`, `b` is `n x m`, `c` is `p x n`, `u` is `n x n`.
/// Constraints: `Computation{info:1|2}` come from TB01LD; `info:3` means the
/// Sylvester equation was (nearly) singular (DTRSYL perturbed).
/// Reference: Req: SSS-TB01KD, plans/20261218_173616_complete-slicot-port.md
#[allow(clippy::too_many_arguments)]
pub fn tb01kd(
    dico: Dico,
    stdom: Stdom,
    joba: Tb01ldJoba,
    alpha: f64,
    mut a: MatMut<'_, f64>,
    mut b: MatMut<'_, f64>,
    mut c: MatMut<'_, f64>,
    mut u: MatMut<'_, f64>,
    wr: &mut [f64],
    wi: &mut [f64],
) -> Result<usize> {
    let n = a.nrows();
    let ndim = tb01ld(dico, stdom, joba, alpha, a.as_mut(), b.as_mut(), c.as_mut(), u.as_mut(), wr, wi)?;
    if n == 0 {
        return Ok(0);
    }
    if ndim > 0 && ndim < n {
        let nr = n - ndim;
        let a11 = a.as_ref().submatrix(0, 0, ndim, ndim).to_owned();
        let a22 = a.as_ref().submatrix(ndim, ndim, nr, nr).to_owned();
        let s = dtrsyl(-1, a11.as_ref(), a22.as_ref(), a.as_mut().submatrix_mut(0, ndim, ndim, nr));
        if s.perturbed {
            return Err(Error::Computation { info: 3, reason: "the Sylvester equation is (nearly) singular" });
        }
        let scale = 1.0 / s.scale;
        let x = a.as_ref().submatrix(0, ndim, ndim, nr).to_owned();
        let x: MatRef<'_, f64> = x.as_ref();
        let b2 = b.as_ref().subrows(ndim, nr).to_owned();
        dgemm(Trans::No, Trans::No, scale, x, b2.as_ref(), 1.0, b.as_mut().subrows_mut(0, ndim));
        let c1 = c.as_ref().subcols(0, ndim).to_owned();
        dgemm(Trans::No, Trans::No, -scale, c1.as_ref(), x, 1.0, c.as_mut().subcols_mut(ndim, nr));
        let u1 = u.as_ref().subcols(0, ndim).to_owned();
        dgemm(Trans::No, Trans::No, -scale, u1.as_ref(), x, 1.0, u.as_mut().subcols_mut(ndim, nr));
        a.as_mut().submatrix_mut(0, ndim, ndim, nr).fill(0.0);
    }
    for j in 0..n {
        for i in j + 2..n {
            a[(i, j)] = 0.0;
        }
    }
    Ok(ndim)
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::{mat, Mat};

    #[test]
    fn block_diagonal_similarity() {
        let a0 = mat![[-1.0, 2.0, 0.5], [3.0, 1.0, -1.0], [0.0, 1.0, -4.0]];
        let mut a = a0.clone();
        let mut b = mat![[1.0], [0.0], [2.0]];
        let mut c = mat![[1.0, 1.0, 0.0]];
        let mut u = Mat::<f64>::zeros(3, 3);
        let (mut wr, mut wi) = (vec![0.0; 3], vec![0.0; 3]);
        let ndim = tb01kd(
            Dico::Continuous,
            Stdom::Stable,
            Tb01ldJoba::General,
            0.0,
            a.as_mut(),
            b.as_mut(),
            c.as_mut(),
            u.as_mut(),
            &mut wr,
            &mut wi,
        )
        .unwrap();
        assert!(ndim > 0 && ndim < 3);
        // A0 U = U A.
        assert!((&a0 * &u - &u * &a).norm_max() < 1e-12);
        for i in 0..ndim {
            for j in ndim..3 {
                assert_eq!(a[(i, j)], 0.0);
            }
        }
    }
}
