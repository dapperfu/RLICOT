//! TB01LD: orthogonal similarity to a block-diagonal-separated real Schur form
//! whose leading block holds the eigenvalues in a domain of interest (SSS-TB01LD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::a::ab09::Stdom;
use crate::error::{Error, Result};
use crate::la::dgees::dgees;
use crate::m::mb03::{mb03qd, mb03qx, JobU};
use crate::types::Dico;
use faer::linalg::matmul::matmul;
use faer::{Accum, Mat, MatMut, Par};

/// Shape of `A` on entry to TB01LD (Fortran JOBA).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Tb01ldJoba {
    /// 'S': A is already in real Schur form.
    Schur,
    /// 'G': A is a general matrix.
    General,
}

/// Purpose: Port of SLICOT TB01LD. Compute `U` so that `U' A U` is real Schur
/// with the `ndim` eigenvalues of the domain (`dico`, `stdom`, `alpha`) in the
/// leading block, and transform `B <- U' B`, `C <- C U`. Returns `ndim`;
/// eigenvalues of the reduced `A` go to `wr`/`wi` (length `n`).
/// Rationale: Same steps as the Fortran: DGEES (when `joba` is General), MB03QD, MB03QX.
/// Assumptions: `a` is `n x n`, `b` is `n x m`, `c` is `p x n`, `u` is `n x n`.
/// Constraints: `Computation{info:1}` means DGEES failed; `info:2` comes from MB03QD (blocks too close to swap).
/// Reference: Req: SSS-TB01LD, plans/20261218_173616_complete-slicot-port.md
#[allow(clippy::too_many_arguments)]
pub fn tb01ld(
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
    if dico == Dico::Discrete && alpha < 0.0 {
        return Err(Error::IllegalArgument("ALPHA"));
    }
    if a.ncols() != n {
        return Err(Error::IllegalArgument("A"));
    }
    if b.nrows() != n {
        return Err(Error::IllegalArgument("B"));
    }
    if c.ncols() != n {
        return Err(Error::IllegalArgument("C"));
    }
    if u.nrows() != n || u.ncols() != n {
        return Err(Error::IllegalArgument("U"));
    }
    if wr.len() < n || wi.len() < n {
        return Err(Error::IllegalArgument("WR/WI"));
    }
    if n == 0 {
        return Ok(0);
    }
    if joba == Tb01ldJoba::General {
        if dgees(a.as_mut(), u.as_mut(), wr, wi).is_err() {
            return Err(Error::Computation { info: 1, reason: "the QR algorithm failed to reduce A to real Schur form" });
        }
    } else {
        u.fill(0.0);
        for i in 0..n {
            u[(i, i)] = 1.0;
        }
    }
    let ndim = mb03qd(dico, stdom, JobU::Update, 0, n - 1, alpha, a.as_mut(), u.as_mut())?;
    let (er, ei) = mb03qx(a.as_ref())?;
    wr[..n].copy_from_slice(&er);
    wi[..n].copy_from_slice(&ei);
    let b0: Mat<f64> = b.to_owned();
    matmul(b.as_mut(), Accum::Replace, u.as_ref().transpose(), b0.as_ref(), 1.0, Par::Seq);
    let c0: Mat<f64> = c.to_owned();
    matmul(c.as_mut(), Accum::Replace, c0.as_ref(), u.as_ref(), 1.0, Par::Seq);
    Ok(ndim)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn separates_stable_part() {
        let n = 4;
        let a0 = Mat::from_fn(n, n, |i, j| (((5 * i + 3 * j + 2) % 9) as f64) - 4.0);
        let b0 = Mat::from_fn(n, 2, |i, j| (i + 2 * j) as f64);
        let c0 = Mat::from_fn(1, n, |_, j| j as f64 - 1.0);
        let (mut a, mut b, mut c, mut u) = (a0.clone(), b0.clone(), c0.clone(), Mat::zeros(n, n));
        let (mut wr, mut wi) = (vec![0.0; n], vec![0.0; n]);
        let nd = tb01ld(Dico::Continuous, Stdom::Stable, Tb01ldJoba::General, 0.0, a.as_mut(), b.as_mut(), c.as_mut(), u.as_mut(), &mut wr, &mut wi).unwrap();
        assert!((u.transpose() * &a0 * &u - &a).norm_max() < 1e-12);
        assert!((u.transpose() * &b0 - &b).norm_max() < 1e-12);
        assert!((&c0 * &u - &c).norm_max() < 1e-12);
        assert_eq!(nd, wr.iter().filter(|&&x| x < 0.0).count());
        assert!(wr[..nd].iter().all(|&x| x < 0.0));
    }

    #[test]
    fn bad_alpha() {
        let mut a = Mat::<f64>::zeros(2, 2);
        let mut b = Mat::<f64>::zeros(2, 1);
        let mut c = Mat::<f64>::zeros(1, 2);
        let mut u = Mat::<f64>::zeros(2, 2);
        let r = tb01ld(Dico::Discrete, Stdom::Stable, Tb01ldJoba::Schur, -1.0, a.as_mut(), b.as_mut(), c.as_mut(), u.as_mut(), &mut [0.0; 2], &mut [0.0; 2]);
        assert_eq!(r, Err(Error::IllegalArgument("ALPHA")));
    }
}
