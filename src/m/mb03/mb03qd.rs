//! MB03QD: reorder the diagonal blocks of a principal submatrix of a real
//! Schur matrix by the location of their eigenvalues (SSS-MB03QD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use super::mb03qy;
use crate::a::ab09::Stdom;
use crate::error::{Error, Result};
use crate::la::dtrexc::dtrexc;
use crate::types::Dico;
use faer::MatMut;

/// How MB03QD treats U (Fortran JOBU).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JobU {
    /// 'I': U is set to the identity first (need not be set on entry) and
    /// returns the transformation UT.
    Identity,
    /// 'U': the given U is updated to `U * UT`.
    Update,
}

/// Purpose: reorder the blocks of `A(nlow:nsup, nlow:nsup)` (0-based,
/// inclusive) of the real Schur matrix `a` so that eigenvalues in the domain
/// given by `dico`, `stdom`, `alpha` come first; `a <- UT^T a UT`, U per
/// `jobu`. Returns NDIM, the number of eigenvalues in the domain.
/// Errors: Computation info 1 when `nlow`/`nsup` split a 2-by-2 block,
/// info 2 when two blocks are too close to swap.
/// Reference: Req: SSS-MB03QD, plans/20261218_173616_complete-slicot-port.md
#[allow(clippy::too_many_arguments)]
pub fn mb03qd(
    dico: Dico,
    stdom: Stdom,
    jobu: JobU,
    nlow: usize,
    nsup: usize,
    alpha: f64,
    mut a: MatMut<'_, f64>,
    mut u: MatMut<'_, f64>,
) -> Result<usize> {
    let n = a.nrows();
    let discr = dico == Dico::Discrete;
    if n < 1 {
        return Err(Error::IllegalArgument("N"));
    }
    if nlow > nsup || nsup >= n {
        return Err(Error::IllegalArgument("NSUP"));
    }
    if discr && alpha < 0.0 {
        return Err(Error::IllegalArgument("ALPHA"));
    }
    if a.ncols() != n {
        return Err(Error::IllegalArgument("A"));
    }
    if u.nrows() != n || u.ncols() != n {
        return Err(Error::IllegalArgument("U"));
    }
    let split = Error::Computation { info: 1, reason: "NLOW or NSUP splits a 2-by-2 diagonal block" };
    if (nlow > 0 && a[(nlow, nlow - 1)] != 0.0) || (nsup + 1 < n && a[(nsup + 1, nsup)] != 0.0) {
        return Err(split);
    }
    if jobu == JobU::Identity {
        u.fill(0.0);
        u.as_mut().diagonal_mut().fill(1.0);
    }
    let lstdom = stdom == Stdom::Stable;
    let mut ndim = 0usize;
    // 1-based L and NUP as in the Fortran, so L can drop below NLOW.
    let nlow1 = nlow + 1;
    let mut l = nsup + 1;
    let mut nup = nsup + 1;
    while l >= nlow1 {
        let mut ib = 1;
        let (mut e1, mut e2) = (0.0, 0.0);
        if l > nlow1 && a[(l - 1, l - 2)] != 0.0 {
            (e1, e2) = mb03qy(l - 2, a.as_mut(), u.as_mut())?;
            if a[(l - 1, l - 2)] != 0.0 {
                ib = 2;
            }
        }
        let tlambd = match (discr, ib) {
            (true, 1) => a[(l - 1, l - 1)].abs(),
            (true, _) => e1.hypot(e2),
            (false, 1) => a[(l - 1, l - 1)],
            (false, _) => e1,
        };
        if (lstdom && tlambd < alpha) || (!lstdom && tlambd > alpha) {
            ndim += ib;
            l -= ib;
        } else if ndim != 0 {
            let r = dtrexc(a.as_mut(), Some(u.as_mut()), l - 1, nup - 1);
            if r.failed {
                return Err(Error::Computation { info: 2, reason: "two adjacent blocks are too close to swap" });
            }
            /* Purpose: DTREXC's IFST and ILST are in/out in the Fortran, where
             * MB03QD passes L and NUP: a 2x2 block moves L to its first row
             * and NUP to the block's final first row before both decrement.
             * Reference: plans/20261218_173616_complete-slicot-port.md */
            l = r.ifst + 1;
            nup = r.ilst + 1;
            nup -= 1;
            l -= 1;
        } else {
            nup -= ib;
            l -= ib;
        }
    }
    Ok(ndim)
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::{mat, Mat};

    #[test]
    fn moves_stable_eigenvalues_to_top() {
        let mut a = mat![[2.0, 1.0, 0.5], [0.0, -1.0, 3.0], [0.0, 0.0, -4.0]];
        let a0 = a.clone();
        let mut u = Mat::<f64>::zeros(3, 3);
        let nd = mb03qd(Dico::Continuous, Stdom::Stable, JobU::Identity, 0, 2, 0.0, a.as_mut(), u.as_mut()).unwrap();
        assert_eq!(nd, 2);
        assert!(a[(0, 0)] < 0.0 && a[(1, 1)] < 0.0 && (a[(2, 2)] - 2.0).abs() < 1e-12);
        let back = &u * &a * u.transpose();
        assert!((back - a0).norm_max() < 1e-12);
    }

    #[test]
    fn discrete_and_errors() {
        let mut a = mat![[0.5, 1.0], [0.0, 2.0]];
        let mut u = Mat::<f64>::identity(2, 2);
        let nd = mb03qd(Dico::Discrete, Stdom::Unstable, JobU::Update, 0, 1, 1.0, a.as_mut(), u.as_mut()).unwrap();
        assert_eq!(nd, 1);
        assert!((a[(0, 0)] - 2.0).abs() < 1e-12);
        let mut b = mat![[1.0, 2.0], [-3.0, 1.0]];
        let r = mb03qd(Dico::Continuous, Stdom::Stable, JobU::Update, 1, 1, 0.0, b.as_mut(), u.as_mut());
        assert!(matches!(r, Err(Error::Computation { info: 1, .. })));
        assert!(mb03qd(Dico::Discrete, Stdom::Stable, JobU::Update, 0, 1, -1.0, b.as_mut(), u.as_mut()).is_err());
    }
}
