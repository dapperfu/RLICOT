//! AB13AD: Hankel-norm of the ALPHA-stable projection of a state-space system.
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::a::ab09::Stdom;
use crate::a::ab13::ab13ax;
use crate::error::{Error, Result};
use crate::la::aux::EPS;
use crate::t::tb01::{tb01id, tb01kd, BalanceJob, Tb01ldJoba};
use crate::types::Dico;
use faer::{Mat, MatMut};

/// Output of [`ab13ad`].
#[derive(Debug, Clone, PartialEq)]
pub struct Ab13ad {
    /// Hankel-norm of the ALPHA-stable projection (the Fortran function value).
    pub norm: f64,
    /// NS, the dimension of the ALPHA-stable subsystem.
    pub ns: usize,
    /// Hankel singular values of the ALPHA-stable part (length NS, decreasing).
    pub hsv: Vec<f64>,
}

/// Purpose: Port of SLICOT AB13AD. Hankel-norm of the ALPHA-stable projection
/// of `(A,B,C)` (`a` n x n, `b` n x m, `c` p x n). On exit `a`, `b`, `c` hold
/// the block-diagonalised system with the stable part in the leading NS block.
/// Rationale: Same steps as the Fortran: TB01ID (if `equil`), TB01KD ('Stable'), AB13AX.
/// Assumptions: alpha <= 0 (continuous) or 0 <= alpha <= 1 (discrete).
/// Constraints: `Computation` 1 (Schur reduction failed), 2 (block separation
/// failed), 3 (stable part not stable), 4 (SVD failed).
/// Reference: plans/20261218_173616_complete-slicot-port.md
pub fn ab13ad(dico: Dico, equil: bool, alpha: f64, mut a: MatMut<'_, f64>, mut b: MatMut<'_, f64>, mut c: MatMut<'_, f64>) -> Result<Ab13ad> {
    let discr = dico == Dico::Discrete;
    let n = a.nrows();
    let (m, p) = (b.ncols(), c.nrows());
    if (discr && !(0.0..=1.0).contains(&alpha)) || (!discr && alpha > 0.0) || alpha.is_nan() {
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
    if n.min(m).min(p) == 0 {
        return Ok(Ab13ad { norm: 0.0, ns: 0, hsv: Vec::new() });
    }
    if equil {
        tb01id(BalanceJob::All, 100.0, a.as_mut(), b.as_mut(), c.as_mut())?;
    }
    let mut alpwrk = alpha;
    if discr {
        if alpha == 1.0 {
            alpwrk = 1.0 - EPS.sqrt();
        }
    } else if alpha == 0.0 {
        alpwrk = -EPS.sqrt();
    }
    let mut t = Mat::<f64>::zeros(n, n);
    let (mut wr, mut wi) = (vec![0.0; n], vec![0.0; n]);
    let ns = tb01kd(dico, Stdom::Stable, Tb01ldJoba::General, alpwrk, a.as_mut(), b.as_mut(), c.as_mut(), t.as_mut(), &mut wr, &mut wi)
        .map_err(|e| match e {
            Error::Computation { info: 3, .. } => {
                Error::Computation { info: 2, reason: "the separation of the ALPHA-stable/unstable diagonal blocks failed" }
            }
            Error::Computation { .. } => Error::Computation { info: 1, reason: "the reduction of A to real Schur form failed" },
            e => e,
        })?;
    if ns == 0 {
        return Ok(Ab13ad { norm: 0.0, ns, hsv: Vec::new() });
    }
    let r = ab13ax(dico, a.as_ref().submatrix(0, 0, ns, ns), b.as_ref().submatrix(0, 0, ns, m), c.as_ref().submatrix(0, 0, p, ns))
        .map_err(|e| match e {
            Error::Computation { info, reason } => Error::Computation { info: info + 2, reason },
            e => e,
        })?;
    Ok(Ab13ad { norm: r.norm, ns, hsv: r.hsv })
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::mat;

    #[test]
    fn first_order_stable_part() {
        // G(s) = 1/(s+1) has Hankel norm 1/2; the unstable mode is dropped.
        let mut a = mat![[-1.0, 0.0], [0.0, 2.0]];
        let mut b = mat![[1.0], [1.0]];
        let mut c = mat![[1.0, 1.0]];
        let r = ab13ad(Dico::Continuous, false, 0.0, a.as_mut(), b.as_mut(), c.as_mut()).unwrap();
        assert_eq!(r.ns, 1);
        assert!((r.norm - 0.5).abs() < 1e-12);
    }
}
