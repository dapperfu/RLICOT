//! SG03BU: Cholesky factor of a d-stable generalized discrete Lyapunov equation in Schur form (SSS-SG03BU).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::Result;
use crate::s::sg03::sg03bv::{sg03b_hammarling, Sg03bvOut};
use crate::types::{Dico, Trans};
use faer::{MatMut, MatRef};

/// SG03BU: compute the upper triangular Cholesky factor `U` (in place of the
/// upper triangular `B`) of the solution `X = U'U` of
/// `A' X A - E' X E = -scale^2 B' B` (`Trans::No`) or `X = U U'` of
/// `A X A' - E X E' = -scale^2 B B'` (`Trans::Yes`), with `A - lambda E`
/// d-stable in generalized Schur form.
/// Errors: `Computation { info: 2 }` for a 2-by-2 block without complex
/// eigenvalues, `info: 3` when the pencil is not d-stable, `info: 4` when the
/// symmetric eigenvalue problem for M3 fails.
///
/// Purpose: Port of SLICOT SG03BU.
/// Rationale: Shares the block loop with SG03BV; see `sg03b_hammarling`.
/// Reference: Req: SSS-SG03BU, plans/20261218_173616_complete-slicot-port.md
pub fn sg03bu(trans: Trans, a: MatRef<'_, f64>, e: MatRef<'_, f64>, b: MatMut<'_, f64>) -> Result<Sg03bvOut> {
    sg03b_hammarling(Dico::Discrete, trans, a, e, b)
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::{mat, Mat};

    #[test]
    fn residual_both_transposes() {
        let a = mat![[0.3, 0.4, 0.1], [-0.5, 0.2, 0.2], [0.0, 0.0, -0.4]];
        let e = mat![[1.0, 0.3, 0.2], [0.0, 1.2, 0.1], [0.0, 0.0, 1.5]];
        let b0 = mat![[1.0, 0.5, 0.2], [0.0, 2.0, 0.3], [0.0, 0.0, 0.7]];
        for t in [Trans::No, Trans::Yes] {
            let mut u = b0.clone();
            let r = sg03bu(t, a.as_ref(), e.as_ref(), u.as_mut()).unwrap();
            let u = Mat::from_fn(3, 3, |i, j| if i <= j { u[(i, j)] } else { 0.0 });
            let res = if t == Trans::No {
                let x = u.transpose() * &u;
                a.transpose() * &x * &a - e.transpose() * &x * &e + b0.transpose() * &b0 * (r.scale * r.scale)
            } else {
                let x = &u * u.transpose();
                &a * &x * a.transpose() - &e * &x * e.transpose() + &b0 * b0.transpose() * (r.scale * r.scale)
            };
            assert!(res.norm_max() < 1e-12, "{t:?}");
        }
    }
}
