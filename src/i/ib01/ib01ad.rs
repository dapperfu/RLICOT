//! IB01AD: preprocess input-output data and estimate the system order for
//! subspace identification, optionally sequentially (SSS-IB01AD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::i::ib01::{ib01md, ib01nd, ib01od, Confirm, Ib01mdAlg, Ib01mdState, Ib01myBatch, Ib01myConct, Meth};
use faer::{MatMut, MatRef};

/// Results of [`ib01ad`].
#[derive(Debug, Clone, PartialEq)]
pub struct Ib01adOut {
    /// Estimated (or user-confirmed) system order; 0 before the last block.
    pub n: usize,
    /// Singular values (length `L*NOBR`); empty before the last block.
    pub sv: Vec<f64>,
    /// For N4SID on the last block, the reciprocal condition numbers of the
    /// triangular factors of `U_f` and `r_1` (Fortran DWORK(2:3)).
    pub rcond: Option<[f64; 2]>,
    /// Maximum of the IB01MD, IB01ND and IB01OD warnings (Fortran IWARN).
    pub iwarn: i32,
}

/// IB01AD: compresses the data `u` (NSMP-by-M, M may be 0) and `y`
/// (NSMP-by-L) into the triangular factor R (IB01MD); on the last block
/// (`Last` or `One`) computes the order revealing SVD (IB01ND) and the
/// order estimate (IB01OD).
///
/// `r` must have `2(M+L)NOBR` columns and at least that many rows (and at
/// least `3*M*NOBR` rows for MOESP with `jobd_moesp`, Fortran JOBD = 'M').
/// In sequential runs pass the same `r` and `state` to every call. `rcond`
/// is the N4SID rank tolerance, `tol` the order tolerance (see IB01OD);
/// `confirm` is Fortran CTRL = 'C' when set.
///
/// Errors: IllegalArgument as IB01MD / IB01ND; Computation INFO = 1 (fast
/// algorithm failed in sequential processing) or 2 (SVD failure).
///
/// Purpose: Data compression and order estimation driver of subspace identification.
/// Rationale: Fortran DWORK/SAVE data live in `Ib01mdState`; no workspace arguments.
/// Assumptions: The Fortran result with a large LDWORK.
/// Reference: Req: SSS-IB01AD, plans/20261218_173616_complete-slicot-port.md
#[allow(clippy::too_many_arguments)]
pub fn ib01ad(
    meth: Meth,
    alg: Ib01mdAlg,
    jobd_moesp: bool,
    batch: Ib01myBatch,
    conct: Ib01myConct,
    confirm: Confirm<'_>,
    nobr: usize,
    u: MatRef<'_, f64>,
    y: MatRef<'_, f64>,
    mut r: MatMut<'_, f64>,
    state: &mut Ib01mdState,
    rcond: f64,
    tol: f64,
) -> Result<Ib01adOut> {
    let m = u.ncols();
    let l = y.ncols();
    let nr = 2 * (m + l) * nobr;
    let last = matches!(batch, Ib01myBatch::Last | Ib01myBatch::One);
    if nobr > 0 && l > 0 && (r.ncols() != nr || r.nrows() < nr || (meth == Meth::Moesp && jobd_moesp && r.nrows() < 3 * m * nobr)) {
        return Err(Error::IllegalArgument("R"));
    }
    let mut iwarn = ib01md(meth, alg, batch, conct, nobr, u, y, r.as_mut().submatrix_mut(0, 0, nr, nr), state)?;
    if !last {
        return Ok(Ib01adOut { n: 0, sv: Vec::new(), rcond: None, iwarn });
    }
    let nd = ib01nd(meth, jobd_moesp, nobr, m, l, r.as_mut(), rcond)?;
    iwarn = iwarn.max(nd.iwarn);
    let (n, iwo) = ib01od(confirm, nobr, l, &nd.sv, tol)?;
    iwarn = iwarn.max(iwo);
    Ok(Ib01adOut { n, sv: nd.sv, rcond: nd.rcond, iwarn })
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::Mat;

    #[test]
    fn bad_r() {
        let u = Mat::<f64>::zeros(40, 1);
        let y = Mat::<f64>::zeros(40, 1);
        let mut r = Mat::<f64>::zeros(8, 7);
        let mut st = Ib01mdState::default();
        let e = ib01ad(Meth::Moesp, Ib01mdAlg::Qr, false, Ib01myBatch::One, Ib01myConct::NotConnected, None, 2, u.as_ref(), y.as_ref(), r.as_mut(), &mut st, 0.0, 0.0);
        assert_eq!(e, Err(Error::IllegalArgument("R")));
    }

    #[test]
    fn simple_order() {
        // y(k) = 0.5 y(k-1) + u(k-1): first order system.
        let ns = 60;
        let u = Mat::from_fn(ns, 1, |i, _| ((i * 7 + 3) % 11) as f64 - 5.0);
        let mut y = Mat::<f64>::zeros(ns, 1);
        for k in 1..ns {
            y[(k, 0)] = 0.5 * y[(k - 1, 0)] + u[(k - 1, 0)];
        }
        let mut r = Mat::<f64>::zeros(12, 12);
        let mut st = Ib01mdState::default();
        let o = ib01ad(Meth::Moesp, Ib01mdAlg::Qr, false, Ib01myBatch::One, Ib01myConct::NotConnected, None, 3, u.as_ref(), y.as_ref(), r.as_mut(), &mut st, 0.0, -1.0).unwrap();
        assert_eq!(o.n, 1);
        assert_eq!(o.sv.len(), 3);
    }
}
