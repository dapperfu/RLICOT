//! NF01BW: `x := (J'*J + c*I)*x` for a Jacobian stored in the compressed
//! block-diagonal form of NF01BD/NF01BY (SSS-NF01BW).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::level2::dgemv;
use crate::types::Trans;
use faer::{Col, ColMut, MatRef};

/// NF01BW: overwrite `x` with `(J'*J + c*I)*x`.
///
/// `J = ( diag(J_1..J_bn) | L )` has `bn` diagonal blocks `bsm x bsn` and a
/// last block column `L` with `st` columns; `n = bn*bsn + st` (`IPAR(1..4) =
/// st, bn, bsm, bsn`). The compressed `j` is `m x (bsn+st)` holding
/// `( J_k | L )` stacked, `m = bn*bsm` (or `bsm` if `bn <= 1`). When `bn <= 1`
/// or `bsn == 0`, `j` is the full `m x n` Jacobian.
/// Purpose: Matrix-vector product used by the Levenberg-Marquardt solvers of chapter NF.
/// Reference: Req: SSS-NF01BW, plans/20261218_173616_complete-slicot-port.md
#[allow(clippy::too_many_arguments)]
pub fn nf01bw(
    st: usize,
    bn: usize,
    bsm: usize,
    bsn: usize,
    c: f64,
    j: MatRef<'_, f64>,
    mut x: ColMut<'_, f64>,
) -> Result<()> {
    let n = bn * bsn + st;
    let m = if bn > 1 { bn * bsm } else { bsm };
    if x.nrows() != n {
        return Err(Error::IllegalArgument("X"));
    }
    let full = bn <= 1 || bsn == 0;
    let nc = if full { n } else { bsn + st };
    if j.nrows() != m || j.ncols() != nc {
        return Err(Error::IllegalArgument("J"));
    }
    if n == 0 {
        return Ok(());
    }
    if m == 0 {
        for i in 0..n {
            x[i] *= c;
        }
        return Ok(());
    }
    let mut w = Col::<f64>::zeros(m);
    if full {
        dgemv(Trans::No, 1.0, j, x.as_ref(), 0.0, w.as_mut());
        dgemv(Trans::Yes, 1.0, j, w.as_ref(), c, x.as_mut());
        return Ok(());
    }
    let xl = bn * bsn;
    let lj = j.subcols(bsn, st);
    if st > 0 {
        dgemv(Trans::No, 1.0, lj, x.as_ref().subrows(xl, st), 0.0, w.as_mut());
    }
    for k in 0..bn {
        let jk = j.submatrix(k * bsm, 0, bsm, bsn);
        let mut wk = w.as_mut().subrows_mut(k * bsm, bsm);
        dgemv(Trans::No, 1.0, jk, x.as_ref().subrows(k * bsn, bsn), 1.0, wk.as_mut());
        dgemv(Trans::Yes, 1.0, jk, wk.as_ref(), c, x.as_mut().subrows_mut(k * bsn, bsn));
    }
    if st > 0 {
        dgemv(Trans::Yes, 1.0, lj, w.as_ref(), c, x.as_mut().subrows_mut(xl, st));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::Mat;

    #[test]
    fn matches_full_product() {
        let (st, bn, bsm, bsn) = (2, 3, 4, 2);
        let m = bn * bsm;
        let n = bn * bsn + st;
        let jc = Mat::from_fn(m, bsn + st, |i, k| ((i * 7 + k * 3) % 11) as f64 - 5.0);
        let full = Mat::from_fn(m, n, |i, k| {
            if k >= bn * bsn {
                jc[(i, bsn + k - bn * bsn)]
            } else if k / bsn == i / bsm {
                jc[(i, k % bsn)]
            } else {
                0.0
            }
        });
        let x0 = Col::from_fn(n, |i| i as f64 * 0.5 - 1.0);
        let want = full.transpose() * (&full * &x0) + &x0 * 0.3;
        let mut x = x0.clone();
        nf01bw(st, bn, bsm, bsn, 0.3, jc.as_ref(), x.as_mut()).unwrap();
        for i in 0..n {
            assert!((x[i] - want[i]).abs() < 1e-12);
        }
        // Full-matrix special case (bn = 1).
        let mut y = x0.subrows(0, 4).to_owned();
        let j1 = full.submatrix(0, 0, 4, 4).to_owned();
        let want = j1.transpose() * (&j1 * &y) + &y * 0.3;
        nf01bw(2, 1, 4, 2, 0.3, j1.as_ref(), y.as_mut()).unwrap();
        for i in 0..4 {
            assert!((y[i] - want[i]).abs() < 1e-12);
        }
        assert!(nf01bw(st, bn, bsm, bsn, 0.3, full.as_ref(), x.as_mut()).is_err());
    }
}
