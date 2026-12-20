//! MB04IY: apply the orthogonal factor from MB04ID to a matrix (SSS-MB04IY).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::dlarf::dlarf;
use crate::la::dorm2r::dorm2r;
use crate::types::{Side, Trans};
use faer::{MatMut, MatRef};

/// MB04IY: `c := op(Q) * c` (`Side::Left`) or `c := c * op(Q)` (`Side::Right`)
/// for the N-by-M `c`, with `Q = H(1)...H(k)` as returned by MB04ID for zero
/// triangle order `p`. `a` holds the K reflectors in its columns (K = `a.ncols()`,
/// `a.nrows()` = N for `Left`, M for `Right`); `tau` has length >= K.
/// Purpose: reuse the MB04ID factor without forming Q.
/// Reference: Req: SSS-MB04IY, plans/20261218_173616_complete-slicot-port.md
pub fn mb04iy(
    side: Side,
    trans: Trans,
    p: usize,
    a: MatRef<'_, f64>,
    tau: &[f64],
    mut c: MatMut<'_, f64>,
) -> Result<()> {
    let left = match side {
        Side::Left => true,
        Side::Right => false,
        Side::Both => return Err(Error::IllegalArgument("SIDE")),
    };
    let tran = trans == Trans::Yes;
    let (n, m) = c.shape();
    let k = a.ncols();
    let nq = if left { n } else { m };
    if k > nq {
        return Err(Error::IllegalArgument("K"));
    }
    if a.nrows() != nq {
        return Err(Error::IllegalArgument("A"));
    }
    if tau.len() < k {
        return Err(Error::IllegalArgument("TAU"));
    }
    if m == 0 || n == 0 || k == 0 || nq < p {
        return Ok(());
    }
    let len = nq - p;
    let single = |i: usize, c: &mut MatMut<'_, f64>| {
        /* Purpose: With NQ = P the Fortran calls DLARF on a length-0 vector, a no-op; skip it.
         * Rationale: Building the empty reflector and setting v[0] panicked (reached from IB01ND).
         * Reference: plans/20261219_211924_check-known-mismatches.md */
        if len == 0 {
            return;
        }
        let mut v = a.col(i).subrows(i, len).to_owned();
        v[0] = 1.0;
        let sub = if left { c.as_mut().subrows_mut(i, len) } else { c.as_mut().subcols_mut(i, len) };
        dlarf(side, v.as_ref(), tau[i], sub);
    };
    let block = |c: &mut MatMut<'_, f64>| {
        if p <= nq.min(k) {
            let sub = if left { c.as_mut().subrows_mut(p, len) } else { c.as_mut().subcols_mut(p, len) };
            dorm2r(side, trans, a.submatrix(p, p, len, k - p), &tau[p..k], sub);
        }
    };
    // Left with Q^T, or right with Q: H(1) acts first.
    if left == tran {
        for i in 0..k.min(p) {
            single(i, &mut c);
        }
        block(&mut c);
    } else {
        block(&mut c);
        for i in (0..k.min(p)).rev() {
            single(i, &mut c);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::m::mb04::mb04id;
    use faer::{mat, Mat};

    #[test]
    fn matches_mb04id_update() {
        let a0 = mat![[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 10.0], [0.0, 1.0, 2.0]];
        let b0 = mat![[1.0, 0.5], [2.0, -1.0], [0.0, 3.0], [1.0, 1.0]];
        let mut a = a0.clone();
        let mut b = b0.clone();
        let tau = mb04id(1, a.as_mut(), b.as_mut()).unwrap();
        let mut c = b0.clone();
        mb04iy(Side::Left, Trans::Yes, 1, a.as_ref(), &tau, c.as_mut()).unwrap();
        assert!((&c - &b).norm_max() < 1e-12);
        mb04iy(Side::Left, Trans::No, 1, a.as_ref(), &tau, c.as_mut()).unwrap();
        assert!((&c - &b0).norm_max() < 1e-12);
        let d0 = Mat::from_fn(2, 4, |i, j| (i * 3 + j) as f64 - 2.0);
        let mut d = d0.clone();
        mb04iy(Side::Right, Trans::No, 1, a.as_ref(), &tau, d.as_mut()).unwrap();
        mb04iy(Side::Right, Trans::Yes, 1, a.as_ref(), &tau, d.as_mut()).unwrap();
        assert!((&d - &d0).norm_max() < 1e-12);
        // (C * Q)^T = Q^T * C^T
        let mut d = d0.clone();
        mb04iy(Side::Right, Trans::No, 1, a.as_ref(), &tau, d.as_mut()).unwrap();
        let mut e = d0.transpose().to_owned();
        mb04iy(Side::Left, Trans::Yes, 1, a.as_ref(), &tau, e.as_mut()).unwrap();
        assert!((d.transpose() - &e).norm_max() < 1e-12);
    }
}
