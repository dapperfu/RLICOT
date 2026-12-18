//! MC03NX: pencil `s*E - A` associated with a polynomial matrix (SSS-MC03NX).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use faer::{Mat, MatRef};

/// MC03NX: given the `mp`-by-`np` polynomial matrix `P(s) = sum p[k] s^k` of
/// degree `dp = p.len() - 1 >= 1`, return `(a, e)`, the `dp*mp`-by-
/// `(dp-1)*mp + np` matrices of the pencil
///
/// ```text
///     | I              |           | O          -P(dp) |
///     |   .            |           | I  .          .   |
/// A = |     .          |  and  E = |    .  .       .   |
///     |       I        |           |       .  O    .   |
///     |          P(0)  |           |          I  -P(1) |
/// ```
///
/// For `mp = 0` or `np = 0` the matrices are empty (the Fortran returns
/// without referencing them).
///
/// Purpose: Build the linearisation pencil used by MC03ND.
/// Reference: Req: SSS-MC03NX, plans/20261218_173616_complete-slicot-port.md
pub fn mc03nx(mp: usize, np: usize, p: &[MatRef<'_, f64>]) -> Result<(Mat<f64>, Mat<f64>)> {
    if p.len() < 2 {
        return Err(Error::IllegalArgument("DP"));
    }
    if p.iter().any(|c| c.nrows() != mp || c.ncols() != np) {
        return Err(Error::IllegalArgument("P"));
    }
    if mp == 0 || np == 0 {
        return Ok((Mat::zeros(0, 0), Mat::zeros(0, 0)));
    }
    let dp = p.len() - 1;
    let h1 = dp * mp;
    let hb = h1 - mp;
    let he = hb + np;
    let mut a = Mat::from_fn(h1, he, |i, j| if i == j { 1.0 } else { 0.0 });
    let mut e = Mat::<f64>::zeros(h1, he);
    for i in 0..hb {
        e[(mp + i, i)] = 1.0;
    }
    a.as_mut().submatrix_mut(hb, hb, mp, np).copy_from(p[0]);
    for (blk, k) in (1..=dp).rev().enumerate() {
        for j in 0..np {
            for i in 0..mp {
                e[(blk * mp + i, hb + j)] = -p[k][(i, j)];
            }
        }
    }
    Ok((a, e))
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::mat;

    #[test]
    fn degree_two_scalar() {
        let p = [mat![[1.0]], mat![[2.0]], mat![[3.0]]];
        let r: Vec<_> = p.iter().map(|m| m.as_ref()).collect();
        let (a, e) = mc03nx(1, 1, &r).unwrap();
        assert_eq!(a, mat![[1.0, 0.0], [0.0, 1.0]]);
        assert_eq!(e, mat![[0.0, -3.0], [1.0, -2.0]]);
        assert!(mc03nx(1, 1, &r[..1]).is_err());
    }
}
