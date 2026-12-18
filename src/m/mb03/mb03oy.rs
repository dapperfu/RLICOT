//! MB03OY: truncated rank-revealing QR with column pivoting (SSS-MB03OY).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::dlaic1::{dlaic1, IcJob};
use crate::la::dlarf::dlarf;
use crate::la::dlarfg::dlarfg;
use crate::la::dnrm2::dnrm2;
use crate::la::idamax::idamax;
use crate::la::level1::dswap;
use crate::m::mb03::RankQr;
use crate::types::Side;
use faer::{Col, MatMut};

/// MB03OY: `A P = Q R` computed column by column and stopped as soon as the
/// next column would make the estimated condition number of R11 exceed
/// `1/rcond` (or a singular value estimate fall below `svlmax*rcond`).
/// On exit the leading `rank` columns of `a` hold R11 and the Householder
/// vectors (with `tau[..rank]`); the remaining columns hold the partially
/// updated matrix, as in the Fortran. `0 <= rcond <= 1`, `svlmax >= 0`.
pub fn mb03oy(mut a: MatMut<'_, f64>, rcond: f64, svlmax: f64) -> Result<RankQr> {
    let (m, n) = (a.nrows(), a.ncols());
    if !(0.0..=1.0).contains(&rcond) {
        return Err(Error::IllegalArgument("RCOND"));
    }
    if svlmax < 0.0 {
        return Err(Error::IllegalArgument("SVLMAX"));
    }
    let mn = m.min(n);
    let mut jpvt: Vec<usize> = (0..n).collect();
    let mut tau = vec![0.0; mn];
    if mn == 0 {
        return Ok(RankQr { rank: 0, sval: [0.0; 3], jpvt, tau });
    }
    let mut vn1 = vec![0.0; n];
    let mut vn2 = vec![0.0; n];
    for j in 0..n {
        vn1[j] = dnrm2(a.as_ref().col(j));
        vn2[j] = vn1[j];
    }
    let mut xmin = Col::<f64>::zeros(mn);
    let mut xmax = Col::<f64>::zeros(mn);
    let (mut smax, mut smin, mut sminpr) = (0.0, 0.0, 0.0);
    let mut rank = 0;
    let mut i = 0;
    let mut aii = 0.0;
    while rank < mn {
        i = rank;
        let w = Col::<f64>::from_fn(n - i, |k| vn1[i + k]);
        let pvt = i + idamax(w.as_ref());
        if pvt != i {
            let (x, y) = a.as_mut().two_cols_mut(pvt, i);
            dswap(x, y);
            jpvt.swap(pvt, i);
            vn1[pvt] = vn1[i];
            vn2[pvt] = vn2[i];
        }
        if i + 1 < m {
            aii = a[(i, i)];
            let col = a.as_mut().col_mut(i);
            let (mut alpha, x) = col.subrows_mut(i, m - i).split_at_row_mut(1);
            tau[i] = dlarfg(&mut alpha[0], x);
        } else {
            tau[m - 1] = 0.0;
        }
        let (smaxpr, s1, c1, s2, c2);
        if rank == 0 {
            smax = a[(0, 0)].abs();
            if smax == 0.0 {
                return Ok(RankQr { rank: 0, sval: [0.0; 3], jpvt, tau });
            }
            smin = smax;
            smaxpr = smax;
            sminpr = smin;
            (s1, c1, s2, c2) = (0.0, 1.0, 0.0, 1.0);
        } else {
            let wv = a.as_ref().col(i).subrows(0, rank);
            let gamma = a[(i, i)];
            let r1 = dlaic1(IcJob::Smallest, xmin.as_ref().subrows(0, rank), smin, wv, gamma);
            let r2 = dlaic1(IcJob::Largest, xmax.as_ref().subrows(0, rank), smax, wv, gamma);
            (sminpr, s1, c1) = r1;
            (smaxpr, s2, c2) = r2;
        }
        if !(svlmax * rcond <= smaxpr && svlmax * rcond <= sminpr && smaxpr * rcond <= sminpr) {
            break;
        }
        if i + 1 < n {
            let mut v = Col::<f64>::zeros(m - i);
            v[0] = 1.0;
            for k in 1..m - i {
                v[k] = a[(i + k, i)];
            }
            dlarf(Side::Left, v.as_ref(), tau[i], a.as_mut().submatrix_mut(i, i + 1, m - i, n - i - 1));
        }
        for j in i + 1..n {
            if vn1[j] != 0.0 {
                let temp = (1.0 - (a[(i, j)].abs() / vn1[j]).powi(2)).max(0.0);
                let temp2 = 1.0 + 0.05 * temp * (vn1[j] / vn2[j]).powi(2);
                if temp2 == 1.0 {
                    if m - i - 1 > 0 {
                        vn1[j] = dnrm2(a.as_ref().col(j).subrows(i + 1, m - i - 1));
                        vn2[j] = vn1[j];
                    } else {
                        vn1[j] = 0.0;
                        vn2[j] = 0.0;
                    }
                } else {
                    vn1[j] *= temp.sqrt();
                }
            }
        }
        for k in 0..rank {
            xmin[k] *= s1;
            xmax[k] *= s2;
        }
        xmin[rank] = c1;
        xmax[rank] = c2;
        smin = sminpr;
        smax = smaxpr;
        rank += 1;
    }
    // Undo the reflector generated for the rejected column.
    if rank < n && i + 1 < m {
        let f = -a[(i, i)] * tau[i];
        for k in i + 1..m {
            a[(k, i)] *= f;
        }
        a[(i, i)] = aii;
    }
    if rank == 0 {
        smin = 0.0;
        sminpr = 0.0;
    }
    Ok(RankQr { rank, sval: [smax, smin, sminpr], jpvt, tau })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::m::mb03::{mb03od, JobQr};
    use faer::mat;

    #[test]
    fn agrees_with_mb03od() {
        let a0 = mat![
            [1.0, 2.0, 6.0, 3.0, 5.0],
            [-2.0, -1.0, -1.0, 0.0, -2.0],
            [5.0, 5.0, 1.0, 5.0, 1.0],
            [-2.0, -1.0, -1.0, 0.0, -2.0],
            [4.0, 8.0, 4.0, 20.0, 4.0],
            [-2.0, -1.0, -1.0, 0.0, -2.0],
        ];
        let mut a = a0.clone();
        let r = mb03oy(a.as_mut(), 5e-16, 0.0).unwrap();
        let mut b = a0.clone();
        let q = mb03od(JobQr::Factor, b.as_mut(), &[false; 5], 5e-16, 0.0).unwrap();
        assert_eq!(r.rank, 4);
        assert_eq!(r.jpvt[..4], q.jpvt[..4]);
        assert!((r.sval[0] - q.sval[0]).abs() < 1e-10 && (r.sval[1] - q.sval[1]).abs() < 1e-10);
        for j in 0..4 {
            for i in 0..=j {
                assert!((a[(i, j)] - b[(i, j)]).abs() < 1e-10);
            }
        }
        assert!(mb03oy(a.as_mut(), 2.0, 0.0).is_err());
        let mut z = mat![[0.0, 0.0], [0.0, 0.0]];
        assert_eq!(mb03oy(z.as_mut(), 0.1, 0.0).unwrap().rank, 0);
    }
}
