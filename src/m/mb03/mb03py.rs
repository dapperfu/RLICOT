//! MB03PY: rank-revealing RQ factorization with row pivoting and
//! incremental condition estimation (SSS-MB03PY).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::dlaic1::{dlaic1, IcJob};
use crate::la::dlarf::dlarf;
use crate::la::dlarfg::dlarfg;
use crate::types::Side;
use faer::{Col, MatMut};

/// Output of [`mb03py`].
#[derive(Debug, Clone, PartialEq)]
pub struct Mb03py {
    /// Effective rank: order of the trailing triangular block R22.
    pub rank: usize,
    /// Estimates: largest and smallest singular value of R22, and smallest
    /// singular value of the next larger trailing block (see SLICOT doc).
    pub sval: [f64; 3],
    /// Row permutation (0-based): row i of `P*A` was row `jpvt[i]` of A.
    pub jpvt: Vec<usize>,
    /// Reflector scalars, length `min(m, n)`; the trailing `rank` are used.
    pub tau: Vec<f64>,
}

/// Purpose: truncated RQ factorization `P*A = R*Q` that stops once the
/// trailing triangle's estimated condition number reaches `1/rcond`.
/// Rationale: faithful port, since the reflector storage and the rank
/// decision must match the Fortran.
/// Reference: Req: SSS-MB03PY, plans/20261218_173616_complete-slicot-port.md
///
/// `0 <= rcond <= 1`, `svlmax >= 0`. On exit the last `rank` rows of `a`
/// hold R22 (upper triangle of `a[m-rank.., n-rank..]`) and the reflector
/// vectors; the first `m-rank` rows hold the partially processed rows.
pub fn mb03py(mut a: MatMut<'_, f64>, rcond: f64, svlmax: f64) -> Result<Mb03py> {
    let (m, n) = (a.nrows(), a.ncols());
    if !(0.0..=1.0).contains(&rcond) {
        return Err(Error::IllegalArgument("RCOND"));
    }
    if svlmax < 0.0 || svlmax.is_nan() {
        return Err(Error::IllegalArgument("SVLMAX"));
    }
    let k = m.min(n);
    let mut out = Mb03py { rank: 0, sval: [0.0; 3], jpvt: (0..m).collect(), tau: vec![0.0; k] };
    if k == 0 {
        return Ok(out);
    }
    let rownorm = |a: &MatMut<'_, f64>, j: usize, len: usize| -> f64 {
        a.as_ref().row(j).subcols(0, len).transpose().norm_l2()
    };
    let mut vn1: Vec<f64> = (0..m).map(|j| rownorm(&a, j, n)).collect();
    let mut vn2 = vn1.clone();
    let mut xmin: Vec<f64> = Vec::new();
    let mut xmax: Vec<f64> = Vec::new();
    let (mut smax, mut smin) = (0.0, 0.0);
    let mut smaxpr: f64;
    let mut sminpr = 0.0;
    let mut rank = 0;
    let (mut r, mut c, mut aii, mut ti) = (0, 0, 0.0, 0);
    let mut stopped = false;
    while rank < k {
        ti = k - rank - 1;
        r = m - rank - 1;
        c = n - rank - 1;
        // Pivot row: first maximum of the partial norms in rows 0..=r.
        let mut pvt = 0;
        for j in 1..=r {
            if vn1[j] > vn1[pvt] {
                pvt = j;
            }
        }
        if pvt != r {
            for j in 0..n {
                let t = a[(pvt, j)];
                a[(pvt, j)] = a[(r, j)];
                a[(r, j)] = t;
            }
            out.jpvt.swap(pvt, r);
            vn1[pvt] = vn1[r];
            vn2[pvt] = vn2[r];
        }
        aii = a[(r, c)];
        let mut alpha = a[(r, c)];
        let tau = dlarfg(&mut alpha, a.as_mut().row_mut(r).subcols_mut(0, c).transpose_mut());
        a[(r, c)] = alpha;
        out.tau[ti] = tau;
        let (s1, s2, c1, c2);
        if rank == 0 {
            smax = a[(m - 1, n - 1)].abs();
            if smax == 0.0 {
                return Ok(out);
            }
            smin = smax;
            smaxpr = smax;
            sminpr = smin;
            (s1, s2, c1, c2) = (1.0, 1.0, 1.0, 1.0);
        } else {
            let w = Col::<f64>::from_fn(rank, |j| a[(r, c + 1 + j)]);
            let gamma = a[(r, c)];
            let xn = Col::<f64>::from_fn(rank, |j| xmin[j]);
            let xx = Col::<f64>::from_fn(rank, |j| xmax[j]);
            let (p1, a1, b1) = dlaic1(IcJob::Smallest, xn.as_ref(), smin, w.as_ref(), gamma);
            let (p2, a2, b2) = dlaic1(IcJob::Largest, xx.as_ref(), smax, w.as_ref(), gamma);
            (sminpr, s1, c1) = (p1, a1, b1);
            (smaxpr, s2, c2) = (p2, a2, b2);
        }
        if svlmax * rcond <= smaxpr && svlmax * rcond <= sminpr && smaxpr * rcond <= sminpr {
            // Apply H(i) to A(0..r, 0..=c) from the right.
            let keep = a[(r, c)];
            a[(r, c)] = 1.0;
            let v = Col::<f64>::from_fn(c + 1, |j| a[(r, j)]);
            dlarf(Side::Right, v.as_ref(), tau, a.as_mut().submatrix_mut(0, 0, r, c + 1));
            a[(r, c)] = keep;
            for j in 0..r {
                if vn1[j] != 0.0 {
                    let temp = (1.0 - (a[(j, c)].abs() / vn1[j]).powi(2)).max(0.0);
                    let temp2 = 1.0 + 0.05 * temp * (vn1[j] / vn2[j]).powi(2);
                    if temp2 == 1.0 {
                        vn1[j] = rownorm(&a, j, c);
                        vn2[j] = vn1[j];
                    } else {
                        vn1[j] *= temp.sqrt();
                    }
                }
            }
            for v in xmin.iter_mut() {
                *v *= s1;
            }
            for v in xmax.iter_mut() {
                *v *= s2;
            }
            xmin.insert(0, c1);
            xmax.insert(0, c2);
            smin = sminpr;
            smax = smaxpr;
            rank += 1;
        } else {
            stopped = true;
            break;
        }
    }
    if stopped {
        // Restore row r from its reflector vector.
        let f = -a[(r, c)] * out.tau[ti];
        for j in 0..c {
            a[(r, j)] *= f;
        }
        a[(r, c)] = aii;
    }
    out.rank = rank;
    out.sval = [smax, smin, sminpr];
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::{mat, Mat};

    #[test]
    fn rank_two() {
        // Row 2 = row 0 + row 1: rank 2.
        let a0 = mat![[1.0, 2.0, 3.0, 1.0], [0.0, 1.0, -1.0, 2.0], [1.0, 3.0, 2.0, 3.0]];
        let mut a = a0.clone();
        let r = mb03py(a.as_mut(), 1e-10, 0.0).unwrap();
        assert_eq!(r.rank, 2);
        assert!(r.sval[2] < 1e-10 * r.sval[0]);
        // Rebuild Q from the trailing two reflectors and check P*A = R*Q on
        // the last two rows.
        let mut q = Mat::<f64>::identity(4, 4);
        for t in 0..2 {
            let ti = 3 - 2 + t; // trailing reflector index in tau (k = 3)
            let row = 3 - 2 + t;
            let col = 4 - 3 + ti;
            let v = Col::<f64>::from_fn(4, |j| if j < col { a[(row, j)] } else if j == col { 1.0 } else { 0.0 });
            // Q = H(k-rank+1) ... H(k): accumulate from the left.
            let mut h = Mat::<f64>::identity(4, 4);
            for i in 0..4 {
                for j in 0..4 {
                    h[(i, j)] -= r.tau[ti] * v[i] * v[j];
                }
            }
            q = &q * &h;
        }
        for t in 0..2 {
            let row = 1 + t;
            let mut rrow = Mat::<f64>::zeros(1, 4);
            for j in (2 + t)..4 {
                rrow[(0, j)] = a[(row, j)];
            }
            let prod: Mat<f64> = &rrow * &q;
            for j in 0..4 {
                assert!((prod[(0, j)] - a0[(r.jpvt[row], j)]).abs() < 1e-12, "row {row} col {j}");
            }
        }
        assert!(mb03py(a.as_mut(), 2.0, 0.0).is_err());
    }
}
