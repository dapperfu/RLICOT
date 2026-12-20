//! MB02YD: least squares solution of `A*x = b, D*x = 0` from a pivoted QR
//! factorization of A (SSS-MB02YD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::dlamch::{dlamch, Mach};
use crate::la::dlartg::dlartg;
use crate::m::mb03::{mb03od, JobQr};
use faer::{Mat, MatMut};

/// How MB02YD determines the rank of S (Fortran COND).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RankCond {
    /// 'E': incremental condition estimation with tolerance `tol`.
    Estimate,
    /// 'N': rank from the first zero diagonal entry of S.
    ZeroDiagonal,
    /// 'U': use the given rank.
    Use(usize),
}

/// Results of MB02YD.
#[derive(Debug, Clone, PartialEq)]
pub struct Mb02yd {
    /// Least squares solution x.
    pub x: Vec<f64>,
    /// Numerical rank of S (the given rank for `RankCond::Use`).
    pub rank: usize,
    /// Diagonal elements of the upper triangular S (DWORK(1:N)).
    pub sdiag: Vec<f64>,
    /// The solution z with x = P*z (DWORK(N+1:2N)).
    pub z: Vec<f64>,
}

/// Purpose: solve `A*x = b, D*x = 0` in the least squares sense given
/// `A*P = Q*R`, and form S with `P'*(A'*A + D*D)*P = S'*S`.
/// Rationale: Givens elimination ported faithfully from MINPACK QRSOLV as in
/// the Fortran, since S's strict upper triangle is a documented output.
/// Reference: Req: SSS-MB02YD, plans/20261218_173616_complete-slicot-port.md
///
/// `r` (n x n): upper triangle R on entry (unaltered on exit); on exit its
/// strict lower triangle holds the strict upper triangle of S transposed.
/// `ipvt` holds zero-based column indices (column j of P is column
/// `ipvt[j]` of I), `diag` the diagonal of D, `qtb` the first n entries of
/// Q'*b. `tol` is used only for `RankCond::Estimate` (<= 0: n*EPS).
pub fn mb02yd(cond: RankCond, mut r: MatMut<'_, f64>, ipvt: &[usize], diag: &[f64], qtb: &[f64], tol: f64) -> Result<Mb02yd> {
    let n = r.nrows();
    if r.ncols() != n {
        return Err(Error::IllegalArgument("R"));
    }
    if ipvt.len() != n || ipvt.iter().any(|&l| l >= n) {
        return Err(Error::IllegalArgument("IPVT"));
    }
    if diag.len() != n {
        return Err(Error::IllegalArgument("DIAG"));
    }
    if qtb.len() != n {
        return Err(Error::IllegalArgument("QTB"));
    }
    if let RankCond::Use(k) = cond {
        if k > n {
            return Err(Error::IllegalArgument("RANK"));
        }
    }
    let ecnd = cond == RankCond::Estimate;
    if n == 0 {
        let rank = if let RankCond::Use(k) = cond { k } else { 0 };
        return Ok(Mb02yd { x: Vec::new(), rank, sdiag: Vec::new(), z: Vec::new() });
    }
    let rdiag: Vec<f64> = (0..n).map(|j| r[(j, j)]).collect();
    for j in 0..n {
        for i in j..n {
            r[(i, j)] = r[(j, i)];
        }
    }
    let mut w = vec![0.0; n];
    let mut c = qtb.to_vec();
    for j in 0..n {
        let l = ipvt[j];
        if diag[l] != 0.0 {
            let mut qtbpj = 0.0;
            w[j] = diag[l];
            for v in w.iter_mut().skip(j + 1) {
                *v = 0.0;
            }
            for k in j..n {
                if w[k] != 0.0 {
                    let (cs, sn, _) = dlartg(r[(k, k)], w[k]);
                    let t = cs * c[k] + sn * qtbpj;
                    qtbpj = -sn * c[k] + cs * qtbpj;
                    c[k] = t;
                    // Reference: plans/20261219_184953_simd-vectorization.md
                    crate::la::simd::with_mat_col(r.as_mut(), k, |rk| {
                        for (x, y) in rk[k..].iter_mut().zip(&mut w[k..]) {
                            let (a, b) = (*x, *y);
                            *x = cs * a + sn * b;
                            *y = cs * b - sn * a;
                        }
                    });
                }
            }
        }
        w[j] = r[(j, j)];
        if !ecnd {
            r[(j, j)] = rdiag[j];
        }
    }
    let rank = match cond {
        RankCond::Use(k) => k,
        RankCond::ZeroDiagonal => w.iter().position(|&d| d == 0.0).unwrap_or(n),
        RankCond::Estimate => {
            let toldef = if tol > 0.0 { tol } else { n as f64 * dlamch(Mach::Eps) };
            let mut s = Mat::<f64>::zeros(n, n);
            for j in 0..n {
                for i in 0..=j {
                    s[(i, j)] = r[(j, i)];
                }
            }
            let rk = mb03od(JobQr::Given, s.as_mut(), &[], toldef, 0.0)?.rank;
            for j in 0..n {
                r[(j, j)] = rdiag[j];
            }
            rk
        }
    };
    for v in c.iter_mut().skip(rank) {
        *v = 0.0;
    }
    for j in (0..rank).rev() {
        let mut t = 0.0;
        for i in j + 1..rank {
            t += r[(i, j)] * c[i];
        }
        c[j] = (c[j] - t) / w[j];
    }
    let mut x = vec![0.0; n];
    for j in 0..n {
        x[ipvt[j]] = c[j];
    }
    Ok(Mb02yd { x, rank, sdiag: w, z: c })
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::mat;

    #[test]
    fn regularized_least_squares() {
        let r0 = mat![[4.0, 1.0, 2.0], [0.0, 3.0, -1.0], [0.0, 0.0, 2.0]];
        let d = [0.5, 1.0, 2.0];
        let qtb = [1.0, 2.0, 3.0];
        for cond in [RankCond::Estimate, RankCond::ZeroDiagonal, RankCond::Use(3)] {
            let mut r = r0.clone();
            let res = mb02yd(cond, r.as_mut(), &[0, 1, 2], &d, &qtb, 0.0).unwrap();
            assert_eq!(res.rank, 3);
            let mut m: Mat<f64> = r0.transpose() * &r0;
            for i in 0..3 {
                m[(i, i)] += d[i] * d[i];
            }
            let rhs: Vec<f64> = (0..3).map(|i| (0..3).map(|k| r0[(k, i)] * qtb[k]).sum()).collect();
            for i in 0..3 {
                let v: f64 = (0..3).map(|k| m[(i, k)] * res.x[k]).sum();
                assert!((v - rhs[i]).abs() < 1e-12);
            }
            let mut s = Mat::<f64>::zeros(3, 3);
            for j in 0..3 {
                assert_eq!(r[(j, j)], r0[(j, j)]);
                s[(j, j)] = res.sdiag[j];
                for i in 0..j {
                    assert_eq!(r[(i, j)], r0[(i, j)]);
                    s[(i, j)] = r[(j, i)];
                }
            }
            let sts: Mat<f64> = s.transpose() * &s;
            for i in 0..3 {
                for j in 0..3 {
                    assert!((sts[(i, j)] - m[(i, j)]).abs() < 1e-12);
                }
            }
        }
    }

    #[test]
    fn permuted_and_rank_deficient() {
        let r0 = mat![[2.0, 1.0], [0.0, 0.0]];
        let mut r = r0.clone();
        let res = mb02yd(RankCond::ZeroDiagonal, r.as_mut(), &[1, 0], &[0.0, 0.0], &[4.0, 1.0], 0.0).unwrap();
        assert_eq!(res.rank, 1);
        assert_eq!(res.x, vec![0.0, 2.0]);
        let mut r = r0.clone();
        let res = mb02yd(RankCond::Estimate, r.as_mut(), &[1, 0], &[0.0, 0.0], &[4.0, 1.0], 0.0).unwrap();
        assert_eq!(res.rank, 1);
        assert!(mb02yd(RankCond::Use(3), r.as_mut(), &[1, 0], &[0.0; 2], &[0.0; 2], 0.0).is_err());
    }
}
