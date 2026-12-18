//! LAPACK DGELSY: minimum-norm least squares solution via QR with column
//! pivoting and rank determination. Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::dlarfg::dlarfg;
use faer::linalg::triangular_solve::{solve_lower_triangular_in_place, solve_upper_triangular_in_place};
use faer::{Mat, MatMut, MatRef, Par};

/// Applies `H = I - tau [1; v][1; v]^T` (v below the diagonal of column `i`
/// of `a`, rows i+1..) to rows i.. of `c`, columns `cols`.
fn apply_reflector(a: MatRef<'_, f64>, i: usize, tau: f64, mut c: MatMut<'_, f64>, cols: std::ops::Range<usize>) {
    if tau == 0.0 {
        return;
    }
    let m = a.nrows();
    for j in cols {
        let mut w = c[(i, j)];
        for r in i + 1..m {
            w += a[(r, i)] * c[(r, j)];
        }
        w *= tau;
        c[(i, j)] -= w;
        for r in i + 1..m {
            c[(r, j)] -= w * a[(r, i)];
        }
    }
}

/// Extreme singular values of the upper triangle of `a[0..k, 0..k]`.
fn extremes(a: MatRef<'_, f64>, k: usize) -> (f64, f64) {
    let t = Mat::from_fn(k, k, |i, j| if i <= j { a[(i, j)] } else { 0.0 });
    let s = t.singular_values().unwrap_or_default();
    let max = s.iter().cloned().fold(0.0, f64::max);
    let min = s.iter().cloned().fold(f64::INFINITY, f64::min);
    (max, min)
}

/// DGELSY: solves `min ||b - a x||` for `a` (m x n), `b` (max(m,n) x nrhs).
///
/// `a` is overwritten by the upper triangular factor `R` of `A P = Q R`
/// (Householder vectors below the diagonal, LAPACK DGEQP3 form; free
/// pivoting, no initial fixed columns). The effective rank is the largest
/// `k` for which the leading k x k block of `R` has condition number below
/// `1/rcond`; rows 0..n of `b` receive the minimum-norm solution. Returns the
/// rank and the column permutation (`jpvt[j]` = original column of column j).
///
/// Differences from LAPACK: the condition numbers of the leading blocks are
/// computed exactly (SVD) instead of by DLAIC1 estimation, and for a rank
/// deficient problem the minimum-norm solution is obtained by an LQ
/// factorization of `[R11 R12]`, so `a` keeps `R12` instead of the DTZRZF form.
pub fn dgelsy(mut a: MatMut<'_, f64>, mut b: MatMut<'_, f64>, rcond: f64) -> Result<(usize, Vec<usize>)> {
    let (m, n) = (a.nrows(), a.ncols());
    if b.nrows() != m.max(n) {
        return Err(Error::IllegalArgument("B"));
    }
    let nrhs = b.ncols();
    let mn = m.min(n);
    let mut jpvt: Vec<usize> = (0..n).collect();
    // DLAQP2: Householder QR with column pivoting and norm downdating.
    let colnorm = |a: &MatMut<'_, f64>, j: usize, from: usize| (from..m).fold(0.0f64, |s, r| s.hypot(a[(r, j)]));
    let mut vn1: Vec<f64> = (0..n).map(|j| colnorm(&a, j, 0)).collect();
    let mut vn2 = vn1.clone();
    let tol3z = f64::EPSILON.sqrt();
    for i in 0..mn {
        let mut pvt = i;
        for j in i + 1..n {
            if vn1[j] > vn1[pvt] {
                pvt = j;
            }
        }
        if pvt != i {
            for r in 0..m {
                let t = a[(r, pvt)];
                a[(r, pvt)] = a[(r, i)];
                a[(r, i)] = t;
            }
            jpvt.swap(pvt, i);
            vn1[pvt] = vn1[i];
            vn2[pvt] = vn2[i];
        }
        let tau = if i + 1 < m {
            let alpha = a[(i, i)];
            let (beta, tau) = dlarfg(alpha, a.as_mut().col_mut(i).subrows_mut(i + 1, m - i - 1));
            a[(i, i)] = beta;
            tau
        } else {
            0.0
        };
        let ar = a.as_ref().to_owned();
        apply_reflector(ar.as_ref(), i, tau, a.as_mut(), i + 1..n);
        apply_reflector(ar.as_ref(), i, tau, b.as_mut().subrows_mut(0, m), 0..nrhs);
        for j in i + 1..n {
            if vn1[j] != 0.0 {
                let t = 1.0 - (a[(i, j)].abs() / vn1[j]).powi(2);
                let t = t.max(0.0);
                let t2 = t * (vn1[j] / vn2[j]).powi(2);
                if t2 <= tol3z {
                    vn1[j] = colnorm(&a, j, i + 1);
                    vn2[j] = vn1[j];
                } else {
                    vn1[j] *= t.sqrt();
                }
            }
        }
    }
    // Rank determination.
    let mut rank = 0;
    if mn > 0 && a[(0, 0)] != 0.0 {
        rank = 1;
        while rank < mn {
            let (smax, smin) = extremes(a.as_ref(), rank + 1);
            if smax * rcond <= smin {
                rank += 1;
            } else {
                break;
            }
        }
    }
    let mut y = Mat::<f64>::zeros(n, nrhs);
    if rank > 0 {
        let r11 = Mat::from_fn(rank, rank, |i, j| if i <= j { a[(i, j)] } else { 0.0 });
        let mut c = b.as_ref().subrows(0, rank).to_owned();
        if rank == n {
            solve_upper_triangular_in_place(r11.as_ref(), c.as_mut(), Par::Seq);
            y.copy_from(&c);
        } else {
            // T = [R11 R12] = L Q^T with T^T = Q L^T; y = Q L^-1 c.
            let tt = Mat::from_fn(n, rank, |i, j| if j <= i { a[(j, i)] } else { 0.0 });
            let qr = tt.qr();
            let q = qr.compute_thin_Q();
            let rt = qr.thin_R().to_owned();
            solve_lower_triangular_in_place(rt.transpose(), c.as_mut(), Par::Seq);
            y = &q * &c;
        }
    }
    for (j, &p) in jpvt.iter().enumerate() {
        for k in 0..nrhs {
            b[(p, k)] = y[(j, k)];
        }
    }
    Ok((rank, jpvt))
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::linalg::solvers::SolveLstsq;
    use faer::mat;

    #[test]
    fn full_rank_and_deficient() {
        let a = mat![[1.0, 2.0], [3.0, 4.0], [5.0, 7.0]];
        let mut b = mat![[1.0], [2.0], [3.0]];
        let x = a.qr().solve_lstsq(b.as_ref().subrows(0, 3));
        let mut aa = a.clone();
        let (rank, _) = dgelsy(aa.as_mut(), b.as_mut(), 1e-12).unwrap();
        assert_eq!(rank, 2);
        assert!((b[(0, 0)] - x[(0, 0)]).abs() < 1e-12 && (b[(1, 0)] - x[(1, 0)]).abs() < 1e-12);
        // Rank 1: columns equal; minimum-norm solution splits evenly.
        let mut a = mat![[1.0, 1.0], [1.0, 1.0]];
        let mut b = mat![[2.0], [2.0]];
        let (rank, _) = dgelsy(a.as_mut(), b.as_mut(), 1e-12).unwrap();
        assert_eq!(rank, 1);
        assert!((b[(0, 0)] - 1.0).abs() < 1e-14 && (b[(1, 0)] - 1.0).abs() < 1e-14);
    }
}
