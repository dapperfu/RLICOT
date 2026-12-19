//! DGELSX: minimum norm solution of a (possibly rank-deficient) linear least
//! squares problem by complete orthogonal factorization (deprecated LAPACK).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::la::dgeqpf::dgeqpf;
use crate::la::dlaic1::{dlaic1, IcJob};
use crate::la::dlamch::{dlamch, Mach};
use crate::la::dlange::{dlange, Norm};
use crate::la::dlatzm::dlatzm;
use crate::la::dorm2r::dorm2r;
use crate::la::dtrsm::dtrsm;
use crate::la::dtzrzf::dtzrzf;
use crate::types::{Diag, Side, Trans, Uplo};
use faer::{Col, MatMut};

fn scale(mut x: MatMut<'_, f64>, from: f64, to: f64) {
    let f = to / from;
    for j in 0..x.ncols() {
        for i in 0..x.nrows() {
            x[(i, j)] *= f;
        }
    }
}

/// Purpose: DGELSX: overwrite the leading N rows of `b` (max(M,N)-by-NRHS) with the
/// minimum norm solution of `min ||A X - B||` for M-by-N `a`. Columns with
/// `initial[j]` set are factored first (Fortran JPVT(j) != 0). Returns
/// `(rank, jpvt)`, the effective rank (from incremental condition estimation with
/// threshold `rcond`) and the zero-based column permutation of DGEQPF.
/// Rationale: Same step order as reference LAPACK: scaling, DGEQPF, DLAIC1 rank loop,
/// DTZRQF (computed here by DTZRZF, which produces the same reflectors), DORM2R,
/// DTRSM, DLATZM and the permutation back.
/// Assumptions: `b.nrows() == max(m, n)` and `initial.len() == n`.
/// Constraints: on exit `a` holds the complete orthogonal factorization as in LAPACK.
/// Reference: plans/20261218_173616_complete-slicot-port.md
pub fn dgelsx(mut a: MatMut<'_, f64>, mut b: MatMut<'_, f64>, initial: &[bool], rcond: f64) -> (usize, Vec<usize>) {
    let (m, n) = (a.nrows(), a.ncols());
    let nrhs = b.ncols();
    assert_eq!(b.nrows(), m.max(n));
    assert_eq!(initial.len(), n);
    let mn = m.min(n);
    if mn == 0 || nrhs == 0 {
        return (0, (0..n).collect());
    }
    let smlnum = dlamch(Mach::SafeMin) / dlamch(Mach::Precision);
    let bignum = 1.0 / smlnum;
    let anrm = dlange(Norm::Max, a.as_ref());
    let mut iascl = 0;
    if anrm > 0.0 && anrm < smlnum {
        scale(a.as_mut(), anrm, smlnum);
        iascl = 1;
    } else if anrm > bignum {
        scale(a.as_mut(), anrm, bignum);
        iascl = 2;
    } else if anrm == 0.0 {
        b.fill(0.0);
        return (0, (0..n).collect());
    }
    let bnrm = dlange(Norm::Max, b.as_ref().subrows(0, m));
    let mut ibscl = 0;
    if bnrm > 0.0 && bnrm < smlnum {
        scale(b.as_mut().subrows_mut(0, m), bnrm, smlnum);
        ibscl = 1;
    } else if bnrm > bignum {
        scale(b.as_mut().subrows_mut(0, m), bnrm, bignum);
        ibscl = 2;
    }
    let (jpvt, tau) = dgeqpf(a.as_mut(), initial);
    let mut xmin = Col::<f64>::zeros(mn);
    let mut xmax = Col::<f64>::zeros(mn);
    xmin[0] = 1.0;
    xmax[0] = 1.0;
    let mut smax = a[(0, 0)].abs();
    let mut smin = smax;
    let rank;
    if a[(0, 0)].abs() == 0.0 {
        b.fill(0.0);
        rank = 0;
    } else {
        let mut r = 1;
        while r < mn {
            let w = a.as_ref().col(r).subrows(0, r);
            let g = a[(r, r)];
            let (sminpr, s1, c1) = dlaic1(IcJob::Smallest, xmin.as_ref().subrows(0, r), smin, w, g);
            let (smaxpr, s2, c2) = dlaic1(IcJob::Largest, xmax.as_ref().subrows(0, r), smax, w, g);
            if smaxpr * rcond <= sminpr {
                for i in 0..r {
                    xmin[i] *= s1;
                    xmax[i] *= s2;
                }
                xmin[r] = c1;
                xmax[r] = c2;
                smin = sminpr;
                smax = smaxpr;
                r += 1;
            } else {
                break;
            }
        }
        rank = r;
        let ztau = if rank < n { dtzrzf(a.as_mut().subrows_mut(0, rank)) } else { Vec::new() };
        dorm2r(Side::Left, Trans::Yes, a.as_ref().subcols(0, mn), &tau, b.as_mut().subrows_mut(0, m));
        dtrsm(
            Side::Left,
            Uplo::Upper,
            Trans::No,
            Diag::NonUnit,
            1.0,
            a.as_ref().submatrix(0, 0, rank, rank),
            b.as_mut().subrows_mut(0, rank),
        );
        b.as_mut().subrows_mut(rank, n - rank).fill(0.0);
        if rank < n {
            let nr = n - rank;
            for i in 0..rank {
                let v = a.as_ref().row(i).subcols(rank, nr).transpose().to_owned();
                let (top, bot) = b.as_mut().split_at_row_mut(rank);
                dlatzm(Side::Left, v.as_ref(), ztau[i], top.subrows_mut(i, 1), bot.subrows_mut(0, nr));
            }
        }
        let mut tmp = vec![0.0; n];
        for j in 0..nrhs {
            for i in 0..n {
                tmp[jpvt[i]] = b[(i, j)];
            }
            for i in 0..n {
                b[(i, j)] = tmp[i];
            }
        }
    }
    if iascl == 1 {
        scale(b.as_mut().subrows_mut(0, n), anrm, smlnum);
    } else if iascl == 2 {
        scale(b.as_mut().subrows_mut(0, n), anrm, bignum);
    }
    if ibscl == 1 {
        scale(b.as_mut().subrows_mut(0, n), smlnum, bnrm);
    } else if ibscl == 2 {
        scale(b.as_mut().subrows_mut(0, n), bignum, bnrm);
    }
    // Upper triangle of R is rescaled back as by DLASCL('U').
    let back = |mut a: MatMut<'_, f64>, from: f64, to: f64| {
        for j in 0..rank {
            for i in 0..=j {
                a[(i, j)] *= to / from;
            }
        }
    };
    if iascl == 1 {
        back(a.as_mut(), smlnum, anrm);
    } else if iascl == 2 {
        back(a.as_mut(), bignum, anrm);
    }
    (rank, jpvt)
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::mat;

    #[test]
    fn full_rank_square() {
        let mut a = mat![[2.0, 1.0], [1.0, 3.0]];
        let mut b = mat![[3.0], [4.0]];
        let (r, _) = dgelsx(a.as_mut(), b.as_mut(), &[false, false], 1e-12);
        assert_eq!(r, 2);
        assert!((b[(0, 0)] - 1.0).abs() < 1e-14 && (b[(1, 0)] - 1.0).abs() < 1e-14);
    }

    #[test]
    fn rank_deficient_min_norm() {
        // x1 + x2 = 2 (twice): minimum norm solution is (1, 1).
        let mut a = mat![[1.0, 1.0], [1.0, 1.0]];
        let mut b = mat![[2.0], [2.0]];
        let (r, _) = dgelsx(a.as_mut(), b.as_mut(), &[false, false], 1e-10);
        assert_eq!(r, 1);
        assert!((b[(0, 0)] - 1.0).abs() < 1e-14 && (b[(1, 0)] - 1.0).abs() < 1e-14);
    }

    #[test]
    fn wide_underdetermined() {
        // 1x3 system [1 2 2] x = 9 -> x = (1, 2, 2).
        let mut a = mat![[1.0, 2.0, 2.0]];
        let mut b = Mat::<f64>::zeros(3, 1);
        b[(0, 0)] = 9.0;
        let (r, _) = dgelsx(a.as_mut(), b.as_mut(), &[false; 3], 1e-12);
        assert_eq!(r, 1);
        for (i, x) in [1.0, 2.0, 2.0].iter().enumerate() {
            assert!((b[(i, 0)] - x).abs() < 1e-14);
        }
    }

    use faer::Mat;
}
