//! DTGEX2: swap adjacent diagonal blocks of a real generalized Schur form.
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::la::aux::{EPS, SAFE_MIN};
use crate::la::dgetrf::dgetrf;
use crate::la::dgetrs::dgetrs;
use crate::la::dgges::dgges;
use crate::types::Trans;
use faer::{Mat, MatMut};

/// Purpose: swap the n1 block at `j1` with the following n2 block of the
/// pair (A, B) in generalized Schur form, updating `q <- q Ql` and `z <- z Zr`.
/// Rationale: as in LAPACK DTGEX2, the generalized Sylvester equation
/// `A11 R - L A22 = -A12, B11 R - L B22 = -B12` gives the deflating
/// subspaces `[R; I]`, `[L; I]`; their QR factors are the transformations.
/// The new 2x2 blocks are standardized by QZ on the block (DLAGV2 equivalent).
/// Constraints: returns false and leaves all matrices unchanged if the
/// Sylvester system is singular or the swap fails the weak stability test.
/// Reference: plans/20261218_173616_complete-slicot-port.md
pub fn dtgex2(mut a: MatMut<'_, f64>, mut b: MatMut<'_, f64>, mut q: MatMut<'_, f64>, mut z: MatMut<'_, f64>, j1: usize, n1: usize, n2: usize) -> bool {
    let n = a.nrows();
    let m = n1 + n2;
    if n1 == 0 || n2 == 0 || j1 + m > n {
        return false;
    }
    let s = a.as_ref().submatrix(j1, j1, m, m).to_owned();
    let t = b.as_ref().submatrix(j1, j1, m, m).to_owned();
    let k = n1 * n2;
    let mut sys = Mat::<f64>::zeros(2 * k, 2 * k);
    let mut rhs = Mat::<f64>::zeros(2 * k, 1);
    for (e, mm) in [(0usize, &s), (1, &t)] {
        for j in 0..n2 {
            for i in 0..n1 {
                let row = e * k + i + n1 * j;
                rhs[(row, 0)] = -mm[(i, n1 + j)];
                for p in 0..n1 {
                    sys[(row, p + n1 * j)] += mm[(i, p)];
                }
                for p in 0..n2 {
                    sys[(row, k + i + n1 * p)] -= mm[(n1 + p, n1 + j)];
                }
            }
        }
    }
    let (ipiv, sing) = dgetrf(sys.as_mut());
    if sing.is_some() {
        return false;
    }
    dgetrs(Trans::No, sys.as_ref(), &ipiv, rhs.as_mut());
    if !rhs.as_ref().is_all_finite() {
        return false;
    }
    // [[X, I_n1], [I_n2, 0]] is nonsingular; its leading n2 columns span [X; I].
    let basis = |off: usize| {
        let mut w = Mat::<f64>::zeros(m, m);
        for j in 0..n2 {
            for i in 0..n1 {
                w[(i, j)] = rhs[(off + i + n1 * j, 0)];
            }
            w[(n1 + j, j)] = 1.0;
        }
        for i in 0..n1 {
            w[(i, n2 + i)] = 1.0;
        }
        w.qr().compute_Q()
    };
    let mut zr = basis(0);
    let mut ql = basis(k);
    let mut s2 = ql.transpose() * &s * &zr;
    let mut t2 = ql.transpose() * &t * &zr;
    let dnorm = s.norm_l2().hypot(t.norm_l2());
    let thresh = (20.0 * EPS * dnorm).max(SAFE_MIN);
    let low = s2.as_ref().submatrix(n2, 0, n1, n2).norm_l2().hypot(t2.as_ref().submatrix(n2, 0, n1, n2).norm_l2());
    if low > thresh {
        return false;
    }
    s2.as_mut().submatrix_mut(n2, 0, n1, n2).fill(0.0);
    t2.as_mut().submatrix_mut(n2, 0, n1, n2).fill(0.0);
    for (o, sz) in [(0usize, n2), (n2, n1)] {
        if sz != 2 {
            continue;
        }
        let mut bs = s2.as_ref().submatrix(o, o, 2, 2).to_owned();
        let mut bt = t2.as_ref().submatrix(o, o, 2, 2).to_owned();
        let Ok(g) = dgges(bs.as_mut(), bt.as_mut()) else { return false };
        let mut qb = Mat::<f64>::identity(m, m);
        let mut zb = Mat::<f64>::identity(m, m);
        qb.as_mut().submatrix_mut(o, o, 2, 2).copy_from(&g.q);
        zb.as_mut().submatrix_mut(o, o, 2, 2).copy_from(&g.z);
        s2 = qb.transpose() * &s2 * &zb;
        t2 = qb.transpose() * &t2 * &zb;
        s2.as_mut().submatrix_mut(o, o, 2, 2).copy_from(&bs);
        t2.as_mut().submatrix_mut(o, o, 2, 2).copy_from(&bt);
        if o == 0 {
            s2.as_mut().submatrix_mut(2, 0, m - 2, 2).fill(0.0);
            t2.as_mut().submatrix_mut(2, 0, m - 2, 2).fill(0.0);
        } else {
            s2.as_mut().submatrix_mut(o, 0, 2, o).fill(0.0);
            t2.as_mut().submatrix_mut(o, 0, 2, o).fill(0.0);
        }
        ql = &ql * &qb;
        zr = &zr * &zb;
    }
    let ra = ql.transpose() * a.as_ref().subrows(j1, m);
    a.as_mut().subrows_mut(j1, m).copy_from(&ra);
    let rb = ql.transpose() * b.as_ref().subrows(j1, m);
    b.as_mut().subrows_mut(j1, m).copy_from(&rb);
    let ca = a.as_ref().subcols(j1, m) * &zr;
    a.as_mut().subcols_mut(j1, m).copy_from(&ca);
    let cb = b.as_ref().subcols(j1, m) * &zr;
    b.as_mut().subcols_mut(j1, m).copy_from(&cb);
    a.as_mut().submatrix_mut(j1, j1, m, m).copy_from(&s2);
    b.as_mut().submatrix_mut(j1, j1, m, m).copy_from(&t2);
    for r in j1 + m..n {
        for c in j1..j1 + m {
            a[(r, c)] = 0.0;
            b[(r, c)] = 0.0;
        }
    }
    let cq = q.as_ref().subcols(j1, m) * &ql;
    q.as_mut().subcols_mut(j1, m).copy_from(&cq);
    let cz = z.as_ref().subcols(j1, m) * &zr;
    z.as_mut().subcols_mut(j1, m).copy_from(&cz);
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::mat;

    fn check(a0: &Mat<f64>, b0: &Mat<f64>, j1: usize, n1: usize, n2: usize) -> (Mat<f64>, Mat<f64>) {
        let n = a0.nrows();
        let (mut a, mut b) = (a0.clone(), b0.clone());
        let (mut q, mut z) = (Mat::<f64>::identity(n, n), Mat::<f64>::identity(n, n));
        assert!(dtgex2(a.as_mut(), b.as_mut(), q.as_mut(), z.as_mut(), j1, n1, n2));
        let ra = &q * &a * z.transpose() - a0;
        let rb = &q * &b * z.transpose() - b0;
        assert!(ra.norm_l2() < 1e-12 && rb.norm_l2() < 1e-12);
        for j in 0..n {
            for i in j + 1..n {
                assert_eq!(b[(i, j)], 0.0);
            }
        }
        (a, b)
    }

    #[test]
    fn swap_1x1() {
        let a = mat![[1.0, 2.0, 3.0], [0.0, 4.0, 5.0], [0.0, 0.0, 6.0]];
        let b = mat![[2.0, 1.0, 1.0], [0.0, 1.0, 1.0], [0.0, 0.0, 3.0]];
        let (a2, b2) = check(&a, &b, 0, 1, 1);
        assert!((a2[(0, 0)] / b2[(0, 0)] - 4.0).abs() < 1e-12);
        assert!((a2[(1, 1)] / b2[(1, 1)] - 0.5).abs() < 1e-12);
    }

    #[test]
    fn swap_2x2_with_1x1() {
        let a = mat![[1.0, 2.0, 3.0], [-2.0, 1.0, 5.0], [0.0, 0.0, 6.0]];
        let b = mat![[1.0, 0.0, 1.0], [0.0, 1.0, 1.0], [0.0, 0.0, 2.0]];
        let (a2, b2) = check(&a, &b, 0, 2, 1);
        assert!((a2[(0, 0)] / b2[(0, 0)] - 3.0).abs() < 1e-12);
        assert_eq!(a2[(1, 0)], 0.0);
        let (a3, _) = check(&a2, &b2, 0, 1, 2);
        assert_eq!(a3[(2, 1)], 0.0);
        assert!(a3[(1, 0)] != 0.0);
    }
}
