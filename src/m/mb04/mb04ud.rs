//! MB04UD: column echelon form of `E` in the pencil `s E - A` (SSS-MB04UD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::aux::EPS;
use crate::la::dlarf::dlarf;
use crate::la::dlarfg::dlarfg;
use crate::la::level1::dswap;
use crate::types::Side;
use faer::{Col, MatMut};

/// What to do with an orthogonal transformation matrix (Fortran 'N', 'I', 'U').
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JobQz {
    /// Not computed; the matrix argument is not referenced.
    None,
    /// Initialised to the identity, then updated.
    Init,
    /// Given on entry and updated.
    Update,
}

/// Purpose: compute orthogonal `Q`, `Z` with `Q^T E Z` in column echelon form,
/// applying the same transformations to `A`.
/// Rationale: faithful port of the Householder sweep, since the echelon form is part of the output.
/// Assumptions: `q` is `m x m` and `z` is `n x n` unless their job is `None`, then they are not referenced.
/// Reference: Req: SSS-MB04UD, plans/20261218_173616_complete-slicot-port.md
///
/// Returns `(ranke, istair)`: the rank of `E` and the 1-based staircase
/// indices (`+j` for a corner at column `j`, `-j` otherwise) of length `m`.
/// `tol <= 0` uses `eps * max|E|`.
pub fn mb04ud(
    jobq: JobQz,
    jobz: JobQz,
    mut a: MatMut<'_, f64>,
    mut e: MatMut<'_, f64>,
    mut q: MatMut<'_, f64>,
    mut z: MatMut<'_, f64>,
    tol: f64,
) -> Result<(usize, Vec<isize>)> {
    let (m, n) = e.shape();
    let updatq = jobq != JobQz::None;
    let updatz = jobz != JobQz::None;
    if a.shape() != (m, n) {
        return Err(Error::IllegalArgument("A"));
    }
    if updatq && q.shape() != (m, m) {
        return Err(Error::IllegalArgument("Q"));
    }
    if updatz && z.shape() != (n, n) {
        return Err(Error::IllegalArgument("Z"));
    }
    if jobq == JobQz::Init {
        q.fill(0.0);
        q.as_mut().diagonal_mut().fill(1.0);
    }
    if jobz == JobQz::Init {
        z.fill(0.0);
        z.as_mut().diagonal_mut().fill(1.0);
    }
    let mut ranke = m.min(n);
    if ranke == 0 {
        return Ok((0, vec![0; m]));
    }
    let mut toler = tol;
    if toler <= 0.0 {
        let mut emax = 0.0f64;
        for j in 0..n {
            for i in 0..m {
                emax = emax.max(e[(i, j)].abs());
            }
        }
        toler = EPS * emax;
    }
    // k and mnk are the Fortran 1-based column / row counters.
    let mut k = n;
    while k > 0 {
        let mnk = m as isize - n as isize + k as isize;
        let mut emxnrm = 0.0;
        let mut lk = mnk;
        let mut l = mnk;
        while l >= 1 {
            let row = (l - 1) as usize;
            let emx = (0..k).map(|j| e[(row, j)].abs()).fold(0.0, f64::max);
            if emx > emxnrm {
                emxnrm = emx;
                lk = l;
            }
            l -= 1;
        }
        if emxnrm < toler || mnk <= 0 {
            if mnk > 0 {
                e.as_mut().submatrix_mut(0, 0, mnk as usize, k).fill(0.0);
            }
            ranke = n - k;
            break;
        }
        let r = (mnk - 1) as usize;
        if lk != mnk {
            let lr = (lk - 1) as usize;
            for j in 0..n {
                let t = e[(lr, j)];
                e[(lr, j)] = e[(r, j)];
                e[(r, j)] = t;
                let t = a[(lr, j)];
                a[(lr, j)] = a[(r, j)];
                a[(r, j)] = t;
            }
            if updatq {
                let (x, y) = q.as_mut().two_cols_mut(lr, r);
                dswap(x, y);
            }
        }
        // Reflector annihilating E(mnk, 1:k-1) into E(mnk, k).
        let mut alpha = e[(r, k - 1)];
        let mut x: Col<f64> = Col::from_fn(k - 1, |j| e[(r, j)]);
        let tau = dlarfg(&mut alpha, x.as_mut());
        let v: Col<f64> = Col::from_fn(k, |j| if j + 1 == k { 1.0 } else { x[j] });
        dlarf(Side::Right, v.as_ref(), tau, e.as_mut().submatrix_mut(0, 0, r, k));
        dlarf(Side::Right, v.as_ref(), tau, a.as_mut().submatrix_mut(0, 0, m, k));
        if updatz {
            dlarf(Side::Right, v.as_ref(), tau, z.as_mut().submatrix_mut(0, 0, n, k));
        }
        e[(r, k - 1)] = alpha;
        for j in 0..k - 1 {
            e[(r, j)] = 0.0;
        }
        k -= 1;
    }
    let mut istair = vec![0isize; m];
    for i in 0..ranke {
        istair[m - 1 - i] = (n - i) as isize;
    }
    let nr1 = -((n - ranke + 1) as isize);
    for s in istair.iter_mut().take(m - ranke) {
        *s = nr1;
    }
    Ok((ranke, istair))
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::{mat, Mat};

    #[test]
    fn invariants() {
        let a0 = mat![[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 10.0]];
        let e0 = mat![[1.0, 2.0, 3.0], [2.0, 4.0, 6.0], [0.0, 1.0, 1.0]];
        let (mut a, mut e) = (a0.clone(), e0.clone());
        let mut q = Mat::<f64>::zeros(3, 3);
        let mut z = Mat::<f64>::zeros(3, 3);
        let (rank, istair) =
            mb04ud(JobQz::Init, JobQz::Init, a.as_mut(), e.as_mut(), q.as_mut(), z.as_mut(), 0.0).unwrap();
        assert_eq!(rank, 2);
        assert_eq!(istair, vec![-2, 2, 3]);
        let r: Mat<f64> = q.transpose() * &e0 * &z;
        let ra: Mat<f64> = q.transpose() * &a0 * &z;
        assert!((&r - &e).norm_max() < 1e-12 && (&ra - &a).norm_max() < 1e-12);
        assert!(e.col(0).norm_max() == 0.0 && e[(2, 1)] == 0.0);
        let mut x = Mat::<f64>::zeros(0, 0);
        let mut y = Mat::<f64>::zeros(0, 0);
        assert!(mb04ud(JobQz::Init, JobQz::None, a.as_mut(), e.as_mut(), x.as_mut(), y.as_mut(), 0.0).is_err());
    }
}
