//! SB06ND: minimum norm deadbeat feedback for a staircase-form (A,B) pair (SSS-SB06ND).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::dlarfg::dlarfg;
use crate::la::dlatzm::dlatzm;
use crate::la::dtrsm::dtrsm;
use crate::la::level3::dgemm;
use crate::types::{Diag, Side, Trans, Uplo};
use faer::{ColRef, MatMut, MatRef};

/// SB06ND: construct the minimum norm feedback `F` (m-by-n) such that
/// `R = A + B*F*U'` is nilpotent, for `(A, B)` (n-by-n, n-by-m) in upper
/// staircase form with triangular stairs as produced by AB01OD (STAGES = 'A'),
/// with stair sizes `kstair` (KMAX = `kstair.len()`).
///
/// On exit `a` holds `U'AU + U'BF`, `b` holds `U'B`, and `u` (n-by-n, the
/// identity or a previous transformation on entry) is multiplied by the
/// transformation that brings `A + BFU'` to real Schur form with zero
/// diagonal blocks. `f` need not be set on entry.
/// Constraints: the stairs must not be wider than m (as AB01OD guarantees);
/// a wider stair is rejected as an illegal KSTAIR instead of reading outside B.
/// Reference: Req: SSS-SB06ND, plans/20261218_173616_complete-slicot-port.md
pub fn sb06nd(
    mut a: MatMut<'_, f64>,
    mut b: MatMut<'_, f64>,
    kstair: &[usize],
    mut u: MatMut<'_, f64>,
    mut f: MatMut<'_, f64>,
) -> Result<()> {
    let n = a.nrows();
    let m = b.ncols();
    let kmax = kstair.len();
    if a.ncols() != n {
        return Err(Error::IllegalArgument("A"));
    }
    if kmax > n {
        return Err(Error::IllegalArgument("KMAX"));
    }
    if b.nrows() != n {
        return Err(Error::IllegalArgument("B"));
    }
    if u.nrows() != n || u.ncols() != n {
        return Err(Error::IllegalArgument("U"));
    }
    if f.nrows() != m || f.ncols() != n {
        return Err(Error::IllegalArgument("F"));
    }
    let ncont: usize = kstair.iter().sum();
    if ncont > n || (m > 0 && kstair.iter().any(|&k| k > m)) {
        return Err(Error::IllegalArgument("KSTAIR"));
    }
    if n == 0 || m == 0 {
        return Ok(());
    }
    // Indices below are the Fortran 1-based ones; `x - 1` addresses storage.
    let mut tau = vec![0.0; n + 1];
    for kmin in 1..=kmax {
        let mut jcur = ncont;
        let kstep = kmax - kmin;
        // Triangularize the bottom part of A (if kstep > 0).
        for kk in (kmax - kstep + 1..=kmax).rev() {
            let kcur = kstair[kk - 1];
            for _ in 0..kcur {
                let jmk = jcur - kcur;
                // Construct Ukk and store it in F(1:kcur, jcur).
                for i in 0..kcur {
                    f[(i, jcur - 1)] = a[(jcur - 1, jmk - 1 + i)];
                }
                let mut alpha = a[(jcur - 1, jcur - 1)];
                tau[jcur] = dlarfg(&mut alpha, f.as_mut().col_mut(jcur - 1).subrows_mut(0, kcur));
                a[(jcur - 1, jcur - 1)] = alpha;
                for i in 0..kcur {
                    a[(jcur - 1, jmk - 1 + i)] = 0.0;
                }
                // Backmultiply A and U with Ukk.
                let v = f.as_ref().col(jcur - 1).subrows(0, kcur);
                apply_right(a.as_mut().subrows_mut(0, jcur - 1), v, tau[jcur], jcur, jmk, kcur);
                apply_right(u.as_mut(), v, tau[jcur], jcur, jmk, kcur);
                jcur -= 1;
            }
        }
        // Eliminate the diagonal block Aii by the feedback Fi.
        let kcur = kstair[kmin - 1];
        let j0 = jcur + 1 - kcur;
        let mkcur = m + 1 - kcur;
        for j in 0..kcur {
            for i in 0..kcur {
                f[(mkcur - 1 + i, j0 - 1 + j)] = a[(j0 - 1 + i, j0 - 1 + j)];
            }
        }
        let bt: MatRef<'_, f64> = b.as_ref().submatrix(j0 - 1, mkcur - 1, kcur, kcur);
        dtrsm(Side::Left, Uplo::Upper, Trans::No, Diag::NonUnit, -1.0, bt, f.as_mut().submatrix_mut(mkcur - 1, j0 - 1, kcur, kcur));
        if j0 > 1 {
            dgemm(
                Trans::No,
                Trans::No,
                1.0,
                b.as_ref().submatrix(0, mkcur - 1, j0 - 1, kcur),
                f.as_ref().submatrix(mkcur - 1, j0 - 1, kcur, kcur),
                1.0,
                a.as_mut().submatrix_mut(0, j0 - 1, j0 - 1, kcur),
            );
        }
        a.as_mut().submatrix_mut(j0 - 1, j0 - 1, kcur, kcur).fill(0.0);
        f.as_mut().submatrix_mut(0, j0 - 1, m - kcur, kcur).fill(0.0);
        if kstep != 0 {
            let mut jkcur = ncont;
            let mut kcur = kcur;
            let mut jcur = 0;
            // Premultiply A with Ukk.
            for kk in (kmax - kstep + 1..=kmax).rev() {
                kcur = kstair[kk - 1];
                jcur = jkcur - kcur;
                for _ in 0..kcur {
                    let v = f.as_ref().col(jkcur - 1).subrows(0, kcur);
                    apply_left(a.as_mut().subcols_mut(jcur - 1, n + 1 - jcur), v, tau[jkcur], jcur, jkcur, kcur);
                    jcur -= 1;
                    jkcur -= 1;
                }
            }
            // Premultiply B with Ukk.
            jcur += kcur;
            jkcur = jcur + kcur;
            for j in (m + 1 - kcur..=m).rev() {
                let v = f.as_ref().col(jkcur - 1).subrows(0, kcur);
                apply_left(b.as_mut().subcols_mut(j - 1, m + 1 - j), v, tau[jkcur], jcur, jkcur, kcur);
                jcur -= 1;
                jkcur -= 1;
            }
        }
    }
    if ncont != n {
        f.as_mut().subcols_mut(ncont, n - ncont).fill(0.0);
    }
    Ok(())
}

/// DLATZM('Right') with C1 = column `jcur` and C2 = columns `jmk..jmk+kcur-1` (1-based).
fn apply_right(x: MatMut<'_, f64>, v: ColRef<'_, f64>, tau: f64, jcur: usize, jmk: usize, kcur: usize) {
    let (left, right) = x.split_at_col_mut(jcur - 1);
    dlatzm(Side::Right, v, tau, right.subcols_mut(0, 1), left.subcols_mut(jmk - 1, kcur));
}

/// DLATZM('Left') with C1 = row `jkcur` and C2 = rows `jcur..jcur+kcur-1` (1-based).
fn apply_left(x: MatMut<'_, f64>, v: ColRef<'_, f64>, tau: f64, jcur: usize, jkcur: usize, kcur: usize) {
    let (top, bottom) = x.split_at_row_mut(jkcur - 1);
    dlatzm(Side::Left, v, tau, bottom.subrows_mut(0, 1), top.subrows_mut(jcur - 1, kcur));
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::{mat, Mat};

    #[test]
    fn nilpotent_closed_loop() {
        // Staircase form: n = 3, m = 1, stairs [1, 1, 1].
        let a0 = mat![[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [0.0, 7.0, 8.0]];
        let b0 = mat![[2.0], [0.0], [0.0]];
        let (mut a, mut b) = (a0.clone(), b0.clone());
        let mut u = Mat::<f64>::identity(3, 3);
        let mut f = Mat::<f64>::from_fn(1, 3, |_, _| f64::NAN);
        sb06nd(a.as_mut(), b.as_mut(), &[1, 1, 1], u.as_mut(), f.as_mut()).unwrap();
        // U orthogonal, U'B returned in b, U'AU + U'BF returned in a.
        assert!((u.transpose() * &u - Mat::<f64>::identity(3, 3)).norm_max() < 1e-13);
        assert!((&b - u.transpose() * &b0).norm_max() < 1e-13);
        let r: Mat<f64> = u.transpose() * (&a0 * &u + &b0 * &f);
        assert!((&r - &a).norm_max() < 1e-12);
        // A + B F U' is nilpotent: its cube vanishes, and a is strictly upper triangular.
        let cl: Mat<f64> = &a0 + &b0 * &f * u.transpose();
        assert!((&cl * &cl * &cl).norm_max() < 1e-10);
        for i in 0..3 {
            for j in 0..=i {
                assert!(a[(i, j)].abs() < 1e-12);
            }
        }
        assert!(sb06nd(a.as_mut(), b.as_mut(), &[2, 2], u.as_mut(), f.as_mut()).is_err());
    }
}
