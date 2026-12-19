//! AB01OD: staircase form of (A, B) with triangularized stairs (SSS-AB01OD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::a::ab01::{ab01nd, Ab01mdJobz};
use crate::error::{Error, Result};
use crate::la::aux::dlaset;
use crate::la::dgerqf::dgerqf;
use crate::la::dormrq::dormrq;
use crate::types::{Part, Side, Trans};
use faer::{Mat, MatMut};

/// Reduction stages of [`ab01od`] (Fortran STAGES).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Ab01odStages {
    /// 'F': forward stage only (orthogonal canonical form, AB01ND).
    Forward,
    /// 'B': backward stage only; (A, B) must already be in AB01ND form.
    Backward,
    /// 'A': both stages.
    All,
}

/// AB01OD: reduce `(A, B)` to upper staircase form `U'*A*U`, `U'*B*V`.
///
/// `a` is `n x n`, `b` is `n x m`. With `jobu`, `u` (`n x n`) receives U; for
/// `Backward` it must hold on entry the U of the forward stage (otherwise
/// `u` need not be set; it is not referenced without `jobu`). `ncont` and
/// `kstair` (stair dimensions, `indcon = kstair.len()`) are outputs, or
/// inputs for `Backward`. `tol` is the rank tolerance of the forward stage
/// (`<= 0` selects `n*n*eps`). Returns V (`m x m`) when `jobv` and the
/// backward stage runs, otherwise a `0 x 0` matrix.
/// Purpose: Staircase reduction with triangular subdiagonal blocks for chapter AB.
/// Rationale: Faithful port of the RQ-based backward stage, since the output form matters.
/// Reference: Req: SSS-AB01OD, plans/20261218_173616_complete-slicot-port.md
#[allow(clippy::too_many_arguments)]
pub fn ab01od(
    stages: Ab01odStages,
    jobu: bool,
    jobv: bool,
    mut a: MatMut<'_, f64>,
    mut b: MatMut<'_, f64>,
    mut u: MatMut<'_, f64>,
    ncont: &mut usize,
    kstair: &mut Vec<usize>,
    tol: f64,
) -> Result<Mat<f64>> {
    let n = a.nrows();
    let m = b.ncols();
    if a.ncols() != n {
        return Err(Error::IllegalArgument("A"));
    }
    if b.nrows() != n {
        return Err(Error::IllegalArgument("B"));
    }
    if jobu && (u.nrows() != n || u.ncols() != n) {
        return Err(Error::IllegalArgument("U"));
    }
    let lstagb = stages == Ab01odStages::Backward;
    let lstgab = stages != Ab01odStages::Forward;
    let ljobvi = lstgab && jobv;
    if lstagb && (*ncont > n || kstair.len() > n || kstair.iter().sum::<usize>() != *ncont) {
        return Err(Error::IllegalArgument("NCONT"));
    }
    let ident_v = || if ljobvi { Mat::identity(m, m) } else { Mat::zeros(0, 0) };
    if n.min(m) == 0 {
        *ncont = 0;
        kstair.clear();
        if jobu {
            dlaset(Part::Full, 0.0, 1.0, u.as_mut());
        }
        return Ok(ident_v());
    }
    if !lstagb {
        let jobz = if jobu { Ab01mdJobz::Identity } else { Ab01mdJobz::None };
        let r = ab01nd(jobz, a.as_mut(), b.as_mut(), tol)?;
        *ncont = r.ncont;
        *kstair = r.nblk;
        if jobu {
            u.copy_from(r.z.as_ref());
        }
    }
    let indcon = kstair.len();
    if !lstgab {
        return Ok(Mat::zeros(0, 0));
    }
    if *ncont == 0 || indcon == 0 {
        return Ok(ident_v());
    }
    // 0-based I0 and J0.
    let mut mcrt = kstair[indcon - 1];
    let mut i0 = *ncont - mcrt;
    for ibstep in (2..=indcon).rev() {
        let ncrt = kstair[ibstep - 2];
        let j0 = i0 - ncrt;
        let mm = ncrt.min(mcrt);
        let tau = dgerqf(a.as_mut().submatrix_mut(i0, j0, mcrt, ncrt));
        let q = a.as_ref().submatrix(i0 + mcrt - mm, j0, mm, ncrt).to_owned();
        let jini = if ibstep > 2 {
            j0 - kstair[ibstep - 3]
        } else {
            dormrq(Side::Left, Trans::No, q.as_ref(), &tau, b.as_mut().submatrix_mut(0, 0, ncrt, m));
            0
        };
        dormrq(Side::Left, Trans::No, q.as_ref(), &tau, a.as_mut().submatrix_mut(j0, jini, ncrt, n - jini));
        dormrq(Side::Right, Trans::Yes, q.as_ref(), &tau, a.as_mut().submatrix_mut(0, j0, i0, ncrt));
        if jobu {
            dormrq(Side::Right, Trans::Yes, q.as_ref(), &tau, u.as_mut().submatrix_mut(0, j0, n, ncrt));
        }
        dlaset(Part::Full, 0.0, 0.0, a.as_mut().submatrix_mut(i0, j0, mcrt, ncrt - mcrt));
        if i0 + 1 < n && mcrt > 1 {
            dlaset(Part::Lower, 0.0, 0.0, a.as_mut().submatrix_mut(i0 + 1, i0 - mcrt, mcrt - 1, mcrt - 1));
        }
        mcrt = ncrt;
        i0 = j0;
    }
    let tau = dgerqf(b.as_mut().submatrix_mut(0, 0, mcrt, m));
    let mut v = Mat::zeros(0, 0);
    if ljobvi {
        let k = tau.len();
        let mut q = Mat::<f64>::identity(m, m);
        dormrq(Side::Left, Trans::No, b.as_ref().submatrix(mcrt - k, 0, k, m), &tau, q.as_mut());
        v = q.transpose().to_owned();
    }
    dlaset(Part::Full, 0.0, 0.0, b.as_mut().submatrix_mut(0, 0, mcrt, m - mcrt));
    if mcrt > 1 {
        dlaset(Part::Lower, 0.0, 0.0, b.as_mut().submatrix_mut(1, m - mcrt, mcrt - 1, mcrt - 1));
    }
    Ok(v)
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::mat;

    #[test]
    fn all_stages_reconstruct() {
        let a0 = mat![[1.0, 2.0, 0.5, 3.0], [4.0, -1.0, 2.0, 1.0], [0.3, 2.0, 5.0, -2.0], [1.0, 0.0, 1.0, 2.0]];
        let b0 = mat![[1.0, 0.0], [2.0, 1.0], [0.0, 3.0], [1.0, 1.0]];
        let (mut a, mut b) = (a0.clone(), b0.clone());
        let mut u = Mat::<f64>::zeros(4, 4);
        let (mut ncont, mut ks) = (0, Vec::new());
        let v = ab01od(Ab01odStages::All, true, true, a.as_mut(), b.as_mut(), u.as_mut(), &mut ncont, &mut ks, 0.0).unwrap();
        assert_eq!(ncont, ks.iter().sum::<usize>());
        let ea = u.transpose() * &a0 * &u - &a;
        let eb = u.transpose() * &b0 * &v - &b;
        assert!(ea.norm_max() < 1e-12 && eb.norm_max() < 1e-12);
        // B1 upper triangular (trailing), rest of B zero.
        for i in 0..4 {
            for j in 0..2 {
                if i >= ks[0] || (j + ks[0] < 2 + i) {
                    assert_eq!(b[(i, j)], 0.0, "({i},{j})");
                }
            }
        }
    }

    #[test]
    fn empty_input() {
        let mut a = Mat::<f64>::identity(2, 2);
        let mut b = Mat::<f64>::zeros(2, 0);
        let mut u = Mat::<f64>::zeros(2, 2);
        let (mut nc, mut ks) = (5, vec![1]);
        let v = ab01od(Ab01odStages::All, true, true, a.as_mut(), b.as_mut(), u.as_mut(), &mut nc, &mut ks, 0.0).unwrap();
        assert_eq!((nc, ks.len(), v.nrows()), (0, 0, 0));
        assert_eq!(u, Mat::<f64>::identity(2, 2));
    }
}
