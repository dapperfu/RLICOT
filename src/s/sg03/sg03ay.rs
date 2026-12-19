//! SG03AY: reduced generalized continuous-time Lyapunov equation (SSS-SG03AY).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::m::mb02::{mb02uu, mb02uv};
use crate::types::Trans;
use faer::{Mat, MatMut, MatRef};

/// Result of [`sg03ay`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Sg03ay {
    /// Scale factor in (0, 1] set to avoid overflow in `X`.
    pub scale: f64,
    /// Fortran INFO = 1: the equation is (almost) singular; perturbed values were used.
    pub perturbed: bool,
}

/// SG03AY: solve `A' X E + E' X A = scale Y` (`Trans::No`) or
/// `A X E' + E X A' = scale Y` (`Trans::Yes`) for `X`, where `A - lambda E`
/// is in generalized Schur form (A upper quasitriangular, E upper triangular).
/// On entry `x` holds `Y` (only its upper triangle need be set); on exit the
/// full symmetric solution `X`.
///
/// Purpose: Lyapunov kernel used by the SG03 generalized Lyapunov solvers.
/// Rationale: Faithful block back/forward substitution so the 2-by-2 block handling, perturbation and scaling match the Fortran.
/// Reference: Req: SSS-SG03AY, plans/20261218_173616_complete-slicot-port.md
pub fn sg03ay(trans: Trans, a: MatRef<'_, f64>, e: MatRef<'_, f64>, mut x: MatMut<'_, f64>) -> Result<Sg03ay> {
    let n = a.nrows();
    if a.ncols() != n {
        return Err(Error::IllegalArgument("A"));
    }
    if e.nrows() != n || e.ncols() != n {
        return Err(Error::IllegalArgument("E"));
    }
    if x.nrows() != n || x.ncols() != n {
        return Err(Error::IllegalArgument("X"));
    }
    let mut res = Sg03ay { scale: 1.0, perturbed: false };
    if n == 0 {
        return Ok(res);
    }
    // 1-based accessors mirroring the Fortran.
    let a_ = |i: usize, j: usize| a[(i - 1, j - 1)];
    let e_ = |i: usize, j: usize| e[(i - 1, j - 1)];
    let notrns = matches!(trans, Trans::No);

    // Solve the small Sylvester system for block (kl..kh, ll..lh).
    let mut solve = |kl: usize, kh: usize, kb: usize, ll: usize, lh: usize, lb: usize, x: &mut MatMut<'_, f64>| -> Result<()> {
        let (ak11, ak12, ak21, ak22) = (a_(kl, kl), a_(kl, kh), a_(kh, kl), a_(kh, kh));
        let (al11, al12, al21, al22) = (a_(ll, ll), a_(ll, lh), a_(lh, ll), a_(lh, lh));
        let (ek11, ek12, ek22) = (e_(kl, kl), e_(kl, kh), e_(kh, kh));
        let (el11, el12, el22) = (e_(ll, ll), e_(ll, lh), e_(lh, lh));
        // Row-major matrix of equation (1); equation (2) uses its transpose.
        let (dim, m, mut rhs): (usize, Vec<f64>, Vec<f64>) = match (kb, lb) {
            (1, 1) => (1, vec![el11 * ak11 + al11 * ek11], vec![x[(kl - 1, ll - 1)]]),
            (2, 1) => (
                2,
                vec![el11 * ak11 + al11 * ek11, el11 * ak21, el11 * ak12 + al11 * ek12, el11 * ak22 + al11 * ek22],
                vec![x[(kl - 1, ll - 1)], x[(kh - 1, ll - 1)]],
            ),
            (1, 2) => (
                2,
                vec![el11 * ak11 + al11 * ek11, al21 * ek11, el12 * ak11 + al12 * ek11, el22 * ak11 + al22 * ek11],
                vec![x[(kl - 1, ll - 1)], x[(kl - 1, lh - 1)]],
            ),
            _ => (
                4,
                vec![
                    el11 * ak11 + al11 * ek11,
                    el11 * ak21,
                    al21 * ek11,
                    0.0,
                    el11 * ak12 + al11 * ek12,
                    el11 * ak22 + al11 * ek22,
                    al21 * ek12,
                    al21 * ek22,
                    el12 * ak11 + al12 * ek11,
                    el12 * ak21,
                    el22 * ak11 + al22 * ek11,
                    el22 * ak21,
                    el12 * ak12 + al12 * ek12,
                    el12 * ak22 + al12 * ek22,
                    el22 * ak12 + al22 * ek12,
                    el22 * ak22 + al22 * ek22,
                ],
                vec![
                    x[(kl - 1, ll - 1)],
                    if kl == ll { x[(kl - 1, kh - 1)] } else { x[(kh - 1, ll - 1)] },
                    x[(kl - 1, lh - 1)],
                    x[(kh - 1, lh - 1)],
                ],
            ),
        };
        let mut mat = Mat::from_fn(dim, dim, |i, j| if notrns { m[i * dim + j] } else { m[j * dim + i] });
        let f = mb02uv(mat.as_mut())?;
        if f.info != 0 {
            res.perturbed = true;
        }
        let s1 = mb02uu(mat.as_ref(), &mut rhs, &f.ipiv, &f.jpiv)?;
        if s1 != 1.0 {
            for j in 0..n {
                for i in 0..n {
                    x[(i, j)] *= s1;
                }
            }
            res.scale *= s1;
        }
        match (kb, lb) {
            (1, 1) => x[(kl - 1, ll - 1)] = rhs[0],
            (2, 1) => {
                x[(kl - 1, ll - 1)] = rhs[0];
                x[(kh - 1, ll - 1)] = rhs[1];
            }
            (1, 2) => {
                x[(kl - 1, ll - 1)] = rhs[0];
                x[(kl - 1, lh - 1)] = rhs[1];
            }
            _ => {
                x[(kl - 1, ll - 1)] = rhs[0];
                x[(kh - 1, ll - 1)] = rhs[1];
                x[(kl - 1, lh - 1)] = rhs[2];
                x[(kh - 1, lh - 1)] = rhs[3];
            }
        }
        Ok(())
    };

    // Block size starting at k (forward) given a subdiagonal at (k+1, k).
    let blk = |k: usize| -> usize { if a_(k + 1, k) != 0.0 { 2 } else { 1 } };

    if notrns {
        let (mut kl, mut kb) = (0usize, 1usize);
        while kl + kb <= n {
            kl += kb;
            kb = if kl == n { 1 } else { blk(kl) };
            let kh = kl + kb - 1;
            for i in kl..=kh {
                for j in 1..kl {
                    x[(i - 1, j - 1)] = x[(j - 1, i - 1)];
                }
            }
            let (mut ll, mut lb) = (kl - 1, 1usize);
            while ll + lb <= n {
                ll += lb;
                lb = if ll == n { 1 } else { blk(ll) };
                let lh = ll + lb - 1;
                if ll > 1 {
                    let mut tm = [[0.0f64; 2]; 2];
                    for i in 0..kb {
                        for j in 0..lb {
                            tm[i][j] = (1..ll).map(|p| x[(kl + i - 1, p - 1)] * e_(p, ll + j)).sum();
                        }
                    }
                    for i in 0..=lh - kl {
                        for j in 0..lb {
                            let s: f64 = (0..kb).map(|p| a_(kl + p, kl + i) * tm[p][j]).sum();
                            x[(kl + i - 1, ll + j - 1)] -= s;
                        }
                    }
                    for i in 0..kb {
                        for j in 0..lb {
                            tm[i][j] = (1..ll).map(|p| x[(kl + i - 1, p - 1)] * a_(p, ll + j)).sum();
                        }
                    }
                    for i in 0..=lh - kh {
                        for j in 0..lb {
                            let s: f64 = (0..kb).map(|p| e_(kl + p, kh + i) * tm[p][j]).sum();
                            x[(kh + i - 1, ll + j - 1)] -= s;
                        }
                    }
                    if kb == 2 {
                        for j in 0..lb {
                            x[(kl - 1, ll + j - 1)] -= e_(kl, kl) * tm[0][j];
                        }
                    }
                }
                solve(kl, kh, kb, ll, lh, lb, &mut x)?;
                if kl < ll {
                    let mut tm = [[0.0f64; 2]; 2];
                    if lb == 2 {
                        for i in 0..kb {
                            tm[i][1] = (0..2).map(|p| x[(kl + i - 1, ll + p - 1)] * e_(ll + p, lh)).sum();
                        }
                    }
                    for i in 0..kb {
                        tm[i][0] = x[(kl + i - 1, ll - 1)] * e_(ll, ll);
                    }
                    for i in 0..lh - kh {
                        for j in 0..lb {
                            let s: f64 = (0..kb).map(|p| a_(kl + p, kh + 1 + i) * tm[p][j]).sum();
                            x[(kh + i, ll + j - 1)] -= s;
                        }
                    }
                    for i in 0..kb {
                        for j in 0..lb {
                            tm[i][j] = (0..lb).map(|p| x[(kl + i - 1, ll + p - 1)] * a_(ll + p, ll + j)).sum();
                        }
                    }
                    for i in 0..lh - kh {
                        for j in 0..lb {
                            let s: f64 = (0..kb).map(|p| e_(kl + p, kh + 1 + i) * tm[p][j]).sum();
                            x[(kh + i, ll + j - 1)] -= s;
                        }
                    }
                }
            }
        }
    } else {
        let mut ll = n + 1;
        while ll > 1 {
            let lh = ll - 1;
            let lb = if lh == 1 { 1 } else { blk(ll - 2) };
            ll -= lb;
            if lh < n {
                for i in ll..=lh {
                    for j in lh + 1..=n {
                        x[(j - 1, i - 1)] = x[(i - 1, j - 1)];
                    }
                }
            }
            let mut kl = lh + 1;
            while kl > 1 {
                let kh = kl - 1;
                let kb = if kh == 1 { 1 } else { blk(kl - 2) };
                kl -= kb;
                let mut tm = [[0.0f64; 2]; 2];
                if kh < n {
                    for i in 0..kb {
                        for j in 0..lb {
                            tm[i][j] = (kh + 1..=n).map(|p| a_(kl + i, p) * x[(p - 1, ll + j - 1)]).sum();
                        }
                    }
                    for i in 0..kb {
                        for j in 0..=ll - kl {
                            let s: f64 = (0..lb).map(|p| tm[i][p] * e_(kl + j, ll + p)).sum();
                            x[(kl + i - 1, kl + j - 1)] -= s;
                        }
                    }
                    if lb == 2 {
                        for i in 0..kb {
                            x[(kl + i - 1, lh - 1)] -= e_(lh, lh) * tm[i][1];
                        }
                    }
                    for i in 0..kb {
                        for j in 0..lb {
                            tm[i][j] = (kh + 1..=n).map(|p| e_(kl + i, p) * x[(p - 1, ll + j - 1)]).sum();
                        }
                    }
                    for i in 0..kb {
                        for j in 0..=lh - kl {
                            let s: f64 = (0..lb).map(|p| tm[i][p] * a_(kl + j, ll + p)).sum();
                            x[(kl + i - 1, kl + j - 1)] -= s;
                        }
                    }
                }
                solve(kl, kh, kb, ll, lh, lb, &mut x)?;
                if kl < ll {
                    for i in 0..kb {
                        for j in 0..lb {
                            tm[i][j] = (0..kb).map(|p| a_(kl + i, kl + p) * x[(kl + p - 1, ll + j - 1)]).sum();
                        }
                    }
                    for i in 0..kb {
                        for j in 0..ll - kl {
                            let s: f64 = (0..lb).map(|p| tm[i][p] * e_(kl + j, ll + p)).sum();
                            x[(kl + i - 1, kl + j - 1)] -= s;
                        }
                    }
                    for j in 0..lb {
                        tm[0][j] = (0..kb).map(|p| x[(kl + p - 1, ll + j - 1)] * e_(kl, kl + p)).sum();
                    }
                    if kb == 2 {
                        for j in 0..lb {
                            tm[1][j] = x[(kh - 1, ll + j - 1)] * e_(kh, kh);
                        }
                    }
                    for i in 0..kb {
                        for j in 0..ll - kl {
                            let s: f64 = (0..lb).map(|p| tm[i][p] * a_(kl + j, ll + p)).sum();
                            x[(kl + i - 1, kl + j - 1)] -= s;
                        }
                    }
                }
            }
        }
    }
    Ok(res)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pencil() -> (Mat<f64>, Mat<f64>) {
        // A: 5x5 quasitriangular with 2x2 blocks at (1:2) and (4:5).
        let a = Mat::from_fn(5, 5, |i, j| {
            if j >= i {
                1.0 + ((3 * i + 7 * j) % 5) as f64 + if i == j { 2.0 } else { 0.0 }
            } else if (i, j) == (1, 0) {
                -1.5
            } else if (i, j) == (4, 3) {
                -0.7
            } else {
                0.0
            }
        });
        let e = Mat::from_fn(5, 5, |i, j| {
            if j > i {
                0.3 * (i + j) as f64 - 0.5
            } else if i == j {
                2.0 + i as f64
            } else {
                0.0
            }
        });
        (a, e)
    }

    fn check(trans: Trans) {
        let (a, e) = pencil();
        let y = Mat::from_fn(5, 5, |i, j| 1.0 + (i.min(j) as f64) + 0.5 * (i.max(j) as f64));
        // Only the upper triangle is given.
        let mut x = Mat::from_fn(5, 5, |i, j| if i <= j { y[(i, j)] } else { 99.0 });
        let r = sg03ay(trans, a.as_ref(), e.as_ref(), x.as_mut()).unwrap();
        assert!(!r.perturbed && r.scale == 1.0);
        let lhs = match trans {
            Trans::No => a.transpose() * &x * &e + e.transpose() * &x * &a,
            Trans::Yes => &a * &x * e.transpose() + &e * &x * a.transpose(),
        };
        for i in 0..5 {
            for j in 0..5 {
                assert!((lhs[(i, j)] - r.scale * y[(i, j)]).abs() < 1e-11, "{i} {j}");
                assert!((x[(i, j)] - x[(j, i)]).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn notrans_residual() {
        check(Trans::No);
    }

    #[test]
    fn trans_residual() {
        check(Trans::Yes);
    }

    #[test]
    fn empty_and_bad_dims() {
        let z = Mat::<f64>::zeros(0, 0);
        let mut x = Mat::<f64>::zeros(0, 0);
        assert_eq!(sg03ay(Trans::No, z.as_ref(), z.as_ref(), x.as_mut()).unwrap().scale, 1.0);
        let a = Mat::<f64>::identity(2, 2);
        let mut x = Mat::<f64>::zeros(3, 3);
        assert!(sg03ay(Trans::No, a.as_ref(), a.as_ref(), x.as_mut()).is_err());
    }

    #[test]
    fn singular_is_perturbed() {
        let a = Mat::<f64>::zeros(1, 1);
        let e = Mat::<f64>::identity(1, 1);
        let mut x = Mat::from_fn(1, 1, |_, _| 1.0);
        assert!(sg03ay(Trans::No, a.as_ref(), e.as_ref(), x.as_mut()).unwrap().perturbed);
    }
}
