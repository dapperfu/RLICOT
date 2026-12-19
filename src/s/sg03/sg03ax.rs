//! SG03AX: reduced generalized discrete-time Lyapunov equation (SSS-SG03AX).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::m::mb02::{mb02uu, mb02uv};
use crate::types::Trans;
use faer::{Mat, MatMut, MatRef};

/// Result of [`sg03ax`].
#[derive(Debug, Clone, PartialEq)]
pub struct Sg03ax {
    /// Scale factor in (0, 1] set to avoid overflow in X.
    pub scale: f64,
    /// Fortran INFO = 1: the equation is (almost) singular and perturbed
    /// values were used to solve it (A and E are unchanged).
    pub perturbed: bool,
}

/// SG03AX: solve for X, in place of the symmetric right hand side Y in `x`
/// (only its upper triangle need be given),
/// `trans = No`:  `A' X A - E' X E = scale * Y`, or
/// `trans = Yes`: `A X A' - E X E' = scale * Y`,
/// where `A - lambda E` is in generalized Schur form (A upper
/// quasitriangular, E upper triangular). On exit `x` holds the full X.
///
/// Purpose: Port of SLICOT SG03AX by block back/forward substitution.
/// Reference: Req: SSS-SG03AX, plans/20261218_173616_complete-slicot-port.md
pub fn sg03ax(trans: Trans, a: MatRef<'_, f64>, e: MatRef<'_, f64>, mut x: MatMut<'_, f64>) -> Result<Sg03ax> {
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
    let mut res = Sg03ax { scale: 1.0, perturbed: false };
    if n == 0 {
        return Ok(res);
    }
    // 1-based accessors mirroring the Fortran.
    let a_ = |i: usize, j: usize| a[(i - 1, j - 1)];
    let e_ = |i: usize, j: usize| e[(i - 1, j - 1)];
    macro_rules! xx {
        ($i:expr, $j:expr) => {
            x[($i - 1, $j - 1)]
        };
    }
    let mut tm = [[0.0f64; 2]; 2];

    // Solve the small system and scale X; returns the solution vector.
    let mut solve = |x: &mut MatMut<'_, f64>, kl, kh, ll, lh, kb, lb, notrns: bool| -> Result<[f64; 4]> {
        let (ak11, ak12, ak21, ak22) = (a_(kl, kl), a_(kl, kh), a_(kh, kl), a_(kh, kh));
        let (al11, al12, al21, al22) = (a_(ll, ll), a_(ll, lh), a_(lh, ll), a_(lh, lh));
        let (ek11, ek12, ek22) = (e_(kl, kl), e_(kl, kh), e_(kh, kh));
        let (el11, el12, el22) = (e_(ll, ll), e_(ll, lh), e_(lh, lh));
        let xv = |x: &MatMut<'_, f64>, i: usize, j: usize| x[(i - 1, j - 1)];
        let mut rhs = [0.0f64; 4];
        let mat: Mat<f64> = if kb == 1 && lb == 1 {
            rhs[0] = xv(x, kl, ll);
            Mat::from_fn(1, 1, |_, _| al11 * ak11 - el11 * ek11)
        } else if kb == 2 && lb == 1 {
            rhs[0] = xv(x, kl, ll);
            rhs[1] = xv(x, kh, ll);
            let m = if notrns {
                [[al11 * ak11 - el11 * ek11, al11 * ak21], [al11 * ak12 - el11 * ek12, al11 * ak22 - el11 * ek22]]
            } else {
                [[al11 * ak11 - el11 * ek11, al11 * ak12 - el11 * ek12], [al11 * ak21, al11 * ak22 - el11 * ek22]]
            };
            Mat::from_fn(2, 2, |i, j| m[i][j])
        } else if kb == 1 && lb == 2 {
            rhs[0] = xv(x, kl, ll);
            rhs[1] = xv(x, kl, lh);
            let m = if notrns {
                [[al11 * ak11 - el11 * ek11, al21 * ak11], [al12 * ak11 - el12 * ek11, al22 * ak11 - el22 * ek11]]
            } else {
                [[al11 * ak11 - el11 * ek11, al12 * ak11 - el12 * ek11], [al21 * ak11, al22 * ak11 - el22 * ek11]]
            };
            Mat::from_fn(2, 2, |i, j| m[i][j])
        } else {
            rhs[0] = xv(x, kl, ll);
            rhs[1] = if kl == ll { xv(x, kl, kh) } else { xv(x, kh, ll) };
            rhs[2] = xv(x, kl, lh);
            rhs[3] = xv(x, kh, lh);
            let m = if notrns {
                [
                    [al11 * ak11 - el11 * ek11, al11 * ak21, al21 * ak11, al21 * ak21],
                    [al11 * ak12 - el11 * ek12, al11 * ak22 - el11 * ek22, al21 * ak12, al21 * ak22],
                    [al12 * ak11 - el12 * ek11, al12 * ak21, al22 * ak11 - el22 * ek11, al22 * ak21],
                    [
                        al12 * ak12 - el12 * ek12,
                        al12 * ak22 - el12 * ek22,
                        al22 * ak12 - el22 * ek12,
                        al22 * ak22 - el22 * ek22,
                    ],
                ]
            } else {
                [
                    [al11 * ak11 - el11 * ek11, al11 * ak12 - el11 * ek12, al12 * ak11 - el12 * ek11, al12 * ak12 - el12 * ek12],
                    [al11 * ak21, al11 * ak22 - el11 * ek22, al12 * ak21, al12 * ak22 - el12 * ek22],
                    [al21 * ak11, al21 * ak12, al22 * ak11 - el22 * ek11, al22 * ak12 - el22 * ek12],
                    [al21 * ak21, al21 * ak22, al22 * ak21, al22 * ak22 - el22 * ek22],
                ]
            };
            Mat::from_fn(4, 4, |i, j| m[i][j])
        };
        let mut mat = mat;
        let dim = mat.nrows();
        let f = mb02uv(mat.as_mut())?;
        if f.info != 0 {
            res.perturbed = true;
        }
        let scale1 = mb02uu(mat.as_ref(), &mut rhs[..dim], &f.ipiv, &f.jpiv)?;
        if scale1 != 1.0 {
            let n = x.nrows();
            for j in 0..n {
                for i in 0..n {
                    x[(i, j)] *= scale1;
                }
            }
            res.scale *= scale1;
        }
        let mut put = |i: usize, j: usize, v: f64| x[(i - 1, j - 1)] = v;
        match (kb, lb) {
            (1, 1) => put(kl, ll, rhs[0]),
            (2, 1) => {
                put(kl, ll, rhs[0]);
                put(kh, ll, rhs[1]);
            }
            (1, 2) => {
                put(kl, ll, rhs[0]);
                put(kl, lh, rhs[1]);
            }
            _ => {
                put(kl, ll, rhs[0]);
                put(kh, ll, rhs[1]);
                put(kl, lh, rhs[2]);
                put(kh, lh, rhs[3]);
            }
        }
        Ok(rhs)
    };

    let bsize_up = |k: usize| if k == n || a_(k + 1, k) == 0.0 { 1 } else { 2 };
    if trans == Trans::No {
        let (mut kl, mut kb) = (0usize, 1usize);
        while kl + kb <= n {
            kl += kb;
            kb = bsize_up(kl);
            let kh = kl + kb - 1;
            for i in kl..=kh {
                for j in 1..kl {
                    xx!(i, j) = xx!(j, i);
                }
            }
            let (mut ll, mut lb) = (kl - 1, 1usize);
            while ll + lb <= n {
                ll += lb;
                lb = bsize_up(ll);
                let lh = ll + lb - 1;
                if ll > 1 {
                    for r in 0..kb {
                        for c in 0..lb {
                            tm[r][c] = (1..ll).map(|k| xx!(kl + r, k) * a_(k, ll + c)).sum();
                        }
                    }
                    for i in kl..=lh {
                        for c in 0..lb {
                            let s: f64 = (0..kb).map(|k| a_(kl + k, i) * tm[k][c]).sum();
                            xx!(i, ll + c) -= s;
                        }
                    }
                    for r in 0..kb {
                        for c in 0..lb {
                            tm[r][c] = (1..ll).map(|k| xx!(kl + r, k) * e_(k, ll + c)).sum();
                        }
                    }
                    for i in kh..=lh {
                        for c in 0..lb {
                            let s: f64 = (0..kb).map(|k| e_(kl + k, i) * tm[k][c]).sum();
                            xx!(i, ll + c) += s;
                        }
                    }
                    if kb == 2 {
                        for c in 0..lb {
                            xx!(kl, ll + c) += e_(kl, kl) * tm[0][c];
                        }
                    }
                }
                solve(&mut x, kl, kh, ll, lh, kb, lb, true)?;
                if kl < ll {
                    for r in 0..kb {
                        for c in 0..lb {
                            tm[r][c] = (0..lb).map(|k| xx!(kl + r, ll + k) * a_(ll + k, ll + c)).sum();
                        }
                    }
                    for i in kh + 1..=lh {
                        for c in 0..lb {
                            let s: f64 = (0..kb).map(|k| a_(kl + k, i) * tm[k][c]).sum();
                            xx!(i, ll + c) -= s;
                        }
                    }
                    if lb == 2 {
                        for r in 0..kb {
                            tm[r][0] = xx!(kl + r, ll) * e_(ll, ll);
                        }
                    }
                    for r in 0..kb {
                        tm[r][lb - 1] = (0..lb).map(|k| xx!(kl + r, ll + k) * e_(ll + k, lh)).sum();
                    }
                    for i in kh + 1..=lh {
                        for c in 0..lb {
                            let s: f64 = (0..kb).map(|k| e_(kl + k, i) * tm[k][c]).sum();
                            xx!(i, ll + c) += s;
                        }
                    }
                }
            }
        }
    } else {
        let bsize_dn = |h: usize| if h == 1 || a_(h, h - 1) == 0.0 { 1 } else { 2 };
        let mut ll = n + 1;
        while ll > 1 {
            let lh = ll - 1;
            let lb = bsize_dn(lh);
            ll -= lb;
            if lh < n {
                for i in ll..=lh {
                    for j in lh + 1..=n {
                        xx!(j, i) = xx!(i, j);
                    }
                }
            }
            let mut kl = lh + 1;
            while kl > 1 {
                let kh = kl - 1;
                let kb = bsize_dn(kh);
                kl -= kb;
                if kh < n {
                    for r in 0..kb {
                        for c in 0..lb {
                            tm[r][c] = (kh + 1..=n).map(|k| a_(kl + r, k) * xx!(k, ll + c)).sum();
                        }
                    }
                    for r in 0..kb {
                        for j in kl..=lh {
                            let s: f64 = (0..lb).map(|k| tm[r][k] * a_(j, ll + k)).sum();
                            xx!(kl + r, j) -= s;
                        }
                    }
                    for r in 0..kb {
                        for c in 0..lb {
                            tm[r][c] = (kh + 1..=n).map(|k| e_(kl + r, k) * xx!(k, ll + c)).sum();
                        }
                    }
                    for r in 0..kb {
                        for j in kl..=ll {
                            let s: f64 = (0..lb).map(|k| tm[r][k] * e_(j, ll + k)).sum();
                            xx!(kl + r, j) += s;
                        }
                    }
                    if lb == 2 {
                        for r in 0..kb {
                            xx!(kl + r, lh) += e_(lh, lh) * tm[r][1];
                        }
                    }
                }
                solve(&mut x, kl, kh, ll, lh, kb, lb, false)?;
                if kl < ll {
                    for r in 0..kb {
                        for c in 0..lb {
                            tm[r][c] = (0..kb).map(|k| a_(kl + r, kl + k) * xx!(kl + k, ll + c)).sum();
                        }
                    }
                    for r in 0..kb {
                        for j in kl..ll {
                            let s: f64 = (0..lb).map(|k| tm[r][k] * a_(j, ll + k)).sum();
                            xx!(kl + r, j) -= s;
                        }
                    }
                    for c in 0..lb {
                        tm[0][c] = (0..kb).map(|r| xx!(kl + r, ll + c) * e_(kl, kl + r)).sum();
                    }
                    if kb == 2 {
                        for c in 0..lb {
                            tm[1][c] = xx!(kh, ll + c) * e_(kh, kh);
                        }
                    }
                    for r in 0..kb {
                        for j in kl..ll {
                            let s: f64 = (0..lb).map(|k| tm[r][k] * e_(j, ll + k)).sum();
                            xx!(kl + r, j) += s;
                        }
                    }
                }
            }
        }
    }
    drop(solve);
    Ok(res)
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::mat;

    fn residual(trans: Trans, a: MatRef<f64>, e: MatRef<f64>, x: MatRef<f64>, y: MatRef<f64>, s: f64) -> f64 {
        let r = if trans == Trans::No {
            a.transpose() * x * a - e.transpose() * x * e
        } else {
            a * x * a.transpose() - e * x * e.transpose()
        };
        let mut m = 0.0f64;
        for i in 0..r.nrows() {
            for j in 0..r.ncols() {
                m = m.max((r[(i, j)] - s * y[(i, j)]).abs());
            }
        }
        m
    }

    #[test]
    fn solves_both_forms() {
        // A has 2x2 blocks at (1:2) and (4:5).
        let a = mat![
            [3.0, 1.5, 0.2, 0.4, -0.3],
            [-2.0, 3.0, 0.7, 0.1, 0.5],
            [0.0, 0.0, 4.0, 0.3, 0.2],
            [0.0, 0.0, 0.0, 2.5, 1.0],
            [0.0, 0.0, 0.0, -1.5, 2.5]
        ];
        let e = mat![
            [1.0, 0.3, -0.2, 0.1, 0.4],
            [0.0, 1.2, 0.5, -0.3, 0.2],
            [0.0, 0.0, 0.9, 0.6, 0.1],
            [0.0, 0.0, 0.0, 1.1, -0.4],
            [0.0, 0.0, 0.0, 0.0, 0.8]
        ];
        let y = Mat::from_fn(5, 5, |i, j| 1.0 + (i + j) as f64 * 0.5 + if i == j { 3.0 } else { 0.0 });
        for t in [Trans::No, Trans::Yes] {
            // Only the upper triangle is given.
            let mut x = Mat::from_fn(5, 5, |i, j| if i <= j { y[(i, j)] } else { -99.0 });
            let r = sg03ax(t, a.as_ref(), e.as_ref(), x.as_mut()).unwrap();
            assert!(!r.perturbed);
            assert!(residual(t, a.as_ref(), e.as_ref(), x.as_ref(), y.as_ref(), r.scale) < 1e-11);
        }
    }

    #[test]
    fn rejects_bad_shape() {
        let a = Mat::<f64>::zeros(2, 2);
        let e = Mat::<f64>::zeros(3, 3);
        let mut x = Mat::<f64>::zeros(2, 2);
        assert!(sg03ax(Trans::No, a.as_ref(), e.as_ref(), x.as_mut()).is_err());
    }
}
