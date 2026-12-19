//! SB03OT: Cholesky factor of the solution of a stable Lyapunov equation
//! with `S` in real Schur form (SSS-SB03OT).
//! Reference: Req: SSS-SB03OT, plans/20261218_173616_complete-slicot-port.md

use super::sb03or::sb03or;
use super::sb03oy::sb03oy;
use crate::error::{Error, Result};
use crate::la::aux::{PRECISION, SAFE_MIN};
use crate::la::dlarfg::dlarfg;
use crate::la::level2::dtrmv;
use crate::la::level3::dtrmm;
use crate::m::mb04::{mb04nd, mb04od};
use crate::types::{Diag, Side, Trans, Uplo};
use faer::{Mat, MatMut, MatRef};

/// SB03OT: compute the upper triangular `U` with `X = op(U)'*op(U)` solving
/// `op(S)'*X + X*op(S) = -scale^2*op(R)'*op(R)` (`discr = false`) or
/// `op(S)'*X*op(S) - X = -scale^2*op(R)'*op(R)` (`discr = true`), where
/// `op(K) = K'` when `ltrans`. `S` (N-by-N) is upper quasi-triangular in
/// Schur canonical form and must be stable (convergent); `R` is upper
/// triangular and is overwritten by `U` (its strict lower part is not referenced).
///
/// Returns `(scale, perturbed)`; `perturbed` is Fortran INFO = 1.
/// Errors (`Computation`): 2 `S` not stable/convergent, 3 `S` not in Schur
/// form (consecutive nonzero subdiagonals), 4 a 2-by-2 block has real eigenvalues.
///
/// Purpose: Hammarling's square-root Lyapunov kernel used by SB03OD.
/// Rationale: Ported step by step (SB03OY, SB03OR, the reflector updates and MB04OD/MB04ND)
/// so the factor matches the Fortran within rounding, including its sign choices.
/// Reference: Req: SSS-SB03OT, plans/20261218_173616_complete-slicot-port.md
pub fn sb03ot(discr: bool, ltrans: bool, s: MatRef<'_, f64>, mut r: MatMut<'_, f64>) -> Result<(f64, bool)> {
    let n = s.nrows();
    if s.ncols() != n {
        return Err(Error::IllegalArgument("S"));
    }
    if r.nrows() != n || r.ncols() != n {
        return Err(Error::IllegalArgument("R"));
    }
    let mut scale = 1.0;
    if n == 0 {
        return Ok((scale, false));
    }
    let eps = PRECISION;
    let smlnum = SAFE_MIN * (n * n) as f64 / eps;
    let bignum = 1.0 / smlnum;
    let mut smax = 0.0f64;
    for j in 0..n {
        for i in 0..n.min(j + 2) {
            smax = smax.max(s[(i, j)].abs());
        }
    }
    let smin = smlnum.max(eps * smax);
    let cont = !discr;
    let lt = if ltrans { Trans::Yes } else { Trans::No };
    let mut infom = false;

    // 1-based accessors, mirroring the Fortran.
    macro_rules! ss {
        ($i:expr, $j:expr) => {
            s[($i - 1, $j - 1)]
        };
    }
    macro_rules! rr {
        ($i:expr, $j:expr) => {
            r[($i - 1, $j - 1)]
        };
    }
    fn rescale(r: &mut MatMut<'_, f64>, scale: &mut f64, scaloc: f64) {
        if scaloc != 1.0 {
            let n = r.nrows();
            for j in 0..n {
                for i in 0..=j {
                    r[(i, j)] *= scaloc;
                }
            }
            *scale *= scaloc;
        }
    }
    let no_schur = || Error::Computation { info: 3, reason: "S is not in real Schur form" };
    let unstable = || Error::Computation { info: 2, reason: "S is not stable (convergent)" };
    // Diagonal 1x1 step: returns ALPHA after R(k,k) := R(k,k)/ALPHA.
    let one_by_one = |skk: f64, rkk: &mut f64, scale: &mut f64, infom: &mut bool| -> Result<(f64, f64)> {
        let mut temp = if discr {
            let a = skk.abs();
            if a - 1.0 >= 0.0 {
                return Err(unstable());
            }
            ((1.0 - a) * (1.0 + a)).sqrt()
        } else {
            if skk >= 0.0 {
                return Err(unstable());
            }
            (2.0 * skk).abs().sqrt()
        };
        let mut scaloc = 1.0;
        if temp < smin {
            temp = smin;
            *infom = true;
        }
        let dr = rkk.abs();
        if temp < 1.0 && dr > 1.0 && dr > bignum * temp {
            scaloc = 1.0 / dr;
        }
        let alpha = temp.copysign(*rkk);
        *rkk /= alpha;
        let _ = scale;
        Ok((alpha, scaloc))
    };
    let sb03oy_step = |k: usize, r: &mut MatMut<'_, f64>| -> Result<(Mat<f64>, Mat<f64>, f64, bool)> {
        let mut b = s.submatrix(k - 1, k - 1, 2, 2).to_owned();
        let mut u = Mat::<f64>::zeros(2, 2);
        u[(0, 0)] = r[(k - 1, k - 1)];
        u[(0, 1)] = r[(k - 1, k)];
        u[(1, 1)] = r[(k, k)];
        let o = sb03oy(discr, lt, 1, b.as_mut(), u.as_mut())?;
        r[(k - 1, k - 1)] = u[(0, 0)];
        r[(k - 1, k)] = u[(0, 1)];
        r[(k, k)] = u[(1, 1)];
        Ok((b, o.a, o.scale, o.perturbed))
    };

    if !ltrans {
        let mut kount = 1;
        while kount <= n {
            let k = kount;
            let tbyt;
            if kount >= n || ss!(k + 1, k) == 0.0 {
                tbyt = false;
                kount += 1;
            } else {
                tbyt = true;
                if k + 1 < n && ss!(k + 2, k + 1) != 0.0 {
                    return Err(no_schur());
                }
                kount += 2;
            }
            if tbyt {
                let (mut b, mut a, scaloc, p) = sb03oy_step(k, &mut r)?;
                infom |= p;
                rescale(&mut r, &mut scale, scaloc);
                if kount <= n {
                    let ks = n - k - 1;
                    let mut w = Mat::<f64>::zeros(ks, 4);
                    for j in 0..ks {
                        w[(j, 0)] = rr!(k, k + 2 + j);
                        w[(j, 1)] = rr!(k + 1, k + 2 + j);
                    }
                    // DTRMM('Right','Upper','N','N', -1, A).
                    for j in 0..ks {
                        w[(j, 1)] = -a[(1, 1)] * w[(j, 1)] + -a[(0, 1)] * w[(j, 0)];
                        w[(j, 0)] *= -a[(0, 0)];
                    }
                    let (c00, c01, c11) = if cont {
                        (-rr!(k, k), -rr!(k, k + 1), -rr!(k + 1, k + 1))
                    } else {
                        (0.0, 0.0, 0.0)
                    };
                    for j in 0..ks {
                        let (s0, s1) = (ss!(k, k + 2 + j), ss!(k + 1, k + 2 + j));
                        if cont {
                            w[(j, 0)] += c00 * s0;
                            w[(j, 0)] += c01 * s1;
                            w[(j, 1)] += c11 * s1;
                        } else {
                            w[(j, 0)] += -rr!(k, k) * b[(0, 0)] * s0;
                            w[(j, 0)] += -(rr!(k, k + 1) * b[(0, 0)] + rr!(k + 1, k + 1) * b[(1, 0)]) * s1;
                            w[(j, 1)] += -rr!(k, k) * b[(0, 1)] * s0;
                            w[(j, 1)] += -(rr!(k, k + 1) * b[(0, 1)] + rr!(k + 1, k + 1) * b[(1, 1)]) * s1;
                        }
                    }
                    let (scaloc, p) =
                        sb03or(discr, false, s.submatrix(k + 1, k + 1, ks, ks), b.as_ref(), w.as_mut().subcols_mut(0, 2))?;
                    infom |= p;
                    rescale(&mut r, &mut scale, scaloc);
                    for j in 0..ks {
                        w[(j, 2)] = w[(j, 0)];
                        w[(j, 3)] = w[(j, 1)];
                    }
                    if cont {
                        for j in 0..ks {
                            std::mem::swap(&mut w[(j, 0)], &mut r[(k - 1, k + 1 + j)]);
                            std::mem::swap(&mut w[(j, 1)], &mut r[(k, k + 1 + j)]);
                        }
                        for j in 0..ks {
                            w[(j, 0)] += -a[(0, 0)] * w[(j, 2)];
                            w[(j, 0)] += -a[(0, 1)] * w[(j, 3)];
                            w[(j, 1)] += -a[(1, 1)] * w[(j, 3)];
                        }
                    } else {
                        dtrmm(
                            Side::Left,
                            Uplo::Upper,
                            Trans::Yes,
                            Diag::NonUnit,
                            1.0,
                            s.submatrix(k + 1, k + 1, ks, ks),
                            w.as_mut().subcols_mut(0, 2),
                        );
                        for jj in 0..ks.saturating_sub(1) {
                            let j2 = k + 2 + jj;
                            let sv = ss!(j2 + 1, j2);
                            if sv != 0.0 {
                                w[(jj, 0)] = sv * w[(jj + 1, 2)] + w[(jj, 0)];
                                w[(jj, 1)] = sv * w[(jj + 1, 3)] + w[(jj, 1)];
                            }
                        }
                        for j in 0..ks {
                            let (s0, s1) = (ss!(k, k + 2 + j), ss!(k + 1, k + 2 + j));
                            w[(j, 0)] += rr!(k, k) * s0;
                            w[(j, 0)] += rr!(k, k + 1) * s1;
                            w[(j, 1)] += rr!(k + 1, k + 1) * s1;
                        }
                        for j in 0..ks {
                            std::mem::swap(&mut w[(j, 2)], &mut r[(k - 1, k + 1 + j)]);
                            std::mem::swap(&mut w[(j, 3)], &mut r[(k, k + 1 + j)]);
                        }
                        let mut al = a[(0, 0)];
                        let tau1 = dlarfg(&mut al, b.as_mut().col_mut(0));
                        a[(0, 0)] = al;
                        let (v1, v2) = (b[(0, 0)], b[(1, 0)]);
                        let (t1, t2) = (tau1 * v1, tau1 * v2);
                        let sum = a[(0, 1)] + v1 * b[(0, 1)] + v2 * b[(1, 1)];
                        b[(0, 1)] -= sum * t1;
                        b[(1, 1)] -= sum * t2;
                        let mut al = a[(1, 1)];
                        let tau2 = dlarfg(&mut al, b.as_mut().col_mut(1));
                        a[(1, 1)] = al;
                        let (v3, v4) = (b[(0, 1)], b[(1, 1)]);
                        let (t3, t4) = (tau2 * v3, tau2 * v4);
                        for j in 0..ks {
                            let sum = w[(j, 2)] + v1 * w[(j, 0)] + v2 * w[(j, 1)];
                            let d1 = w[(j, 0)] - sum * t1;
                            let d2 = w[(j, 1)] - sum * t2;
                            let sum = w[(j, 3)] + v3 * d1 + v4 * d2;
                            w[(j, 0)] = d1 - sum * t3;
                            w[(j, 1)] = d2 - sum * t4;
                        }
                    }
                    let mut x = Mat::<f64>::from_fn(2, ks, |i, j| w[(j, i)]);
                    mb04od(
                        Uplo::Lower,
                        r.as_mut().submatrix_mut(k + 1, k + 1, ks, ks),
                        x.as_mut(),
                        Mat::<f64>::zeros(ks, 0).as_mut(),
                        Mat::<f64>::zeros(2, 0).as_mut(),
                    )?;
                }
            } else {
                let skk = ss!(k, k);
                let (alpha, scaloc) = one_by_one(skk, &mut r[(k - 1, k - 1)], &mut scale, &mut infom)?;
                rescale(&mut r, &mut scale, scaloc);
                if kount <= n {
                    let ks = n - k;
                    let mut w = Mat::<f64>::zeros(ks, 2);
                    for j in 0..ks {
                        w[(j, 0)] = rr!(k, k + 1 + j) * -alpha;
                    }
                    let f = if cont { -rr!(k, k) } else { -skk * rr!(k, k) };
                    for j in 0..ks {
                        w[(j, 0)] += f * ss!(k, k + 1 + j);
                    }
                    let (scaloc, p) = sb03or(
                        discr,
                        false,
                        s.submatrix(k, k, ks, ks),
                        s.submatrix(k - 1, k - 1, 1, 1),
                        w.as_mut().subcols_mut(0, 1),
                    )?;
                    infom |= p;
                    rescale(&mut r, &mut scale, scaloc);
                    for j in 0..ks {
                        w[(j, 1)] = w[(j, 0)];
                        std::mem::swap(&mut w[(j, 0)], &mut r[(k - 1, k + j)]);
                    }
                    if cont {
                        for j in 0..ks {
                            w[(j, 0)] += -alpha * w[(j, 1)];
                        }
                    } else {
                        let g = alpha * rr!(k, k);
                        for j in 0..ks {
                            w[(j, 0)] *= -skk;
                        }
                        for j in 0..ks {
                            w[(j, 0)] += g * ss!(k, k + 1 + j);
                        }
                        for jj in 0..ks.saturating_sub(1) {
                            let j1 = k + 1 + jj;
                            let sv = ss!(j1 + 1, j1);
                            if sv != 0.0 {
                                w[(jj, 0)] = alpha * sv * w[(jj + 1, 1)] + w[(jj, 0)];
                            }
                        }
                        dtrmv(Uplo::Upper, Trans::Yes, Diag::NonUnit, s.submatrix(k, k, ks, ks), w.as_mut().col_mut(1));
                        for j in 0..ks {
                            w[(j, 0)] += alpha * w[(j, 1)];
                        }
                    }
                    let mut x = Mat::<f64>::from_fn(1, ks, |_, j| w[(j, 0)]);
                    mb04od(
                        Uplo::Lower,
                        r.as_mut().submatrix_mut(k, k, ks, ks),
                        x.as_mut(),
                        Mat::<f64>::zeros(ks, 0).as_mut(),
                        Mat::<f64>::zeros(1, 0).as_mut(),
                    )?;
                }
            }
        }
    } else {
        let mut kount = n as isize;
        while kount >= 1 {
            let mut k = kount as usize;
            let tbyt;
            if kount == 1 || ss!(k, k - 1) == 0.0 {
                tbyt = false;
                kount -= 1;
            } else {
                tbyt = true;
                k -= 1;
                if k > 1 && ss!(k, k - 1) != 0.0 {
                    return Err(no_schur());
                }
                kount -= 2;
            }
            if tbyt {
                let (mut b, mut a, scaloc, p) = sb03oy_step(k, &mut r)?;
                infom |= p;
                rescale(&mut r, &mut scale, scaloc);
                if kount >= 1 {
                    let ks = k - 1;
                    let mut w = Mat::<f64>::zeros(ks, 4);
                    for j in 0..ks {
                        w[(j, 0)] = r[(j, k - 1)];
                        w[(j, 1)] = r[(j, k)];
                    }
                    // DTRMM('Right','Upper','Transpose','N', -1, A).
                    for j in 0..ks {
                        w[(j, 0)] *= -a[(0, 0)];
                        w[(j, 0)] += -a[(0, 1)] * w[(j, 1)];
                        w[(j, 1)] *= -a[(1, 1)];
                    }
                    for j in 0..ks {
                        let (s0, s1) = (s[(j, k - 1)], s[(j, k)]);
                        if cont {
                            w[(j, 0)] += -rr!(k, k) * s0;
                            w[(j, 1)] += -rr!(k, k + 1) * s0;
                            w[(j, 1)] += -rr!(k + 1, k + 1) * s1;
                        } else {
                            w[(j, 0)] += -(rr!(k, k) * b[(0, 0)] + rr!(k, k + 1) * b[(0, 1)]) * s0;
                            w[(j, 0)] += -rr!(k + 1, k + 1) * b[(0, 1)] * s1;
                            w[(j, 1)] += -(rr!(k, k) * b[(1, 0)] + rr!(k, k + 1) * b[(1, 1)]) * s0;
                            w[(j, 1)] += -rr!(k + 1, k + 1) * b[(1, 1)] * s1;
                        }
                    }
                    let (scaloc, p) =
                        sb03or(discr, true, s.submatrix(0, 0, ks, ks), b.as_ref(), w.as_mut().subcols_mut(0, 2))?;
                    infom |= p;
                    rescale(&mut r, &mut scale, scaloc);
                    for j in 0..ks {
                        w[(j, 2)] = w[(j, 0)];
                        w[(j, 3)] = w[(j, 1)];
                    }
                    if cont {
                        for j in 0..ks {
                            std::mem::swap(&mut w[(j, 0)], &mut r[(j, k - 1)]);
                            std::mem::swap(&mut w[(j, 1)], &mut r[(j, k)]);
                        }
                        for j in 0..ks {
                            w[(j, 0)] += -a[(0, 0)] * w[(j, 2)];
                            w[(j, 1)] += -a[(0, 1)] * w[(j, 2)];
                            w[(j, 1)] += -a[(1, 1)] * w[(j, 3)];
                        }
                    } else {
                        dtrmm(
                            Side::Left,
                            Uplo::Upper,
                            Trans::No,
                            Diag::NonUnit,
                            1.0,
                            s.submatrix(0, 0, ks, ks),
                            w.as_mut().subcols_mut(0, 2),
                        );
                        for jj in 1..ks {
                            let sv = s[(jj, jj - 1)];
                            if sv != 0.0 {
                                w[(jj, 0)] = sv * w[(jj - 1, 2)] + w[(jj, 0)];
                                w[(jj, 1)] = sv * w[(jj - 1, 3)] + w[(jj, 1)];
                            }
                        }
                        for j in 0..ks {
                            let (s0, s1) = (s[(j, k - 1)], s[(j, k)]);
                            w[(j, 0)] += rr!(k, k) * s0;
                            w[(j, 1)] += rr!(k, k + 1) * s0;
                            w[(j, 1)] += rr!(k + 1, k + 1) * s1;
                        }
                        for j in 0..ks {
                            std::mem::swap(&mut w[(j, 2)], &mut r[(j, k - 1)]);
                            std::mem::swap(&mut w[(j, 3)], &mut r[(j, k)]);
                        }
                        let mut al = a[(1, 1)];
                        let tau1 = dlarfg(&mut al, b.as_mut().row_mut(1).transpose_mut());
                        a[(1, 1)] = al;
                        let (v1, v2) = (b[(1, 0)], b[(1, 1)]);
                        let (t1, t2) = (tau1 * v1, tau1 * v2);
                        let sum = a[(0, 1)] + v1 * b[(0, 0)] + v2 * b[(0, 1)];
                        b[(0, 0)] -= sum * t1;
                        b[(0, 1)] -= sum * t2;
                        let mut al = a[(0, 0)];
                        let tau2 = dlarfg(&mut al, b.as_mut().row_mut(0).transpose_mut());
                        a[(0, 0)] = al;
                        let (v3, v4) = (b[(0, 0)], b[(0, 1)]);
                        let (t3, t4) = (tau2 * v3, tau2 * v4);
                        for j in 0..ks {
                            let sum = w[(j, 3)] + v1 * w[(j, 0)] + v2 * w[(j, 1)];
                            let d1 = w[(j, 0)] - sum * t1;
                            let d2 = w[(j, 1)] - sum * t2;
                            let sum = w[(j, 2)] + v3 * d1 + v4 * d2;
                            w[(j, 0)] = d1 - sum * t3;
                            w[(j, 1)] = d2 - sum * t4;
                        }
                    }
                    let mut x = w.as_ref().subcols(0, 2).to_owned();
                    mb04nd(
                        Uplo::Lower,
                        r.as_mut().submatrix_mut(0, 0, ks, ks),
                        x.as_mut(),
                        Mat::<f64>::zeros(0, ks).as_mut(),
                        Mat::<f64>::zeros(0, 2).as_mut(),
                    )?;
                }
            } else {
                let skk = ss!(k, k);
                let (alpha, scaloc) = one_by_one(skk, &mut r[(k - 1, k - 1)], &mut scale, &mut infom)?;
                rescale(&mut r, &mut scale, scaloc);
                if kount >= 1 {
                    let ks = k - 1;
                    let mut w = Mat::<f64>::zeros(ks, 2);
                    for j in 0..ks {
                        w[(j, 0)] = r[(j, k - 1)] * -alpha;
                    }
                    let f = if cont { -rr!(k, k) } else { -skk * rr!(k, k) };
                    for j in 0..ks {
                        w[(j, 0)] += f * s[(j, k - 1)];
                    }
                    let (scaloc, p) = sb03or(
                        discr,
                        true,
                        s.submatrix(0, 0, ks, ks),
                        s.submatrix(k - 1, k - 1, 1, 1),
                        w.as_mut().subcols_mut(0, 1),
                    )?;
                    infom |= p;
                    rescale(&mut r, &mut scale, scaloc);
                    for j in 0..ks {
                        w[(j, 1)] = w[(j, 0)];
                        std::mem::swap(&mut w[(j, 0)], &mut r[(j, k - 1)]);
                    }
                    if cont {
                        for j in 0..ks {
                            w[(j, 0)] += -alpha * w[(j, 1)];
                        }
                    } else {
                        let g = alpha * rr!(k, k);
                        for j in 0..ks {
                            w[(j, 0)] *= -skk;
                        }
                        for j in 0..ks {
                            w[(j, 0)] += g * s[(j, k - 1)];
                        }
                        for jj in 1..ks {
                            let sv = s[(jj, jj - 1)];
                            if sv != 0.0 {
                                w[(jj, 0)] = alpha * sv * w[(jj - 1, 1)] + w[(jj, 0)];
                            }
                        }
                        dtrmv(Uplo::Upper, Trans::No, Diag::NonUnit, s.submatrix(0, 0, ks, ks), w.as_mut().col_mut(1));
                        for j in 0..ks {
                            w[(j, 0)] += alpha * w[(j, 1)];
                        }
                    }
                    let mut x = w.as_ref().subcols(0, 1).to_owned();
                    mb04nd(
                        Uplo::Lower,
                        r.as_mut().submatrix_mut(0, 0, ks, ks),
                        x.as_mut(),
                        Mat::<f64>::zeros(0, ks).as_mut(),
                        Mat::<f64>::zeros(0, 1).as_mut(),
                    )?;
                }
            }
        }
    }
    Ok((scale, infom))
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::mat;

    fn upper(r: &Mat<f64>) -> Mat<f64> {
        Mat::from_fn(r.nrows(), r.ncols(), |i, j| if i <= j { r[(i, j)] } else { 0.0 })
    }

    #[test]
    fn residuals() {
        let s = mat![
            [-1.0, 0.3, -0.2, 0.5, 0.1],
            [0.0, -0.6, 0.5, 0.2, -0.3],
            [0.0, -0.4, -0.6, 0.6, 0.2],
            [0.0, 0.0, 0.0, -0.5, 0.9],
            [0.0, 0.0, 0.0, 0.0, -0.3],
        ];
        let r0 = Mat::from_fn(5, 5, |i, j| if i <= j { 1.0 + (i + 2 * j) as f64 * 0.1 } else { 0.0 });
        for discr in [false, true] {
            let s = if discr { &s * 0.9 } else { s.clone() };
            for lt in [false, true] {
                let mut r = r0.clone();
                let (sc, p) = sb03ot(discr, lt, s.as_ref(), r.as_mut()).unwrap();
                assert!(!p && sc == 1.0);
                let u = upper(&r);
                let (os, ou, orr) = if lt {
                    (s.transpose().to_owned(), u.transpose().to_owned(), r0.transpose().to_owned())
                } else {
                    (s.clone(), u.clone(), r0.clone())
                };
                let x: Mat<f64> = ou.transpose() * &ou;
                let rhs: Mat<f64> = orr.transpose() * &orr;
                let res: Mat<f64> = if discr {
                    os.transpose() * &x * &os - &x + &rhs
                } else {
                    os.transpose() * &x + &x * &os + &rhs
                };
                assert!(res.norm_max() < 1e-11, "{discr} {lt} {}", res.norm_max());
            }
        }
        let mut r = r0.clone();
        let bad = mat![[1.0, 0.0], [0.0, -1.0]];
        assert!(sb03ot(false, false, bad.as_ref(), r.as_mut().submatrix_mut(0, 0, 2, 2)).is_err());
    }
}
