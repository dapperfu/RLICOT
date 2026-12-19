//! SG03BV: Cholesky factor of a c-stable generalized continuous Lyapunov equation in Schur form (SSS-SG03BV).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::dlamch::{dlamch, Mach};
use crate::la::drotg::drotg;
use crate::la::dsyev::dsyevx_range;
use crate::la::level3::{dgemm, dsyrk, dtrmm};
use crate::s::sg03::{sg03bw, sg03bx};
use crate::types::{Diag, Dico, Side, Trans, Uplo};
use faer::{Mat, MatMut, MatRef};

/// Result of [`sg03bv`] and [`sg03bu`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Sg03bvOut {
    /// Scale factor in (0, 1] set to avoid overflow in `U`.
    pub scale: f64,
    /// Fortran INFO = 1: a generalized Sylvester equation was (nearly)
    /// singular and perturbed values were used.
    pub perturbed: bool,
}

/// Scale the upper triangle of `b` by `s`.
fn scale_upper(b: &mut MatMut<'_, f64>, s: f64) {
    for j in 0..b.ncols() {
        for i in 0..=j {
            b[(i, j)] *= s;
        }
    }
}

/// Purpose: Shared body of SG03BV (continuous) and SG03BU (discrete); the two
/// Fortran routines differ only in the Step I scalar, the Sylvester right hand
/// side and the Step III update.
/// Rationale: Faithful block Hammarling loop with the same BLAS steps and
/// Givens updates as the Fortran so results agree within rounding.
/// Constraints: SG03BU's DSYEVX factorization of M3 is done by [`dsyevx_range`];
/// only the span of the selected eigenvectors enters the result.
/// Reference: Req: SSS-SG03BV, plans/20261218_173616_complete-slicot-port.md
/// Reference: Req: SSS-SG03BU, plans/20261218_173616_complete-slicot-port.md
pub(crate) fn sg03b_hammarling(
    dico: Dico,
    trans: Trans,
    a: MatRef<'_, f64>,
    e: MatRef<'_, f64>,
    mut b: MatMut<'_, f64>,
) -> Result<Sg03bvOut> {
    let n = a.nrows();
    if a.ncols() != n {
        return Err(Error::IllegalArgument("A"));
    }
    if e.nrows() != n || e.ncols() != n {
        return Err(Error::IllegalArgument("E"));
    }
    if b.nrows() != n || b.ncols() != n {
        return Err(Error::IllegalArgument("B"));
    }
    let mut out = Sg03bvOut { scale: 1.0, perturbed: false };
    if n == 0 {
        return Ok(out);
    }
    let disc = dico == Dico::Discrete;
    let notrns = trans == Trans::No;
    let eps = dlamch(Mach::Precision);
    let uflt = dlamch(Mach::SafeMin);
    let smlnum = uflt / eps;
    let unstable = Error::Computation { info: 3, reason: "the pencil A - lambda E is not stable" };

    // Block ranges: notrns walks forwards, trans backwards.
    let mut pos = if notrns { 0 } else { n };
    loop {
        let (kl, kb);
        if notrns {
            if pos >= n {
                break;
            }
            kl = pos;
            kb = if kl == n - 1 || a[(kl + 1, kl)] == 0.0 { 1 } else { 2 };
            pos = kl + kb;
        } else {
            if pos == 0 {
                break;
            }
            let kh = pos - 1;
            kb = if kh == 0 || a[(kh, kh - 1)] == 0.0 { 1 } else { 2 };
            kl = kh + 1 - kb;
            pos = kl;
        }
        let kh = kl + kb; // exclusive

        // STEP I.
        let mut ui = Mat::<f64>::zeros(2, 2);
        let mut m1 = Mat::<f64>::zeros(kb, kb);
        let mut m2 = Mat::<f64>::zeros(kb, kb);
        if kb == 1 {
            let (akk, ekk) = (a[(kl, kl)], e[(kl, kl)]);
            let mut delta1 = if disc { ekk * ekk - akk * akk } else { -2.0 * akk * ekk };
            if delta1 <= 0.0 {
                return Err(unstable);
            }
            delta1 = delta1.sqrt();
            let z = 2.0 * b[(kl, kl)].abs() * smlnum;
            if z > delta1 {
                let s1 = delta1 / z;
                out.scale *= s1;
                scale_upper(&mut b, s1);
            }
            ui[(0, 0)] = b[(kl, kl)] / delta1;
            m1[(0, 0)] = akk / ekk;
            m2[(0, 0)] = delta1 / ekk;
        } else {
            let r = sg03bx(
                dico,
                trans,
                a.submatrix(kl, kl, 2, 2),
                e.submatrix(kl, kl, 2, 2),
                b.as_ref().submatrix(kl, kl, 2, 2),
            )?;
            ui.copy_from(&r.u);
            m1.copy_from(&r.m1);
            m2.copy_from(&r.m2);
            if r.scale != 1.0 {
                out.scale *= r.scale;
                scale_upper(&mut b, r.scale);
            }
        }
        let uik = ui.as_ref().submatrix(0, 0, kb, kb).to_owned();

        if notrns && kh < n {
            let nr = n - kh;
            let (no, ye) = (Trans::No, Trans::Yes);
            // STEP II.
            let mut x = Mat::<f64>::zeros(nr, kb);
            let b12 = b.as_ref().submatrix(kl, kh, kb, nr).to_owned();
            let a12 = a.submatrix(kl, kh, kb, nr);
            let e12 = e.submatrix(kl, kh, kb, nr);
            let a22 = a.submatrix(kh, kh, nr, nr);
            let e22 = e.submatrix(kh, kh, nr, nr);
            dgemm(ye, no, -1.0, b12.as_ref(), m2.as_ref(), 0.0, x.as_mut());
            let mut tm = Mat::<f64>::zeros(kb, kb);
            dgemm(ye, no, 1.0, uik.as_ref(), m1.as_ref(), 0.0, tm.as_mut());
            let mut ident = Mat::<f64>::identity(kb, kb);
            let r = if disc {
                dgemm(ye, ye, 1.0, e12, uik.as_ref(), 1.0, x.as_mut());
                dgemm(ye, no, -1.0, a12, tm.as_ref(), 1.0, x.as_mut());
                ident *= -1.0;
                sg03bw(no, a22, e22, m1.as_ref(), ident.as_ref(), x.as_mut())?
            } else {
                dgemm(ye, ye, -1.0, a12, uik.as_ref(), 1.0, x.as_mut());
                dgemm(ye, no, -1.0, e12, tm.as_ref(), 1.0, x.as_mut());
                sg03bw(no, a22, e22, ident.as_ref(), m1.as_ref(), x.as_mut())?
            };
            out.perturbed |= r.perturbed;
            let mut uik = uik;
            if r.scale != 1.0 {
                out.scale *= r.scale;
                scale_upper(&mut b, r.scale);
                ui *= r.scale;
                uik *= r.scale;
            }
            // STEP III.
            let b12 = b.as_ref().submatrix(kl, kh, kb, nr).to_owned();
            let mut y = Mat::<f64>::zeros(nr, kb);
            if disc {
                let m3c = m3_factor(&m1, &m2, notrns)?;
                let mut w = Mat::<f64>::zeros(nr, kb);
                dgemm(ye, no, 1.0, b12.as_ref(), m3c.submatrix(0, 0, kb, kb), 0.0, y.as_mut());
                dgemm(ye, ye, 1.0, a12, uik.as_ref(), 0.0, w.as_mut());
                for i in 0..nr {
                    let cnt = (i + 2).min(nr);
                    for j in 0..kb {
                        let mut t = 0.0;
                        for k in 0..cnt {
                            t += x[(k, j)] * a22[(k, i)];
                        }
                        w[(i, j)] += t;
                    }
                }
                dgemm(no, no, 1.0, w.as_ref(), m3c.submatrix(kb, 0, kb, kb), 1.0, y.as_mut());
            } else {
                let mut w = x.clone();
                dtrmm(Side::Left, Uplo::Upper, ye, Diag::NonUnit, 1.0, e22, w.as_mut());
                dgemm(ye, ye, 1.0, e12, uik.as_ref(), 1.0, w.as_mut());
                y.copy_from(b12.transpose());
                dgemm(no, ye, -1.0, w.as_ref(), m2.as_ref(), 1.0, y.as_mut());
            }
            for j in 0..kb {
                for i in 0..nr {
                    let (mut xx, mut zz) = (b[(kh + i, kh + i)], y[(i, j)]);
                    let g = drotg(&mut xx, &mut zz);
                    for k in 0..nr - i {
                        let (p, q) = (b[(kh + i, kh + i + k)], y[(i + k, j)]);
                        b[(kh + i, kh + i + k)] = g.c * p + g.s * q;
                        y[(i + k, j)] = g.c * q - g.s * p;
                    }
                }
            }
            for i in kh..n {
                if b[(i, i)] < 0.0 {
                    for k in i..n {
                        b[(i, k)] = -b[(i, k)];
                    }
                }
            }
            for j in 0..kb {
                for i in 0..nr {
                    b[(kl + j, kh + i)] = x[(i, j)];
                }
            }
        } else if !notrns && kl > 0 {
            let nr = kl;
            let (no, ye) = (Trans::No, Trans::Yes);
            // STEP II.
            let mut x = Mat::<f64>::zeros(nr, kb);
            let b12 = b.as_ref().submatrix(0, kl, nr, kb).to_owned();
            let a12 = a.submatrix(0, kl, nr, kb);
            let e12 = e.submatrix(0, kl, nr, kb);
            let a11 = a.submatrix(0, 0, nr, nr);
            let e11 = e.submatrix(0, 0, nr, nr);
            dgemm(no, ye, -1.0, b12.as_ref(), m2.as_ref(), 0.0, x.as_mut());
            let mut tm = Mat::<f64>::zeros(kb, kb);
            dgemm(no, ye, 1.0, uik.as_ref(), m1.as_ref(), 0.0, tm.as_mut());
            let mut ident = Mat::<f64>::identity(kb, kb);
            let r = if disc {
                dgemm(no, no, 1.0, e12, uik.as_ref(), 1.0, x.as_mut());
                dgemm(no, no, -1.0, a12, tm.as_ref(), 1.0, x.as_mut());
                ident *= -1.0;
                sg03bw(ye, a11, e11, m1.as_ref(), ident.as_ref(), x.as_mut())?
            } else {
                dgemm(no, no, -1.0, a12, uik.as_ref(), 1.0, x.as_mut());
                dgemm(no, no, -1.0, e12, tm.as_ref(), 1.0, x.as_mut());
                sg03bw(ye, a11, e11, ident.as_ref(), m1.as_ref(), x.as_mut())?
            };
            out.perturbed |= r.perturbed;
            let mut uik = uik;
            if r.scale != 1.0 {
                out.scale *= r.scale;
                scale_upper(&mut b, r.scale);
                ui *= r.scale;
                uik *= r.scale;
            }
            // STEP III.
            let b12 = b.as_ref().submatrix(0, kl, nr, kb).to_owned();
            let mut y = Mat::<f64>::zeros(nr, kb);
            if disc {
                let m3c = m3_factor(&m1, &m2, notrns)?;
                let mut w = Mat::<f64>::zeros(nr, kb);
                dgemm(no, no, 1.0, b12.as_ref(), m3c.submatrix(0, 0, kb, kb), 0.0, y.as_mut());
                dgemm(no, no, 1.0, a12, uik.as_ref(), 0.0, w.as_mut());
                for i in 0..nr {
                    let start = i.saturating_sub(1);
                    for j in 0..kb {
                        let mut t = 0.0;
                        for k in start..nr {
                            t += x[(k, j)] * a11[(i, k)];
                        }
                        w[(i, j)] += t;
                    }
                }
                dgemm(no, no, 1.0, w.as_ref(), m3c.submatrix(kb, 0, kb, kb), 1.0, y.as_mut());
            } else {
                let mut w = x.clone();
                dtrmm(Side::Left, Uplo::Upper, no, Diag::NonUnit, 1.0, e11, w.as_mut());
                dgemm(no, no, 1.0, e12, uik.as_ref(), 1.0, w.as_mut());
                y.copy_from(&b12);
                dgemm(no, no, -1.0, w.as_ref(), m2.as_ref(), 1.0, y.as_mut());
            }
            for j in 0..kb {
                for i in (0..nr).rev() {
                    let (mut xx, mut zz) = (b[(i, i)], y[(i, j)]);
                    let g = drotg(&mut xx, &mut zz);
                    for k in 0..=i {
                        let (p, q) = (b[(k, i)], y[(k, j)]);
                        b[(k, i)] = g.c * p + g.s * q;
                        y[(k, j)] = g.c * q - g.s * p;
                    }
                }
            }
            for i in 0..nr {
                if b[(i, i)] < 0.0 {
                    for k in 0..=i {
                        b[(k, i)] = -b[(k, i)];
                    }
                }
            }
            for j in 0..kb {
                for i in 0..nr {
                    b[(i, kl + j)] = x[(i, j)];
                }
            }
        }
        // Step I result into the diagonal block (upper triangle).
        for j in 0..kb {
            for i in 0..=j {
                b[(kl + i, kl + j)] = ui[(i, j)];
            }
        }
    }
    Ok(out)
}

/// Purpose: SG03BU's factor `M3C` (columns spanning the eigenvalues of M3 in
/// (1/2, 2]) of the 2KB-by-2KB matrix M3 built from M1 and M2.
/// Constraints: INFO = 4 when the eigensolver fails or finds fewer than KB
/// such eigenvalues (the Fortran would then read unset columns).
/// Reference: Req: SSS-SG03BU, plans/20261218_173616_complete-slicot-port.md
fn m3_factor(m1: &Mat<f64>, m2: &Mat<f64>, notrns: bool) -> Result<Mat<f64>> {
    let kb = m1.nrows();
    let t = if notrns { Trans::No } else { Trans::Yes };
    let mut m3 = Mat::<f64>::identity(2 * kb, 2 * kb);
    dsyrk(Uplo::Upper, t, -1.0, m2.as_ref(), 1.0, m3.as_mut().submatrix_mut(0, 0, kb, kb));
    if notrns {
        dgemm(Trans::No, Trans::Yes, -1.0, m2.as_ref(), m1.as_ref(), 0.0, m3.as_mut().submatrix_mut(0, kb, kb, kb));
    } else {
        dgemm(Trans::Yes, Trans::No, -1.0, m2.as_ref(), m1.as_ref(), 0.0, m3.as_mut().submatrix_mut(0, kb, kb, kb));
    }
    dsyrk(Uplo::Upper, t, -1.0, m1.as_ref(), 1.0, m3.as_mut().submatrix_mut(kb, kb, kb, kb));
    let fail = Error::Computation { info: 4, reason: "symmetric eigenvalue problem for M3 failed" };
    let (w, z) = dsyevx_range(m3.as_ref(), 0.5, 2.0).map_err(|_| fail.clone())?;
    if w.len() < kb {
        return Err(fail);
    }
    Ok(z)
}

/// SG03BV: compute the upper triangular Cholesky factor `U` (in place of the
/// upper triangular `B`) of the solution `X = U'U` of
/// `A' X E + E' X A = -scale^2 B' B` (`Trans::No`) or `X = U U'` of
/// `A X E' + E X A' = -scale^2 B B'` (`Trans::Yes`), with `A - lambda E`
/// c-stable in generalized Schur form.
/// Errors: `Computation { info: 2 }` for a 2-by-2 block without complex
/// eigenvalues, `info: 3` when the pencil is not stable.
///
/// Purpose: Port of SLICOT SG03BV.
/// Reference: Req: SSS-SG03BV, plans/20261218_173616_complete-slicot-port.md
pub fn sg03bv(trans: Trans, a: MatRef<'_, f64>, e: MatRef<'_, f64>, b: MatMut<'_, f64>) -> Result<Sg03bvOut> {
    sg03b_hammarling(Dico::Continuous, trans, a, e, b)
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::mat;

    #[test]
    fn residual_both_transposes() {
        let a = mat![[-1.0, 2.0, 0.5], [-3.0, -1.5, 1.0], [0.0, 0.0, -2.0]];
        let e = mat![[1.0, 0.3, 0.2], [0.0, 2.0, 0.1], [0.0, 0.0, 1.5]];
        let b0 = mat![[1.0, 0.5, 0.2], [0.0, 2.0, 0.3], [0.0, 0.0, 0.7]];
        for t in [Trans::No, Trans::Yes] {
            let mut u = b0.clone();
            let r = sg03bv(t, a.as_ref(), e.as_ref(), u.as_mut()).unwrap();
            let u = Mat::from_fn(3, 3, |i, j| if i <= j { u[(i, j)] } else { 0.0 });
            let res = if t == Trans::No {
                let x = u.transpose() * &u;
                a.transpose() * &x * &e + e.transpose() * &x * &a + b0.transpose() * &b0 * (r.scale * r.scale)
            } else {
                let x = &u * u.transpose();
                &a * &x * e.transpose() + &e * &x * a.transpose() + &b0 * b0.transpose() * (r.scale * r.scale)
            };
            assert!(res.norm_max() < 1e-12, "{t:?}");
        }
    }
}
