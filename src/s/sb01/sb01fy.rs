//! SB01FY: inner denominator of a right-coprime factorization of a system
//! of order 1 or 2 (SSS-SB01FY).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::dlapy2::dlapy2;
use crate::la::dlapy3::dlapy3;
use crate::la::dlarfg::dlarfg;
use crate::la::dlatzm::dlatzm;
use crate::la::drotg::drotg;
use crate::la::dtrtri::dtrtri;
use crate::m::mb04::mb04ox;
use crate::s::sb03::sb03oy;
use crate::types::{Diag, Side, Trans, Uplo};
use faer::{Mat, MatRef};

/// Result of [`sb01fy`].
#[derive(Debug, Clone)]
pub struct Sb01fy {
    /// `m x n` state feedback F.
    pub f: Mat<f64>,
    /// `m x m` upper triangular V (identity when `discr` is false); the
    /// strict lower triangle is zero.
    pub v: Mat<f64>,
}

/// SB01FY: for `(A, B)` with A (`n x n`, `n` = 1 or 2) unstable
/// (continuous) or divergent (`discr`), compute F with `A + B*F` stable
/// (or convergent) such that `(A+B*F, B*V, F, V)` is inner, the stabilizing
/// solution of the corresponding Riccati equation being used.
/// Errors: INFO = 1 (uncontrollable), 2 (A stable / convergent),
/// 3 (A has real eigenvalues, `n == 2`).
///
/// Purpose: Port of SLICOT SB01FY (used by SB08FD/SB08HD-type factorizations).
/// Rationale: Same reflector and Lyapunov steps as the Fortran.
/// Reference: Req: SSS-SB01FY, plans/20261218_173616_complete-slicot-port.md
pub fn sb01fy(discr: bool, a: MatRef<'_, f64>, b: MatRef<'_, f64>) -> Result<Sb01fy> {
    let n = a.nrows();
    let m = b.ncols();
    if !(n == 1 || n == 2) || a.ncols() != n {
        return Err(Error::IllegalArgument("N"));
    }
    if m == 0 {
        return Err(Error::IllegalArgument("M"));
    }
    if b.nrows() != n {
        return Err(Error::IllegalArgument("B"));
    }
    let info = |k: i32| -> Error {
        Error::Computation {
            info: k,
            reason: match k {
                1 => "the pair (A,B) is not controllable",
                2 => "A is stable or convergent",
                _ => "A has real eigenvalues",
            },
        }
    };
    // F starts as B'.
    let mut f = Mat::<f64>::zeros(m, n);
    for i in 0..m {
        for j in 0..n {
            f[(i, j)] = b[(j, i)];
        }
    }
    let mut u = Mat::<f64>::zeros(2, 2);
    let scale;
    let mut r11;
    let (mut r12, mut r22) = (0.0, 0.0);
    if n == 1 {
        if m > 1 {
            let mut alpha = f[(0, 0)];
            dlarfg(&mut alpha, f.as_mut().col_mut(0).subrows_mut(1, m - 1));
            f[(0, 0)] = alpha;
        }
        r11 = f[(0, 0)].abs();
        let temp = if discr {
            let t = a[(0, 0)].abs();
            if t <= 1.0 {
                return Err(info(2));
            }
            r11 / ((t - 1.0) * (t + 1.0)).sqrt()
        } else {
            if a[(0, 0)] <= 0.0 {
                return Err(info(2));
            }
            r11 / (2.0 * a[(0, 0)]).abs().sqrt()
        };
        u[(0, 0)] = temp;
        scale = 1.0;
    } else {
        if m > 1 {
            let mut alpha = f[(0, 0)];
            let tau = dlarfg(&mut alpha, f.as_mut().col_mut(0).subrows_mut(1, m - 1));
            f[(0, 0)] = alpha;
            let v = f.as_ref().col(0).subrows(1, m - 1).to_owned();
            let (c1, c2) = f.as_mut().subcols_mut(1, 1).split_at_row_mut(1);
            dlatzm(Side::Left, v.as_ref(), tau, c1, c2);
        }
        r11 = f[(0, 0)];
        r12 = f[(0, 1)];
        if m > 2 {
            let mut alpha = f[(1, 1)];
            dlarfg(&mut alpha, f.as_mut().col_mut(1).subrows_mut(2, m - 2));
            f[(1, 1)] = alpha;
        }
        r22 = if m == 1 { 0.0 } else { f[(1, 1)] };
        let mut at = Mat::<f64>::zeros(2, 2);
        at[(0, 0)] = a[(0, 0)];
        at[(0, 1)] = a[(1, 0)];
        at[(1, 0)] = a[(0, 1)];
        at[(1, 1)] = a[(1, 1)];
        u[(0, 0)] = r11;
        u[(0, 1)] = r12;
        u[(1, 1)] = r22;
        match sb03oy(discr, Trans::No, -1, at.as_mut(), u.as_mut()) {
            Ok(o) if !o.perturbed => scale = o.scale,
            Err(Error::Computation { info: 4, .. }) => return Err(info(3)),
            Ok(_) | Err(Error::Computation { .. }) => return Err(info(2)),
            Err(e) => return Err(e),
        }
    }
    // Exact controllability check.
    if (0..n).any(|i| u[(i, i)] == 0.0) {
        return Err(info(1));
    }
    let mut v = Mat::<f64>::identity(m, m);
    if discr {
        // V*V' = inv(I + F*F') with F = B'*inv(U).
        for i in 0..m {
            f[(i, 0)] = b[(0, i)] / u[(0, 0)] * scale;
        }
        if n == 2 {
            for i in 0..m {
                f[(i, 1)] = (b[(1, i)] - f[(i, 0)] * u[(0, 1)]) / u[(1, 1)] * scale;
            }
            mb04ox(v.as_mut(), f.as_mut().col_mut(1))?;
        }
        mb04ox(v.as_mut(), f.as_mut().col_mut(0))?;
        dtrtri(Uplo::Upper, Diag::NonUnit, v.as_mut())?;
    }
    if n == 1 {
        if discr {
            let temp = -a[(0, 0)];
            r11 = dlapy2(u[(0, 0)], r11);
            for i in 0..m {
                f[(i, 0)] = ((b[(0, i)] / r11) / r11) * temp;
            }
        } else {
            r11 = u[(0, 0)];
            for i in 0..m {
                f[(i, 0)] = -((b[(0, i)] / r11) / r11);
            }
        }
    } else {
        if discr {
            let mut temp = u[(0, 0)];
            let rot = drotg(&mut r11, &mut temp);
            let (cs, sn) = (rot.c, rot.s);
            let t = -sn * r12 + cs * u[(0, 1)];
            r12 = cs * r12 + sn * u[(0, 1)];
            r22 = dlapy3(r22, t, u[(1, 1)]);
        } else {
            r11 = u[(0, 0)];
            r12 = u[(0, 1)];
            r22 = u[(1, 1)];
        }
        for i in 0..m {
            f[(i, 0)] = -b[(0, i)] / r11;
            f[(i, 1)] = -(b[(1, i)] + f[(i, 0)] * r12) / r22;
            f[(i, 1)] /= r22;
            f[(i, 0)] = (f[(i, 0)] - f[(i, 1)] * r12) / r11;
        }
        if discr {
            for i in 0..m {
                let t = f[(i, 0)] * a[(0, 0)] + f[(i, 1)] * a[(1, 0)];
                f[(i, 1)] = f[(i, 0)] * a[(0, 1)] + f[(i, 1)] * a[(1, 1)];
                f[(i, 0)] = t;
            }
        }
    }
    Ok(Sb01fy { f, v })
}
