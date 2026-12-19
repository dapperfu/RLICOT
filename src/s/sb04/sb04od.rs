//! SB04OD: solve the generalized Sylvester equations `AR - LB = sC`,
//! `DR - LE = sF` (or the transposed pair) with optional Dif estimate
//! (SSS-SB04OD).
//! Reference: Req: SSS-SB04OD, plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::aux::dlascl;
use crate::la::dgges::dgges;
use crate::la::dlamch::{dlamch, Mach};
use crate::la::dlange::{dlange, Norm};
use crate::la::dtgsy2::dtgsyl_job;
use crate::types::{Part, Trans};
use faer::{Mat, MatMut};

/// Which pencils are reduced to generalized Schur form (Fortran REDUCE).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Sb04odReduce {
    /// 'R': both (A,D) and (B,E).
    Both,
    /// 'A': only (A,D).
    A,
    /// 'B': only (B,E).
    B,
    /// 'N': neither; both are already in generalized Schur form.
    None,
}

/// Dif estimate requested for TRANS = 'N' (Fortran JOBD).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Sb04odJobd {
    /// 'N': no Dif estimate.
    None,
    /// 'D': solve and estimate Dif by the look-ahead method (DTGSYL IJOB = 1).
    D,
    /// 'F': solve and estimate Dif with DGECON on subsystems (IJOB = 2).
    F,
    /// '1': only the look-ahead Dif estimate (IJOB = 3).
    One,
    /// '2': only the DGECON-based Dif estimate (IJOB = 4).
    Two,
}

/// Output of [`sb04od`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Sb04odResult {
    /// Scale factor `0 <= scale <= 1` applied to the right-hand sides.
    pub scale: f64,
    /// Dif estimate (TRANS = 'N' and JOBD != 'N' only).
    pub dif: Option<f64>,
}

/// Scale `x` into `[smlnum, bignum]` as DGEGS callers do; returns the
/// `(from, to)` pair to undo it.
fn scale_in(mut x: MatMut<'_, f64>, smlnum: f64, bignum: f64) -> Option<(f64, f64)> {
    let nrm = dlange(Norm::Max, x.as_ref());
    let to = if nrm > 0.0 && nrm < smlnum {
        smlnum
    } else if nrm > bignum {
        bignum
    } else {
        return None;
    };
    dlascl(Part::Full, nrm, to, x.as_mut()).ok();
    Some((to, nrm))
}

/// Upper quasi-triangular check: no two consecutive nonzero subdiagonals.
fn quasi_ok(t: faer::MatRef<'_, f64>) -> bool {
    let n = t.nrows();
    let mut i = 0;
    while i + 2 < n {
        if t[(i + 1, i)] != 0.0 {
            if t[(i + 2, i + 1)] != 0.0 {
                return false;
            }
            i += 1;
        }
        i += 1;
    }
    true
}

/// SB04OD: with `a`, `d` (`m x m`), `b`, `e` (`n x n`), `c`, `f` (`m x n`)
/// solve `A R - L B = scale C`, `D R - L E = scale F` (`Trans::No`) or
/// `A' R + D' L = scale C`, `R B' + L E' = scale (-F)` (`Trans::Yes`);
/// R overwrites `c` and L overwrites `f`. Pencils selected by `reduce` are
/// reduced to generalized Schur form in place, with `p`, `q` (`m x m`;
/// `A <- P' A Q`) and `u`, `v` (`n x n`; `B <- U' B V`) receiving the
/// transformations; unused transformation arguments may have any shape.
/// `jobd` is used only for `Trans::No`.
///
/// Errors: `Error::Computation` with INFO = 1 (QZ failed), 2 (a matrix not
/// reduced is not quasi-triangular) or 3 (common or close generalized
/// eigenvalues).
/// Purpose: generalized Sylvester solver and separation estimate.
/// Rationale: same steps as the Fortran (scaled DGEGS, transformation of the
/// right-hand sides, DTGSYL, back transformation, including the Fortran's
/// choice of P/Q/U/V in each product); DGEGS is replaced by [`dgges`].
/// Constraints: the Schur forms, and hence P, Q, U, V, may differ from
/// LAPACK's DGEGS by the signs of Schur vectors; R and L do not.
/// Reference: Req: SSS-SB04OD, plans/20261218_173616_complete-slicot-port.md
#[allow(clippy::too_many_arguments)]
pub fn sb04od(
    reduce: Sb04odReduce,
    trans: Trans,
    jobd: Sb04odJobd,
    mut a: MatMut<'_, f64>,
    mut b: MatMut<'_, f64>,
    mut c: MatMut<'_, f64>,
    mut d: MatMut<'_, f64>,
    mut e: MatMut<'_, f64>,
    mut f: MatMut<'_, f64>,
    mut p: MatMut<'_, f64>,
    mut q: MatMut<'_, f64>,
    mut u: MatMut<'_, f64>,
    mut v: MatMut<'_, f64>,
) -> Result<Sb04odResult> {
    let (m, n) = (a.nrows(), b.nrows());
    let redra = matches!(reduce, Sb04odReduce::Both | Sb04odReduce::A);
    let redrb = matches!(reduce, Sb04odReduce::Both | Sb04odReduce::B);
    let tran = trans == Trans::Yes;
    if a.ncols() != m {
        return Err(Error::IllegalArgument("A"));
    }
    if b.ncols() != n {
        return Err(Error::IllegalArgument("B"));
    }
    if c.nrows() != m || c.ncols() != n {
        return Err(Error::IllegalArgument("C"));
    }
    if d.nrows() != m || d.ncols() != m {
        return Err(Error::IllegalArgument("D"));
    }
    if e.nrows() != n || e.ncols() != n {
        return Err(Error::IllegalArgument("E"));
    }
    if f.nrows() != m || f.ncols() != n {
        return Err(Error::IllegalArgument("F"));
    }
    if redra && (p.nrows() != m || p.ncols() != m) {
        return Err(Error::IllegalArgument("P"));
    }
    if redra && (q.nrows() != m || q.ncols() != m) {
        return Err(Error::IllegalArgument("Q"));
    }
    if redrb && (u.nrows() != n || u.ncols() != n) {
        return Err(Error::IllegalArgument("U"));
    }
    if redrb && (v.nrows() != n || v.ncols() != n) {
        return Err(Error::IllegalArgument("V"));
    }
    let want_dif = !tran && jobd != Sb04odJobd::None;
    if n == 0 || m == 0 {
        return Ok(Sb04odResult { scale: 1.0, dif: if want_dif { Some(1.0) } else { None } });
    }
    let fail = |info: i32, reason: &'static str| Error::Computation { info, reason };
    if reduce != Sb04odReduce::None {
        let safmin = dlamch(Mach::SafeMin);
        let smlnum = safmin.sqrt() / dlamch(Mach::Precision);
        let bignum = 1.0 / smlnum;
        let mut reduce_pencil = |mut x: MatMut<'_, f64>, mut y: MatMut<'_, f64>, mut l: MatMut<'_, f64>, mut r: MatMut<'_, f64>| -> Result<()> {
            let sx = scale_in(x.as_mut(), smlnum, bignum);
            let sy = scale_in(y.as_mut(), smlnum, bignum);
            let g = dgges(x.as_mut(), y.as_mut());
            if let Some((from, to)) = sx {
                dlascl(Part::Full, from, to, x.as_mut()).ok();
            }
            if let Some((from, to)) = sy {
                dlascl(Part::Upper, from, to, y.as_mut()).ok();
            }
            let g = g.map_err(|_| fail(1, "QZ algorithm failed"))?;
            l.copy_from(&g.q);
            r.copy_from(&g.z);
            Ok(())
        };
        if reduce != Sb04odReduce::B {
            reduce_pencil(a.as_mut(), d.as_mut(), p.as_mut(), q.as_mut())?;
        }
        if reduce != Sb04odReduce::A {
            reduce_pencil(b.as_mut(), e.as_mut(), u.as_mut(), v.as_mut())?;
        }
    }
    if reduce != Sb04odReduce::Both {
        if reduce != Sb04odReduce::A && !quasi_ok(a.as_ref()) {
            return Err(fail(2, "A is not quasi-triangular"));
        }
        if reduce != Sb04odReduce::B && !quasi_ok(b.as_ref()) {
            return Err(fail(2, "B is not quasi-triangular"));
        }
    }
    // Left factor (Fortran: transposed), right factor; None means identity.
    let left = |x: &mut MatMut<'_, f64>, lm: Option<&Mat<f64>>, tr: bool| {
        if let Some(lm) = lm {
            let t = if tr { lm.transpose() * x.as_ref() } else { lm * x.as_ref() };
            x.copy_from(&t);
        }
    };
    let right = |x: &mut MatMut<'_, f64>, rm: Option<&Mat<f64>>, tr: bool| {
        if let Some(rm) = rm {
            let t = if tr { x.as_ref() * rm.transpose() } else { x.as_ref() * rm };
            x.copy_from(&t);
        }
    };
    let (pm, qm) = if reduce != Sb04odReduce::B { (Some(p.to_owned()), Some(q.to_owned())) } else { (None, None) };
    let (um, vm) = if reduce != Sb04odReduce::A { (Some(u.to_owned()), Some(v.to_owned())) } else { (None, None) };
    let redc = reduce != Sb04odReduce::None;
    if redc {
        if !tran {
            left(&mut c, pm.as_ref(), true);
            right(&mut c, vm.as_ref(), false);
            left(&mut f, pm.as_ref(), true);
            right(&mut f, vm.as_ref(), false);
        } else {
            left(&mut c, qm.as_ref(), true);
            right(&mut c, vm.as_ref(), false);
            left(&mut f, pm.as_ref(), true);
            right(&mut f, um.as_ref(), false);
        }
    }
    let ijob = if tran {
        0
    } else {
        match jobd {
            Sb04odJobd::None => 0,
            Sb04odJobd::D => 1,
            Sb04odJobd::F => 2,
            Sb04odJobd::One => 3,
            Sb04odJobd::Two => 4,
        }
    };
    let r = dtgsyl_job(trans, ijob, a.as_ref(), b.as_ref(), c.as_mut(), d.as_ref(), e.as_ref(), f.as_mut())?;
    if r.info != 0 {
        return Err(fail(3, "common or close generalized eigenvalues"));
    }
    if redc {
        if !tran {
            left(&mut c, qm.as_ref(), false);
            right(&mut c, vm.as_ref(), true);
            left(&mut f, pm.as_ref(), false);
            right(&mut f, um.as_ref(), true);
        } else {
            left(&mut c, pm.as_ref(), false);
            right(&mut c, vm.as_ref(), true);
            left(&mut f, pm.as_ref(), false);
            right(&mut f, vm.as_ref(), true);
        }
    }
    Ok(Sb04odResult { scale: r.scale, dif: if want_dif { r.dif } else { None } })
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::mat;

    #[test]
    fn solves_notrans_reduced() {
        let a0 = mat![[1.6, -3.1, 1.9], [-3.8, 4.2, 2.4], [0.5, 2.2, -4.5]];
        let b0 = mat![[1.1, 0.1], [-1.3, -3.1]];
        let d0 = mat![[2.5, 0.1, 1.7], [-2.5, 0.0, 0.9], [0.1, 5.1, -7.3]];
        let e0 = mat![[6.0, 2.4], [-3.6, 2.5]];
        let r = Mat::from_fn(3, 2, |i, j| 1.0 + i as f64 - 0.5 * j as f64);
        let l = Mat::from_fn(3, 2, |i, j| 0.3 * i as f64 + j as f64);
        let mut c = &a0 * &r - &l * &b0;
        let mut f = &d0 * &r - &l * &e0;
        let (mut a, mut b, mut d, mut e) = (a0.clone(), b0.clone(), d0.clone(), e0.clone());
        let (mut p, mut q, mut u, mut v) = (Mat::zeros(3, 3), Mat::zeros(3, 3), Mat::zeros(2, 2), Mat::zeros(2, 2));
        let o = sb04od(
            Sb04odReduce::Both,
            Trans::No,
            Sb04odJobd::D,
            a.as_mut(),
            b.as_mut(),
            c.as_mut(),
            d.as_mut(),
            e.as_mut(),
            f.as_mut(),
            p.as_mut(),
            q.as_mut(),
            u.as_mut(),
            v.as_mut(),
        )
        .unwrap();
        assert!(o.dif.unwrap() > 0.0);
        for i in 0..3 {
            for j in 0..2 {
                assert!((c[(i, j)] - o.scale * r[(i, j)]).abs() < 1e-10);
                assert!((f[(i, j)] - o.scale * l[(i, j)]).abs() < 1e-10);
            }
        }
    }
}
