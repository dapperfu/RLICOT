//! TG01BD: orthogonal reduction of a descriptor system to generalized Hessenberg form (SSS-TG01BD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::aux::dlaset;
use crate::la::dgeqrf::dgeqrf;
use crate::la::dlartg::dlartg;
use crate::la::dormqr::dormqr;
use crate::la::drot::drot;
use crate::t::tg01::OrthAccum;
use crate::types::{Part, Side, Trans};
use faer::MatMut;

/// Form of E on entry to TG01BD (Fortran JOBE = 'U', 'G').
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EForm {
    /// E is upper triangular.
    Upper,
    /// E is a general matrix; it is first reduced by QR.
    General,
}

/// Rotate rows `i` and `i + 1` of `m` over columns `c0..`.
fn rot_rows(m: MatMut<'_, f64>, i: usize, c0: usize, c: f64, s: f64) {
    let nc = m.ncols() - c0;
    let (top, bot) = m.subcols_mut(c0, nc).split_at_row_mut(i + 1);
    drot(top.row_mut(i).transpose_mut(), bot.row_mut(0).transpose_mut(), c, s);
}

/// Rotate columns `j + 1` (as x) and `j` (as y) of `m` over rows `0..nr`.
fn rot_cols(m: MatMut<'_, f64>, j: usize, nr: usize, c: f64, s: f64) {
    let (left, right) = m.subrows_mut(0, nr).split_at_col_mut(j + 1);
    drot(right.col_mut(0), left.col_mut(j), c, s);
}

/// TG01BD: reduce `a` (N x N) to upper Hessenberg and `e` to upper
/// triangular form by orthogonal `Q`, `Z`: `a <- Q^T a Z`, `e <- Q^T e Z`,
/// `b <- Q^T b` (N x M), `c <- c Z` (P x N). `q` and `z` (N x N) are set
/// or updated (`q <- q Q`, `z <- z Z`) as `compq`/`compz` say, and are
/// not referenced for `None`. `ilo..ihi` (0-based, half open) is the
/// active block: `a` and `e` are assumed already upper triangular outside
/// it (use `0..n` without prior balancing); `ilo <= ihi <= n`.
#[allow(clippy::too_many_arguments)]
pub fn tg01bd(
    jobe: EForm,
    compq: OrthAccum,
    compz: OrthAccum,
    ilo: usize,
    ihi: usize,
    mut a: MatMut<'_, f64>,
    mut e: MatMut<'_, f64>,
    mut b: MatMut<'_, f64>,
    mut c: MatMut<'_, f64>,
    mut q: MatMut<'_, f64>,
    mut z: MatMut<'_, f64>,
) -> Result<()> {
    let n = a.nrows();
    let (m, p) = (b.ncols(), c.nrows());
    let (withb, withc) = (m > 0, p > 0);
    let (ilq, ilz) = (compq != OrthAccum::None, compz != OrthAccum::None);
    if a.ncols() != n {
        return Err(Error::IllegalArgument("A"));
    }
    if ihi > n || ilo > ihi || (n > 0 && ilo == ihi) {
        return Err(Error::IllegalArgument(if ihi > n { "IHI" } else { "ILO" }));
    }
    if e.nrows() != n || e.ncols() != n {
        return Err(Error::IllegalArgument("E"));
    }
    if withb && b.nrows() != n {
        return Err(Error::IllegalArgument("B"));
    }
    if withc && c.ncols() != n {
        return Err(Error::IllegalArgument("C"));
    }
    if ilq && (q.nrows() != n || q.ncols() != n) {
        return Err(Error::IllegalArgument("Q"));
    }
    if ilz && (z.nrows() != n || z.ncols() != n) {
        return Err(Error::IllegalArgument("Z"));
    }
    if compq == OrthAccum::Init {
        dlaset(Part::Full, 0.0, 1.0, q.as_mut());
    }
    if compz == OrthAccum::Init {
        dlaset(Part::Full, 0.0, 1.0, z.as_mut());
    }
    if n <= 1 {
        return Ok(());
    }
    let jrow = ihi - ilo;
    let jcol = n - ilo;
    if jobe == EForm::General {
        let mut eb = e.as_mut().submatrix_mut(ilo, ilo, jrow, jcol);
        let tau = dgeqrf(eb.as_mut());
        let eb = eb.as_ref();
        dormqr(Side::Left, Trans::Yes, eb, &tau, a.as_mut().submatrix_mut(ilo, ilo, jrow, jcol));
        if withb {
            dormqr(Side::Left, Trans::Yes, eb, &tau, b.as_mut().subrows_mut(ilo, jrow));
        }
        if ilq {
            let eq = eb.subcols(0, jrow);
            dormqr(Side::Right, Trans::No, eq, &tau, q.as_mut().subcols_mut(ilo, jrow));
        }
    }
    for j in 0..jrow {
        for i in j + 1..jrow {
            e[(ilo + i, ilo + j)] = 0.0;
        }
    }
    for jc in ilo..ihi.saturating_sub(2) {
        for r in (jc + 2..ihi).rev() {
            let (cs, s, rr) = dlartg(a[(r - 1, jc)], a[(r, jc)]);
            a[(r - 1, jc)] = rr;
            a[(r, jc)] = 0.0;
            rot_rows(a.as_mut(), r - 1, jc + 1, cs, s);
            rot_rows(e.as_mut(), r - 1, r - 1, cs, s);
            if withb {
                rot_rows(b.as_mut(), r - 1, 0, cs, s);
            }
            if ilq {
                let (left, right) = q.as_mut().split_at_col_mut(r);
                drot(left.col_mut(r - 1), right.col_mut(0), cs, s);
            }
            let (cs, s, rr) = dlartg(e[(r, r)], e[(r, r - 1)]);
            e[(r, r)] = rr;
            e[(r, r - 1)] = 0.0;
            rot_cols(a.as_mut(), r - 1, ihi, cs, s);
            rot_cols(e.as_mut(), r - 1, r, cs, s);
            if withc {
                rot_cols(c.as_mut(), r - 1, p, cs, s);
            }
            if ilz {
                rot_cols(z.as_mut(), r - 1, n, cs, s);
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::{mat, Mat};

    fn run(jobe: EForm, ilo: usize, ihi: usize, a0: &Mat<f64>, e0: &Mat<f64>) {
        let n = a0.nrows();
        let b0 = Mat::<f64>::from_fn(n, 2, |i, j| (i + 2 * j) as f64 - 1.5);
        let c0 = Mat::<f64>::from_fn(1, n, |_, j| 1.0 + j as f64);
        let (mut a, mut e, mut b, mut c) = (a0.clone(), e0.clone(), b0.clone(), c0.clone());
        let mut q = Mat::<f64>::zeros(n, n);
        let mut z = Mat::<f64>::zeros(n, n);
        tg01bd(jobe, OrthAccum::Init, OrthAccum::Init, ilo, ihi, a.as_mut(), e.as_mut(), b.as_mut(), c.as_mut(), q.as_mut(), z.as_mut()).unwrap();
        assert!((&q * &a * z.transpose() - a0).norm_max() < 1e-12);
        assert!((&q * &e * z.transpose() - e0).norm_max() < 1e-12);
        assert!((&q * &b - &b0).norm_max() < 1e-12);
        assert!((&c0 * &z - &c).norm_max() < 1e-12);
        for j in 0..n {
            for i in j + 1..n {
                assert_eq!(e[(i, j)], 0.0);
                if i > j + 1 {
                    assert_eq!(a[(i, j)], 0.0);
                }
            }
        }
    }

    #[test]
    fn reduces_to_hessenberg_triangular() {
        let a0 = mat![[1.0, 2.0, 0.5, 4.0], [3.0, -1.0, 2.0, 1.0], [0.0, 1.0, 1.0, -2.0], [2.0, 5.0, -3.0, 1.0]];
        let e0 = mat![[2.0, 1.0, 0.0, 1.0], [1.0, 3.0, 1.0, 0.0], [4.0, 0.0, 1.0, 2.0], [1.0, 1.0, 1.0, 1.0]];
        run(EForm::General, 0, 4, &a0, &e0);
        let et = Mat::<f64>::from_fn(4, 4, |i, j| if i <= j { e0[(i, j)] } else { 0.0 });
        run(EForm::Upper, 0, 4, &a0, &et);
        // Already triangular outside rows/columns 1..3.
        let mut a1 = a0.clone();
        for j in 0..4 {
            for i in j + 1..4 {
                if j == 0 || i == 3 {
                    a1[(i, j)] = 0.0;
                }
            }
        }
        run(EForm::General, 1, 3, &a1, &et);
        let mut a = a0.clone();
        let mut e = e0.clone();
        let mut x = Mat::<f64>::zeros(4, 0);
        let mut y = Mat::<f64>::zeros(0, 4);
        let mut q = Mat::<f64>::zeros(0, 0);
        let mut z = Mat::<f64>::zeros(0, 0);
        assert!(tg01bd(EForm::General, OrthAccum::None, OrthAccum::None, 2, 1, a.as_mut(), e.as_mut(), x.as_mut(), y.as_mut(), q.as_mut(), z.as_mut()).is_err());
    }
}
