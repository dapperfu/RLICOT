//! TG01FD: orthogonal reduction of a descriptor system to SVD-like coordinate form (SSS-TG01FD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::aux::{dlaset, EPS};
use crate::la::dlarfg::dlarfg;
use crate::la::dlatzm::dlatzm;
use crate::la::dormqr::dormqr;
use crate::m::mb03::mb03oy;
use crate::t::tg01::OrthAccum;
use crate::types::{Part, Side, Trans};
use faer::{Col, Mat, MatMut};

/// Reduction of A22 in [`tg01fd`] (Fortran JOBA).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JobA22 {
    /// 'N': do not reduce A22.
    None,
    /// 'R': reduce A22 to SVD-like upper triangular form `[Ar 0; 0 0]`.
    Reduce,
    /// 'T': reduce A22 to upper trapezoidal form `[Ar X; 0 0]`.
    Trapezoidal,
}

/// Ranks returned by [`tg01fd`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Tg01fd {
    /// RANKE: estimated rank of E, the order of Er.
    pub ranke: usize,
    /// RNKA22: estimated rank of A22 (order of Ar); `None` for [`JobA22::None`].
    pub rnka22: Option<usize>,
}

/// Permute columns `c0..c0+jpvt.len()` of rows `0..rows` of `x` so that new
/// column `c0+i` is old column `c0+jpvt[i]`.
fn permute_cols(mut x: MatMut<'_, f64>, rows: usize, c0: usize, jpvt: &[usize]) {
    let old = Mat::from_fn(rows, jpvt.len(), |i, j| x[(i, c0 + j)]);
    for (j, &k) in jpvt.iter().enumerate() {
        for i in 0..rows {
            x[(i, c0 + j)] = old[(i, k)];
        }
    }
}

/// Apply `Y'` from the right to columns `kk` and `ir..` of `x` (first `rows`
/// rows), where `Y` is the reflector with vector `[1; v]`, as DLATZM does.
fn apply_right(x: MatMut<'_, f64>, rows: usize, kk: usize, ir: usize, v: &Col<f64>, tau: f64) {
    if rows == 0 {
        return;
    }
    let nc = v.nrows();
    let (left, right) = x.subrows_mut(0, rows).split_at_col_mut(ir);
    dlatzm(Side::Right, v.as_ref(), tau, left.subcols_mut(kk, 1), right.subcols_mut(0, nc));
}

/// TG01FD: compute orthogonal `Q`, `Z` such that `Q'(A - lambda E)Z` has
/// `Q'EZ = [Er 0; 0 0]` with `Er` (RANKE x RANKE) upper triangular and
/// invertible; with `joba` = Reduce/Trapezoidal, A22 is further reduced to
/// `[Ar X; 0 0]` (X = 0 for Reduce). `a`, `e` are L x N, `b` is L x M
/// (`b <- Q'b`), `c` is P x N (`c <- cZ`). `q` (L x L) and `z` (N x N) are
/// set or updated according to `compq`/`compz` and not referenced for
/// [`OrthAccum::None`]. `tol < 1` is the rank tolerance (`<= 0`: `L*N*EPS`).
///
/// Purpose: SVD-like coordinate form used by the descriptor-system routines.
/// Rationale: rank-revealing QR (MB03OY) plus RQ-like Householder sweeps, as in the Fortran.
/// Reference: Req: SSS-TG01FD, plans/20261218_173616_complete-slicot-port.md
#[allow(clippy::too_many_arguments)]
pub fn tg01fd(
    compq: OrthAccum,
    compz: OrthAccum,
    joba: JobA22,
    mut a: MatMut<'_, f64>,
    mut e: MatMut<'_, f64>,
    mut b: MatMut<'_, f64>,
    mut c: MatMut<'_, f64>,
    mut q: MatMut<'_, f64>,
    mut z: MatMut<'_, f64>,
    tol: f64,
) -> Result<Tg01fd> {
    let (l, n, m, p) = (a.nrows(), a.ncols(), b.ncols(), c.nrows());
    let ilq = compq != OrthAccum::None;
    let ilz = compz != OrthAccum::None;
    let red = joba != JobA22::None;
    if e.nrows() != l || e.ncols() != n {
        return Err(Error::IllegalArgument("E"));
    }
    if m > 0 && b.nrows() != l {
        return Err(Error::IllegalArgument("B"));
    }
    if c.ncols() != n {
        return Err(Error::IllegalArgument("C"));
    }
    if ilq && (q.nrows() != l || q.ncols() != l) {
        return Err(Error::IllegalArgument("Q"));
    }
    if ilz && (z.nrows() != n || z.ncols() != n) {
        return Err(Error::IllegalArgument("Z"));
    }
    if tol >= 1.0 {
        return Err(Error::IllegalArgument("TOL"));
    }
    if compq == OrthAccum::Init {
        dlaset(Part::Full, 0.0, 1.0, q.as_mut());
    }
    if compz == OrthAccum::Init {
        dlaset(Part::Full, 0.0, 1.0, z.as_mut());
    }
    let mut out = Tg01fd { ranke: 0, rnka22: if red { Some(0) } else { None } };
    if l == 0 || n == 0 {
        return Ok(out);
    }
    let toldef = if tol > 0.0 { tol } else { (l * n) as f64 * EPS };
    let svlmax = e.as_ref().norm_l2().max(a.as_ref().norm_l2());

    // E P = Qr [E11 E12; 0 E22] with rank determination.
    let rq = mb03oy(e.as_mut(), toldef, svlmax)?;
    let ranke = rq.rank;
    out.ranke = ranke;
    if ranke > 0 {
        let tau = &rq.tau[..ranke];
        dormqr(Side::Left, Trans::Yes, e.as_ref(), tau, a.as_mut());
        if m > 0 {
            dormqr(Side::Left, Trans::Yes, e.as_ref(), tau, b.as_mut());
        }
        if ilq {
            dormqr(Side::Right, Trans::No, e.as_ref(), tau, q.as_mut());
        }
        for j in 0..ranke {
            for i in j + 1..l {
                e[(i, j)] = 0.0;
            }
        }
        permute_cols(a.as_mut(), l, 0, &rq.jpvt);
        permute_cols(c.as_mut(), p, 0, &rq.jpvt);
        if ilz {
            permute_cols(z.as_mut(), n, 0, &rq.jpvt);
        }
        // [E11 E12] = [Er 0] Y; apply Y' from the right.
        if ranke < n {
            let lh = n - ranke + 1;
            let ir1 = ranke;
            for k in (0..ranke).rev() {
                let mut alpha = e[(k, k)];
                let t = dlarfg(&mut alpha, e.as_mut().row_mut(k).subcols_mut(ir1, lh - 1).transpose_mut());
                e[(k, k)] = alpha;
                let v = Col::from_fn(lh - 1, |j| e[(k, ir1 + j)]);
                apply_right(e.as_mut(), k, k, ir1, &v, t);
                apply_right(a.as_mut(), l, k, ir1, &v, t);
                apply_right(c.as_mut(), p, k, ir1, &v, t);
                if ilz {
                    apply_right(z.as_mut(), n, k, ir1, &v, t);
                }
            }
            dlaset(Part::Full, 0.0, 0.0, e.as_mut().subcols_mut(ir1, lh - 1));
        }
    } else {
        dlaset(Part::Full, 0.0, 0.0, e.as_mut());
    }

    if !red {
        return Ok(out);
    }
    let (la22, na22) = (l - ranke, n - ranke);
    if la22.min(na22) == 0 {
        return Ok(out);
    }
    let ir1 = ranke;
    let rq2 = mb03oy(a.as_mut().submatrix_mut(ir1, ir1, la22, na22), toldef, svlmax)?;
    let rnka22 = rq2.rank;
    out.rnka22 = Some(rnka22);
    if rnka22 == 0 {
        dlaset(Part::Full, 0.0, 0.0, a.as_mut().submatrix_mut(ir1, ir1, la22, na22));
        return Ok(out);
    }
    let tau = &rq2.tau[..rnka22];
    let refl = a.as_ref().submatrix(ir1, ir1, la22, rnka22).to_owned();
    dormqr(Side::Left, Trans::Yes, refl.as_ref(), tau, a.as_mut().submatrix_mut(ir1, 0, la22, ranke));
    if m > 0 {
        dormqr(Side::Left, Trans::Yes, refl.as_ref(), tau, b.as_mut().subrows_mut(ir1, la22));
    }
    if ilq {
        dormqr(Side::Right, Trans::No, refl.as_ref(), tau, q.as_mut().subcols_mut(ir1, la22));
    }
    for j in 0..rnka22 {
        for i in j + 1..la22 {
            a[(ir1 + i, ir1 + j)] = 0.0;
        }
    }
    permute_cols(a.as_mut(), ranke, ranke, &rq2.jpvt);
    permute_cols(c.as_mut(), p, ranke, &rq2.jpvt);
    if ilz {
        permute_cols(z.as_mut(), n, ranke, &rq2.jpvt);
    }
    if joba == JobA22::Reduce && rnka22 < na22 {
        let lh = na22 - rnka22 + 1;
        let ire1 = ranke + rnka22;
        for k in (0..rnka22).rev() {
            let kk = ranke + k;
            let mut alpha = a[(kk, kk)];
            let t = dlarfg(&mut alpha, a.as_mut().row_mut(kk).subcols_mut(ire1, lh - 1).transpose_mut());
            a[(kk, kk)] = alpha;
            let v = Col::from_fn(lh - 1, |j| a[(kk, ire1 + j)]);
            apply_right(a.as_mut(), kk, kk, ire1, &v, t);
            apply_right(c.as_mut(), p, kk, ire1, &v, t);
            if ilz {
                apply_right(z.as_mut(), n, kk, ire1, &v, t);
            }
        }
        dlaset(Part::Full, 0.0, 0.0, a.as_mut().submatrix_mut(ir1, ire1, la22, lh - 1));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::mat;

    #[test]
    fn reduces_consistently() {
        let a0 = mat![[1.0, 2.0, 0.5], [3.0, -1.0, 2.0], [0.0, 1.0, 1.0]];
        let e0 = mat![[1.0, 2.0, 3.0], [2.0, 4.0, 6.0], [1.0, 0.0, 1.0]];
        let b0 = mat![[1.0], [0.0], [2.0]];
        let c0 = mat![[1.0, 1.0, 0.0]];
        let (mut a, mut e, mut b, mut c) = (a0.clone(), e0.clone(), b0.clone(), c0.clone());
        let mut q = Mat::<f64>::zeros(3, 3);
        let mut z = Mat::<f64>::zeros(3, 3);
        let r = tg01fd(
            OrthAccum::Init, OrthAccum::Init, JobA22::Reduce,
            a.as_mut(), e.as_mut(), b.as_mut(), c.as_mut(), q.as_mut(), z.as_mut(), 0.0,
        )
        .unwrap();
        assert_eq!(r.ranke, 2);
        assert_eq!(r.rnka22, Some(1));
        assert!((q.transpose() * &a0 * &z - &a).norm_max() < 1e-12);
        assert!((q.transpose() * &e0 * &z - &e).norm_max() < 1e-12);
        assert!((q.transpose() * &b0 - &b).norm_max() < 1e-12);
        assert!((&c0 * &z - &c).norm_max() < 1e-12);
        assert_eq!(e[(2, 2)], 0.0);
        assert_eq!(e[(0, 2)], 0.0);
        assert!(tg01fd(
            OrthAccum::None, OrthAccum::None, JobA22::None,
            a.as_mut(), e.as_mut(), b.as_mut(), c.as_mut(), q.as_mut(), z.as_mut(), 1.0,
        )
        .is_err());
    }
}
