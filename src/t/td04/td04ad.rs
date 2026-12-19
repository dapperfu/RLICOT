//! TD04AD: minimal state-space realization of a transfer matrix given over common denominators (SSS-TD04AD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::a::ag08::Equil;
use crate::error::{Error, Result};
use crate::t::tb01::{tb01pd, tb01xd, JobD, Tb01pdJob};
use crate::t::td03::{td03ay, RowCol};
use faer::{Mat, MatRef};

/// Minimal realization returned by [`td04ad`].
#[derive(Debug, Clone, PartialEq)]
pub struct Td04ad {
    /// Order of the minimal realization.
    pub nr: usize,
    /// `nr x nr` upper block Hessenberg state matrix.
    pub a: Mat<f64>,
    /// `nr x m` input matrix.
    pub b: Mat<f64>,
    /// `p x nr` output matrix.
    pub c: Mat<f64>,
    /// `p x m` feedthrough matrix.
    pub d: Mat<f64>,
    /// Fortran IWORK(1:N): orders of the diagonal blocks of A, followed by zeros.
    pub blocks: Vec<usize>,
}

/// Purpose: Port of SLICOT TD04AD. Find a minimal state-space realization of the
/// proper `p x m` transfer matrix T(s) given as rows (columns) over common denominators.
/// Rationale: Same steps as the Fortran: TD03AY on T(s) (or T'(s)), TB01PD('Minimal',
/// 'Scale'), and for `Columns` TB01XD to dualize back.
/// Assumptions: `index` has `p` (`Rows`) or `m` (`Columns`) entries; `dcoeff` is
/// `porm x kdcoef` with `kdcoef >= max(index) + 1`; `ucoeff[k]` is the `p x m`
/// Fortran `UCOEFF(.,.,k+1)`, at least `kdcoef` of them. The input is not modified.
/// Constraints: `Computation{info: i}` when TD03AY finds a too small leading
/// coefficient of row `i` of D(s). For `Columns` with minimal order 0 the Fortran
/// calls TB01XD with KL = -1, which rejects it and leaves D untransposed; this port
/// returns the transposed `p x m` D.
/// Reference: Req: SSS-TD04AD, plans/20261218_173616_complete-slicot-port.md
pub fn td04ad(rowcol: RowCol, m: usize, p: usize, index: &[usize], dcoeff: MatRef<'_, f64>, ucoeff: &[Mat<f64>], tol: f64) -> Result<Td04ad> {
    let rows = rowcol == RowCol::Rows;
    let (pwork, mwork) = if rows { (p, m) } else { (m, p) };
    if index.len() != pwork {
        return Err(Error::IllegalArgument("INDEX"));
    }
    let n: usize = index.iter().sum();
    let kdcoef = index.iter().copied().max().unwrap_or(0) + 1;
    if dcoeff.nrows() != pwork || dcoeff.ncols() < kdcoef {
        return Err(Error::IllegalArgument("DCOEFF"));
    }
    if ucoeff.len() < kdcoef || ucoeff.iter().any(|u| u.nrows() != p || u.ncols() != m) {
        return Err(Error::IllegalArgument("UCOEFF"));
    }
    if n.max(m).max(p) == 0 {
        return Ok(Td04ad { nr: 0, a: Mat::zeros(0, 0), b: Mat::zeros(0, m), c: Mat::zeros(p, 0), d: Mat::zeros(p, m), blocks: Vec::new() });
    }
    let uw: Vec<Mat<f64>> = if rows {
        ucoeff[..kdcoef].to_vec()
    } else {
        ucoeff[..kdcoef].iter().map(|u| u.transpose().to_owned()).collect()
    };
    let ay = td03ay(index, dcoeff.submatrix(0, 0, pwork, kdcoef), &uw)?;
    let mut a = ay.a;
    let mx = m.max(p);
    let mut b = Mat::<f64>::zeros(n, mx);
    let mut c = Mat::<f64>::zeros(mx, n);
    let mut d = Mat::<f64>::zeros(mx, mx);
    b.as_mut().submatrix_mut(0, 0, n, mwork).copy_from(&ay.b);
    c.as_mut().submatrix_mut(0, 0, pwork, n).copy_from(&ay.c);
    d.as_mut().submatrix_mut(0, 0, pwork, mwork).copy_from(&ay.d);
    let r = tb01pd(Tb01pdJob::Minimal, Equil::Scale, mwork, pwork, a.as_mut(), b.as_mut(), c.as_mut(), tol)?;
    let nr = r.nr;
    if !rows {
        let iw = |k: usize| r.blocks.get(k).copied().unwrap_or(0);
        let kl = if nr == 0 { 0 } else { (iw(0) + iw(1)).saturating_sub(1).min(nr - 1) };
        tb01xd(
            JobD::WithD,
            mwork,
            pwork,
            kl,
            nr.saturating_sub(1),
            a.as_mut().submatrix_mut(0, 0, nr, nr),
            b.as_mut().submatrix_mut(0, 0, nr, mx),
            c.as_mut().submatrix_mut(0, 0, mx, nr),
            d.as_mut(),
        )?;
    }
    Ok(Td04ad {
        nr,
        a: a.as_ref().submatrix(0, 0, nr, nr).to_owned(),
        b: b.as_ref().submatrix(0, 0, nr, m).to_owned(),
        c: c.as_ref().submatrix(0, 0, p, nr).to_owned(),
        d: d.as_ref().submatrix(0, 0, p, m).to_owned(),
        blocks: r.blocks,
    })
}
