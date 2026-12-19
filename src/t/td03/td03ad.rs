//! TD03AD: relatively prime polynomial matrix representation of a transfer matrix given over common denominators (SSS-TD03AD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use super::td03ay::td03ay;
use crate::a::ab07::ab07md;
use crate::a::ag08::Equil;
use crate::error::{Error, Result};
use crate::t::tb01::{tb01xd, JobD};
use crate::t::tb03::tb03ad;
use crate::t::tc01::{tc01od, Leri};
use faer::{Mat, MatRef};

/// How T(s) is given over common denominators (Fortran ROWCOL).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RowCol {
    /// 'R': rows over common denominators, T(s) = inv(D(s)) U(s).
    Rows,
    /// 'C': columns over common denominators, T(s) = U(s) inv(D(s)).
    Columns,
}

/// Result of [`td03ad`].
#[derive(Debug, Clone, PartialEq)]
pub struct Td03ad {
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
    /// Row (`Left`) or column (`Right`) degrees of P(s). Fortran INDEXP.
    pub indexp: Vec<usize>,
    /// `pcoeff[k]` is Fortran `PCOEFF(.,.,k+1)`, `k < kpcoef = max(indexp) + 1`.
    pub pcoeff: Vec<Mat<f64>>,
    /// `qcoeff[k]` is Fortran `QCOEFF(.,.,k+1)` (`p x m` for `Left`, see Assumptions for `Right`).
    pub qcoeff: Vec<Mat<f64>>,
    /// `vcoeff[k]` is Fortran `VCOEFF(.,.,k+1)` as produced by TB03AD.
    pub vcoeff: Vec<Mat<f64>>,
}

/// Purpose: Port of SLICOT TD03AD. Find a minimal realization and a relatively
/// prime left (`inv(P) Q`) or right (`Q inv(P)`) polynomial matrix representation
/// of the proper `p x m` transfer matrix T(s) given as rows (columns) over common
/// denominators.
/// Rationale: Same steps as the Fortran: TD03AY on T(s) (or T'(s)), AB07MD when
/// exactly one of ROWCOL = 'C', LERI = 'R' holds, TB03AD('Left'), and for `Right`
/// TB01XD plus TC01OD to dualize back.
/// Assumptions: `indexd` has `p` (`Rows`) or `m` (`Columns`) entries; `dcoeff` is
/// `porm x kdcoef` with `kdcoef >= max(indexd) + 1`; `ucoeff[k]` is the `p x m`
/// Fortran `UCOEFF(.,.,k+1)`, at least `kdcoef` of them. The input is not modified
/// (the Fortran transposes it in place and restores it). For `Right` the
/// coefficients are those of the dual left representation transposed by TC01OD.
/// Constraints: `Computation{info: i}` for `i <= porm` when TD03AY finds a too small
/// leading coefficient of row `i` of D(s); `info = pwork + 1` or `pwork + 2` for the
/// TB03AD failures. When the minimal order is 0 and `Right` is requested the Fortran
/// calls TB01XD with KL = -1, which rejects it and leaves D in dual layout; this port
/// returns the transposed `p x m` D.
/// Reference: Req: SSS-TD03AD, plans/20261218_173616_complete-slicot-port.md
#[allow(clippy::too_many_arguments)]
pub fn td03ad(
    rowcol: RowCol,
    leri: Leri,
    equil: Equil,
    m: usize,
    p: usize,
    indexd: &[usize],
    dcoeff: MatRef<'_, f64>,
    ucoeff: &[Mat<f64>],
    tol: f64,
) -> Result<Td03ad> {
    let rows = rowcol == RowCol::Rows;
    let left = leri == Leri::Left;
    let (mut pwork, mut mwork) = if rows { (p, m) } else { (m, p) };
    if indexd.len() != pwork {
        return Err(Error::IllegalArgument("INDEXD"));
    }
    let n: usize = indexd.iter().sum();
    let kdcoef = indexd.iter().copied().max().unwrap_or(0) + 1;
    if dcoeff.nrows() != pwork || dcoeff.ncols() < kdcoef {
        return Err(Error::IllegalArgument("DCOEFF"));
    }
    if ucoeff.len() < kdcoef || ucoeff.iter().any(|u| u.nrows() != p || u.ncols() != m) {
        return Err(Error::IllegalArgument("UCOEFF"));
    }
    if n.max(m).max(p) == 0 {
        return Ok(Td03ad {
            nr: 0,
            a: Mat::zeros(0, 0),
            b: Mat::zeros(0, m),
            c: Mat::zeros(p, 0),
            d: Mat::zeros(p, m),
            indexp: Vec::new(),
            pcoeff: Vec::new(),
            qcoeff: Vec::new(),
            vcoeff: Vec::new(),
        });
    }
    // T(s) by columns: realize T'(s) = inv(D(s)) U'(s).
    let uw: Vec<Mat<f64>> = if rows {
        ucoeff[..kdcoef].to_vec()
    } else {
        ucoeff[..kdcoef].iter().map(|u| u.transpose().to_owned()).collect()
    };
    let ay = td03ay(indexd, dcoeff.submatrix(0, 0, pwork, kdcoef), &uw)?;
    let mut a = ay.a;
    let (mut bs, mut cs, mut ds) = (ay.b, ay.c, ay.d);
    if rows != left {
        let du = ab07md(a.as_mut(), bs.as_ref(), cs.as_ref(), Some(ds.as_ref()))?;
        bs = du.b;
        cs = du.c;
        ds = du.d.expect("AB07MD returns D for JOBD = 'D'");
        std::mem::swap(&mut pwork, &mut mwork);
    }
    // Fortran storage shapes expected by TB03AD and TB01XD.
    let mx = m.max(p);
    let mut b = Mat::<f64>::zeros(n, mx);
    let mut c = Mat::<f64>::zeros(mx, n);
    let mut d = Mat::<f64>::zeros(mx, mx);
    b.as_mut().submatrix_mut(0, 0, n, mwork).copy_from(&bs);
    c.as_mut().submatrix_mut(0, 0, pwork, n).copy_from(&cs);
    d.as_mut().submatrix_mut(0, 0, pwork, mwork).copy_from(&ds);
    let r = match tb03ad(Leri::Left, equil, mwork, pwork, a.as_mut(), b.as_mut(), c.as_mut(), d.as_mut(), tol) {
        Ok(r) => r,
        Err(Error::Computation { info, reason }) => return Err(Error::Computation { info: pwork as i32 + info, reason }),
        Err(e) => return Err(e),
    };
    let nr = r.nr;
    let kpcoef = r.index.iter().copied().max().unwrap_or(0) + 1;
    let mut pcoeff = r.pcoeff;
    let mut qcoeff = r.qcoeff;
    pcoeff.truncate(kpcoef);
    qcoeff.truncate(kpcoef);
    if !left {
        let iw = |k: usize| r.nblk.get(k).copied().unwrap_or(0);
        let kl = if nr == 0 { 0 } else { (iw(0) + if n >= 2 { iw(1) } else { 0 }).saturating_sub(1) };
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
        tc01od(Leri::Left, &mut pcoeff, &mut qcoeff)?;
    }
    Ok(Td03ad {
        nr,
        a: a.as_ref().submatrix(0, 0, nr, nr).to_owned(),
        b: b.as_ref().submatrix(0, 0, nr, m).to_owned(),
        c: c.as_ref().submatrix(0, 0, p, nr).to_owned(),
        d: d.as_ref().submatrix(0, 0, p, m).to_owned(),
        indexp: r.index,
        pcoeff,
        qcoeff,
        vcoeff: r.vcoeff,
    })
}
