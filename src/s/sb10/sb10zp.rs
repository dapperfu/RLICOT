//! SB10ZP: make a SISO system minimum phase and stable (SSS-SB10ZP).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::a::ab04::ab04md;
use crate::a::ab07::ab07nd;
use crate::error::{Error, Result};
use crate::la::dgeev::dgeev_eig;
use crate::m::mc01::mc01pd;
use crate::t::td03::RowCol;
use crate::t::td04::td04ad;
use crate::types::Dico;
use faer::{Mat, MatRef};

/// Transformed system returned by [`sb10zp`]; its order `a.nrows()` may be
/// smaller than the input order (minimal realization).
#[derive(Debug, Clone)]
pub struct Sb10zp {
    /// State matrix A (nr-by-nr).
    pub a: Mat<f64>,
    /// Input vector B (nr-by-1).
    pub b: Mat<f64>,
    /// Output vector C (1-by-nr).
    pub c: Mat<f64>,
    /// Feedthrough D.
    pub d: f64,
}

/// Purpose: Port of SLICOT SB10ZP: transform the SISO system `(a, b, c, d)`
/// (continuous or discrete per `discfl`) into a stable, minimum-phase one with the
/// same `|G(jw)|`: poles and zeros with positive real part (of the continuous-time
/// equivalent) are mirrored into the left half plane.
/// Rationale: Same steps as the Fortran: AB04MD (discrete systems), DGEEV of A and of
/// the inverse system (AB07ND), MC01PD for the polynomials, TD04AD for the minimal
/// realization, scaling by `sqrt|d|`, and AB04MD back.
/// Assumptions: `a` n-by-n, `b` n-by-1, `c` 1-by-n.
/// Constraints: Errors (Fortran INFO) 1/6 bilinear transformation failed, 2/4 eigenvalue
/// failure, 3 `d` singular (AB07ND), 5 TD04AD failed. MC01PD cannot fail on DGEEV
/// output; if it did the Fortran ignores it, this port reports INFO = 5.
/// Reference: Req: SSS-SB10ZP, plans/20261218_173616_complete-slicot-port.md
pub fn sb10zp(discfl: Dico, a: MatRef<'_, f64>, b: MatRef<'_, f64>, c: MatRef<'_, f64>, d: f64) -> Result<Sb10zp> {
    let n = a.nrows();
    if a.ncols() != n {
        return Err(Error::IllegalArgument("A"));
    }
    if b.nrows() != n || b.ncols() != 1 {
        return Err(Error::IllegalArgument("B"));
    }
    if c.nrows() != 1 || c.ncols() != n {
        return Err(Error::IllegalArgument("C"));
    }
    let (mut a, mut b, mut c) = (a.to_owned(), b.to_owned(), c.to_owned());
    let mut dm = Mat::<f64>::from_fn(1, 1, |_, _| d);
    if n == 0 {
        return Ok(Sb10zp { a, b, c, d });
    }
    let err = |info, reason| Error::Computation { info, reason };
    let disc = discfl == Dico::Discrete;
    if disc {
        ab04md(Dico::Discrete, 1.0, 1.0, a.as_mut(), b.as_mut(), c.as_mut(), dm.as_mut())
            .map_err(|_| err(1, "the discrete-to-continuous transformation failed"))?;
    }
    let scald = dm[(0, 0)];
    let scalc = scald.abs().sqrt();
    let scalb = scalc.copysign(scald);
    let (mut rep, imp) = dgeev_eig(a.as_ref()).map_err(|_| err(2, "the poles could not be computed"))?;
    ab07nd(a.as_mut(), b.as_mut(), c.as_mut(), dm.as_mut()).map_err(|_| err(3, "the system is not invertible"))?;
    let (mut rez, imz) = dgeev_eig(a.as_ref()).map_err(|_| err(4, "the zeros could not be computed"))?;
    for i in 0..n {
        if rep[i] > 0.0 {
            rep[i] = -rep[i];
        }
        if rez[i] > 0.0 {
            rez[i] = -rez[i];
        }
    }
    let mc = |re: &[f64], im: &[f64]| mc01pd(re, im).map_err(|_| err(5, "the polynomial could not be formed"));
    let p = mc(&rep, &imp)?;
    let q = mc(&rez, &imz)?;
    // Decreasing powers, as TD04AD reads them.
    let dcoeff = Mat::<f64>::from_fn(1, n + 1, |_, k| p[n - k]);
    let ucoeff: Vec<Mat<f64>> = (0..=n).map(|k| Mat::from_fn(1, 1, |_, _| q[n - k])).collect();
    let t = td04ad(RowCol::Rows, 1, 1, &[n], dcoeff.as_ref(), &ucoeff, -1.0)
        .map_err(|_| err(5, "the minimal realization failed"))?;
    let nr = t.nr;
    let (mut a, mut b, mut c) = (
        t.a.submatrix(0, 0, nr, nr).to_owned(),
        t.b.submatrix(0, 0, nr, 1).to_owned(),
        t.c.submatrix(0, 0, 1, nr).to_owned(),
    );
    if nr > 0 {
        b *= scalb;
        c[(0, nr - 1)] *= scalc;
    }
    dm[(0, 0)] = scald;
    if disc {
        ab04md(Dico::Continuous, 1.0, 1.0, a.as_mut(), b.as_mut(), c.as_mut(), dm.as_mut())
            .map_err(|_| err(6, "the continuous-to-discrete transformation failed"))?;
    }
    Ok(Sb10zp { a, b, c, d: dm[(0, 0)] })
}
