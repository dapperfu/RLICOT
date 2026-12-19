//! TB04BD: transfer matrix of a state-space system as ratios of polynomials (SSS-TB04BD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use super::tb04bv::PolyOrder;
use super::tb04bx::tb04bx;
use crate::a::ag08::Equil;
use crate::error::{Error, Result};
use crate::la::aux::EPS;
use crate::la::dhseqr::dhseqr_eig;
use crate::la::dlange::{dlange, Norm};
use crate::m::mc01::{mc01pd, mc01py};
use crate::t::tb01::{tb01id, tb01zd, BalanceJob, JobZ};
use faer::{Col, Mat, MatMut, MatRef};

/// Poles, zeros and gain of one SISO element `(i, j)`, as TB04BD/TB04CD compute them.
pub(crate) struct SisoPzg {
    pub pr: Vec<f64>,
    pub pi: Vec<f64>,
    pub zr: Vec<f64>,
    pub zi: Vec<f64>,
    /// `D(i,j)` when it is nonzero, else the TB04BX gain.
    pub gain: f64,
    /// Order of the minimal SISO realization (number of poles).
    pub ip: usize,
}

/// Purpose: The loop body shared by TB04BD and TB04CD: for every input `j` remove the
/// uncontrollable part (TB01ZD), then for every output `i` the unobservable part of the
/// dual, and find poles, zeros and gain of the minimal SISO realization.
/// Rationale: The two Fortran routines run the same steps and differ only in what they
/// store; one copy keeps them in step. `visit(i, j, None)` reports a null element.
/// Assumptions: `a`, `b`, `c` are already balanced if requested; `b` column `j` is
/// overwritten by TB01ZD, as in the Fortran.
/// Constraints: `Computation{info:2}` when DHSEQR fails on the poles, `info:1` on the zeros.
/// Reference: Req: SSS-TB04BD, plans/20261218_173616_complete-slicot-port.md
/// Reference: Req: SSS-TB04CD, plans/20261218_173616_complete-slicot-port.md
pub(crate) fn siso_sweep(
    a: MatRef<'_, f64>,
    mut b: MatMut<'_, f64>,
    c: MatRef<'_, f64>,
    d: Option<MatRef<'_, f64>>,
    tol: f64,
    anorm: f64,
    mut visit: impl FnMut(usize, usize, Option<SisoPzg>) -> Result<()>,
) -> Result<()> {
    let n = a.nrows();
    let (m, p) = (b.ncols(), c.nrows());
    let epsn = n as f64 * EPS;
    let mut dij = 0.0;
    for j in 0..m {
        let mut ia = a.to_owned();
        let mut ic = c.to_owned();
        let mut bj = Col::from_fn(n, |r| b[(r, j)]);
        let ncont = tb01zd(JobZ::None, ia.as_mut(), bj.as_mut(), ic.as_mut(), tol)?.ncont;
        for r in 0..n {
            b[(r, j)] = bj[r];
        }
        for i in 0..p {
            if let Some(d) = d {
                dij = d[(i, j)];
            }
            if ncont == 0 {
                visit(i, j, None)?;
                continue;
            }
            let mut iac = ia.as_ref().submatrix(0, 0, ncont, ncont).transpose().to_owned();
            let mut ib = Mat::from_fn(1, ncont, |_, r| bj[r]);
            let mut icc = Col::from_fn(ncont, |r| ic[(i, r)]);
            let ip = tb01zd(JobZ::None, iac.as_mut(), icc.as_mut(), ib.as_mut(), tol)?.ncont;
            if ip == 0 {
                visit(i, j, None)?;
                continue;
            }
            let mut ias = iac.as_ref().submatrix(0, 0, ip, ip).to_owned();
            let mut h = ias.clone();
            let (mut pr, mut pi) = (vec![0.0; ip], vec![0.0; ip]);
            if dhseqr_eig(h.as_mut(), &mut pr, &mut pi) != 0 {
                return Err(Error::Computation { info: 2, reason: "the QR algorithm failed computing the poles" });
            }
            let dijnz = d.is_some() && dij != 0.0;
            let fndeig = dijnz || ip > 1;
            let mut iz = 0;
            let mut zh = Mat::<f64>::zeros(0, 0);
            if dijnz {
                iz = ip;
                zh = ias.clone();
                let f = -icc[0] / dij;
                for q in 0..iz {
                    zh[(0, q)] += f * ib[(0, q)];
                }
            } else if fndeig {
                let toldef = if tol <= 0.0 {
                    let bn = dlange(Norm::Frobenius, ib.as_ref().submatrix(0, 0, 1, ip).transpose());
                    epsn * anorm.max(bn)
                } else {
                    tol
                };
                if let Some(im) = (1..ip).find(|&im| ib[(0, im - 1)].abs() > toldef) {
                    iz = ip - im;
                    zh = ias.as_ref().submatrix(im, im, iz, iz).to_owned();
                    let f = -ias[(im, im - 1)] / ib[(0, im - 1)];
                    for q in 0..iz {
                        zh[(0, q)] += f * ib[(0, im + q)];
                    }
                }
            }
            let (mut zr, mut zi) = (vec![0.0; iz], vec![0.0; iz]);
            if fndeig && dhseqr_eig(zh.as_mut(), &mut zr, &mut zi) != 0 {
                return Err(Error::Computation { info: 1, reason: "the QR algorithm failed computing the zeros" });
            }
            let gain = if dijnz {
                dij
            } else {
                let mut bv: Vec<f64> = icc.iter().copied().collect();
                let cv: Vec<f64> = (0..ncont).map(|q| ib[(0, q)]).collect();
                tb04bx(ias.as_mut(), &mut bv, &cv, dij, &pr, &pi, &zr, &zi)?
            };
            visit(i, j, Some(SisoPzg { pr, pi, zr, zi, gain, ip }))?;
        }
    }
    Ok(())
}

/// Result of [`tb04bd`]. Element `(i, j)` is at index `j*p + i` of the degree
/// vectors and at `(j*p + i)*md ..` of the coefficient vectors, as the Fortran.
#[derive(Debug, Clone, PartialEq)]
pub struct Tb04bd {
    /// Numerator degrees.
    pub ign: Vec<usize>,
    /// Denominator degrees.
    pub igd: Vec<usize>,
    /// Numerator coefficients (`p*m*md`, zeros beyond each degree).
    pub gn: Vec<f64>,
    /// Monic denominator coefficients (`p*m*md`, zeros beyond each degree).
    pub gd: Vec<f64>,
}

/// Purpose: Port of SLICOT TB04BD. Transfer matrix `G(i,j) = GN(i,j)/GD(i,j)` of
/// `(A, B, C, D)`, from the poles, zeros and gain of each minimal SISO element.
/// Rationale: Same steps as the Fortran (TB01ID, TB01ZD twice, DHSEQR, TB04BX, MC01PD/MC01PY).
/// Assumptions: `a` `n x n`, `b` `n x m`, `c` `p x n`, `d` `p x m` (`None` is JOBD = 'Z').
/// On exit `a`, `b`, `c` hold the balanced matrices (when `equil` is Scale) and each
/// column of `b` its TB01ZD transform, as the Fortran leaves them.
/// Constraints: `md >= 1`; a degree that does not fit in `md` coefficients is an
/// IllegalArgument("MD") (the Fortran would write past the element). `tol <= 0` uses defaults.
/// Reference: Req: SSS-TB04BD, plans/20261218_173616_complete-slicot-port.md
#[allow(clippy::too_many_arguments)]
pub fn tb04bd(
    order: PolyOrder,
    equil: Equil,
    md: usize,
    mut a: MatMut<'_, f64>,
    mut b: MatMut<'_, f64>,
    mut c: MatMut<'_, f64>,
    d: Option<MatRef<'_, f64>>,
    tol: f64,
) -> Result<Tb04bd> {
    let n = a.nrows();
    let (m, p) = (b.ncols(), c.nrows());
    if md < 1 {
        return Err(Error::IllegalArgument("MD"));
    }
    if a.ncols() != n {
        return Err(Error::IllegalArgument("A"));
    }
    if b.nrows() != n {
        return Err(Error::IllegalArgument("B"));
    }
    if c.ncols() != n {
        return Err(Error::IllegalArgument("C"));
    }
    if let Some(d) = d {
        if d.nrows() != p || d.ncols() != m {
            return Err(Error::IllegalArgument("D"));
        }
    }
    let mut out = Tb04bd { ign: vec![0; p * m], igd: vec![0; p * m], gn: vec![0.0; p * m * md], gd: vec![0.0; p * m * md] };
    let null = |out: &mut Tb04bd, i: usize, j: usize| {
        let k = (j * p + i) * md;
        out.gn[k] = d.map_or(0.0, |d| d[(i, j)]);
        out.gd[k] = 1.0;
    };
    if n.min(p).min(m) == 0 {
        for j in 0..m {
            for i in 0..p {
                null(&mut out, i, j);
            }
        }
        return Ok(out);
    }
    let anorm = dlange(Norm::Frobenius, a.as_ref());
    if equil == Equil::Scale {
        tb01id(BalanceJob::All, 100.0, a.as_mut(), b.as_mut(), c.as_mut())?;
    }
    let ascend = order == PolyOrder::Increasing;
    siso_sweep(a.as_ref(), b.as_mut(), c.as_ref(), d, tol, anorm, |i, j, e| {
        let Some(e) = e else {
            null(&mut out, i, j);
            return Ok(());
        };
        let (iz, ip) = (e.zr.len(), e.ip);
        if ip >= md {
            return Err(Error::IllegalArgument("MD"));
        }
        let k = (j * p + i) * md;
        let num = if ascend { mc01pd(&e.zr, &e.zi)? } else { mc01py(&e.zr, &e.zi)? };
        for (q, v) in num.iter().take(iz + 1).enumerate() {
            out.gn[k + q] = v * e.gain;
        }
        let den = if ascend { mc01pd(&e.pr, &e.pi)? } else { mc01py(&e.pr, &e.pi)? };
        out.gd[k..k + ip + 1].copy_from_slice(&den[..ip + 1]);
        out.ign[j * p + i] = iz;
        out.igd[j * p + i] = ip;
        Ok(())
    })?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn second_order_siso() {
        // G(s) = (s + 4) / (s^2 + 3 s + 2) in controllable canonical form.
        let mut a = faer::mat![[0.0, 1.0], [-2.0, -3.0]];
        let mut b = faer::mat![[0.0], [1.0]];
        let mut c = faer::mat![[4.0, 1.0]];
        let r = tb04bd(PolyOrder::Decreasing, Equil::NoScale, 3, a.as_mut(), b.as_mut(), c.as_mut(), None, 0.0).unwrap();
        assert_eq!((r.ign[0], r.igd[0]), (1, 2));
        for (x, e) in r.gn[..2].iter().zip([1.0, 4.0]) {
            assert!((x - e).abs() < 1e-10, "{x} {e}");
        }
        for (x, e) in r.gd.iter().zip([1.0, 3.0, 2.0]) {
            assert!((x - e).abs() < 1e-10, "{x} {e}");
        }
    }

    #[test]
    fn bad_md() {
        let mut a = Mat::<f64>::zeros(1, 1);
        let mut b = Mat::<f64>::zeros(1, 1);
        let mut c = Mat::<f64>::zeros(1, 1);
        let r = tb04bd(PolyOrder::Increasing, Equil::NoScale, 0, a.as_mut(), b.as_mut(), c.as_mut(), None, 0.0);
        assert_eq!(r, Err(Error::IllegalArgument("MD")));
    }
}
