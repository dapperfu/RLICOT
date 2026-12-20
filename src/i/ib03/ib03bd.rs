//! IB03BD: Wiener system identification (linear part by subspace methods,
//! static neural network nonlinearity), trust-region Levenberg-Marquardt
//! with structured QR factorizations (SSS-IB03BD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use super::ib03ad::{ib03_check, ib03_init_warn, ib03_linear, ib03_linear_output, Ib03Init, Ib03InitStats, Ib03Whole};
use crate::error::{Error, Result};
use crate::i::ib01::Ib01mdAlg;
use crate::m::mb02::RankCond;
use crate::m::md03::{md03ba, md03bb, md03bd, Md03Cond, Md03Scale, Md03bdOptions, Md03bdProblem, Xinit};
use crate::n::nf01::{nf01be, nf01bf, nf01bp, nf01br_nranks, nf01bs, Nf01brCond};
use faer::{ColMut, ColRef, Mat, MatMut, MatRef};

/// Results of [`ib03bd`].
#[derive(Debug, Clone, PartialEq)]
pub struct Ib03bdOut {
    /// Order of the linear part (estimated when `n` was `None`).
    pub n: usize,
    /// Total function evaluations (IWORK(1)) and Jacobian evaluations (IWORK(2)).
    pub nfev: usize,
    pub njev: usize,
    /// Whole optimization: residual norm, iterations, final Levenberg factor (DWORK(2:4)).
    pub fnorm: f64,
    pub iter: usize,
    pub par: f64,
    /// Initialization step statistics (DWORK(5:8)); `itercg` is 0.
    pub init: Option<Ib03InitStats>,
    /// Reciprocal condition numbers of IB01BD and IB01CD (DWORK(9:)).
    pub rcond: Vec<f64>,
    /// Final permutation of the whole optimization (1-based) and the ranks
    /// of the NF01BR blocks (what the Fortran means to return in IWORK(4:)).
    pub ipvt: Vec<usize>,
    pub ranks: Vec<usize>,
    /// IWARN = k*100 + j*10 + i as documented (negative: user IFLAG).
    pub iwarn: i32,
}

const FACTOR: f64 = 100.0;

/// Single output static network fitted in the initialization
/// (FCN = NF01BE, QRFACT = MD03BA, LMPARM = MD03BB).
struct Ib03bdStatic<'a> {
    nn: usize,
    z: MatRef<'a, f64>,
    y: ColRef<'a, f64>,
}

impl Md03bdProblem for Ib03bdStatic<'_> {
    fn jac_shape(&self, m: usize, n: usize) -> (usize, usize) {
        (m, n)
    }
    fn fcn(&mut self, x: &[f64], e: &mut [f64]) -> Result<i32> {
        nf01be(1, self.nn, self.z, self.y, x, e, MatMut::from_column_major_slice_mut(&mut [], 0, 0))?;
        Ok(0)
    }
    fn jac(&mut self, x: &[f64], e: &[f64], j: MatMut<'_, f64>) -> Result<(i32, usize)> {
        let mut ec = e.to_vec();
        nf01be(2, self.nn, self.z, self.y, x, &mut ec, j)?;
        Ok((0, 0))
    }
    fn qrfact(&mut self, fnorm: f64, mut j: MatMut<'_, f64>, e: &mut [f64], jnorms: &mut [f64], ipvt: &mut [usize]) -> Result<f64> {
        let out = md03ba(fnorm, j.as_ref(), ColMut::from_slice_mut(e))?;
        let n = out.r.ncols();
        j.as_mut().submatrix_mut(0, 0, n, n).copy_from(&out.r);
        jnorms.copy_from_slice(&out.jnorms);
        for (d, s) in ipvt.iter_mut().zip(&out.ipvt) {
            *d = s + 1;
        }
        Ok(out.gnorm)
    }
    fn lmparm(
        &mut self,
        cond: Md03Cond,
        j: MatMut<'_, f64>,
        ipvt: &[usize],
        diag: &[f64],
        qtb: &[f64],
        delta: f64,
        par: &mut f64,
        ranks: &mut Vec<usize>,
        x: &mut [f64],
        rx: &mut [f64],
        tol: f64,
    ) -> Result<()> {
        let n = x.len();
        ranks.resize(1, 0);
        let c = if cond == Md03Cond::Estimate { RankCond::Estimate } else { RankCond::Use(ranks[0]) };
        let ip: Vec<usize> = ipvt.iter().map(|&v| v - 1).collect();
        let r = md03bb(c, j.submatrix_mut(0, 0, n, n), &ip, diag, &qtb[..n], delta, *par, tol)?;
        *par = r.par;
        ranks[0] = r.rank;
        x.copy_from_slice(&r.x);
        rx.copy_from_slice(&r.rx);
        Ok(())
    }
}

impl Md03bdProblem for Ib03Whole<'_> {
    fn jac_shape(&self, m: usize, _n: usize) -> (usize, usize) {
        (m, self.ipar[3] + self.ipar[0])
    }
    fn fcn(&mut self, x: &[f64], e: &mut [f64]) -> Result<i32> {
        nf01bf(1, self.nfun(), x.len(), &self.ipar, self.u, self.y, x, e, MatMut::from_column_major_slice_mut(&mut [], 0, 0))?;
        Ok(0)
    }
    fn jac(&mut self, x: &[f64], e: &[f64], j: MatMut<'_, f64>) -> Result<(i32, usize)> {
        let mut ec = e.to_vec();
        match nf01bf(2, self.nfun(), x.len(), &self.ipar, self.u, self.y, x, &mut ec, j)? {
            crate::n::nf01::Nf01bfOut::Jacobian { nfevl, .. } => Ok((0, nfevl)),
            _ => Err(Error::IllegalArgument("IFLAG")),
        }
    }
    fn qrfact(&mut self, fnorm: f64, mut j: MatMut<'_, f64>, e: &mut [f64], jnorms: &mut [f64], ipvt: &mut [usize]) -> Result<f64> {
        let [st, bn, bsm, bsn, ..] = self.ipar;
        let ipar = [st as i32, bn as i32, bsm as i32, bsn as i32];
        let out = nf01bs(&ipar, fnorm, j.as_ref(), ColMut::from_slice_mut(e))?;
        let (rr, rc) = (out.r.nrows(), out.r.ncols());
        j.as_mut().submatrix_mut(0, 0, rr, rc).copy_from(&out.r);
        jnorms.copy_from_slice(&out.jnorms);
        for (d, s) in ipvt.iter_mut().zip(&out.ipvt) {
            *d = s + 1;
        }
        Ok(out.gnorm)
    }
    fn lmparm(
        &mut self,
        cond: Md03Cond,
        j: MatMut<'_, f64>,
        ipvt: &[usize],
        diag: &[f64],
        qtb: &[f64],
        delta: f64,
        par: &mut f64,
        ranks: &mut Vec<usize>,
        x: &mut [f64],
        rx: &mut [f64],
        tol: f64,
    ) -> Result<()> {
        let [st, bn, _, bsn, ..] = self.ipar;
        let n = x.len();
        ranks.resize(nf01br_nranks(st, bn, bsn), 0);
        let c = if cond == Md03Cond::Estimate { Nf01brCond::Estimate } else { Nf01brCond::Use };
        let nc = if bn > 1 && bsn > 0 { bsn + st } else { n };
        let ip: Vec<usize> = ipvt.iter().map(|&v| v - 1).collect();
        let r = nf01bp(c, st, bn, bsn, j.submatrix_mut(0, 0, n, nc), &ip, diag, &qtb[..n], delta, *par, ranks, tol)?;
        *par = r.par;
        x.copy_from_slice(&r.x);
        rx.copy_from_slice(&r.rx);
        Ok(())
    }
}

/// IB03BD: as [`ib03ad`](super::ib03ad::ib03ad), but the optimizations use
/// MD03BD (SCALE = 'I', COND = 'E', FACTOR = 100, GTOL = TOL = 0) with
/// NF01BE/MD03BA/MD03BB for the initialization and NF01BF/NF01BS/NF01BP
/// for the whole system. `tol1`/`tol2` are FTOL and XTOL of the two steps.
///
/// Errors: IllegalArgument for the Fortran INFO < 0 cases (no workspace
/// errors); Computation with INFO = 100*k for IB01AD/IB01BD/IB01CD failures,
/// 5..7 for TB01VD, 10*i for the initialization and i for the whole
/// MD03BD optimization.
///
/// Purpose: Port of SLICOT IB03BD.
/// Rationale: Same steps as the Fortran; the FCN/QRFACT/LMPARM routines are trait implementations.
/// Assumptions: The Fortran result with a large LDWORK.
/// Constraints: no workspace arguments. The Fortran copies IWORK(1:NX+L) to
/// IWORK(4:) with an overlapping forward loop, which smears IWORK(1:3);
/// the permutation and ranks are returned intact in `ipvt` / `ranks`.
/// Reference: Req: SSS-IB03BD, plans/20261218_173616_complete-slicot-port.md
#[allow(clippy::too_many_arguments)]
pub fn ib03bd(
    init: Ib03Init,
    nobr: usize,
    n: Option<usize>,
    nn: usize,
    itmax1: usize,
    itmax2: usize,
    nprint: usize,
    u: MatRef<'_, f64>,
    y: MatRef<'_, f64>,
    x: &mut [f64],
    tol1: f64,
    tol2: f64,
    seed: [i32; 4],
) -> Result<Ib03bdOut> {
    let d = ib03_check(init, nobr, n, nn, u, y, x)?;
    let (m, l, nsmp, bsn, nths) = (d.m, d.l, d.nsmp, d.bsn, d.nths);
    let mut out = Ib03bdOut {
        n: n.unwrap_or(0),
        nfev: 0,
        njev: 0,
        fnorm: 0.0,
        iter: 0,
        par: 0.0,
        init: None,
        rcond: Vec::new(),
        ipvt: Vec::new(),
        ranks: Vec::new(),
        iwarn: 0,
    };
    let mut z = Mat::<f64>::zeros(nsmp, l);
    if init.linear() {
        let lin = ib03_linear(Ib01mdAlg::FastQr, nobr, n, &d, u, y, x, 4)?;
        out.n = lin.n;
        out.iwarn = lin.iwarn;
        out.rcond = lin.rcond;
        z = lin.z;
    }
    let n = out.n;
    let lths = n * (m + l + 1) + l * m;
    let nx = nths + lths;
    let (mut iw1, mut iw2) = (0, 0);
    if init.nonlinear() {
        if !init.linear() {
            z = ib03_linear_output(n, &d, u, x)?;
        }
        let mut st = Ib03InitStats { fnorm: 0.0, iter: 0, itercg: 0, par: 0.0 };
        let opt = Md03bdOptions { itmax: itmax1, factor: FACTOR, nprint, ftol: tol1, xtol: tol1, gtol: 0.0, tol: 0.0 };
        for i in 0..l {
            let mut prob = Ib03bdStatic { nn, z: z.as_ref(), y: y.col(i) };
            let mut diag = vec![0.0; bsn];
            let r = md03bd(Xinit::Random(seed), Md03Scale::Internal, Md03Cond::Estimate, &mut prob, nsmp, opt, &mut x[i * bsn..(i + 1) * bsn], &mut diag)
                .map_err(|e| match e {
                    Error::Computation { info, reason } => Error::Computation { info: 10 * info, reason },
                    o => o,
                })?;
            if r.iwarn < 0 {
                out.iwarn = r.iwarn;
                out.nfev = iw1 + r.nfev;
                out.njev = iw2 + r.njev;
                out.init = Some(st);
                return Ok(out);
            } else if r.iwarn > 0 {
                out.iwarn = ib03_init_warn(out.iwarn, r.iwarn);
            }
            st.fnorm = st.fnorm.max(r.fnorm);
            st.par = st.par.max(r.par);
            st.iter += r.iter;
            iw1 += r.nfev;
            iw2 += r.njev;
        }
        out.init = Some(st);
    }
    let mut prob = Ib03Whole { ipar: [lths, l, nsmp, bsn, m, n, nn], u, y };
    let opt = Md03bdOptions { itmax: itmax2, factor: FACTOR, nprint, ftol: tol2, xtol: tol2, gtol: 0.0, tol: 0.0 };
    let mut diag = vec![0.0; nx];
    let r = md03bd(Xinit::Given, Md03Scale::Internal, Md03Cond::Estimate, &mut prob, nsmp * l, opt, &mut x[..nx], &mut diag)?;
    out.nfev = iw1 + r.nfev;
    out.njev = iw2 + r.njev;
    out.fnorm = r.fnorm;
    out.iter = r.iter;
    out.par = r.par;
    out.ipvt = r.ipvt;
    out.ranks = r.ranks;
    out.iwarn = if r.iwarn < 0 { r.iwarn } else { out.iwarn + r.iwarn };
    Ok(out)
}
