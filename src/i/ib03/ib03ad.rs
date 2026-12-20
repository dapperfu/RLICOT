//! IB03AD: Wiener system identification (linear part by subspace methods,
//! static neural network nonlinearity), Levenberg-Marquardt with a Cholesky
//! or conjugate gradients step solver (SSS-IB03AD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::i::ib01::{
    ib01ad, ib01bd, ib01cd, Ib01bdJobck, Ib01bdMeth, Ib01cdComuse, Ib01mdAlg, Ib01mdState, Ib01myBatch, Ib01myConct,
    Ib01pdJob, Ib01qdJob, Ib01qdJobx0, Meth,
};
use crate::m::mb02::Ata;
use crate::m::md03::{md03ad, Md03adAlg, Md03adOptions, Md03adProblem, Xinit};
use crate::n::nf01::{nf01ba, nf01bb, nf01bu, nf01bw, Jtj, Nf01baOut, Nf01bbOut, Stor as JtjStor};
use crate::t::tb01::{tb01vd, tb01vy, Apply};
use crate::t::tf01::tf01mx;
use crate::types::Uplo;
use faer::{ColMut, ColRef, Mat, MatMut, MatRef};

/// INIT of IB03AD / IB03BD: which parts are initialized before the whole
/// optimization.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Ib03Init {
    /// 'L': the linear part only (subspace identification).
    Linear,
    /// 'S': the static nonlinearity only (from the given linear part).
    Static,
    /// 'B': both.
    Both,
    /// 'N': none; `x` holds all initial parameters.
    None,
}

impl Ib03Init {
    pub(crate) fn linear(self) -> bool {
        matches!(self, Ib03Init::Linear | Ib03Init::Both)
    }
    pub(crate) fn nonlinear(self) -> bool {
        matches!(self, Ib03Init::Static | Ib03Init::Both)
    }
}

/// Statistics of the nonlinear initialization step (one optimization per
/// output): maximal residual norm, total iterations, total CG iterations
/// (IB03AD only, 0 for IB03BD) and maximal final Levenberg factor.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Ib03InitStats {
    pub fnorm: f64,
    pub iter: usize,
    pub itercg: usize,
    pub par: f64,
}

/// Results of [`ib03ad`].
#[derive(Debug, Clone, PartialEq)]
pub struct Ib03adOut {
    /// Order of the linear part (estimated when `n` was `None`).
    pub n: usize,
    /// Total function evaluations (IWORK(1)) and Jacobian evaluations (IWORK(2)).
    pub nfev: usize,
    pub njev: usize,
    /// Whole optimization: residual norm, iterations, CG iterations and
    /// final Levenberg factor (DWORK(2:5)).
    pub fnorm: f64,
    pub iter: usize,
    pub itercg: usize,
    pub par: f64,
    /// Initialization step statistics (DWORK(6:10)) for INIT = S or B.
    pub init: Option<Ib03InitStats>,
    /// Reciprocal condition numbers of IB01BD and IB01CD (DWORK(11:)) for INIT = L or B.
    pub rcond: Vec<f64>,
    /// IWARN = k*100 + j*10 + i as documented (negative: user IFLAG).
    pub iwarn: i32,
}

/// Map a Computation error of an IB01 routine to INFO = 100*INFO.
pub(crate) fn x100(e: Error) -> Error {
    match e {
        Error::Computation { info, reason } => Error::Computation { info: 100 * info, reason },
        o => o,
    }
}

/// Checked dimensions shared by IB03AD and IB03BD.
pub(crate) struct Ib03Dims {
    pub m: usize,
    pub l: usize,
    pub nsmp: usize,
    pub bsn: usize,
    pub nths: usize,
}

/// Parameter checks of IB03AD/IB03BD (INFO = -4 .. -9, -14, -16, -18 in the Fortran).
pub(crate) fn ib03_check(
    init: Ib03Init,
    nobr: usize,
    n: Option<usize>,
    nn: usize,
    u: MatRef<'_, f64>,
    y: MatRef<'_, f64>,
    x: &[f64],
) -> Result<Ib03Dims> {
    let init1 = init.linear();
    let (m, l, nsmp) = (u.ncols(), y.ncols(), y.nrows());
    if init1 && nobr == 0 {
        return Err(Error::IllegalArgument("NOBR"));
    }
    if init1 && l == 0 {
        return Err(Error::IllegalArgument("L"));
    }
    if u.nrows() != nsmp {
        return Err(Error::IllegalArgument("U"));
    }
    if init1 && nsmp + 1 < 2 * (m + l + 1) * nobr {
        return Err(Error::IllegalArgument("NSMP"));
    }
    match n {
        None if !init1 => return Err(Error::IllegalArgument("N")),
        Some(k) if init1 && (k == 0 || k >= nobr) => return Err(Error::IllegalArgument("N")),
        _ => {}
    }
    let bsn = nn * (l + 2) + 1;
    let nths = bsn * l;
    if let Some(k) = n {
        if x.len() < nths + k * (m + l + 1) + l * m {
            return Err(Error::IllegalArgument("LX"));
        }
    }
    Ok(Ib03Dims { m, l, nsmp, bsn, nths })
}

/// The linear part found by [`ib03_linear`].
pub(crate) struct Ib03Linear {
    pub n: usize,
    /// Output of the linear part, NSMP-by-L.
    pub z: Mat<f64>,
    pub rcond: Vec<f64>,
    pub iwarn: i32,
}

/// INIT = L or B: IB01AD (MOESP, fast QR), IB01BD (combined MOESP+N4SID,
/// all matrices, no Kalman gain), IB01CD (x0 with B, D used), TF01MX for
/// the linear output and TB01VD for the output normal form parameters,
/// which are stored in `x[nths..]`. TB01VD errors give INFO + `tb_off`.
pub(crate) fn ib03_linear(
    alg: Ib01mdAlg,
    nobr: usize,
    n: Option<usize>,
    d: &Ib03Dims,
    u: MatRef<'_, f64>,
    y: MatRef<'_, f64>,
    x: &mut [f64],
    tb_off: i32,
) -> Result<Ib03Linear> {
    let (m, l, nsmp) = (d.m, d.l, d.nsmp);
    let nr = 2 * (m + l) * nobr;
    let mut r = Mat::<f64>::zeros(nr, nr);
    let mut st = Ib01mdState::default();
    let ad = ib01ad(Meth::Moesp, alg, false, Ib01myBatch::One, Ib01myConct::NotConnected, None, nobr, u, y, r.as_mut(), &mut st, -1.0, -1.0)
        .map_err(x100)?;
    let mut iwarn = 0;
    if ad.iwarn != 0 {
        iwarn = 100 * ad.iwarn;
    }
    let n = n.unwrap_or(ad.n);
    if n == 0 || n >= nobr {
        // IB01BD rejects the order (Fortran INFO = 100*INFOL, INFOL < 0).
        return Err(Error::IllegalArgument("N"));
    }
    if x.len() < d.nths + n * (m + l + 1) + l * m {
        return Err(Error::IllegalArgument("LX"));
    }
    let mut a = Mat::<f64>::zeros(n, n);
    let mut c = Mat::<f64>::zeros(l, n);
    let bd = ib01bd(Ib01bdMeth::Combined, Ib01pdJob::All, Ib01bdJobck::None, nobr, n, m, l, nsmp, r.as_mut(), a.as_mut(), c.as_mut(), -1.0)
        .map_err(x100)?;
    if bd.iwarn != 0 {
        iwarn = 100 * bd.iwarn;
    }
    let mut rcond = bd.rcond.to_vec();
    let mut b = bd.b.unwrap_or_else(|| Mat::zeros(n, m));
    let dm = bd.d.unwrap_or_else(|| Mat::zeros(l, m));
    let cd = ib01cd(Ib01qdJobx0::Compute, Ib01cdComuse::Use, Ib01qdJob::D, a.as_ref(), b.as_ref(), c.as_ref(), dm.as_ref(), u, y, -1.0)
        .map_err(|e| match e {
            Error::Computation { info: 1, reason } => Error::Computation { info: 1000, reason },
            o => x100(o),
        })?;
    if cd.iwarn != 0 {
        iwarn = 100 * cd.iwarn;
    }
    rcond.push(cd.rcond);
    let mut x0: Vec<f64> = cd.x0.iter().copied().collect();
    x0.resize(n, 0.0);
    let s = Mat::<f64>::from_fn(n + l, n + m, |i, j| match (i < n, j < n) {
        (true, true) => a[(i, j)],
        (true, false) => b[(i, j - n)],
        (false, true) => c[(i - n, j)],
        (false, false) => dm[(i - n, j - n)],
    });
    let mut xs = x0.clone();
    let z = tf01mx(s.as_ref(), u, ColMut::from_slice_mut(&mut xs))?;
    let theta = tb01vd(Apply::Bijective, a.as_mut(), b.as_mut(), c.as_mut(), dm.as_ref(), &mut x0).map_err(|e| match e {
        Error::Computation { info, reason } => Error::Computation { info: info + tb_off, reason },
        o => o,
    })?;
    let nl = theta.len().min(x.len() - d.nths);
    x[d.nths..d.nths + nl].copy_from_slice(&theta[..nl]);
    Ok(Ib03Linear { n, z, rcond, iwarn })
}

/// INIT = S only: rebuild the linear part from `x[nths..]` (TB01VY) and
/// return its output (TF01MX), NSMP-by-L.
pub(crate) fn ib03_linear_output(n: usize, d: &Ib03Dims, u: MatRef<'_, f64>, x: &[f64]) -> Result<Mat<f64>> {
    let (m, l) = (d.m, d.l);
    let mut a = Mat::<f64>::zeros(n, n);
    let mut b = Mat::<f64>::zeros(n, m);
    let mut c = Mat::<f64>::zeros(l, n);
    let mut dm = Mat::<f64>::zeros(l, m);
    let mut x0 = vec![0.0; n];
    tb01vy(Apply::Bijective, &x[d.nths..], a.as_mut(), b.as_mut(), c.as_mut(), dm.as_mut(), &mut x0)?;
    let s = Mat::<f64>::from_fn(n + l, n + m, |i, j| match (i < n, j < n) {
        (true, true) => a[(i, j)],
        (true, false) => b[(i, j - n)],
        (false, true) => c[(i - n, j)],
        (false, false) => dm[(i - n, j - n)],
    });
    tf01mx(s.as_ref(), u, ColMut::from_slice_mut(&mut x0))
}

/// Combine the warning of one initialization run into IWARN (Fortran loop 10/30).
pub(crate) fn ib03_init_warn(iwarn: i32, iwarnl: i32) -> i32 {
    if iwarn > 100 {
        iwarn.max((iwarn / 100) * 100 + 10 * iwarnl)
    } else {
        iwarn.max(10 * iwarnl)
    }
}

/// Single output static network fitted in the initialization (FCN = NF01BA).
struct Ib03adStatic<'a> {
    nn: usize,
    z: MatRef<'a, f64>,
    y: ColRef<'a, f64>,
}

impl Md03adProblem for Ib03adStatic<'_> {
    fn jac_shape(&self, m: usize, n: usize) -> (usize, usize) {
        (m, n)
    }
    fn fcn(&mut self, x: &[f64], e: &mut [f64]) -> Result<i32> {
        nf01ba(1, self.nn, self.z, self.y, x, e, MatMut::from_column_major_slice_mut(&mut [], 0, 0))?;
        Ok(0)
    }
    fn jac(&mut self, x: &[f64], e: &[f64], j: MatMut<'_, f64>, jte: &mut [f64]) -> Result<(i32, i64)> {
        let mut ec = e.to_vec();
        match nf01ba(2, self.nn, self.z, self.y, x, &mut ec, j)? {
            Nf01baOut::Jacobian { jte: Some(v), nfevl } => {
                for (t, s) in jte.iter_mut().zip(v.iter()) { *t = *s; }
                Ok((0, nfevl as i64))
            }
            _ => Err(Error::IllegalArgument("IFLAG")),
        }
    }
}

/// The whole Wiener system (FCN = NF01BB, JPJ = NF01BU / NF01BW).
/// `ipar` = (LTHS, L, NSMP, BSN, M, N, NN).
pub(crate) struct Ib03Whole<'a> {
    pub ipar: [usize; 7],
    pub u: MatRef<'a, f64>,
    pub y: MatRef<'a, f64>,
}

impl Ib03Whole<'_> {
    pub(crate) fn nfun(&self) -> usize {
        self.ipar[1] * self.ipar[2]
    }
    fn jpar(&self) -> [i32; 4] {
        [self.ipar[0] as i32, self.ipar[1] as i32, self.ipar[2] as i32, self.ipar[3] as i32]
    }
}

impl Md03adProblem for Ib03Whole<'_> {
    fn jac_shape(&self, m: usize, _n: usize) -> (usize, usize) {
        (m, self.ipar[3] + self.ipar[0])
    }
    fn fcn(&mut self, x: &[f64], e: &mut [f64]) -> Result<i32> {
        nf01bb(1, self.nfun(), &self.ipar, self.u, self.y, x, e, MatMut::from_column_major_slice_mut(&mut [], 0, 0))?;
        Ok(0)
    }
    fn jac(&mut self, x: &[f64], e: &[f64], j: MatMut<'_, f64>, jte: &mut [f64]) -> Result<(i32, i64)> {
        let mut ec = e.to_vec();
        match nf01bb(2, self.nfun(), &self.ipar, self.u, self.y, x, &mut ec, j)? {
            Nf01bbOut::Jacobian { nfevl, jte: v, .. } => {
                jte.copy_from_slice(&v[..jte.len()]);
                Ok((0, nfevl as i64))
            }
            _ => Err(Error::IllegalArgument("IFLAG")),
        }
    }
    fn jpj_direct(&mut self, uplo: Uplo, par: f64, j: MatRef<'_, f64>, ata: &mut Ata) -> Result<()> {
        let stor = match ata {
            Ata::Full(_) => JtjStor::Full,
            Ata::Packed(_) => JtjStor::Packed,
        };
        *ata = match nf01bu(stor, uplo, &self.jpar(), &[par], j)? {
            Jtj::Full(m) => Ata::Full(m),
            Jtj::Packed(p) => Ata::Packed(p),
        };
        Ok(())
    }
    fn jpj_iter(&mut self, par: f64, j: MatRef<'_, f64>, x: &mut [f64]) -> Result<()> {
        let [st, bn, bsm, bsn, ..] = self.ipar;
        nf01bw(st, bn, bsm, bsn, par, j, ColMut::from_slice_mut(x))
    }
}

/// IB03AD: identify a Wiener system (discrete-time linear part of order N
/// in output normal form followed by a one-hidden-layer tanh network with
/// NN neurons per output). `u` is NSMP-by-M, `y` NSMP-by-L; `x` (length at
/// least `(NN*(L+2)+1)*L + N*(L+M+1) + L*M`) holds the initial parameters
/// as INIT requires and the optimal ones on exit. `n = None` (Fortran
/// N < 0, INIT = L or B only) lets IB01AD estimate the order. `seed` is
/// DWORK(1:4) for the random initialization of the nonlinear part (the
/// same seed for every output).
///
/// Errors: IllegalArgument for the Fortran INFO < 0 cases (no workspace
/// errors); Computation with INFO = 100*k for IB01AD/IB01BD/IB01CD failures,
/// 4..6 for TB01VD, 10*i for the initialization and i for the whole
/// MD03AD optimization.
///
/// Purpose: Port of SLICOT IB03AD.
/// Rationale: Same steps as the Fortran; the FCN/JPJ routines (NF01BA with
/// NF01BV/NF01BX, NF01BB with NF01BU/NF01BW) are trait implementations.
/// Assumptions: The Fortran result with a large LDWORK. The Fortran tests a
/// stale INFOL after the initialization MD03AD calls; here their errors
/// are reported (INFO = 10*i) as documented.
/// Constraints: no workspace arguments; IWORK/DWORK outputs are fields of the result.
/// Reference: Req: SSS-IB03AD, plans/20261218_173616_complete-slicot-port.md
#[allow(clippy::too_many_arguments)]
pub fn ib03ad(
    init: Ib03Init,
    alg: Md03adAlg,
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
) -> Result<Ib03adOut> {
    let d = ib03_check(init, nobr, n, nn, u, y, x)?;
    let (m, l, nsmp, bsn, nths) = (d.m, d.l, d.nsmp, d.bsn, d.nths);
    let mut out = Ib03adOut { n: n.unwrap_or(0), nfev: 0, njev: 0, fnorm: 0.0, iter: 0, itercg: 0, par: 0.0, init: None, rcond: Vec::new(), iwarn: 0 };
    let mut z = Mat::<f64>::zeros(nsmp, l);
    if init.linear() {
        let lin = ib03_linear(Ib01mdAlg::FastQr, nobr, n, &d, u, y, x, 3)?;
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
        let opt = Md03adOptions { itmax: itmax1, nprint, tol: tol1, cgtol: tol1 };
        for i in 0..l {
            let mut prob = Ib03adStatic { nn, z: z.as_ref(), y: y.col(i) };
            let r = md03ad(Xinit::Random(seed), alg, &mut prob, nsmp, opt, &mut x[i * bsn..(i + 1) * bsn]).map_err(|e| match e {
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
            st.itercg += r.itercg;
            iw1 += r.nfev;
            iw2 += r.njev;
        }
        out.init = Some(st);
    }
    let mut prob = Ib03Whole { ipar: [lths, l, nsmp, bsn, m, n, nn], u, y };
    let opt = Md03adOptions { itmax: itmax2, nprint, tol: tol2, cgtol: tol2 };
    let r = md03ad(Xinit::Given, alg, &mut prob, nsmp * l, opt, &mut x[..nx])?;
    out.nfev = iw1 + r.nfev;
    out.njev = iw2 + r.njev;
    out.fnorm = r.fnorm;
    out.iter = r.iter;
    out.itercg = r.itercg;
    out.par = r.par;
    out.iwarn = if r.iwarn < 0 { r.iwarn } else { out.iwarn + r.iwarn };
    Ok(out)
}
