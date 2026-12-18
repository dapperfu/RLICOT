//! MD03BD: Levenberg-Marquardt minimisation of a sum of squares with
//! user-supplied function, QR factorisation and LM parameter routines (SSS-MD03BD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::aux::EPS;
use crate::la::dlarnv::{dlarnv, Dist};
use faer::{Mat, MatMut, MatRef};

/// XINIT: how the initial point is obtained.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Xinit {
    /// 'R': random point from DLARNV (uniform (-1,1)) with this seed
    /// (the Fortran's DWORK(1:4) entries; reduced as MD03BD does).
    Random([i32; 4]),
    /// 'G': `x` holds the given initial point.
    Given,
}

/// SCALE: variable scaling.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Md03Scale {
    /// 'I': internal scaling from the Jacobian column norms.
    Internal,
    /// 'S': `diag` holds positive user scale factors.
    Specified,
}

/// COND: whether LMPARM estimates condition numbers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Md03Cond {
    /// 'E': estimate condition numbers of the triangular factors.
    Estimate,
    /// 'N': only check for exact zero diagonal entries.
    NoEstimate,
}

/// The user routines FCN, QRFACT and LMPARM of MD03BD. The Jacobian
/// storage `j` is a `ldj`-by-`nc` matrix of the shape given by
/// [`jac_shape`](Md03bdProblem::jac_shape) (FCN with IFLAG = 3); its layout
/// is private to the implementation (full or compressed block form).
/// A returned `Err` maps to MD03BD INFO = 1, 2, 3, 4 as documented; a
/// negative returned flag asks MD03BD to stop (IWARN = flag).
pub trait Md03bdProblem {
    /// FCN, IFLAG = 3: the Jacobian storage shape `(ldj, nc)`.
    fn jac_shape(&self, m: usize, n: usize) -> (usize, usize);
    /// FCN, IFLAG = 1: `e = f(x)`. Returns IFLAG (negative to stop).
    fn fcn(&mut self, x: &[f64], e: &mut [f64]) -> Result<i32>;
    /// FCN, IFLAG = 2: Jacobian at `x` (`e` holds f(x)). Returns
    /// (IFLAG, NFEVL), NFEVL being the function evaluations used.
    fn jac(&mut self, x: &[f64], e: &[f64], j: MatMut<'_, f64>) -> Result<(i32, usize)>;
    /// FCN, IFLAG = 0: progress report every NPRINT iterations. Returns IFLAG.
    fn report(&mut self, _x: &[f64], _nfev: usize, _e: &[f64], _j: MatRef<'_, f64>) -> i32 {
        0
    }
    /// QRFACT: factor `j*P = Q*R` in place, set `ipvt` (P, 1-based as in
    /// SLICOT), `jnorms` (column norms of J), `e := Q'*e`; return GNORM.
    fn qrfact(&mut self, fnorm: f64, j: MatMut<'_, f64>, e: &mut [f64], jnorms: &mut [f64], ipvt: &mut [usize]) -> Result<f64>;
    /// LMPARM: given `delta`, update `par` and compute the step `x` and
    /// `rx`; `qtb` is Q'*e and `ranks` the IWORK(N+1:N+r) entries.
    #[allow(clippy::too_many_arguments)]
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
    ) -> Result<()>;
}

/// Scalar controls of MD03BD (negative / non-positive tolerances select the defaults).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Md03bdOptions {
    pub itmax: usize,
    pub factor: f64,
    pub nprint: usize,
    pub ftol: f64,
    pub xtol: f64,
    pub gtol: f64,
    pub tol: f64,
}

/// Results of MD03BD (the Fortran NFEV, NJEV, IWARN, DWORK(2:4) and
/// DWORK(5:), IWORK outputs).
#[derive(Debug, Clone)]
pub struct Md03bdResult {
    pub nfev: usize,
    pub njev: usize,
    /// Final residual norm ||e|| (DWORK(2)).
    pub fnorm: f64,
    pub iter: usize,
    /// Final Levenberg factor.
    pub par: f64,
    /// IWARN: termination reason (1..8), or the negative user IFLAG.
    pub iwarn: i32,
    /// Final Z*Q'*e (DWORK(5:4+M)).
    pub e: Vec<f64>,
    /// Final Jacobian storage as left by QRFACT/LMPARM.
    pub j: Mat<f64>,
    /// Permutation (IWORK(1:N), 1-based).
    pub ipvt: Vec<usize>,
    /// Ranks (IWORK(N+1:N+r)).
    pub ranks: Vec<usize>,
}

/// MD03BD: minimise `sum e_i(x)^2` over `x` (length `n <= m`) with a
/// trust-region Levenberg-Marquardt method (MINPACK LMDER structure).
/// `x` holds the initial point for `Xinit::Given` and the solution on exit;
/// `diag` holds the scale factors (input for `Specified`, output always).
///
/// Purpose: SLICOT LM driver; the problem-specific steps are user callbacks.
/// Rationale: A trait replaces the FCN/QRFACT/LMPARM externals and their IPAR/DPAR/workspace.
/// Reference: Req: SSS-MD03BD, plans/20261218_173616_complete-slicot-port.md
#[allow(clippy::too_many_arguments)]
pub fn md03bd<P: Md03bdProblem>(
    xinit: Xinit,
    scale: Md03Scale,
    cond: Md03Cond,
    prob: &mut P,
    m: usize,
    opt: Md03bdOptions,
    x: &mut [f64],
    diag: &mut [f64],
) -> Result<Md03bdResult> {
    let n = x.len();
    if n > m {
        return Err(Error::IllegalArgument("N"));
    }
    if opt.factor <= 0.0 || opt.factor.is_nan() {
        return Err(Error::IllegalArgument("FACTOR"));
    }
    if diag.len() != n {
        return Err(Error::IllegalArgument("DIAG"));
    }
    let iscal = scale == Md03Scale::Internal;
    if !iscal && diag.iter().any(|&d| d <= 0.0) {
        return Err(Error::IllegalArgument("DIAG"));
    }
    let mut res = Md03bdResult {
        nfev: 0,
        njev: 0,
        fnorm: 0.0,
        iter: 0,
        par: 0.0,
        iwarn: 0,
        e: vec![0.0; m],
        j: Mat::zeros(0, 0),
        ipvt: vec![0; n],
        ranks: Vec::new(),
    };
    if n == 0 {
        return Ok(res);
    }
    let (ldj, nc) = prob.jac_shape(m, n);
    let mut j = Mat::<f64>::zeros(ldj, nc);

    let nrm = |v: &[f64]| v.iter().map(|t| t * t).sum::<f64>().sqrt();
    let epsmch = EPS;
    let (mut ftdef, mut xtdef, mut gtdef, mut toldef) = (opt.ftol, opt.xtol, opt.gtol, opt.tol);
    if ftdef < 0.0 {
        ftdef = epsmch.sqrt();
    }
    if xtdef < 0.0 {
        xtdef = epsmch.sqrt();
    }
    if gtdef < 0.0 {
        gtdef = epsmch;
    }
    if toldef <= 0.0 {
        toldef = n as f64 * epsmch;
    }
    if let Xinit::Random(s) = xinit {
        let mut seed = [s[0] % 4096, s[1] % 4096, s[2] % 4096, (2 * s[3] + 1) % 4096];
        dlarnv(Dist::Uniform11, &mut seed, x)?;
    }

    let fcn_err = |_| Error::Computation { info: 1, reason: "FCN returned INFO <> 0 for IFLAG = 1" };
    let mut e = vec![0.0; m];
    let mut jnorms = vec![0.0; n];
    let (mut wa1, mut wa2, mut wa3) = (vec![0.0; n], vec![0.0; n], vec![0.0; m]);
    let mut par = 0.0;
    let mut iter = 1usize;
    let mut iwarn = 0i32;
    let mut iflag = prob.fcn(x, &mut e).map_err(fcn_err)?;
    res.nfev = 1;
    let mut fnorm = nrm(&e);
    let (mut delta, mut xnorm) = (0.0, 0.0);

    'outer: {
        if iflag < 0 || fnorm == 0.0 {
            break 'outer;
        }
        loop {
            let (fl, nfevl) = prob
                .jac(x, &e, j.as_mut())
                .map_err(|_| Error::Computation { info: 2, reason: "FCN returned INFO <> 0 for IFLAG = 2" })?;
            iflag = fl;
            res.nfev += nfevl;
            res.njev += 1;
            if iflag < 0 {
                break 'outer;
            }
            if opt.nprint > 0 && (iter - 1) % opt.nprint == 0 {
                iflag = prob.report(x, res.nfev, &e, j.as_ref());
                if iflag < 0 {
                    break 'outer;
                }
            }
            let gnorm = prob
                .qrfact(fnorm, j.as_mut(), &mut e, &mut jnorms, &mut res.ipvt)
                .map_err(|_| Error::Computation { info: 3, reason: "QRFACT returned INFO <> 0" })?;
            if iter == 1 {
                if iscal {
                    for k in 0..n {
                        diag[k] = if jnorms[k] == 0.0 { 1.0 } else { jnorms[k] };
                    }
                }
                for k in 0..n {
                    wa1[k] = diag[k] * x[k];
                }
                xnorm = nrm(&wa1);
                delta = opt.factor * xnorm;
                if delta == 0.0 {
                    delta = opt.factor;
                }
            } else if iscal {
                for k in 0..n {
                    diag[k] = diag[k].max(jnorms[k]);
                }
            }
            if gnorm <= gtdef {
                iwarn = 4;
                break 'outer;
            }
            loop {
                prob.lmparm(
                    cond,
                    j.as_mut(),
                    &res.ipvt,
                    diag,
                    &e,
                    delta,
                    &mut par,
                    &mut res.ranks,
                    &mut wa1,
                    &mut wa2,
                    toldef,
                )
                .map_err(|_| Error::Computation { info: 4, reason: "LMPARM returned INFO <> 0" })?;
                let temp1 = nrm(&wa2) / fnorm;
                for k in 0..n {
                    wa2[k] = diag[k] * wa1[k];
                    wa1[k] = x[k] - wa1[k];
                }
                let pnorm = nrm(&wa2);
                let temp2 = (par.sqrt() * pnorm) / fnorm;
                let prered = temp1 * temp1 + temp2 * temp2 / 0.5;
                let dirder = -(temp1 * temp1 + temp2 * temp2);
                if iter == 1 {
                    delta = delta.min(pnorm);
                }
                iflag = prob.fcn(&wa1, &mut wa3).map_err(fcn_err)?;
                res.nfev += 1;
                if iflag < 0 {
                    break 'outer;
                }
                let fnorm1 = nrm(&wa3);
                let mut actred = -1.0;
                if 0.1 * fnorm1 < fnorm {
                    actred = 1.0 - (fnorm1 / fnorm).powi(2);
                }
                let ratio = if prered != 0.0 { actred / prered } else { 0.0 };
                if ratio <= 0.25 {
                    let mut temp = if actred >= 0.0 { 0.5 } else { 0.5 * dirder / (dirder + 0.5 * actred) };
                    if 0.1 * fnorm1 >= fnorm || temp < 0.1 {
                        temp = 0.1;
                    }
                    delta = temp * delta.min(pnorm / 0.1);
                    par /= temp;
                } else if par == 0.0 || ratio >= 0.75 {
                    delta = pnorm / 0.5;
                    par *= 0.5;
                }
                if ratio >= 1e-4 {
                    for k in 0..n {
                        x[k] = wa1[k];
                        wa1[k] = diag[k] * x[k];
                    }
                    e.copy_from_slice(&wa3);
                    xnorm = nrm(&wa1);
                    fnorm = fnorm1;
                    iter += 1;
                }
                let fconv = actred.abs() <= ftdef && prered <= ftdef && 0.5 * ratio <= 1.0;
                if fconv {
                    iwarn = 1;
                }
                if delta <= xtdef * xnorm {
                    iwarn = 2;
                }
                if fconv && iwarn == 2 {
                    iwarn = 3;
                }
                if iwarn != 0 {
                    break 'outer;
                }
                if iter >= opt.itmax {
                    iwarn = 5;
                }
                if actred.abs() <= epsmch && prered <= epsmch && 0.5 * ratio <= 1.0 {
                    iwarn = 6;
                }
                if delta <= epsmch * xnorm {
                    iwarn = 7;
                }
                if gnorm <= epsmch {
                    iwarn = 8;
                }
                if iwarn != 0 {
                    break 'outer;
                }
                if ratio >= 1e-4 {
                    break;
                }
            }
        }
    }
    if iflag < 0 {
        iwarn = iflag;
    }
    if opt.nprint > 0 {
        let fl = prob.report(x, res.nfev, &e, j.as_ref());
        if fl < 0 {
            iwarn = fl;
        }
    }
    res.fnorm = fnorm;
    res.iter = iter;
    res.par = par;
    res.iwarn = iwarn;
    res.e = e;
    res.j = j;
    Ok(res)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Linear-in-parameters test problem e(x) = A x - b with a dense
    /// Jacobian, an unpivoted Householder QR and a plain LM step for the
    /// trust region (enough to exercise the driver).
    struct Lin {
        a: Mat<f64>,
        b: Vec<f64>,
        r: Mat<f64>,
    }

    impl Md03bdProblem for Lin {
        fn jac_shape(&self, m: usize, n: usize) -> (usize, usize) {
            (m, n)
        }
        fn fcn(&mut self, x: &[f64], e: &mut [f64]) -> Result<i32> {
            for i in 0..e.len() {
                e[i] = (0..x.len()).map(|k| self.a[(i, k)] * x[k]).sum::<f64>() - self.b[i];
            }
            Ok(0)
        }
        fn jac(&mut self, _x: &[f64], _e: &[f64], mut j: MatMut<'_, f64>) -> Result<(i32, usize)> {
            j.copy_from(&self.a);
            Ok((0, 0))
        }
        fn qrfact(&mut self, fnorm: f64, j: MatMut<'_, f64>, e: &mut [f64], jn: &mut [f64], ipvt: &mut [usize]) -> Result<f64> {
            let n = j.ncols();
            for k in 0..n {
                jn[k] = j.as_ref().col(k).norm_l2();
                ipvt[k] = k + 1;
            }
            let qr = j.as_ref().qr();
            let q = qr.compute_Q();
            self.r = qr.R().to_owned();
            let qte: Vec<f64> = (0..e.len()).map(|i| (0..e.len()).map(|l| q[(l, i)] * e[l]).sum()).collect();
            let mut g: f64 = 0.0;
            for k in 0..n {
                let s: f64 = (0..=k).map(|i| self.r[(i, k)] * qte[i]).sum();
                g = g.max((s / fnorm).abs() / jn[k]);
            }
            e.copy_from_slice(&qte);
            Ok(g)
        }
        fn lmparm(
            &mut self,
            _c: Md03Cond,
            _j: MatMut<'_, f64>,
            _p: &[usize],
            diag: &[f64],
            qtb: &[f64],
            delta: f64,
            par: &mut f64,
            _r: &mut Vec<usize>,
            x: &mut [f64],
            rx: &mut [f64],
            _tol: f64,
        ) -> Result<()> {
            // Solve (R'R + par D^2) x = R' qtb, raising par until ||D x|| <= delta.
            let n = x.len();
            let mut p = *par;
            loop {
                let rtr: Mat<f64> = self.r.transpose() * &self.r;
                let h = Mat::from_fn(n, n, |i, k| rtr[(i, k)] + if i == k { p * diag[i] * diag[i] } else { 0.0 });
                let g = Mat::from_fn(n, 1, |i, _| (0..=i).map(|l| self.r[(l, i)] * qtb[l]).sum());
                let s = faer::linalg::solvers::Solve::solve(&h.partial_piv_lu(), &g);
                let dx: f64 = (0..n).map(|i| (diag[i] * s[(i, 0)]).powi(2)).sum::<f64>().sqrt();
                if dx <= 1.1 * delta {
                    for i in 0..n {
                        x[i] = s[(i, 0)];
                    }
                    break;
                }
                p = if p == 0.0 { 1e-3 } else { 2.0 * p };
            }
            for i in 0..n {
                rx[i] = -(i..n).map(|k| self.r[(i, k)] * x[k]).sum::<f64>();
            }
            *par = p;
            Ok(())
        }
    }

    #[test]
    fn linear_least_squares() {
        let a = Mat::from_fn(5, 2, |i, k| if k == 0 { 1.0 } else { i as f64 });
        let b = vec![1.0, 3.1, 4.9, 7.2, 9.0];
        let mut p = Lin { a, b, r: Mat::zeros(0, 0) };
        let opt = Md03bdOptions { itmax: 100, factor: 100.0, nprint: 0, ftol: -1.0, xtol: -1.0, gtol: -1.0, tol: -1.0 };
        let mut x = vec![0.0, 0.0];
        let mut d = vec![0.0; 2];
        let r = md03bd(Xinit::Given, Md03Scale::Internal, Md03Cond::NoEstimate, &mut p, 5, opt, &mut x, &mut d).unwrap();
        // Normal equations solution: slope 2.01, intercept 1.02
        assert!((x[0] - 1.02).abs() < 1e-6 && (x[1] - 2.01).abs() < 1e-6, "{x:?} {r:?}");
        assert!(r.iwarn > 0 && r.nfev >= 1 && r.njev >= 1);
        let mut x = vec![0.0; 2];
        let r = md03bd(Xinit::Random([1, 2, 3, 4]), Md03Scale::Internal, Md03Cond::NoEstimate, &mut p, 5, opt, &mut x, &mut d).unwrap();
        assert!((x[1] - 2.01).abs() < 1e-6, "{r:?}");
        let mut d = vec![0.0; 2];
        assert!(md03bd(Xinit::Given, Md03Scale::Specified, Md03Cond::NoEstimate, &mut p, 5, opt, &mut x, &mut d).is_err());
    }
}
